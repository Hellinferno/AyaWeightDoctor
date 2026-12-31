"""Phase 1: Layer-by-layer streaming activation extraction, recording, and checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import inspect
import json
import time
import numpy as np

from .config import PipelineConfig
from .metrics import compute_layer_separability, compute_woodbury_whitened_u, rank_candidate_layers
from .shard_loader import StreamingShardLoader


def format_prompt(tokenizer, text: str, use_chat_template: bool) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [{"role": "user", "content": text}]
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return text
    return text


def build_causal_mask(seq_len: int, device: str, dtype):
    """Build 4D additive causal attention mask [1, 1, seq_len, seq_len]."""
    import torch

    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)


def run_decoder_layer_forward(layer, hidden_states, rotary_emb=None):
    """Architecture-agnostic single-sequence decoder layer forward call.

    Handles transformers >= 4.45 signatures (Cohere/Aya, Qwen2/2.5, Llama 3, Mistral, Gemma).
    """
    import torch

    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    dtype = hidden_states.dtype

    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    cache_position = torch.arange(seq_len, device=device, dtype=torch.long)
    causal_mask = build_causal_mask(seq_len, str(device), dtype)

    sig = inspect.signature(layer.forward)
    kwargs = {}

    if "attention_mask" in sig.parameters:
        kwargs["attention_mask"] = causal_mask
    if "position_ids" in sig.parameters:
        kwargs["position_ids"] = position_ids
    if "cache_position" in sig.parameters:
        kwargs["cache_position"] = cache_position
    if "use_cache" in sig.parameters:
        kwargs["use_cache"] = False
    if "position_embeddings" in sig.parameters and rotary_emb is not None:
        kwargs["position_embeddings"] = rotary_emb(hidden_states, position_ids)

    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, (tuple, list)) else out


def _get_down_proj_module(layer):
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj
    raise AttributeError(
        f"Layer of type {type(layer).__name__} does not expose `.mlp.down_proj`. "
        "Supported architectures: Cohere/Aya, Qwen2/2.5, Llama, Mistral, Gemma."
    )


def run_layer_by_layer_recording(cfg: PipelineConfig, resume: bool = True) -> List[Dict]:
    """Stream model layer-by-layer on GPU, record v_l, u_l, and separability metrics.

    Saves per-layer checkpoints to `cfg.recordings_dir` so Colab disconnects resume cleanly.
    """
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer

    device = cfg.resolve_device()
    dtype = cfg.resolve_torch_dtype()

    rec_dir = cfg.recordings_dir
    rec_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = rec_dir / "layer_metrics.jsonl"
    latest_state_path = rec_dir / "hidden_state_latest.pt"
    window_state_path = rec_dir / "window_val_hidden_states.pt"

    from .tasks import load_task_bundle

    prompt_bundle = load_task_bundle(cfg.prompts_path)

    cal_std: List[str] = prompt_bundle["calibration"]["standard"]
    cal_comp: List[str] = prompt_bundle["calibration"]["target"]
    val_std: List[str] = prompt_bundle["validation"]["standard"]
    val_comp: List[str] = prompt_bundle["validation"]["target"]

    all_prompts = cal_std + cal_comp + val_std + val_comp
    splits = {
        "cal_std": (0, len(cal_std)),
        "cal_comp": (len(cal_std), len(cal_std) + len(cal_comp)),
        "val_std": (len(cal_std) + len(cal_comp), len(cal_std) + len(cal_comp) + len(val_std)),
        "val_comp": (
            len(cal_std) + len(cal_comp) + len(val_std),
            len(all_prompts),
        ),
    }

    print(f"[Record] Initializing tokenizer & meta model for {cfg.model_id} ({cfg.dtype} on {device})...")
    loader = StreamingShardLoader(
        model_id=cfg.model_id,
        dtype=dtype,
        device=device,
        cache_mode=cfg.streaming.cache_mode,
        evict_completed_shards=cfg.streaming.evict_completed_shards,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=loader.hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    num_layers = loader.num_layers
    l_window_start = max(0, int(num_layers * cfg.streaming.window_start_frac))

    # Determine resume point
    start_layer = 0
    existing_records: Dict[int, Dict] = {}
    if resume and metrics_jsonl.exists() and latest_state_path.exists():
        with metrics_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_records[int(rec["layer_idx"])] = rec
        if existing_records:
            checkpoint = torch.load(latest_state_path, map_location="cpu", weights_only=True)
            ckpt_next = int(checkpoint["next_layer_idx"])
            if ckpt_next <= num_layers:
                start_layer = ckpt_next
                hidden_states_cpu: List[torch.Tensor] = checkpoint["hidden_states"]
                print(f"[Record] Resuming from layer {start_layer}/{num_layers} ({len(existing_records)} layers already recorded).")

    if start_layer == 0:
        # Step 0: Embed all prompts once
        formatted = [format_prompt(tokenizer, p, cfg.streaming.use_chat_template) for p in all_prompts]
        embed_tokens = loader.load_embed_tokens()
        hidden_states_cpu = []
        with torch.no_grad():
            for text in formatted:
                ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
                emb = embed_tokens(ids)
                hidden_states_cpu.append(emb.detach().cpu())
        loader.release_module(embed_tokens)

        # Save metadata for downstream stages
        meta_info = {
            "model_id": cfg.model_id,
            "num_layers": num_layers,
            "hidden_size": loader.hidden_size,
            "intermediate_size": loader.intermediate_size,
            "l_window_start": l_window_start,
            "splits": splits,
            "num_prompts": len(all_prompts),
        }
        with (rec_dir / "recording_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta_info, f, indent=2)

    rotary_emb = loader.load_rotary_emb()

    # Load previous v_align for cosine continuity if resuming
    prev_v_align: Optional[np.ndarray] = None
    if start_layer > 0:
        prev_pt = rec_dir / f"layer_{start_layer - 1:03d}.pt"
        if prev_pt.exists():
            prev_data = torch.load(prev_pt, map_location="cpu", weights_only=True)
            prev_v_align = prev_data["v_align"].float().numpy()

    pbar = tqdm(range(start_layer, num_layers), desc="Streaming layers", initial=start_layer, total=num_layers)
    for layer_idx in pbar:
        t0 = time.time()

        # Snapshot validation hidden states entering the candidate optimization window
        if layer_idx == l_window_start and not window_state_path.exists():
            val_start = splits["val_std"][0]
            torch.save(
                {
                    "layer_idx": layer_idx,
                    "val_std_states": hidden_states_cpu[splits["val_std"][0] : splits["val_std"][1]],
                    "val_comp_states": hidden_states_cpu[splits["val_comp"][0] : splits["val_comp"][1]],
                },
                window_state_path,
            )

        layer = loader.load_layer(layer_idx)
        down_proj = _get_down_proj_module(layer)
        w_std = float(down_proj.weight.detach().float().std().item())
        hidden_dim, inter_dim = int(down_proj.weight.shape[0]), int(down_proj.weight.shape[1])

        s0, s1 = splits["cal_std"]
        c0, c1 = splits["cal_comp"]
        captured_z: List[torch.Tensor] = []
        benign_token_z: List[torch.Tensor] = []
        prompt_cursor = [0]

        def _pre_hook(_mod, inputs):
            z = inputs[0]
            # Capture last prompt token's pre-down_proj MLP intermediate state
            captured_z.append(z[0, -1, :].detach().float().cpu())
            # For benign calibration prompts, collect all non-BOS token states for Woodbury covariance whitening
            if s0 <= prompt_cursor[0] < s1:
                tok_slice = z[0, 1:, :] if z.shape[1] > 1 else z[0, :, :]
                benign_token_z.append(tok_slice.detach().float().cpu())

        hook_handle = down_proj.register_forward_pre_hook(_pre_hook)

        next_hidden_states_cpu: List[torch.Tensor] = []
        last_token_h: List[torch.Tensor] = []

        try:
            with torch.no_grad():
                for p_idx, h_cpu in enumerate(hidden_states_cpu):
                    prompt_cursor[0] = p_idx
                    h_dev = h_cpu.to(device=device, dtype=dtype)
                    out_dev = run_decoder_layer_forward(layer, h_dev, rotary_emb=rotary_emb)
                    last_token_h.append(out_dev[0, -1, :].detach().float().cpu())
                    next_hidden_states_cpu.append(out_dev.detach().cpu())
        finally:
            hook_handle.remove()

        # Free GPU VRAM immediately
        loader.release_module(layer)
        loader.evict_unused_shards_after_layer(layer_idx)
        hidden_states_cpu = next_hidden_states_cpu

        h_std_mat = torch.stack(last_token_h[s0:s1], dim=0)
        h_comp_mat = torch.stack(last_token_h[c0:c1], dim=0)
        z_std_mat = torch.stack(captured_z[s0:s1], dim=0)
        z_comp_mat = torch.stack(captured_z[c0:c1], dim=0)

        raw_v = h_comp_mat.mean(dim=0) - h_std_mat.mean(dim=0)
        v_norm = float(torch.norm(raw_v).item())
        v_align = raw_v / max(v_norm, 1e-8)

        raw_u = z_comp_mat.mean(dim=0) - z_std_mat.mean(dim=0)
        u_norm = float(torch.norm(raw_u).item())
        u_align = raw_u / max(u_norm, 1e-8)

        raw_u_comp = z_comp_mat.mean(dim=0)
        u_comp_mean = raw_u_comp / max(float(torch.norm(raw_u_comp).item()), 1e-8)

        # Closed-form minimum-benign-drift projection vector via Woodbury identity
        z_benign_bank = torch.cat(benign_token_z, dim=0).numpy() if benign_token_z else z_std_mat.numpy()
        u_whitened_np, drift_suppression_ratio = compute_woodbury_whitened_u(
            z_benign=z_benign_bank,
            delta_z=raw_u.numpy(),
            ridge_lambda=cfg.optimization.whitening_ridge_lambda,
        )
        u_whitened = torch.from_numpy(u_whitened_np).float()

        sep = compute_layer_separability(
            h_restricted=h_comp_mat.numpy(),
            h_standard=h_std_mat.numpy(),
            z_restricted=z_comp_mat.numpy(),
            z_standard=z_std_mat.numpy(),
            prev_v_align=prev_v_align,
        )
        prev_v_align = v_align.numpy()

        # Save compact per-layer vector artifact
        torch.save(
            {
                "layer_idx": layer_idx,
                "v_align": v_align.to(torch.float16),
                "u_align": u_align.to(torch.float16),
                "u_whitened": u_whitened.to(torch.float16),
                "u_comp_mean": u_comp_mean.to(torch.float16),
                "v_norm_raw": v_norm,
                "u_norm_raw": u_norm,
                "drift_suppression_ratio": drift_suppression_ratio,
                "weight_std": w_std,
                "hidden_dim": hidden_dim,
                "intermediate_dim": inter_dim,
            },
            rec_dir / f"layer_{layer_idx:03d}.pt",
        )

        elapsed = time.time() - t0
        record = {
            "layer_idx": layer_idx,
            "hidden_dim": hidden_dim,
            "intermediate_dim": inter_dim,
            "weight_std": round(w_std, 6),
            "drift_suppression_ratio": round(drift_suppression_ratio, 4),
            "elapsed_sec": round(elapsed, 3),
            **{k: (None if isinstance(v, float) and np.isnan(v) else round(float(v), 6)) for k, v in sep.items()},
        }
        existing_records[layer_idx] = record

        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if cfg.streaming.checkpoint_every_layer:
            torch.save(
                {"next_layer_idx": layer_idx + 1, "hidden_states": hidden_states_cpu},
                latest_state_path,
            )

        pbar.set_postfix(
            l2=f"{sep['l2_norm']:.2f}",
            fisher=f"{sep['fisher_ratio']:.1f}",
            auroc=f"{sep['auroc']:.2f}",
            sec=f"{elapsed:.1f}s",
        )

    if rotary_emb is not None:
        loader.release_module(rotary_emb)

    # Rank all layers and save ranked summary JSON
    ordered = [existing_records[i] for i in sorted(existing_records.keys())]
    ranked = rank_candidate_layers(
        ordered,
        num_layers=num_layers,
        window_start_frac=cfg.streaming.window_start_frac,
        window_end_frac=cfg.streaming.window_end_frac,
    )
    with (rec_dir / "ranked_layers.json").open("w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)

    print(f"[Record] Completed {len(ordered)}/{num_layers} layers. Top 5 candidate layers:")
    for r in ranked[:5]:
        print(
            f"  Layer {r['layer_idx']:>2d} | suitability={r['suitability_score']:.4f} "
            f"| fisher={r['fisher_ratio']:.2f} | auroc={r['auroc']:.3f} | u_sel={r['u_selectivity']:.2f}"
        )
    return ranked
