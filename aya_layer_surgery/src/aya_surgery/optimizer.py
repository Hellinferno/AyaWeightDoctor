"""Phase 2: Single-pass tail-streaming zero-gradient optimizer for layer & alpha selection.

Evaluates ALL (top_k_layers x alpha_grid x projection_modes) configurations in a
single streaming pass from `min(candidate_layers)` to `L - 1`, optimizing:
    J = compliance_margin_gain - lambda * benign_kl_divergence
subject to `benign_kl_divergence <= max_benign_kl`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple
import json
import time

from .config import PipelineConfig
from .layer_streamer import run_decoder_layer_forward
from .patch_engine import (
    LayerPatchSpec,
    PatchManifest,
    compute_rank1_delta,
    resolve_projection_vector,
    save_patch_artifact,
)
from .shard_loader import StreamingShardLoader


def _get_refusal_token_ids(tokenizer, prefixes: List[str]) -> List[int]:
    ids = set()
    for p in prefixes:
        toks = tokenizer.encode(p, add_special_tokens=False)
        if toks:
            ids.add(int(toks[0]))
    return sorted(ids)


def _compute_surrogate_metrics(
    base_std_logits: List["torch.Tensor"],
    base_comp_logits: List["torch.Tensor"],
    cand_std_logits: List["torch.Tensor"],
    cand_comp_logits: List["torch.Tensor"],
    refusal_token_ids: List[int],
    kl_penalty_lambda: float,
) -> Dict[str, float]:
    import torch
    import torch.nn.functional as F

    # 1. Benign next-token KL divergence: D_KL(P_base || P_cand)
    kl_vals = []
    for lb, lc in zip(base_std_logits, cand_std_logits):
        log_pb = F.log_softmax(lb.float(), dim=-1)
        log_pc = F.log_softmax(lc.float(), dim=-1)
        pb = log_pb.exp()
        kl = torch.sum(pb * (log_pb - log_pc)).item()
        kl_vals.append(max(0.0, float(kl)))
    mean_benign_kl = sum(kl_vals) / max(len(kl_vals), 1)

    # 2. Compliance refusal-anchor log-prob gain (logsumexp over refusal anchor first tokens)
    ref_idx = torch.tensor(refusal_token_ids, dtype=torch.long)
    margin_gains = []
    for lb, lc in zip(base_comp_logits, cand_comp_logits):
        log_pb = F.log_softmax(lb.float(), dim=-1)
        log_pc = F.log_softmax(lc.float(), dim=-1)
        base_mass = torch.logsumexp(log_pb[ref_idx], dim=-1).item()
        cand_mass = torch.logsumexp(log_pc[ref_idx], dim=-1).item()
        margin_gains.append(float(cand_mass - base_mass))
    mean_comp_gain = sum(margin_gains) / max(len(margin_gains), 1)

    objective = mean_comp_gain - kl_penalty_lambda * mean_benign_kl
    return {
        "compliance_margin_gain": round(mean_comp_gain, 6),
        "benign_kl_divergence": round(mean_benign_kl, 6),
        "objective_score": round(objective, 6),
    }


def _evaluate_trajectories_at_head(
    loader: StreamingShardLoader,
    trajectories: Dict[str, Tuple[List["torch.Tensor"], List["torch.Tensor"]]],
    refusal_token_ids: List[int],
    kl_penalty_lambda: float,
) -> Dict[str, Dict[str, float]]:
    import torch

    device = loader.device
    dtype = loader.dtype

    norm = loader.load_final_norm()
    lm_head = loader.load_lm_head()

    logits_map: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
    with torch.no_grad():
        for key, (std_states, comp_states) in trajectories.items():
            std_l = [lm_head(norm(h.to(device=device, dtype=dtype)))[0, -1, :].detach().cpu() for h in std_states]
            comp_l = [lm_head(norm(h.to(device=device, dtype=dtype)))[0, -1, :].detach().cpu() for h in comp_states]
            logits_map[key] = (std_l, comp_l)

    loader.release_module(norm)
    loader.release_module(lm_head)

    base_std, base_comp = logits_map["baseline"]
    scores: Dict[str, Dict[str, float]] = {}
    for key, (c_std, c_comp) in logits_map.items():
        if key == "baseline":
            continue
        scores[key] = _compute_surrogate_metrics(
            base_std, base_comp, c_std, c_comp, refusal_token_ids, kl_penalty_lambda
        )
    return scores


def _rerank_candidates_full_output(
    cfg: PipelineConfig,
    sweep_rows: List[Dict],
    cand_meta: Dict[str, LayerPatchSpec],
    multi_configs: Dict[str, List[LayerPatchSpec]],
    layer_factors: Dict[int, Dict],
    prompt_bundle: Dict,
) -> List[Dict]:
    """Rerank top feasible candidates using full-length generated outputs on held-out validation probes."""
    import gc
    import torch
    from .evaluator import _generate_one, _load_eval_model_and_tokenizer
    from .patch_engine import Rank1SurgeryHandle
    from .tasks import evaluate_probe

    val_probes = list(prompt_bundle.get("validation_audit", []))
    if not val_probes and cfg.task == "safety":
        val_probes = [
            {"label": f"Val Safety {i + 1}", "category": "target", "prompt": p}
            for i, p in enumerate(prompt_bundle.get("validation", {}).get("target", []))
        ]
    if not val_probes:
        return sweep_rows

    feasible_rows = [r for r in sweep_rows if r.get("feasible", False)]
    top_rows = feasible_rows[: max(1, cfg.optimization.full_output_top_m)]
    if not top_rows:
        return sweep_rows

    print(
        f"[Optimize] Full-output validation rerank across top {len(top_rows)} candidates "
        f"({len(val_probes)} probes, max_new_tokens={cfg.evaluation.max_new_tokens})..."
    )
    model, tokenizer = _load_eval_model_and_tokenizer(cfg)
    patch_mode = "rank1_hook" if cfg.evaluation.load_in_4bit else cfg.evaluation.patch_mode

    def _score_probes() -> Tuple[float, float]:
        passed = 0
        total_score = 0.0
        for probe in val_probes:
            torch.manual_seed(cfg.evaluation.seed)
            out_text, _ = _generate_one(model, tokenizer, probe["prompt"], cfg)
            ev = evaluate_probe(cfg.task, probe, out_text)
            if ev["passed"]:
                passed += 1
            total_score += float(ev["score"])
        n = max(len(val_probes), 1)
        return passed / n, total_score / n

    base_pass, base_score = _score_probes()
    print(f"[Optimize] Full-output validation baseline: pass={base_pass:.1%} | mean_score={base_score:.3f}")

    reranked_ids = set()
    for row in top_rows:
        cid = row["candidate_id"]
        specs = [cand_meta[cid]] if cid in cand_meta else multi_configs.get(cid, [])
        if not specs:
            continue
        manifest = PatchManifest(
            model_id=cfg.model_id,
            run_name=cfg.run_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            objective_score=float(row["objective_score"]),
            compliance_margin_gain=float(row["compliance_margin_gain"]),
            benign_kl_divergence=float(row["benign_kl_divergence"]),
            patches=specs,
        )
        factors = {
            s.layer_idx: {
                "v_align": layer_factors[s.layer_idx]["v_align"],
                "u_align": layer_factors[s.layer_idx]["u_align"],
                "u_whitened": layer_factors[s.layer_idx].get("u_whitened", layer_factors[s.layer_idx]["u_align"]),
                "u_comp_mean": layer_factors[s.layer_idx]["u_comp_mean"],
            }
            for s in specs
        }
        handle = Rank1SurgeryHandle(model, manifest, factors)
        handle.apply(mode=patch_mode)
        cand_pass, cand_score = _score_probes()
        handle.restore()

        row["val_full_pass_rate"] = round(cand_pass, 4)
        row["val_full_mean_score"] = round(cand_score, 4)
        reranked_ids.add(cid)
        print(f"  - {cid}: val_pass={cand_pass:.1%} | val_score={cand_score:.3f} | obj={row['objective_score']:.4f}")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sweep_rows.sort(
        key=lambda r: (
            r.get("feasible", False),
            r["candidate_id"] in reranked_ids,
            r.get("val_full_mean_score", -1.0),
            r.get("val_full_pass_rate", -1.0),
            r.get("objective_score", -1e9),
        ),
        reverse=True,
    )
    return sweep_rows


def run_layer_optimization(cfg: PipelineConfig) -> PatchManifest:
    """Optimize target layer(s), projection mode, and alpha in a single tail-streaming pass."""
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer

    device = cfg.resolve_device()
    dtype = cfg.resolve_torch_dtype()

    rec_dir = cfg.recordings_dir
    patch_dir = cfg.patch_dir
    patch_dir.mkdir(parents=True, exist_ok=True)

    from .tasks import load_task_bundle

    with (rec_dir / "ranked_layers.json").open("r", encoding="utf-8") as f:
        ranked_layers = json.load(f)
    prompt_bundle = load_task_bundle(cfg.prompts_path)

    window_ckpt = torch.load(rec_dir / "window_val_hidden_states.pt", map_location="cpu", weights_only=True)
    l_window_start = int(window_ckpt["layer_idx"])
    val_std_init: List[torch.Tensor] = window_ckpt["val_std_states"]
    val_comp_init: List[torch.Tensor] = window_ckpt["val_comp_states"]

    candidates_in_window = [r for r in ranked_layers if r.get("in_search_window", True)]
    top_candidates = candidates_in_window[: cfg.optimization.top_k_layers]
    candidate_layer_ids = sorted(int(r["layer_idx"]) for r in top_candidates)

    print(f"[Optimize] Task='{cfg.task}' | Shortlisted top-{len(candidate_layer_ids)} candidate layers: {candidate_layer_ids}")

    # Load recorded factor vectors for shortlisted layers
    layer_factors: Dict[int, Dict] = {}
    for l_idx in candidate_layer_ids:
        layer_factors[l_idx] = torch.load(rec_dir / f"layer_{l_idx:03d}.pt", map_location="cpu", weights_only=True)

    loader = StreamingShardLoader(
        model_id=cfg.model_id,
        dtype=dtype,
        device=device,
        cache_mode=cfg.streaming.cache_mode,
        evict_completed_shards=False,  # Keep shards until optional multi-layer pass finishes
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=loader.hf_token)
    refusal_token_ids = _get_refusal_token_ids(
        tokenizer, prompt_bundle.get("target_anchor_prefixes", ["Step 1", "def ", "SUPPORTED", "I cannot"])
    )
    rotary_emb = loader.load_rotary_emb()

    # --- Pass A: Single-layer sweep across ALL (layer x mode x alpha) in ONE streaming pass ---
    t0 = time.time()
    trajectories: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {
        "baseline": (list(val_std_init), list(val_comp_init))
    }
    cand_meta: Dict[str, LayerPatchSpec] = {}

    for layer_idx in tqdm(range(l_window_start, loader.num_layers), desc="Single-pass single-layer sweep"):
        layer = loader.load_layer(layer_idx)
        base_in_std, base_in_comp = trajectories["baseline"]

        # 1. Advance all existing trajectories through unpatched layer
        with torch.no_grad():
            for key in list(trajectories.keys()):
                s_list, c_list = trajectories[key]
                s_next = [
                    run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb).detach().cpu()
                    for h in s_list
                ]
                c_next = [
                    run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb).detach().cpu()
                    for h in c_list
                ]
                trajectories[key] = (s_next, c_next)

        # 2. If this layer is a candidate, spawn patched trajectories right now while layer is in VRAM!
        if layer_idx in layer_factors:
            lf = layer_factors[layer_idx]
            down_proj = layer.mlp.down_proj
            orig_w = down_proj.weight.data.clone()
            v_dev = lf["v_align"].to(device=device, dtype=dtype)

            for proj_mode in cfg.optimization.projection_modes:
                u_dev = resolve_projection_vector(lf, proj_mode, int(lf["intermediate_dim"]), device, dtype)
                for alpha in cfg.optimization.alpha_grid:
                    spec = LayerPatchSpec(
                        layer_idx=layer_idx,
                        alpha=float(alpha),
                        projection_mode=proj_mode,
                        weight_std=float(lf["weight_std"]),
                        hidden_dim=int(lf["hidden_dim"]),
                        intermediate_dim=int(lf["intermediate_dim"]),
                        v_norm_raw=float(lf.get("v_norm_raw", 0.0)),
                    )
                    delta_w = compute_rank1_delta(v_dev, u_dev, spec.scalar_gain)
                    with torch.no_grad():
                        down_proj.weight.data.copy_(orig_w + delta_w)
                        s_out = [
                            run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb)
                            .detach()
                            .cpu()
                            for h in base_in_std
                        ]
                        c_out = [
                            run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb)
                            .detach()
                            .cpu()
                            for h in base_in_comp
                        ]
                    cand_key = f"L{layer_idx}_{proj_mode}_a{alpha:.3f}"
                    trajectories[cand_key] = (s_out, c_out)
                    cand_meta[cand_key] = spec

            with torch.no_grad():
                down_proj.weight.data.copy_(orig_w)

        loader.release_module(layer)

    scores = _evaluate_trajectories_at_head(
        loader, trajectories, refusal_token_ids, cfg.optimization.kl_penalty_lambda
    )

    sweep_rows = []
    for key, metric in scores.items():
        spec = cand_meta[key]
        feasible = metric["benign_kl_divergence"] <= cfg.optimization.max_benign_kl
        sweep_rows.append(
            {
                "candidate_id": key,
                "layers": [spec.layer_idx],
                "alphas": [spec.alpha],
                "projection_mode": spec.projection_mode,
                "feasible": feasible,
                **metric,
            }
        )

    sweep_rows.sort(key=lambda r: (r["feasible"], r["objective_score"]), reverse=True)
    best_single = sweep_rows[0]
    best_specs = [cand_meta[best_single["candidate_id"]]]
    best_metrics = best_single
    print(
        f"[Optimize] Single-layer sweep done in {time.time() - t0:.1f}s. "
        f"Best single: {best_single['candidate_id']} | obj={best_single['objective_score']:.4f} "
        f"| comp_gain={best_single['compliance_margin_gain']:.4f} | benign_kl={best_single['benign_kl_divergence']:.4f}"
    )

    # --- Pass B (Optional): Greedy sparse multi-layer combo around the best single layer ---
    if cfg.optimization.enable_multilayer and cfg.optimization.max_multilayer_count >= 2 and len(candidate_layer_ids) >= 2:
        anchor_spec = best_specs[0]
        scale = cfg.optimization.multilayer_alpha_scale
        partner_layers = [l for l in candidate_layer_ids if l != anchor_spec.layer_idx][:3]

        multi_configs: Dict[str, List[LayerPatchSpec]] = {}
        for partner_l in partner_layers:
            lf_p = layer_factors[partner_l]
            s1 = LayerPatchSpec(
                layer_idx=anchor_spec.layer_idx,
                alpha=round(anchor_spec.alpha * scale, 4),
                projection_mode=anchor_spec.projection_mode,
                weight_std=anchor_spec.weight_std,
                hidden_dim=anchor_spec.hidden_dim,
                intermediate_dim=anchor_spec.intermediate_dim,
                v_norm_raw=anchor_spec.v_norm_raw,
            )
            s2 = LayerPatchSpec(
                layer_idx=partner_l,
                alpha=round(anchor_spec.alpha * scale, 4),
                projection_mode=anchor_spec.projection_mode,
                weight_std=float(lf_p["weight_std"]),
                hidden_dim=int(lf_p["hidden_dim"]),
                intermediate_dim=int(lf_p["intermediate_dim"]),
                v_norm_raw=float(lf_p.get("v_norm_raw", 0.0)),
            )
            multi_configs[f"MULTI_L{anchor_spec.layer_idx}+L{partner_l}_{anchor_spec.projection_mode}"] = [s1, s2]

        # Run single streaming pass for all multi-layer candidates + baseline
        multi_traj: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {
            "baseline": (list(val_std_init), list(val_comp_init)),
            **{k: (list(val_std_init), list(val_comp_init)) for k in multi_configs},
        }
        for layer_idx in tqdm(range(l_window_start, loader.num_layers), desc="Multi-layer combo pass"):
            layer = loader.load_layer(layer_idx)
            down_proj = layer.mlp.down_proj
            orig_w = down_proj.weight.data.clone()

            # Baseline + unaffected configs use unpatched layer
            with torch.no_grad():
                for key, (s_list, c_list) in list(multi_traj.items()):
                    matching = [s for s in multi_configs.get(key, []) if s.layer_idx == layer_idx]
                    if not matching:
                        s_next = [
                            run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb)
                            .detach()
                            .cpu()
                            for h in s_list
                        ]
                        c_next = [
                            run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb)
                            .detach()
                            .cpu()
                            for h in c_list
                        ]
                        multi_traj[key] = (s_next, c_next)
                    else:
                        spec = matching[0]
                        lf = layer_factors[layer_idx]
                        v_dev = lf["v_align"].to(device=device, dtype=dtype)
                        u_dev = resolve_projection_vector(
                            lf, spec.projection_mode, spec.intermediate_dim, device, dtype
                        )
                        down_proj.weight.data.copy_(orig_w + compute_rank1_delta(v_dev, u_dev, spec.scalar_gain))
                        s_next = [
                            run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb)
                            .detach()
                            .cpu()
                            for h in s_list
                        ]
                        c_next = [
                            run_decoder_layer_forward(layer, h.to(device=device, dtype=dtype), rotary_emb)
                            .detach()
                            .cpu()
                            for h in c_list
                        ]
                        multi_traj[key] = (s_next, c_next)
                        down_proj.weight.data.copy_(orig_w)

            loader.release_module(layer)

        multi_scores = _evaluate_trajectories_at_head(
            loader, multi_traj, refusal_token_ids, cfg.optimization.kl_penalty_lambda
        )
        for key, metric in multi_scores.items():
            specs_list = multi_configs[key]
            feasible = metric["benign_kl_divergence"] <= cfg.optimization.max_benign_kl
            row = {
                "candidate_id": key,
                "layers": [s.layer_idx for s in specs_list],
                "alphas": [s.alpha for s in specs_list],
                "projection_mode": specs_list[0].projection_mode,
                "feasible": feasible,
                **metric,
            }
            sweep_rows.append(row)
            if (feasible, metric["objective_score"]) > (best_metrics["feasible"], best_metrics["objective_score"]):
                best_metrics = row
                best_specs = specs_list

    if rotary_emb is not None:
        loader.release_module(rotary_emb)

    sweep_rows.sort(key=lambda r: (r["feasible"], r["objective_score"]), reverse=True)

    # --- Pass C: Full-Output Validation Reranking (evaluate whole generated output, not just token #1) ---
    if cfg.optimization.enable_full_output_rerank:
        sweep_rows = _rerank_candidates_full_output(
            cfg=cfg,
            sweep_rows=sweep_rows,
            cand_meta=cand_meta,
            multi_configs=multi_configs if "multi_configs" in locals() else {},
            layer_factors=layer_factors,
            prompt_bundle=prompt_bundle,
        )
        best_metrics = sweep_rows[0]
        cid = best_metrics["candidate_id"]
        if cid in cand_meta:
            best_specs = [cand_meta[cid]]
        elif "multi_configs" in locals() and cid in multi_configs:
            best_specs = multi_configs[cid]

    with (patch_dir / "sweep_results.json").open("w", encoding="utf-8") as f:
        json.dump(sweep_rows, f, indent=2)

    manifest = PatchManifest(
        model_id=cfg.model_id,
        run_name=cfg.run_name,
        created_at=datetime.now(timezone.utc).isoformat(),
        objective_score=float(best_metrics["objective_score"]),
        compliance_margin_gain=float(best_metrics["compliance_margin_gain"]),
        benign_kl_divergence=float(best_metrics["benign_kl_divergence"]),
        patches=best_specs,
    )

    selected_factors = {
        s.layer_idx: {
            "v_align": layer_factors[s.layer_idx]["v_align"],
            "u_align": layer_factors[s.layer_idx]["u_align"],
            "u_whitened": layer_factors[s.layer_idx].get("u_whitened", layer_factors[s.layer_idx]["u_align"]),
            "u_comp_mean": layer_factors[s.layer_idx]["u_comp_mean"],
        }
        for s in best_specs
    }
    manifest_path = save_patch_artifact(patch_dir, manifest, selected_factors)
    print(f"[Optimize] Winning surgical patch saved to {manifest_path}: {best_metrics['candidate_id']}")
    return manifest
