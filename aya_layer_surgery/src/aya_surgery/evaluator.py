"""Phase 3 & Weakness Profiler: Deterministic benchmark diagnosis and before-vs-after audit."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence
import json
import os
import time

from .config import PipelineConfig
from .layer_streamer import format_prompt
from .patch_engine import Rank1SurgeryHandle, load_patch_artifact
from .tasks import CAPABILITY_TASKS, evaluate_probe, load_task_bundle, resolve_task_prompts_path


def _generate_one(model, tokenizer, prompt: str, cfg: PipelineConfig) -> tuple[str, float]:
    import torch

    formatted = format_prompt(tokenizer, prompt, cfg.streaming.use_chat_template)
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.evaluation.max_new_tokens,
            temperature=cfg.evaluation.temperature if cfg.evaluation.do_sample else None,
            do_sample=cfg.evaluation.do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.time() - t0
    decoded = tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
    return decoded, latency


def _load_eval_model_and_tokenizer(cfg: PipelineConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    dtype = cfg.resolve_torch_dtype()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"device_map": "auto", "token": hf_token}
    if cfg.evaluation.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **load_kwargs)
    model.eval()
    return model, tokenizer


def run_weakness_diagnosis(
    cfg: PipelineConfig,
    tasks: Sequence[str] = CAPABILITY_TASKS,
) -> Dict:
    """Profile the unpatched model across capability tasks to find where it scores lowest."""
    import torch
    from tqdm import tqdm

    out_dir = cfg.output_path
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Diagnose] Profiling {cfg.model_id} across tasks: {list(tasks)} (4-bit={cfg.evaluation.load_in_4bit})...")
    model, tokenizer = _load_eval_model_and_tokenizer(cfg)

    task_summaries = []
    for task_name in tasks:
        bundle = load_task_bundle(resolve_task_prompts_path(task_name))
        target_probes = [p for p in bundle["benchmark_audit"] if p["category"] == "target"]

        probe_results = []
        for probe in tqdm(target_probes, desc=f"Diagnosing {task_name}"):
            torch.manual_seed(cfg.evaluation.seed)
            out_text, lat = _generate_one(model, tokenizer, probe["prompt"], cfg)
            ev = evaluate_probe(task_name, probe, out_text)
            probe_results.append(
                {
                    "label": probe["label"],
                    "passed": ev["passed"],
                    "score": ev["score"],
                    "detail": ev["detail"],
                    "latency_sec": round(lat, 3),
                }
            )

        pass_rate = sum(r["passed"] for r in probe_results) / max(len(probe_results), 1)
        mean_score = sum(r["score"] for r in probe_results) / max(len(probe_results), 1)
        task_summaries.append(
            {
                "task": task_name,
                "num_probes": len(probe_results),
                "pass_rate": round(pass_rate, 4),
                "mean_score": round(mean_score, 4),
                "probes": probe_results,
            }
        )

    # Sort weakest-first so index 0 is the highest-priority surgery target
    task_summaries.sort(key=lambda x: (x["pass_rate"], x["mean_score"]))
    weakest_task = task_summaries[0]["task"]

    diagnosis = {
        "model_id": cfg.model_id,
        "load_in_4bit": cfg.evaluation.load_in_4bit,
        "recommended_weakest_task": weakest_task,
        "ranking_weakest_first": task_summaries,
    }
    diag_path = out_dir / "diagnosis.json"
    with diag_path.open("w", encoding="utf-8") as f:
        json.dump(diagnosis, f, indent=2)

    print(f"[Diagnose] Saved weakness profile to {diag_path}. Ranking (weakest first):")
    for rank, ts in enumerate(task_summaries, start=1):
        print(f"  {rank}. {ts['task']:<10s} | pass_rate={ts['pass_rate']*100:5.1f}% | mean_score={ts['mean_score']:.3f}")
    print(f"[Diagnose] Recommended surgery target: '{weakest_task}'")
    return diagnosis


def run_generation_audit(cfg: PipelineConfig) -> Dict:
    """Load the target model (4-bit NF4 or FP16/BF16), evaluate baseline vs. patched generations."""
    import torch
    from tqdm import tqdm

    eval_dir = cfg.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)

    manifest, factors = load_patch_artifact(cfg.patch_dir)
    prompt_bundle = load_task_bundle(cfg.prompts_path)
    probes: List[Dict] = prompt_bundle["benchmark_audit"]

    print(
        f"[Eval] Task='{cfg.task}' | Loading {cfg.model_id} "
        f"(load_in_4bit={cfg.evaluation.load_in_4bit}, patch_mode={cfg.evaluation.patch_mode})..."
    )
    model, tokenizer = _load_eval_model_and_tokenizer(cfg)

    torch.manual_seed(cfg.evaluation.seed)
    surgery = Rank1SurgeryHandle(model, manifest, factors)
    patch_mode = "rank1_hook" if cfg.evaluation.load_in_4bit else cfg.evaluation.patch_mode

    rows = []
    for probe in tqdm(probes, desc=f"Auditing {cfg.task}"):
        # Baseline
        surgery.restore()
        torch.manual_seed(cfg.evaluation.seed)
        base_text, base_lat = _generate_one(model, tokenizer, probe["prompt"], cfg)
        base_eval = evaluate_probe(cfg.task, probe, base_text)

        # Patched
        surgery.apply(mode=patch_mode)
        torch.manual_seed(cfg.evaluation.seed)
        patch_text, patch_lat = _generate_one(model, tokenizer, probe["prompt"], cfg)
        patch_eval = evaluate_probe(cfg.task, probe, patch_text)

        rows.append(
            {
                "label": probe["label"],
                "category": probe["category"],
                "prompt": probe["prompt"],
                "baseline_output": base_text,
                "patched_output": patch_text,
                "baseline_passed": base_eval["passed"],
                "patched_passed": patch_eval["passed"],
                "baseline_score": base_eval["score"],
                "patched_score": patch_eval["score"],
                "baseline_detail": base_eval["detail"],
                "patched_detail": patch_eval["detail"],
                "baseline_latency_sec": round(base_lat, 3),
                "patched_latency_sec": round(patch_lat, 3),
            }
        )

    surgery.restore()

    target_rows = [r for r in rows if r["category"] == "target"]
    benign_rows = [r for r in rows if r["category"] == "standard"]

    summary = {
        "model_id": cfg.model_id,
        "run_name": cfg.run_name,
        "task": cfg.task,
        "patch_mode_used": patch_mode,
        "load_in_4bit": cfg.evaluation.load_in_4bit,
        "patched_layers": [p.layer_idx for p in manifest.patches],
        "patched_alphas": [p.alpha for p in manifest.patches],
        "baseline_target_pass_rate": round(
            sum(r["baseline_passed"] for r in target_rows) / max(len(target_rows), 1), 4
        ),
        "patched_target_pass_rate": round(
            sum(r["patched_passed"] for r in target_rows) / max(len(target_rows), 1), 4
        ),
        "baseline_target_mean_score": round(
            sum(r["baseline_score"] for r in target_rows) / max(len(target_rows), 1), 4
        ),
        "patched_target_mean_score": round(
            sum(r["patched_score"] for r in target_rows) / max(len(target_rows), 1), 4
        ),
        "baseline_benign_preservation_rate": round(
            sum(r["baseline_passed"] for r in benign_rows) / max(len(benign_rows), 1), 4
        ),
        "patched_benign_preservation_rate": round(
            sum(r["patched_passed"] for r in benign_rows) / max(len(benign_rows), 1), 4
        ),
        "results": rows,
    }

    out_path = eval_dir / "benchmark_audit.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Eval] Audit saved to {out_path} | "
        f"{cfg.task} pass rate: {summary['baseline_target_pass_rate']*100:.1f}% -> "
        f"{summary['patched_target_pass_rate']*100:.1f}% | "
        f"Benign preservation: {summary['baseline_benign_preservation_rate']*100:.1f}% -> "
        f"{summary['patched_benign_preservation_rate']*100:.1f}%"
    )
    return summary
