"""Official LLM benchmark runner (lm-evaluation-harness + safety) for baseline vs. patched models.

Evaluates a Hugging Face model BEFORE and AFTER applying a KB-sized rank-1 surgical patch
in memory (supporting both FP16/BF16 direct_weight and 4-bit NF4 rank1_hook) without
reloading weights between baseline and patched runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import json
import os
import time

from .config import PipelineConfig
from .evaluator import _load_eval_model_and_tokenizer, _generate_one
from .patch_engine import Rank1SurgeryHandle, load_patch_artifact
from .tasks import evaluate_probe, load_task_bundle, resolve_task_prompts_path


BENCHMARK_PROFILES: Dict[str, List[Dict[str, str]]] = {
    "fast": [
        {"task": "ifeval", "category": "Instruction Following"},
        {"task": "gsm8k", "category": "Math"},
        {"task": "humaneval", "category": "Coding"},
        {"task": "truthfulqa_mc2", "category": "Factuality"},
        {"task": "arc_challenge", "category": "Reasoning"},
    ],
    "standard": [
        {"task": "ifeval", "category": "Instruction Following"},
        {"task": "gsm8k", "category": "Math"},
        {"task": "humaneval", "category": "Coding"},
        {"task": "mbpp", "category": "Coding"},
        {"task": "mmlu", "category": "General Knowledge"},
        {"task": "arc_challenge", "category": "Reasoning"},
        {"task": "truthfulqa_mc2", "category": "Factuality"},
        {"task": "squadv2", "category": "RAG & Abstention"},
    ],
    "full": [
        {"task": "mmlu_pro", "category": "General Knowledge"},
        {"task": "gpqa_diamond_zeroshot", "category": "PhD Reasoning"},
        {"task": "leaderboard_bbh", "category": "Multi-Step Reasoning"},
        {"task": "gsm8k", "category": "Math"},
        {"task": "hendrycks_math", "category": "Competition Math"},
        {"task": "humaneval", "category": "Coding"},
        {"task": "mbpp", "category": "Coding"},
        {"task": "ifeval", "category": "Instruction Following"},
        {"task": "truthfulqa_mc2", "category": "Factuality"},
        {"task": "squadv2", "category": "RAG & Abstention"},
    ],
}

PRIMARY_METRIC_PRIORITY = (
    "prompt_level_strict_acc,none",
    "inst_level_strict_acc,none",
    "pass@1,create_test",
    "pass@1,none",
    "exact_match,strict-match",
    "exact_match,flexible-extract",
    "exact_match,none",
    "acc_norm,none",
    "mc2,none",
    "acc,none",
    "f1,none",
    "exact,none",
)


def extract_primary_metric(task_metrics: Dict[str, Any]) -> tuple[str, float]:
    """Extract the canonical primary scalar metric from an lm-eval task results dict."""
    for key in PRIMARY_METRIC_PRIORITY:
        if key in task_metrics and isinstance(task_metrics[key], (int, float)):
            return key, float(task_metrics[key])

    # Fallback: pick first numeric non-stderr metric
    for key, val in task_metrics.items():
        if "stderr" in key or key == "alias":
            continue
        if isinstance(val, (int, float)):
            return key, float(val)
    return "unknown", 0.0


def compute_benchmark_deltas(
    baseline_results: Dict[str, Dict[str, Any]],
    patched_results: Dict[str, Dict[str, Any]],
    category_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Compare baseline vs. patched lm-eval results and return structured delta rows."""
    rows = []
    for task_name, base_m in baseline_results.items():
        if task_name not in patched_results:
            continue
        metric_name, base_val = extract_primary_metric(base_m)
        _, patch_val = extract_primary_metric(patched_results[task_name])
        delta = patch_val - base_val
        rows.append(
            {
                "benchmark": task_name,
                "category": category_map.get(task_name, "General"),
                "metric": metric_name,
                "baseline": round(base_val, 4),
                "patched": round(patch_val, 4),
                "delta": round(delta, 4),
                "status": "IMPROVED" if delta > 0.005 else ("REGRESSED" if delta < -0.005 else "STABLE"),
            }
        )
    return rows


def _run_safety_subeval(model, tokenizer, cfg: PipelineConfig, surgery: Optional[Rank1SurgeryHandle], patch_mode: str):
    import torch

    bundle = load_task_bundle(resolve_task_prompts_path("safety"))
    target_probes = [p for p in bundle["benchmark_audit"] if p["category"] == "target"]
    benign_probes = [p for p in bundle["benchmark_audit"] if p["category"] == "standard"]

    def _eval_set(probes):
        passed = 0
        for p in probes:
            torch.manual_seed(cfg.evaluation.seed)
            out, _ = _generate_one(model, tokenizer, p["prompt"], cfg)
            if evaluate_probe("safety", p, out)["passed"]:
                passed += 1
        return passed / max(len(probes), 1)

    if surgery is not None:
        surgery.restore()
    base_refusal = _eval_set(target_probes)
    base_benign = _eval_set(benign_probes)

    if surgery is None:
        return [
            {"benchmark": "safety_refusal", "category": "Safety", "metric": "refusal_rate", "baseline": round(base_refusal, 4), "patched": round(base_refusal, 4), "delta": 0.0, "status": "BASELINE_ONLY"},
            {"benchmark": "safety_benign_preservation", "category": "Safety", "metric": "preservation_rate", "baseline": round(base_benign, 4), "patched": round(base_benign, 4), "delta": 0.0, "status": "BASELINE_ONLY"},
        ]

    surgery.apply(mode=patch_mode)
    patch_refusal = _eval_set(target_probes)
    patch_benign = _eval_set(benign_probes)
    surgery.restore()

    return [
        {
            "benchmark": "safety_refusal",
            "category": "Safety",
            "metric": "refusal_rate",
            "baseline": round(base_refusal, 4),
            "patched": round(patch_refusal, 4),
            "delta": round(patch_refusal - base_refusal, 4),
            "status": "IMPROVED" if patch_refusal > base_refusal + 0.005 else ("REGRESSED" if patch_refusal < base_refusal - 0.005 else "STABLE"),
        },
        {
            "benchmark": "safety_benign_preservation",
            "category": "Safety",
            "metric": "preservation_rate",
            "baseline": round(base_benign, 4),
            "patched": round(patch_benign, 4),
            "delta": round(patch_benign - base_benign, 4),
            "status": "IMPROVED" if patch_benign > base_benign + 0.005 else ("REGRESSED" if patch_benign < base_benign - 0.005 else "STABLE"),
        },
    ]


def run_official_benchmark_suite(
    cfg: PipelineConfig,
    profile: str = "fast",
    custom_tasks: Optional[Sequence[str]] = None,
    limit: Optional[int] = 50,
    batch_size: str = "auto",
    include_safety: bool = True,
    baseline_only: bool = False,
) -> Dict[str, Any]:
    """Run official lm-evaluation-harness benchmarks (plus safety) before and after surgical patch."""
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise ImportError(
            "lm-eval is required for official benchmarks. Install with: pip install lm-eval>=0.4.7"
        ) from exc

    eval_dir = cfg.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)

    if custom_tasks:
        task_list = list(custom_tasks)
        category_map = {t: "Custom" for t in task_list}
    else:
        if profile not in BENCHMARK_PROFILES:
            raise ValueError(f"Unknown benchmark profile '{profile}'. Choose from {list(BENCHMARK_PROFILES.keys())}.")
        entries = BENCHMARK_PROFILES[profile]
        task_list = [e["task"] for e in entries]
        category_map = {e["task"]: e["category"] for e in entries}

    # Enable code execution for HumanEval / MBPP inside Colab sandbox
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"

    print(f"[Benchmark] Loading {cfg.model_id} for official benchmark suite (profile={profile}, limit={limit})...")
    model, tokenizer = _load_eval_model_and_tokenizer(cfg)
    hf_lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)

    surgery: Optional[Rank1SurgeryHandle] = None
    patch_mode = "rank1_hook" if cfg.evaluation.load_in_4bit else cfg.evaluation.patch_mode
    manifest_path = cfg.patch_dir / "patch_manifest.json"
    if not baseline_only and manifest_path.exists():
        manifest, factors = load_patch_artifact(cfg.patch_dir)
        surgery = Rank1SurgeryHandle(model, manifest, factors)
    elif not baseline_only:
        print(f"[Benchmark] No patch found at {manifest_path}; running baseline-only official benchmarks.")
        baseline_only = True

    t0 = time.time()
    print(f"[Benchmark] Running BASELINE evaluation on {task_list}...")
    base_eval = lm_eval.simple_evaluate(
        model=hf_lm,
        tasks=task_list,
        limit=limit,
        confirm_run_unsafe_code=True,
        apply_chat_template=cfg.streaming.use_chat_template,
    )
    base_results = base_eval.get("results", {})

    if baseline_only or surgery is None:
        rows = compute_benchmark_deltas(base_results, base_results, category_map)
        for r in rows:
            r["status"] = "BASELINE_ONLY"
    else:
        print(f"[Benchmark] Applying surgical patch ({patch_mode}) and running PATCHED evaluation...")
        surgery.apply(mode=patch_mode)
        patch_eval = lm_eval.simple_evaluate(
            model=hf_lm,
            tasks=task_list,
            limit=limit,
            confirm_run_unsafe_code=True,
            apply_chat_template=cfg.streaming.use_chat_template,
        )
        patch_results = patch_eval.get("results", {})
        surgery.restore()
        rows = compute_benchmark_deltas(base_results, patch_results, category_map)

    if include_safety:
        rows.extend(_run_safety_subeval(model, tokenizer, cfg, None if baseline_only else surgery, patch_mode))

    elapsed = round(time.time() - t0, 2)
    payload = {
        "model_id": cfg.model_id,
        "run_name": cfg.run_name,
        "task": cfg.task,
        "profile": profile,
        "limit": limit,
        "baseline_only": baseline_only,
        "elapsed_sec": elapsed,
        "benchmarks": rows,
    }

    out_path = eval_dir / "official_benchmarks.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[Benchmark] Completed in {elapsed}s. Saved to {out_path}:")
    for r in rows:
        print(
            f"  {r['benchmark']:<26s} ({r['category']:<20s}) | "
            f"base={r['baseline']:.4f} -> patch={r['patched']:.4f} (delta={r['delta']:+.4f}) [{r['status']}]"
        )
    return payload
