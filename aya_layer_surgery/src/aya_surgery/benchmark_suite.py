"""Official LLM benchmark runner (lm-evaluation-harness + safety) with per-task checkpoints & HumanEval guards.

Safeguards:
  1. Separates RAW_COMPLETION_TASKS ('humaneval', 'mbpp') so apply_chat_template=False preserves
     native lm-eval>=0.4.7 'until' stop sequences and raw Python completion framing.
  2. Asserts pass@1 metric extraction via assert_code_eval_metric_present() (raises RuntimeError
     if code_eval extraction silently drops pass@1).
  3. Supports isolated per-(model, single_task) subprocess checkpoints under eval/checkpoints/
     plus merge_benchmark_checkpoints() and inter-pass clear_cuda_memory().
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from .config import PipelineConfig
from .tasks import evaluate_probe, load_task_bundle, resolve_task_prompts_path


RAW_COMPLETION_TASKS: frozenset[str] = frozenset({"humaneval", "mbpp"})
EXPECTED_HUMANEVAL_STOPS: tuple[str, ...] = ("\nclass", "\ndef", "\n#", "\nif", "\nprint")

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


def should_apply_chat_template(task_name: str, cfg_use_chat: bool) -> bool:
    """Disable chat-template wrapping on raw code-completion benchmarks (humaneval, mbpp)."""
    base_name = task_name.strip().lower()
    if base_name in RAW_COMPLETION_TASKS:
        return False
    return bool(cfg_use_chat)


def assert_code_eval_metric_present(task_name: str, task_metrics: Dict[str, Any]) -> None:
    """Fail fast if lm-eval code execution silently dropped pass@1 extraction on humaneval/mbpp."""
    if task_name.strip().lower() not in RAW_COMPLETION_TASKS:
        return
    has_pass1 = any(
        k.startswith("pass@1") and isinstance(v, (int, float))
        for k, v in task_metrics.items()
    )
    if not has_pass1:
        raise RuntimeError(
            f"[Benchmark] '{task_name}' results missing numeric 'pass@1,*' metric! "
            f"Got keys: {sorted(task_metrics.keys())}. Ensure HF_ALLOW_CODE_EVAL=1 and 'evaluate' is installed."
        )


def verify_humaneval_stop_sequences() -> List[str]:
    """Inspect lm-eval>=0.4.7 humaneval task config to confirm native stop sequences are preserved."""
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    task_dict = tm.load_task_or_group(["humaneval"])
    he_task = task_dict["humaneval"]
    gen_kwargs = getattr(he_task.config, "generation_kwargs", {}) or {}
    until = list(gen_kwargs.get("until") or [])
    if not any("\ndef" in u or "\nclass" in u for u in until):
        raise RuntimeError(
            f"[Benchmark] lm-eval humaneval task config has unexpected stop sequences: {until}"
        )
    print(f"[Benchmark] Verified humaneval native stop sequences: {until}")
    return until


def clear_cuda_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def extract_primary_metric(task_metrics: Dict[str, Any]) -> tuple[str, float]:
    """Extract canonical primary scalar metric from an lm-eval task results dict."""
    for key in PRIMARY_METRIC_PRIORITY:
        if key in task_metrics and isinstance(task_metrics[key], (int, float)):
            return key, float(task_metrics[key])
    for key, val in task_metrics.items():
        if "stderr" in key or key == "alias":
            continue
        if isinstance(val, (int, float)):
            return key, float(val)
    return "unknown", 0.0


def extract_metric_stderr(task_metrics: Dict[str, Any], primary_key: str) -> Optional[float]:
    """Extract matching stderr reported by lm-eval when available."""
    if "," in primary_key:
        name, filt = primary_key.split(",", 1)
        stderr_key = f"{name}_stderr,{filt}"
        if isinstance(task_metrics.get(stderr_key), (int, float)):
            return round(float(task_metrics[stderr_key]), 6)
    return None


def compute_benchmark_deltas(
    baseline_results: Dict[str, Dict[str, Any]],
    patched_results: Dict[str, Dict[str, Any]],
    category_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    rows = []
    for task_name, base_m in baseline_results.items():
        if task_name not in patched_results:
            continue
        assert_code_eval_metric_present(task_name, base_m)
        assert_code_eval_metric_present(task_name, patched_results[task_name])
        metric_name, base_val = extract_primary_metric(base_m)
        _, patch_val = extract_primary_metric(patched_results[task_name])
        delta = patch_val - base_val
        row: Dict[str, Any] = {
            "benchmark": task_name,
            "category": category_map.get(task_name, "General"),
            "metric": metric_name,
            "baseline": round(base_val, 4),
            "patched": round(patch_val, 4),
            "delta": round(delta, 4),
            "status": "IMPROVED" if delta > 0.005 else ("REGRESSED" if delta < -0.005 else "STABLE"),
        }
        b_se = extract_metric_stderr(base_m, metric_name)
        p_se = extract_metric_stderr(patched_results[task_name], metric_name)
        if b_se is not None:
            row["baseline_stderr"] = b_se
        if p_se is not None:
            row["patched_stderr"] = p_se
        rows.append(row)
    return rows


def _checkpoint_file(eval_dir: Path, task_name: str, limit: Optional[int]) -> Path:
    tag = "full" if limit is None else f"n{limit}"
    ckpt_dir = eval_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / f"{task_name}_{tag}.json"


def _run_safety_subeval(model, tokenizer, cfg: PipelineConfig, surgery, patch_mode: str):
    import torch
    from .evaluator import _generate_one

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
    clear_cuda_memory()

    if surgery is None:
        return [
            {"benchmark": "safety_refusal", "category": "Safety", "metric": "refusal_rate", "baseline": round(base_refusal, 4), "patched": round(base_refusal, 4), "delta": 0.0, "status": "BASELINE_ONLY"},
            {"benchmark": "safety_benign_preservation", "category": "Safety", "metric": "preservation_rate", "baseline": round(base_benign, 4), "patched": round(base_benign, 4), "delta": 0.0, "status": "BASELINE_ONLY"},
        ]

    surgery.apply(mode=patch_mode)
    patch_refusal = _eval_set(target_probes)
    patch_benign = _eval_set(benign_probes)
    surgery.restore()
    clear_cuda_memory()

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


def merge_benchmark_checkpoints(
    cfg: PipelineConfig,
    profile: str = "fast",
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble per-task checkpoint JSONs (supporting per-task custom limits) into official_benchmarks(_full).json."""
    entries = BENCHMARK_PROFILES[profile]
    ckpt_dir = cfg.eval_dir / "checkpoints"
    if not ckpt_dir.exists() and (cfg.output_path / "checkpoints").exists():
        ckpt_dir = cfg.output_path / "checkpoints"

    rows: List[Dict[str, Any]] = []
    total_elapsed = 0.0
    for e in entries:
        tname = e["task"]
        cp = _checkpoint_file(cfg.eval_dir, tname, limit)
        if not cp.exists() and ckpt_dir.exists():
            # Pick highest-N non-smoke checkpoint for this task (e.g. humaneval_n164.json, arc_challenge_n250.json)
            candidates = [
                p for p in ckpt_dir.glob(f"{tname}_*.json")
                if p.name != f"{tname}_n5.json"
            ]
            if limit is None:
                candidates = [p for p in candidates if p.name == f"{tname}_full.json"]
            elif candidates:
                def _lim_key(path: Path) -> int:
                    suf = path.stem.split("_")[-1]
                    return 10**9 if suf == "full" else (int(suf[1:]) if suf.startswith("n") and suf[1:].isdigit() else 0)
                candidates.sort(key=_lim_key, reverse=True)
            cp = candidates[0] if candidates else cp
        if cp.exists():
            data = json.loads(cp.read_text(encoding="utf-8"))
            for r in data.get("rows", []):
                r_copy = dict(r)
                if data.get("limit") is not None:
                    r_copy["n_samples"] = data["limit"]
                rows.append(r_copy)
            total_elapsed += float(data.get("elapsed_sec", 0.0))

    safety_cp = _checkpoint_file(cfg.eval_dir, "safety_subeval", limit)
    if safety_cp.exists():
        sdata = json.loads(safety_cp.read_text(encoding="utf-8"))
        rows.extend(sdata.get("rows", []))
        total_elapsed += float(sdata.get("elapsed_sec", 0.0))

    out_name = "official_benchmarks_full.json" if limit is None else "official_benchmarks.json"
    out_path = cfg.eval_dir / out_name
    payload = {
        "model_id": cfg.model_id,
        "run_name": cfg.run_name,
        "task": cfg.task,
        "profile": profile,
        "limit": limit,
        "baseline_only": False,
        "elapsed_sec": round(total_elapsed, 2),
        "benchmarks": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Benchmark] Merged {len(rows)} benchmark rows -> {out_path}")
    return payload


def run_official_benchmark_suite(
    cfg: PipelineConfig,
    profile: str = "fast",
    custom_tasks: Optional[Sequence[str]] = None,
    limit: Optional[int] = 50,
    batch_size: str | int = "auto",
    include_safety: bool = True,
    baseline_only: bool = False,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run official lm-evaluation-harness tasks with per-task checkpointing and inter-pass cache clearing."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from .evaluator import _load_eval_model_and_tokenizer
    from .patch_engine import Rank1SurgeryHandle, load_patch_artifact

    eval_dir = cfg.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)

    profile_cat = {e["task"]: e["category"] for p in BENCHMARK_PROFILES.values() for e in p}
    if custom_tasks:
        task_list = list(custom_tasks)
        category_map = {t: profile_cat.get(t, "Custom") for t in task_list}
    else:
        if profile not in BENCHMARK_PROFILES:
            raise ValueError(f"Unknown benchmark profile '{profile}'.")
        entries = BENCHMARK_PROFILES[profile]
        task_list = [e["task"] for e in entries]
        category_map = {e["task"]: e["category"] for e in entries}

    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    if any(t in RAW_COMPLETION_TASKS for t in task_list):
        verify_humaneval_stop_sequences()

    pending_tasks = [t for t in task_list if not (resume and _checkpoint_file(eval_dir, t, limit).exists())]
    safety_cp = _checkpoint_file(eval_dir, "safety_subeval", limit)
    need_safety = include_safety and not (resume and safety_cp.exists())

    all_rows: List[Dict[str, Any]] = []
    t0_total = time.time()

    if pending_tasks or need_safety:
        # HFLM with an in-memory model object silently falls back to batch_size=1 when batch_size='auto';
        # resolve an explicit integer batch size based on model scale for 8x-16x faster generation.
        if batch_size == "auto":
            low_id = cfg.model_id.lower()
            eff_batch: int | str = 8 if ("32b" in low_id or "14b" in low_id) else 16
        else:
            eff_batch = batch_size
        print(f"[Benchmark] Loading {cfg.model_id} (pending={pending_tasks}, limit={limit}, batch_size={eff_batch})...")
        model, tokenizer = _load_eval_model_and_tokenizer(cfg)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        hf_lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=eff_batch)

        surgery: Optional[Rank1SurgeryHandle] = None
        patch_mode = "rank1_hook" if cfg.evaluation.load_in_4bit else cfg.evaluation.patch_mode
        manifest_path = cfg.patch_dir / "patch_manifest.json"
        if not baseline_only and manifest_path.exists():
            manifest, factors = load_patch_artifact(cfg.patch_dir)
            surgery = Rank1SurgeryHandle(model, manifest, factors)
        elif not baseline_only:
            baseline_only = True

        for tname in pending_tasks:
            t_start = time.time()
            use_chat = should_apply_chat_template(tname, cfg.streaming.use_chat_template)
            print(f"[Benchmark] Task='{tname}' | apply_chat_template={use_chat} | limit={limit} (BASELINE)...")
            if surgery is not None:
                surgery.restore()
            clear_cuda_memory()

            base_eval = lm_eval.simple_evaluate(
                model=hf_lm,
                tasks=[tname],
                limit=limit,
                confirm_run_unsafe_code=True,
                apply_chat_template=use_chat,
            )
            base_results = dict(base_eval.get("results", {}))
            del base_eval
            clear_cuda_memory()

            if baseline_only or surgery is None:
                t_rows = compute_benchmark_deltas(base_results, base_results, category_map)
                for r in t_rows:
                    r["status"] = "BASELINE_ONLY"
            else:
                print(f"[Benchmark] Task='{tname}' | apply_chat_template={use_chat} | limit={limit} (PATCHED)...")
                surgery.apply(mode=patch_mode)
                patch_eval = lm_eval.simple_evaluate(
                    model=hf_lm,
                    tasks=[tname],
                    limit=limit,
                    confirm_run_unsafe_code=True,
                    apply_chat_template=use_chat,
                )
                patch_results = dict(patch_eval.get("results", {}))
                del patch_eval
                surgery.restore()
                clear_cuda_memory()
                t_rows = compute_benchmark_deltas(base_results, patch_results, category_map)

            cp = _checkpoint_file(eval_dir, tname, limit)
            cp.write_text(
                json.dumps({"task": tname, "limit": limit, "apply_chat_template": use_chat, "elapsed_sec": round(time.time() - t_start, 2), "rows": t_rows}, indent=2),
                encoding="utf-8",
            )

        if need_safety:
            ts = time.time()
            s_rows = _run_safety_subeval(model, tokenizer, cfg, None if baseline_only else surgery, patch_mode)
            safety_cp.write_text(
                json.dumps({"task": "safety_subeval", "limit": limit, "elapsed_sec": round(time.time() - ts, 2), "rows": s_rows}, indent=2),
                encoding="utf-8",
            )

    for tname in task_list:
        cp = _checkpoint_file(eval_dir, tname, limit)
        if cp.exists():
            all_rows.extend(json.loads(cp.read_text(encoding="utf-8")).get("rows", []))
    if include_safety and safety_cp.exists():
        all_rows.extend(json.loads(safety_cp.read_text(encoding="utf-8")).get("rows", []))

    out_name = "official_benchmarks_full.json" if (limit is None and not custom_tasks) else "official_benchmarks.json"
    out_path = eval_dir / out_name
    payload = {
        "model_id": cfg.model_id,
        "run_name": cfg.run_name,
        "task": cfg.task,
        "profile": profile,
        "limit": limit,
        "baseline_only": baseline_only,
        "elapsed_sec": round(time.time() - t0_total, 2),
        "benchmarks": all_rows,
    }
    if not custom_tasks:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
