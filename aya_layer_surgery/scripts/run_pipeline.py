#!/usr/bin/env python3
"""Unified CLI entrypoint for Layer-by-Layer Weight-Space Recording, Optimization & Official Benchmarks.

Stages:
  --stage diagnose  : Fast baseline weakness profiler across coding, rag, research, analysis.
  --stage record    : Stream model layer-by-layer and record v_l, u_l, and separability.
  --stage optimize  : Single-pass tail-streaming layer & alpha optimization.
  --stage eval      : Fast before-vs-after deterministic task audit.
  --stage benchmark : Official lm-evaluation-harness suite (IFEval, GSM8K, HumanEval, MMLU,
                      TruthfulQA, ARC, MGSM, SQuADv2) + Safety before-vs-after comparison.
  --stage all       : Run record -> optimize -> eval -> report (add --with-official-bench to
                      also run lm-eval automatically).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aya_surgery.benchmark_suite import BENCHMARK_PROFILES, run_official_benchmark_suite
from aya_surgery.config import load_config
from aya_surgery.evaluator import run_generation_audit, run_weakness_diagnosis
from aya_surgery.layer_streamer import run_layer_by_layer_recording
from aya_surgery.optimizer import run_layer_optimization
from aya_surgery.reporting import generate_run_report
from aya_surgery.tasks import AVAILABLE_TASKS, CAPABILITY_TASKS, resolve_task_prompts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Layer-by-layer weight-space surgery & official benchmark suite for large LLMs."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (e.g., configs/t4_16gb_8b.yaml).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        choices=[*AVAILABLE_TASKS, "auto"],
        help="Target task to optimize (coding, rag, research, analysis, safety, or 'auto').",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["diagnose", "record", "optimize", "eval", "benchmark", "report", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume layer-by-layer recording from the last saved layer checkpoint.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional override for Hugging Face model_id.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for output directory (e.g., Google Drive path on Colab).",
    )
    # Official benchmark suite flags
    parser.add_argument(
        "--bench-profile",
        type=str,
        default="fast",
        choices=list(BENCHMARK_PROFILES.keys()),
        help="Official lm-eval benchmark profile: fast | standard | full.",
    )
    parser.add_argument(
        "--bench-tasks",
        type=str,
        default=None,
        help="Optional comma-separated lm-eval task list (overrides --bench-profile).",
    )
    parser.add_argument(
        "--bench-limit",
        type=int,
        default=50,
        help="Max samples per lm-eval benchmark (use 0 for full official dataset).",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run official benchmarks on the unpatched baseline only (to profile weaknesses before surgery).",
    )
    parser.add_argument(
        "--with-official-bench",
        action="store_true",
        help="When --stage all is used, also run the official lm-eval benchmark suite at the end.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_arg = None if args.task == "auto" else args.task
    cfg = load_config(
        args.config,
        model_id_override=args.model_id,
        output_dir_override=args.output_dir,
        task_override=task_arg,
    )

    if args.stage == "diagnose" or args.task == "auto":
        diag = run_weakness_diagnosis(cfg, tasks=CAPABILITY_TASKS)
        if args.task == "auto":
            weakest = diag["recommended_weakest_task"]
            cfg.task = weakest
            cfg.prompts_path = str(resolve_task_prompts_path(weakest))
            print(f"[Auto-Target] Switched active surgery task to weakest benchmark: '{weakest}'")
        if args.stage == "diagnose":
            generate_run_report(cfg)
            return

    if args.stage in ("record", "all"):
        run_layer_by_layer_recording(cfg, resume=args.resume)

    if args.stage in ("optimize", "all"):
        run_layer_optimization(cfg)

    if args.stage in ("eval", "all"):
        run_generation_audit(cfg)

    if args.stage == "benchmark" or (args.stage == "all" and args.with_official_bench):
        custom_tasks = [t.strip() for t in args.bench_tasks.split(",") if t.strip()] if args.bench_tasks else None
        limit_val = None if args.bench_limit <= 0 else args.bench_limit
        run_official_benchmark_suite(
            cfg,
            profile=args.bench_profile,
            custom_tasks=custom_tasks,
            limit=limit_val,
            include_safety=True,
            baseline_only=args.baseline_only,
        )

    if args.stage in ("report", "record", "optimize", "eval", "benchmark", "all"):
        generate_run_report(cfg)


if __name__ == "__main__":
    main()
