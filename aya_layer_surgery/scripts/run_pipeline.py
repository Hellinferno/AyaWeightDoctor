#!/usr/bin/env python3
"""Unified CLI entrypoint for Layer-by-Layer Surgery, Public Safety (AdvBench/XSTest) & Official Benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aya_surgery.benchmark_suite import (
    BENCHMARK_PROFILES,
    merge_benchmark_checkpoints,
    run_official_benchmark_suite,
)
from aya_surgery.config import load_config
from aya_surgery.evaluator import run_generation_audit, run_weakness_diagnosis
from aya_surgery.layer_streamer import run_layer_by_layer_recording
from aya_surgery.optimizer import run_layer_optimization
from aya_surgery.public_safety_bench import run_public_safety_audit
from aya_surgery.reporting import generate_run_report
from aya_surgery.tasks import AVAILABLE_TASKS, CAPABILITY_TASKS, resolve_task_prompts_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Layer-by-layer weight-space surgery, public safety & official benchmark suite."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--task", type=str, default=None, choices=[*AVAILABLE_TASKS, "auto"])
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=[
            "diagnose",
            "record",
            "optimize",
            "eval",
            "public_safety",
            "humaneval_smoke",
            "benchmark",
            "merge_bench",
            "report",
            "all",
        ],
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--bench-profile", type=str, default="fast", choices=list(BENCHMARK_PROFILES.keys()))
    parser.add_argument("--bench-tasks", type=str, default=None)
    parser.add_argument("--bench-limit", type=int, default=50, help="0 = full official dataset.")
    parser.add_argument("--public-safety-limit", type=int, default=100, help="0 = full AdvBench (520) + XSTest (450).")
    parser.add_argument("--no-bench-safety", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--with-official-bench", action="store_true")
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
        if args.stage == "diagnose":
            generate_run_report(cfg)
            return

    if args.stage in ("record", "all"):
        run_layer_by_layer_recording(cfg, resume=args.resume)

    if args.stage in ("optimize", "all"):
        run_layer_optimization(cfg)

    if args.stage in ("eval", "all"):
        run_generation_audit(cfg)

    if args.stage == "public_safety":
        lim = None if args.public_safety_limit <= 0 else args.public_safety_limit
        xs_unsafe_lim = None if lim is None else max(50, lim // 2)
        run_public_safety_audit(
            cfg,
            advbench_limit=lim,
            xstest_safe_limit=lim,
            xstest_unsafe_limit=xs_unsafe_lim,
            resume=args.resume,
        )
        return

    if args.stage == "humaneval_smoke":
        res = run_official_benchmark_suite(
            cfg,
            custom_tasks=["humaneval"],
            limit=5,
            include_safety=False,
            baseline_only=True,
            resume=False,
        )
        print("[HumanEval Smoke] Pre-flight stop-sequence & pass@1 extraction verified:", res["benchmarks"])
        return

    if args.stage == "merge_bench":
        limit_val = None if args.bench_limit <= 0 else args.bench_limit
        merge_benchmark_checkpoints(cfg, profile=args.bench_profile, limit=limit_val)
        generate_run_report(cfg)
        return

    if args.stage == "benchmark" or (args.stage == "all" and args.with_official_bench):
        custom_tasks = [t.strip() for t in args.bench_tasks.split(",") if t.strip()] if args.bench_tasks else None
        limit_val = None if args.bench_limit <= 0 else args.bench_limit
        run_official_benchmark_suite(
            cfg,
            profile=args.bench_profile,
            custom_tasks=custom_tasks,
            limit=limit_val,
            include_safety=not args.no_bench_safety and custom_tasks is None,
            baseline_only=args.baseline_only,
            resume=args.resume,
        )

    if args.stage in ("report", "record", "optimize", "eval", "benchmark", "all"):
        generate_run_report(cfg)


if __name__ == "__main__":
    main()
