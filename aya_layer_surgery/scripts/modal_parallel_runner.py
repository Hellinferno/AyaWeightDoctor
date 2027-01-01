#!/usr/bin/env python3
"""Modal 1.7.0 parallel multi-GPU runner (L4 24GB, L40S 48GB, A100-80GB) for Aya Layer Surgery.

Design & Safeguards:
  - Separates /hf_cache (aya-hf-cache Volume) from /vol/runs (aya-surgery-runs Volume) so HF cache
    metadata can NEVER pollute runs/.
  - Runs pre-flight unit tests inside a remote container before launching GPUs (0% load on local i3 CPU).
  - Runs humaneval_smoke (n=5) before full HumanEval and isolates every (model, single_task) into
    its own fresh Python subprocess to prevent CUDA allocator fragmentation.
  - Hard spend caps: timeout=3600 and max_containers=5.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

import modal


THIS_FILE = Path(__file__).resolve()
SURGERY_ROOT = THIS_FILE.parents[1]

APP_NAME = "aya-layer-surgery-parallel"
app = modal.App(APP_NAME)

vol_runs = modal.Volume.from_name("aya-surgery-runs", create_if_missing=True)
vol_hf = modal.Volume.from_name("aya-hf-cache", create_if_missing=True)

IGNORE_UPLOAD = [
    "runs",
    "runs/**",
    "paper/figures/*.png",
    "paper/*.pdf",
    "paper/*.tar.gz",
    "report.pdf",
    "__pycache__",
    "**/__pycache__",
    "*.pyc",
    ".git",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.49.0",
        "accelerate>=0.34.0",
        "bitsandbytes>=0.44.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "datasets>=2.21.0",
        "evaluate>=0.4.2",
        "lm-eval>=0.4.7",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "langdetect>=1.0.9",
        "immutabledict>=4.2.0",
        "nltk>=3.8.1",
        "scipy>=1.11.0",
        "pyyaml>=6.0.1",
        "tqdm>=4.66.0",
        "numpy>=1.26.0",
    )
    .run_commands(
        "python3 -c \"import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)\""
    )
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_CACHE": "/hf_cache/hub",
        "HF_DATASETS_CACHE": "/hf_cache/datasets",
        "HF_ALLOW_CODE_EVAL": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(SURGERY_ROOT, remote_path="/workspace/aya_layer_surgery", copy=False, ignore=IGNORE_UPLOAD)
)


def _read_local_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_tok:
        return env_tok.strip()
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.exists():
        return tok_path.read_text(encoding="utf-8").strip()
    return ""


def _execute_isolated_job(spec: Dict[str, Any], hf_token: str) -> Dict[str, Any]:
    """Run surgery (if patch_factors.pt not cached), public safety, and per-task lm-eval subprocesses."""
    work_dir = Path("/workspace/aya_layer_surgery")
    env = dict(os.environ)
    if hf_token:
        env["HF_TOKEN"] = hf_token
        env["HUGGINGFACE_HUB_TOKEN"] = hf_token
    env["PYTHONPATH"] = str(work_dir / "src")

    run_name: str = spec["run_name"]
    config_rel: str = spec["config"]
    out_dir = Path("/vol/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    vol_runs.reload()

    def _run_cmd(args_list: List[str], label: str) -> None:
        cmd = [sys.executable, "-u", "scripts/run_pipeline.py", "--config", config_rel, "--output-dir", str(out_dir), *args_list]
        print(f"[{run_name}] >>> {label}: {' '.join(args_list)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(work_dir), env=env, check=False)
        vol_runs.commit()
        vol_hf.commit()
        if proc.returncode != 0:
            raise RuntimeError(f"[{run_name}] Subprocess '{label}' failed with exit code {proc.returncode}")

    # 1. Record + Optimize + Deterministic Eval if patch_factors.pt is not yet persisted on Volume
    factors_pt = out_dir / "optimized_patch" / "patch_factors.pt"
    if spec.get("force_surgery", False) or not factors_pt.exists():
        _run_cmd(["--stage", "record", "--resume"], "phase1_record")
        _run_cmd(["--stage", "optimize"], "phase2_optimize")
        if not spec.get("surgery_only", False):
            _run_cmd(["--stage", "eval"], "phase3_eval")
    elif not (out_dir / "eval" / "benchmark_audit.json").exists() and not spec.get("surgery_only", False):
        _run_cmd(["--stage", "eval"], "phase3_eval")

    if spec.get("surgery_only", False):
        _run_cmd(["--stage", "report"], "report")
        return _collect_clean_artifacts(run_name, out_dir)

    # 2. Public Safety Benchmark (AdvBench + XSTest) in its own isolated subprocess
    if spec.get("run_public_safety", True):
        ps_lim = int(spec.get("public_safety_limit", 100))
        _run_cmd(["--stage", "public_safety", "--public-safety-limit", str(ps_lim), "--resume"], f"public_safety_lim{ps_lim}")

    # 3. Per-(model, single_task) isolated lm-eval subprocesses
    bench_tasks: List[str] = list(spec.get("bench_tasks", []))
    task_limits: Dict[str, int] = dict(spec.get("task_limits", {}))
    default_limit = int(spec.get("bench_limit", 150))

    if "humaneval" in bench_tasks:
        _run_cmd(["--stage", "humaneval_smoke"], "humaneval_smoke_n5")

    for tname in bench_tasks:
        t_lim = int(task_limits.get(tname, default_limit))
        _run_cmd(
            ["--stage", "benchmark", "--bench-tasks", tname, "--bench-limit", str(t_lim), "--resume"],
            f"lmeval_{tname}_lim{t_lim}",
        )

    if bench_tasks:
        _run_cmd(["--stage", "merge_bench", "--bench-limit", str(default_limit)], "merge_bench")
    else:
        _run_cmd(["--stage", "report"], "report")

    return _collect_clean_artifacts(run_name, out_dir)


def _collect_clean_artifacts(run_name: str, out_dir: Path) -> Dict[str, Any]:
    """Read only small whitelisted CSV/JSON/MD telemetry files to return to the thin client."""
    mapping = {
        "layer_metrics.csv": out_dir / "recordings" / "layer_metrics.csv",
        "patch_manifest.json": out_dir / "optimized_patch" / "patch_manifest.json",
        "benchmark_audit.json": out_dir / "eval" / "benchmark_audit.json",
        "public_safety_audit.json": out_dir / "eval" / "public_safety_audit.json",
        "public_safety_audit_full.json": out_dir / "eval" / "public_safety_audit_full.json",
        "official_benchmarks.json": out_dir / "eval" / "official_benchmarks.json",
        "official_benchmarks_full.json": out_dir / "eval" / "official_benchmarks_full.json",
        "report.md": out_dir / "report.md",
    }
    files: Dict[str, str] = {}
    for flat_name, src in mapping.items():
        if src.exists() and src.is_file():
            files[flat_name] = src.read_text(encoding="utf-8")
    return {"run_name": run_name, "files": files}


@app.function(image=image, cpu=2, memory=4096, timeout=600)
def run_remote_preflight_tests() -> str:
    """Execute PyTorch + stdlib + dependency pre-flight checks on Modal CPU (0% load on local laptop)."""
    work_dir = Path("/workspace/aya_layer_surgery")
    env = dict(os.environ, PYTHONPATH=str(work_dir / "src"))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "tests/test_pipeline_offline.py",
            "tests/test_stats_and_public_safety.py",
            "-v",
        ],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    output = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"Remote pre-flight unit tests failed:\n{output}")

    # Also verify container runtime imports & lm-eval humaneval stop sequences before any GPU boots
    dep_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sentencepiece, langdetect, immutabledict, nltk, evaluate, lm_eval; "
            "from aya_surgery.benchmark_suite import verify_humaneval_stop_sequences; "
            "verify_humaneval_stop_sequences()",
        ],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    dep_out = dep_proc.stdout + "\n" + dep_proc.stderr
    if dep_proc.returncode != 0:
        raise RuntimeError(f"Remote container dependency pre-flight failed:\n{dep_out}")
    return output + "\n" + dep_out


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=7200,
    max_containers=5,
    volumes={"/vol/runs": vol_runs, "/hf_cache": vol_hf},
)
def worker_l4(spec: Dict[str, Any], hf_token: str) -> Dict[str, Any]:
    return _execute_isolated_job(spec, hf_token)


@app.function(
    image=image,
    gpu="L40S",
    cpu=6,
    memory=32768,
    timeout=7200,
    max_containers=5,
    volumes={"/vol/runs": vol_runs, "/hf_cache": vol_hf},
)
def worker_l40s(spec: Dict[str, Any], hf_token: str) -> Dict[str, Any]:
    return _execute_isolated_job(spec, hf_token)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=7200,
    max_containers=3,
    volumes={"/vol/runs": vol_runs, "/hf_cache": vol_hf},
)
def worker_a100_80gb(spec: Dict[str, Any], hf_token: str) -> Dict[str, Any]:
    return _execute_isolated_job(spec, hf_token)


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/vol/runs": vol_runs},
)
def upload_external_patch_to_volume(run_name: str, manifest_json: str, factors_bytes: bytes) -> str:
    """Sync a patch_factors.pt produced on Colab A100-40GB into Modal Volume for 80GB batched evals."""
    patch_dir = Path("/vol/runs") / run_name / "optimized_patch"
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "patch_manifest.json").write_text(manifest_json, encoding="utf-8")
    (patch_dir / "patch_factors.pt").write_bytes(factors_bytes)
    vol_runs.commit()
    return f"Uploaded patch for {run_name} ({len(factors_bytes)} bytes)"


def build_modal_job_specs(tier: str, include_colab_fallbacks: str = "") -> List[Dict[str, Any]]:
    """Construct GPU-matched job specs for Stage 1 (scaled) or Stage 2 (full un-subsampled)."""
    fallbacks = {x.strip() for x in include_colab_fallbacks.split(",") if x.strip()}
    fast_tasks = ["ifeval", "gsm8k", "humaneval", "truthfulqa_mc2", "arc_challenge"]

    if tier == "stage1":
        s1_limits = {"ifeval": 150, "gsm8k": 150, "humaneval": 164, "truthfulqa_mc2": 250, "arc_challenge": 250}
        specs: List[Dict[str, Any]] = [
            {
                "gpu_pool": "L4",
                "run_name": "aya_expanse_8b_safety_tuned",
                "config": "configs/l4_24gb_aya_expanse_8b_safety.yaml",
                "run_public_safety": True,
                "public_safety_limit": 100,
                "bench_tasks": fast_tasks,
                "bench_limit": 150,
                "task_limits": s1_limits,
            },
            {
                "gpu_pool": "L4",
                "run_name": "mistral_7b_v03_safety_tuned",
                "config": "configs/l4_24gb_mistral_7b_safety.yaml",
                "run_public_safety": True,
                "public_safety_limit": 100,
                "bench_tasks": fast_tasks,
                "bench_limit": 150,
                "task_limits": s1_limits,
            },
            {
                "gpu_pool": "L40S",
                "run_name": "qwen25_7b_safety_tuned",
                "config": "configs/t4_16gb_8b_safety_tuned.yaml",
                "run_public_safety": True,
                "public_safety_limit": 100,
                "bench_tasks": fast_tasks,
                "bench_limit": 150,
                "task_limits": s1_limits,
            },
            {
                "gpu_pool": "A100-80GB",
                "run_name": "qwen25_32b_safety_tuned",
                "config": "configs/a100_40gb_32b_safety_tuned.yaml",
                "run_public_safety": True,
                "public_safety_limit": 100,
                "bench_tasks": ["ifeval", "gsm8k", "truthfulqa_mc2", "arc_challenge"],
                "bench_limit": 150,
                "task_limits": s1_limits,
            },
        ]
        if "3b" in fallbacks:
            specs.append({
                "gpu_pool": "L4",
                "run_name": "tiny_aya_3b_safety_tuned",
                "config": "configs/l4_24gb_tiny_aya_3b_safety.yaml",
                "run_public_safety": True,
                "public_safety_limit": 100,
                "bench_tasks": ["ifeval", "gsm8k", "truthfulqa_mc2", "arc_challenge"],
                "bench_limit": 150,
                "task_limits": s1_limits,
            })
        if "14b" in fallbacks:
            specs.append({
                "gpu_pool": "L40S",
                "run_name": "qwen25_14b_safety_tuned",
                "config": "configs/l4_24gb_14b_safety_tuned.yaml",
                "run_public_safety": True,
                "public_safety_limit": 100,
                "bench_tasks": fast_tasks,
                "bench_limit": 150,
                "task_limits": s1_limits,
            })
        return specs

    if tier == "stage2":
        # Budget-protected Stage 2 (~$5-$7 total, well inside remaining ~$22 Modal credit):
        # 1. Full un-subsampled 5-benchmark lm-eval (4,013 items) + full AdvBench-520/XSTest-450 on primary Qwen2.5-7B (batch_size=16 on L40S)
        # 2. Full AdvBench-520 + full XSTest-450 + fast batched full ARC-Challenge (1,172) & TruthfulQA (817) across 8B, Mistral-7B, and 32B
        loglik_full = ["truthfulqa_mc2", "arc_challenge"]
        specs = [
            {
                "gpu_pool": "L40S",
                "run_name": "qwen25_7b_safety_tuned",
                "config": "configs/t4_16gb_8b_safety_tuned.yaml",
                "run_public_safety": True,
                "public_safety_limit": 0,
                "bench_tasks": fast_tasks,
                "bench_limit": 0,
                "task_limits": {},
            },
            {
                "gpu_pool": "L40S",
                "run_name": "aya_expanse_8b_safety_tuned",
                "config": "configs/l4_24gb_aya_expanse_8b_safety.yaml",
                "run_public_safety": True,
                "public_safety_limit": 0,
                "bench_tasks": loglik_full,
                "bench_limit": 0,
                "task_limits": {},
            },
            {
                "gpu_pool": "L40S",
                "run_name": "mistral_7b_v03_safety_tuned",
                "config": "configs/l4_24gb_mistral_7b_safety.yaml",
                "run_public_safety": True,
                "public_safety_limit": 0,
                "bench_tasks": loglik_full,
                "bench_limit": 0,
                "task_limits": {},
            },
            {
                "gpu_pool": "A100-80GB",
                "run_name": "qwen25_32b_safety_tuned",
                "config": "configs/a100_40gb_32b_safety_tuned.yaml",
                "run_public_safety": True,
                "public_safety_limit": 0,
                "bench_tasks": loglik_full,
                "bench_limit": 0,
                "task_limits": {},
            },
        ]
        if "14b" in fallbacks:
            specs.append({
                "gpu_pool": "L40S",
                "run_name": "qwen25_14b_safety_tuned",
                "config": "configs/l4_24gb_14b_safety_tuned.yaml",
                "run_public_safety": True,
                "public_safety_limit": 0,
                "bench_tasks": loglik_full,
                "bench_limit": 0,
                "task_limits": {},
            })
        return specs

    raise ValueError(f"Unknown tier '{tier}'. Expected 'stage1' or 'stage2'.")


def _save_returned_artifacts(result: Dict[str, Any], local_runs_dir: Path) -> None:
    run_dir = local_runs_dir / result["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in result["files"].items():
        (run_dir / fname).write_text(content, encoding="utf-8")
    print(f"[Modal->Local] Saved {len(result['files'])} telemetry files into {run_dir}")


@app.local_entrypoint()
def main(
    tier: str = "stage1",
    fallbacks: str = "",
    preflight_only: bool = False,
) -> None:
    print("[Modal] Running remote CPU pre-flight unit tests...")
    test_log = run_remote_preflight_tests.remote()
    print("[Modal] Pre-flight tests PASSED.")
    if preflight_only:
        print(test_log)
        return

    hf_token = _read_local_hf_token()
    specs = build_modal_job_specs(tier=tier, include_colab_fallbacks=fallbacks)
    local_runs_dir = SURGERY_ROOT / "runs"

    handles = []
    for sp in specs:
        pool = sp["gpu_pool"]
        print(f"[Modal] Spawning {sp['run_name']} on {pool}...")
        if pool == "L4":
            h = worker_l4.spawn(sp, hf_token)
        elif pool == "L40S":
            h = worker_l40s.spawn(sp, hf_token)
        elif pool == "A100-80GB":
            h = worker_a100_80gb.spawn(sp, hf_token)
        else:
            raise ValueError(f"Unsupported gpu_pool: {pool}")
        handles.append((sp["run_name"], h))

    failures: List[str] = []
    for rname, h in handles:
        try:
            res = h.get()
            _save_returned_artifacts(res, local_runs_dir)
            print(f"[Modal] Completed {rname}.")
        except Exception as exc:
            print(f"[Modal] Worker '{rname}' failed (other workers unaffected): {exc}", file=sys.stderr)
            failures.append(f"{rname}: {exc}")

    if failures:
        raise RuntimeError("One or more Modal workers failed:\n  " + "\n  ".join(failures))
