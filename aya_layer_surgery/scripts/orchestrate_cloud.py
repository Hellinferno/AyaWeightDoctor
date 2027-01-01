#!/usr/bin/env python3
"""Feather-light thin-client cloud coordinator (<40 MB RAM, ~0% CPU on i3 laptops).

Coordinates Google Colab CLI (L4 24GB + A100 40GB) and Modal (L4 + L40S + A100-80GB) in parallel:
  - Runs at BELOW_NORMAL_PRIORITY_CLASS on Windows so the laptop stays completely responsive.
  - Isolates HF_HOME=/tmp/hf_cache on Colab VMs outside /content/aya_layer_surgery/runs.
  - Executes detached remote processes on Colab, sleeps quietly (60s intervals) at 0% local CPU,
    sends 4-minute keepalive heartbeats, unwraps Jupytext JSON-wrapped report.md files, and
    ALWAYS runs `colab stop` inside `finally:` so compute units can never leak.
  - Automatically falls back to Modal if a Colab GPU tier returns HTTP 503 capacity unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional
import zipfile


THIS_FILE = Path(__file__).resolve()
SURGERY_ROOT = THIS_FILE.parents[1]


def _set_below_normal_priority() -> None:
    if os.name == "nt":
        try:
            import ctypes
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


def _build_lightweight_colab_zip(dest_zip: Path) -> Path:
    skip_top = {"runs", "__pycache__", ".git", ".pytest_cache"}
    banned_ext = {".pyc", ".pyo", ".pdf", ".png", ".gz", ".pt", ".safetensors", ".bin", ".lock"}
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(SURGERY_ROOT.rglob("*")):
            if p.is_dir():
                continue
            rel = p.relative_to(SURGERY_ROOT)
            if rel.parts[0] in skip_top or "__pycache__" in rel.parts or p.suffix.lower() in banned_ext:
                continue
            zf.write(p, Path("aya_layer_surgery") / rel)
    return dest_zip


def unwrap_jupytext_markdown(raw_text: str) -> str:
    """Unwrap Colab Jupytext JSON notebook wrapper if colab download wrapped a .md file."""
    stripped = raw_text.strip()
    if stripped.startswith("{") and '"cells"' in stripped:
        try:
            nb = json.loads(stripped)
            chunks = []
            for cell in nb.get("cells", []):
                src = cell.get("source", [])
                chunks.append("".join(src) if isinstance(src, list) else str(src))
            if chunks:
                return "\n\n".join(chunks).strip() + "\n"
        except json.JSONDecodeError:
            pass
    return raw_text


def _colab_cmd(args: List[str], timeout: int = 360) -> subprocess.CompletedProcess:
    colab_bin = shutil.which("colab") or str(Path(sys.executable).resolve().parent / "Scripts" / "colab.exe")
    return subprocess.run([colab_bin, *args], capture_output=True, text=True, timeout=timeout, check=False)


def _exec_colab_py(session: str, code: str, timeout: int = 300) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_py = tf.name
    try:
        return _colab_cmd(["exec", "-s", session, "--timeout", str(timeout), "-f", tmp_py], timeout=timeout + 60)
    finally:
        Path(tmp_py).unlink(missing_ok=True)


def _provision_and_launch_colab_lane(
    session: str,
    gpu: str,
    zip_path: Path,
    commands_script: str,
) -> bool:
    """Allocate Colab GPU VM, upload code + HF token, and launch detached job. Returns False on 503/refused."""
    print(f"[Colab:{session}] Requesting {gpu} runtime...")
    res = _colab_cmd(["new", "--gpu", gpu, "--session", session], timeout=240)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0 or "503" in out or "refused" in out.lower():
        print(f"[Colab:{session}] {gpu} unavailable ({out.strip().splitlines()[-1] if out.strip() else 'error'}); falling back to Modal.")
        _colab_cmd(["stop", "-s", session], timeout=60)
        return False

    up = _colab_cmd(["upload", "-s", session, str(zip_path), "/content/aya_layer_surgery_colab.zip"], timeout=240)
    if up.returncode != 0:
        print(f"[Colab:{session}] Upload failed; falling back to Modal.")
        _colab_cmd(["stop", "-s", session], timeout=60)
        return False

    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.exists():
        _exec_colab_py(session, "import pathlib; pathlib.Path('/root/.cache/huggingface').mkdir(parents=True, exist_ok=True)")
        _colab_cmd(["upload", "-s", session, str(tok_file), "/root/.cache/huggingface/token"], timeout=120)

    setup_code = """
import os, subprocess, zipfile
os.makedirs('/tmp/hf_cache', exist_ok=True)
with zipfile.ZipFile('/content/aya_layer_surgery_colab.zip', 'r') as zf:
    zf.extractall('/content')
subprocess.run(['pip', 'install', '-q', 'transformers>=4.49.0', 'accelerate>=0.34.0', 'bitsandbytes>=0.44.0', 'safetensors>=0.4.5', 'datasets>=2.21.0', 'evaluate>=0.4.2', 'lm-eval>=0.4.7', 'sentencepiece>=0.2.0', 'protobuf>=4.25.0', 'langdetect>=1.0.9', 'immutabledict>=4.2.0', 'nltk>=3.8.1'], check=True)
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
print('COLAB_SETUP_OK')
"""
    s_res = _exec_colab_py(session, setup_code, timeout=420)
    if "COLAB_SETUP_OK" not in (s_res.stdout or ""):
        print(f"[Colab:{session}] Package setup failed; falling back to Modal.")
        _colab_cmd(["stop", "-s", session], timeout=60)
        return False

    launch_code = f"""
import os, pathlib, subprocess
driver = pathlib.Path('/content/run_detached_lane.sh')
driver.write_text({commands_script!r}, encoding='utf-8')
env = dict(os.environ, HF_HOME='/tmp/hf_cache', HF_HUB_CACHE='/tmp/hf_cache/hub', HF_ALLOW_CODE_EVAL='1', PYTHONPATH='/content/aya_layer_surgery/src')
log_f = open('/content/lane.log', 'w')
p = subprocess.Popen(['bash', str(driver)], cwd='/content/aya_layer_surgery', env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
pathlib.Path('/content/lane.pid').write_text(str(p.pid))
print('LAUNCHED_PID=' + str(p.pid))
"""
    l_res = _exec_colab_py(session, launch_code, timeout=120)
    if "LAUNCHED_PID=" not in (l_res.stdout or ""):
        _colab_cmd(["stop", "-s", session], timeout=60)
        return False
    print(f"[Colab:{session}] Detached {gpu} worker running in cloud.")
    return True


def _build_colab_bash_commands(tier: str, lane: str) -> tuple[str, List[str]]:
    if lane == "l4_3b" and tier == "stage1":
        cfg = "configs/l4_24gb_tiny_aya_3b_safety.yaml"
        rname = "tiny_aya_3b_safety_tuned"
        cmds = [
            "set -e",
            "trap 'echo LANE_FAILED > /content/lane.failed' ERR",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage record --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage optimize",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage eval",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage public_safety --public-safety-limit 100 --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage benchmark --bench-tasks ifeval --bench-limit 150 --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage benchmark --bench-tasks gsm8k --bench-limit 150 --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage benchmark --bench-tasks truthfulqa_mc2 --bench-limit 250 --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage benchmark --bench-tasks arc_challenge --bench-limit 250 --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg} --stage merge_bench --bench-limit 150",
            "echo LANE_DONE > /content/lane.done",
        ]
        return "\n".join(cmds) + "\n", [rname]

    if lane == "a100_14b_32b":
        cfg14 = "configs/l4_24gb_14b_safety_tuned.yaml"
        cfg32 = "configs/a100_40gb_32b_safety_tuned.yaml"
        ps_lim = 100 if tier == "stage1" else 0
        t_lim = 150 if tier == "stage1" else 0
        fast_lim = 250 if tier == "stage1" else 0
        he_lim = 164 if tier == "stage1" else 0
        cmds = ["set -e", "trap 'echo LANE_FAILED > /content/lane.failed' ERR"]
        if tier == "stage1":
            # 32B Phase 1-2 streaming surgery on 40GB A100 (<3.5GB streaming VRAM)
            cmds.extend([
                f"python3 -u scripts/run_pipeline.py --config {cfg32} --stage record --resume",
                f"python3 -u scripts/run_pipeline.py --config {cfg32} --stage optimize",
                f"python3 -u scripts/run_pipeline.py --config {cfg32} --stage report",
            ])
        # 14B native BF16 on 40GB A100: isolated per-task subprocesses
        cmds.extend([
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage record --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage optimize",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage eval",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage public_safety --public-safety-limit {ps_lim} --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage humaneval_smoke",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage benchmark --bench-tasks humaneval --bench-limit {he_lim} --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage benchmark --bench-tasks ifeval --bench-limit {t_lim} --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage benchmark --bench-tasks gsm8k --bench-limit {t_lim} --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage benchmark --bench-tasks truthfulqa_mc2 --bench-limit {fast_lim} --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage benchmark --bench-tasks arc_challenge --bench-limit {fast_lim} --resume",
            f"python3 -u scripts/run_pipeline.py --config {cfg14} --stage merge_bench --bench-limit {t_lim}",
            "echo LANE_DONE > /content/lane.done",
        ])
        runs = ["qwen25_32b_safety_tuned", "qwen25_14b_safety_tuned"] if tier == "stage1" else ["qwen25_14b_safety_tuned"]
        return "\n".join(cmds) + "\n", runs

    return "echo LANE_DONE > /content/lane.done\n", []


def _download_colab_run_artifacts(session: str, run_names: List[str]) -> None:
    rel_map = {
        "layer_metrics.csv": "recordings/layer_metrics.csv",
        "patch_manifest.json": "optimized_patch/patch_manifest.json",
        "benchmark_audit.json": "eval/benchmark_audit.json",
        "public_safety_audit.json": "eval/public_safety_audit.json",
        "public_safety_audit_full.json": "eval/public_safety_audit_full.json",
        "official_benchmarks.json": "eval/official_benchmarks.json",
        "official_benchmarks_full.json": "eval/official_benchmarks_full.json",
        "report.md": "report.md",
    }
    for rname in run_names:
        local_dir = SURGERY_ROOT / "runs" / rname
        local_dir.mkdir(parents=True, exist_ok=True)
        for flat_name, remote_rel in rel_map.items():
            remote_path = f"/content/aya_layer_surgery/runs/{rname}/{remote_rel}"
            dest_path = local_dir / flat_name
            dl = _colab_cmd(["download", "-s", session, remote_path, str(dest_path)], timeout=120)
            if dl.returncode == 0 and dest_path.exists() and flat_name == "report.md":
                dest_path.write_text(unwrap_jupytext_markdown(dest_path.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"[Colab->{rname}] Downloaded clean telemetry into {local_dir}")


def run_orchestration(tier: str, mode: str = "both", dry_run: bool = False) -> int:
    _set_below_normal_priority()

    if dry_run:
        print(f"[DryRun] Tier={tier} | Mode={mode}")
        print("  - Colab L4  (24GB): tiny_aya_3b_safety_tuned" if tier == "stage1" else "  - Colab L4: skipped in stage2")
        print("  - Colab A100(40GB): qwen25_32b streaming surgery + qwen25_14b native-BF16 evals")
        print("  - Modal L4/L40S/A100-80GB: aya_expanse_8b + mistral_7b_v03 + qwen25_7b + qwen25_32b evals")
        return 0

    active_colab: Dict[str, List[str]] = {}
    modal_fallbacks: List[str] = []
    modal_bin = shutil.which("modal") or str(Path(sys.executable).resolve().parent / "Scripts" / "modal.exe")
    creationflags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if os.name == "nt" else 0

    # Run fast Modal CPU pre-flight check BEFORE allocating any Colab GPU session
    if mode in ("both", "modal-only"):
        pf_cmd = [modal_bin, "run", str(SURGERY_ROOT / "scripts" / "modal_parallel_runner.py"), "--preflight-only"]
        print("[Modal] Running fast remote CPU pre-flight check before GPU allocation...")
        pf = subprocess.run(pf_cmd, cwd=str(SURGERY_ROOT), creationflags=creationflags, check=False)
        if pf.returncode != 0:
            raise RuntimeError(f"Modal CPU pre-flight check failed with exit code {pf.returncode} (0 GPU credits spent).")

    try:
        if mode in ("both", "colab-only"):
            with tempfile.TemporaryDirectory(prefix="aya_zip_") as tmpd:
                zpath = _build_lightweight_colab_zip(Path(tmpd) / "aya_layer_surgery_colab.zip")
                if tier == "stage1":
                    cmd_3b, runs_3b = _build_colab_bash_commands(tier, "l4_3b")
                    if _provision_and_launch_colab_lane("aya_l4_3b", "L4", zpath, cmd_3b):
                        active_colab["aya_l4_3b"] = runs_3b
                    else:
                        modal_fallbacks.append("3b")

                cmd_a100, runs_a100 = _build_colab_bash_commands(tier, "a100_14b_32b")
                if _provision_and_launch_colab_lane("aya_a100_scale", "A100", zpath, cmd_a100):
                    active_colab["aya_a100_scale"] = runs_a100
                else:
                    modal_fallbacks.append("14b")
        else:
            if tier == "stage1":
                modal_fallbacks.extend(["3b", "14b"])
            else:
                modal_fallbacks.append("14b")

        modal_proc: Optional[subprocess.Popen] = None
        if mode in ("both", "modal-only"):
            modal_bin = shutil.which("modal") or str(Path(sys.executable).resolve().parent / "Scripts" / "modal.exe")
            fb_arg = ",".join(modal_fallbacks)
            m_cmd = [modal_bin, "run", str(SURGERY_ROOT / "scripts" / "modal_parallel_runner.py"), "--tier", tier]
            if fb_arg:
                m_cmd.extend(["--fallbacks", fb_arg])
            print(f"[Modal] Launching parallel cloud containers: {' '.join(m_cmd)}")
            creationflags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) if os.name == "nt" else 0
            modal_proc = subprocess.Popen(m_cmd, cwd=str(SURGERY_ROOT), creationflags=creationflags)

        # Quiet 0%-CPU sleep loop monitoring remote Colab + Modal completion
        last_heartbeat = 0.0
        pending_colab = set(active_colab.keys())
        while pending_colab or (modal_proc is not None and modal_proc.poll() is None):
            now = time.time()
            if pending_colab and (now - last_heartbeat >= 210.0):
                last_heartbeat = now
                for sess in list(pending_colab):
                    chk = _exec_colab_py(
                        sess,
                        "import pathlib\n"
                        "if pathlib.Path('/content/lane.done').exists(): print('DONE')\n"
                        "elif pathlib.Path('/content/lane.failed').exists(): print('FAILED')\n"
                        "else: print('RUNNING')\n"
                        "lines = pathlib.Path('/content/lane.log').read_text(errors='replace').splitlines() if pathlib.Path('/content/lane.log').exists() else []\n"
                        "print('\\n'.join(lines[-8:]))",
                        timeout=90,
                    )
                    out_s = (chk.stdout or "").strip()
                    first_line = out_s.splitlines()[0] if out_s else "checking..."
                    print(f"[Heartbeat:{sess}] {first_line}")
                    if first_line == "DONE":
                        _download_colab_run_artifacts(sess, active_colab[sess])
                        _colab_cmd(["stop", "-s", sess], timeout=60)
                        pending_colab.discard(sess)
                        print(f"[Colab:{sess}] Finished, downloaded, and VM stopped.")
                    elif first_line == "FAILED":
                        print(f"[Colab:{sess}] Remote job reported error:\n{out_s}", file=sys.stderr)
                        _download_colab_run_artifacts(sess, active_colab[sess])
                        _colab_cmd(["stop", "-s", sess], timeout=60)
                        pending_colab.discard(sess)
                        raise RuntimeError(f"Colab lane {sess} failed; VM stopped immediately to save credits.")
            time.sleep(30)

        if modal_proc is not None and modal_proc.returncode != 0:
            raise RuntimeError(f"Modal parallel runner exited with code {modal_proc.returncode}")

        print(f"[Orchestrator] Tier '{tier}' completed across all cloud lanes.")
        return 0
    finally:
        # Guaranteed leak protection even on Ctrl+C or unhandled error
        for sess in list(active_colab.keys()):
            _colab_cmd(["stop", "-s", sess], timeout=60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Thin-client parallel Colab + Modal orchestrator.")
    parser.add_argument("--tier", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--mode", choices=["both", "modal-only", "colab-only"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return run_orchestration(tier=args.tier, mode=args.mode, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
