#!/usr/bin/env python3
"""Pure-stdlib repository, archive, and LaTeX portability hygiene verifier (<0.1s on CPU).

Checks:
  1. Zero Hugging Face cache metadata, lock files, tokens, or raw weight binaries inside runs/ or git staging.
  2. Zero hardcoded Windows drive-letter paths (e.g. 'd:\\', 'C:\\', 'Users\\Lenovo') inside paper/*.{tex,py}.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
from typing import List


BANNED_DIR_NAMES = frozenset({
    "__pycache__",
    ".cache",
    ".huggingface",
    "huggingface",
    "blobs",
    "snapshots",
    "refs",
})
BANNED_FILE_NAMES = frozenset({
    "token",
    ".env",
    "Thumbs.db",
    ".DS_Store",
})
BANNED_SUFFIXES = frozenset({
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".lock",
    ".pyc",
    ".pyo",
})
DRIVE_PATH_RE = re.compile(r"(?i)(?:[cd]:\\|[cd]:/|users[\\/]lenovo|[\\/]ayaweight(?![a-z]))")


def verify_clean_tree(surgery_root: Path, check_git_repo: Path | None = None) -> List[str]:
    """Return list of hygiene violations (empty list == clean)."""
    errors: List[str] = []

    runs_dir = surgery_root / "runs"
    if runs_dir.exists():
        for p in runs_dir.rglob("*"):
            rel = p.relative_to(surgery_root)
            if any(part in BANNED_DIR_NAMES or part.startswith("models--") or part.startswith("datasets--") for part in rel.parts):
                errors.append(f"Banned cache directory inside runs/: {rel}")
                continue
            if p.is_file():
                if p.name in BANNED_FILE_NAMES:
                    errors.append(f"Banned secret/OS file inside runs/: {rel}")
                elif p.suffix.lower() in BANNED_SUFFIXES:
                    errors.append(f"Banned binary/lock file inside runs/: {rel}")

    paper_dir = surgery_root / "paper"
    if paper_dir.exists():
        for p in sorted(paper_dir.glob("*")):
            if p.is_file() and p.suffix.lower() in {".tex", ".py", ".bib"}:
                text = p.read_text(encoding="utf-8", errors="replace")
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if DRIVE_PATH_RE.search(line):
                        errors.append(f"Hardcoded local path in {p.name}:{lineno}: {line.strip()}")

    if check_git_repo is not None and (check_git_repo / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(check_git_repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            path_part = line[3:].strip().strip('"')
            low = path_part.lower()
            if any(low.endswith(ext) for ext in (".safetensors", ".bin", ".pt", ".pth", ".lock")) or low.endswith("/token") or low == "token":
                errors.append(f"Banned file visible in git status: {path_part}")
            if "models--" in low or "/blobs/" in low or "/snapshots/" in low:
                errors.append(f"HF cache artifact visible in git status: {path_part}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify repo, runs/, and paper/ hygiene.")
    default_surgery = Path(__file__).resolve().parents[1]
    parser.add_argument("--surgery-root", type=Path, default=default_surgery)
    parser.add_argument("--git-root", type=Path, default=None)
    args = parser.parse_args()

    surgery_root = args.surgery_root.resolve()
    git_root = args.git_root.resolve() if args.git_root else (
        surgery_root.parent if (surgery_root.parent / ".git").exists() else None
    )

    violations = verify_clean_tree(surgery_root, check_git_repo=git_root)
    if violations:
        print("[HYGIENE FAIL] Detected violations:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(f"[HYGIENE OK] Clean tree verified at {surgery_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
