#!/usr/bin/env python3
"""Portable ACL LaTeX PDF builder and arXiv (.tar.gz) packager with isolated temp-dir verification.

Zero hardcoded paths (uses Path(__file__).resolve() exclusively). Runs tectonic at lowered CPU
priority on Windows so background builds stay gentle on thin laptops.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


PAPER_DIR = Path(__file__).resolve().parent


def _low_priority_creationflags() -> int:
    if os.name == "nt":
        return getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
    return 0


def _find_tectonic() -> str:
    found = shutil.which("tectonic")
    if found:
        return found
    py_scripts = Path(sys.executable).resolve().parent / "Scripts" / "tectonic.exe"
    if py_scripts.exists():
        return str(py_scripts)
    raise FileNotFoundError(
        "tectonic executable not found on PATH. Run 01_stage0_arxiv_latex.ps1 to install tectonic.exe."
    )


def assert_no_type3_fonts(fig_dir: Path) -> None:
    pdfs = sorted(fig_dir.glob("fig*.pdf"))
    if len(pdfs) < 3:
        raise FileNotFoundError(f"Expected >=3 vector figure PDFs in {fig_dir}, found {[p.name for p in pdfs]}")
    for pdf in pdfs:
        raw = pdf.read_bytes()
        if b"/Subtype /Type3" in raw:
            raise RuntimeError(f"arXiv font check failed: Type-3 bitmap font detected in {pdf.name}")


def build_paper_and_arxiv_bundle(
    paper_dir: Path = PAPER_DIR,
    bundle_name: str = "arxiv_submission_v1.tar.gz",
    verify_isolated_tarball: bool = True,
) -> tuple[Path, Path]:
    paper_dir = paper_dir.resolve()
    surgery_root = paper_dir.parent
    tectonic_bin = _find_tectonic()

    assert_no_type3_fonts(paper_dir / "figures")

    print(f"[LaTeX] Compiling {paper_dir / 'main.tex'} via {tectonic_bin}...")
    proc = subprocess.run(
        [
            tectonic_bin,
            "-X",
            "compile",
            "--keep-intermediates",
            "--outdir",
            str(paper_dir),
            str(paper_dir / "main.tex"),
        ],
        cwd=str(paper_dir),
        creationflags=_low_priority_creationflags(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"tectonic compile failed with exit code {proc.returncode}")

    compiled_pdf = paper_dir / "main.pdf"
    bbl_file = paper_dir / "main.bbl"
    if not compiled_pdf.exists() or compiled_pdf.stat().st_size < 20_000:
        raise RuntimeError("Compiled main.pdf is missing or unexpectedly small.")
    if not bbl_file.exists() or bbl_file.stat().st_size < 200:
        raise RuntimeError("main.bbl was not generated; arXiv AutoTeX requires precompiled .bbl.")

    # Sync report.pdf to aya_layer_surgery/report.pdf and parent git root if present
    report_pdf = surgery_root / "report.pdf"
    shutil.copy2(compiled_pdf, report_pdf)
    if (surgery_root.parent / ".git").exists():
        shutil.copy2(compiled_pdf, surgery_root.parent / "report.pdf")

    # Package clean arXiv .tar.gz with relative POSIX archive paths
    bundle_path = paper_dir / bundle_name
    required_files = [
        "main.tex",
        "main.bbl",
        "generated_tables.tex",
        "references.bib",
        "acl.sty",
        "acl_natbib.bst",
    ]
    with tarfile.open(bundle_path, "w:gz") as tf:
        for fname in required_files:
            fpath = paper_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Required arXiv source file missing: {fpath}")
            tf.add(fpath, arcname=fname)
        for fig_pdf in sorted((paper_dir / "figures").glob("fig*.pdf")):
            tf.add(fig_pdf, arcname=f"figures/{fig_pdf.name}")

    # Verify extracted tarball compiles cleanly inside an isolated out-of-repo temp directory
    if verify_isolated_tarball:
        with tempfile.TemporaryDirectory(prefix="arxiv_verify_") as tmpdir:
            tmp_path = Path(tmpdir)
            with tarfile.open(bundle_path, "r:gz") as tf:
                tf.extractall(path=tmp_path)
            vproc = subprocess.run(
                [tectonic_bin, "-X", "compile", str(tmp_path / "main.tex")],
                cwd=str(tmp_path),
                creationflags=_low_priority_creationflags(),
                capture_output=True,
                text=True,
                check=False,
            )
            if vproc.returncode != 0 or not (tmp_path / "main.pdf").exists():
                print(vproc.stdout, file=sys.stderr)
                print(vproc.stderr, file=sys.stderr)
                raise RuntimeError("Isolated temp-dir arXiv tarball compile verification failed!")
        print(f"[arXiv] Verified standalone tarball compilation in isolated temp directory: {bundle_path.name}")

    return report_pdf, bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile ACL LaTeX paper and package arXiv .tar.gz.")
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    parser.add_argument("--bundle", type=str, default="arxiv_submission_v1.tar.gz")
    parser.add_argument("--skip-tarball-verify", action="store_true")
    args = parser.parse_args()

    pdf_out, tar_out = build_paper_and_arxiv_bundle(
        paper_dir=args.paper_dir,
        bundle_name=args.bundle,
        verify_isolated_tarball=not args.skip_tarball_verify,
    )
    print(f"[Done] PDF: {pdf_out} ({pdf_out.stat().st_size} bytes)")
    print(f"[Done] arXiv bundle: {tar_out} ({tar_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
