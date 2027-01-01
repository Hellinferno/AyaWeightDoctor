"""Pure-stdlib offline verification tests for ACL LaTeX paper, vector PDFs, and arXiv tarball (<0.2s on CPU)."""

from __future__ import annotations

from pathlib import Path
import re
import tarfile
import unittest


TESTS_DIR = Path(__file__).resolve().parent
SURGERY_ROOT = TESTS_DIR.parent
PAPER_DIR = SURGERY_ROOT / "paper"
DRIVE_RE = re.compile(r"(?i)(?:[cd]:\\|[cd]:/|users[\\/]lenovo|[\\/]ayaweight(?![a-z]))")


class TestLatexAndArxivBundle(unittest.TestCase):
    def test_paper_files_free_of_hardcoded_local_paths(self) -> None:
        checked = 0
        for p in sorted(PAPER_DIR.glob("*")):
            if p.is_file() and p.suffix in {".tex", ".py", ".bib"}:
                checked += 1
                text = p.read_text(encoding="utf-8")
                self.assertIsNone(
                    DRIVE_RE.search(text),
                    f"Hardcoded machine path found in {p.name}",
                )
        self.assertGreaterEqual(checked, 4)

    def test_figures_exported_as_vector_pdf_without_type3_fonts(self) -> None:
        fig_dir = PAPER_DIR / "figures"
        for name in ("fig1_depth_profiles.pdf", "fig2_pareto_whitening.pdf", "fig3_lmeval_and_tasks.pdf"):
            pdf_path = fig_dir / name
            self.assertTrue(pdf_path.exists(), f"Missing vector figure {pdf_path}")
            self.assertGreater(pdf_path.stat().st_size, 8_000)
            raw = pdf_path.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF-"), f"Invalid PDF header in {name}")
            self.assertNotIn(b"/Subtype /Type3", raw, f"Type-3 bitmap font detected in {name}")

    def test_main_tex_fixes_reviewer_items_and_author_block(self) -> None:
        tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
        self.assertTrue(
            r"\usepackage[preprint]{acl}" in tex or r"\usepackage[final]{acl}" in tex,
            "Expected official ACL package import in main.tex",
        )
        self.assertIn("Ravi", tex)
        self.assertIn("b25bs1273@iitj.ac.in", tex)
        self.assertIn("Indian Institute of Technology Jodhpur", tex)
        self.assertIn("Qwen2.5-7B-Instruct", tex)
        self.assertNotIn("Qwen2.5-78", tex)
        self.assertNotIn("Im-eval", tex)
        self.assertIn(r"\alpha_l", tex)
        self.assertIn(r"\|\mathbf{v}_l\|_2", tex)
        self.assertIn("L14\\_uniform\\_a0.200", tex)
        self.assertIn("zero optimization headroom", tex.lower())

    def test_compiled_report_pdf_and_arxiv_tarball_complete(self) -> None:
        report_pdf = SURGERY_ROOT / "report.pdf"
        self.assertTrue(report_pdf.exists(), "Missing compiled report.pdf")
        self.assertTrue(report_pdf.read_bytes().startswith(b"%PDF-"))
        self.assertGreater(report_pdf.stat().st_size, 50_000)

        tarballs = sorted(PAPER_DIR.glob("arxiv_submission_*.tar.gz"))
        self.assertGreaterEqual(len(tarballs), 1, "No arxiv_submission_*.tar.gz found in paper/")
        latest_tar = tarballs[-1]
        with tarfile.open(latest_tar, "r:gz") as tf:
            names = set(tf.getnames())
        for req in (
            "main.tex",
            "main.bbl",
            "generated_tables.tex",
            "acl.sty",
            "acl_natbib.bst",
            "figures/fig1_depth_profiles.pdf",
            "figures/fig2_pareto_whitening.pdf",
            "figures/fig3_lmeval_and_tasks.pdf",
        ):
            self.assertIn(req, names, f"Missing {req} inside {latest_tar.name}")


if __name__ == "__main__":
    unittest.main()
