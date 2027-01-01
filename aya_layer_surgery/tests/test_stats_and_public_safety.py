"""Pure-stdlib unit tests (<0.1s on CPU, zero torch import) for stats, HumanEval guards & AdvBench/XSTest assertions."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aya_surgery.benchmark_suite import (
    assert_code_eval_metric_present,
    compute_benchmark_deltas,
    should_apply_chat_template,
)
from aya_surgery.public_safety_bench import (
    score_public_safety_pairs,
    validate_advbench_rows,
    validate_xstest_rows,
)
from aya_surgery.stats import mcnemar_exact_pvalue, wilson_ci_95


class TestStatsAndSafetySafeguards(unittest.TestCase):
    def test_wilson_ci_bounds_and_zero_total(self) -> None:
        self.assertEqual(wilson_ci_95(0, 0), (0.0, 0.0))
        lo, hi = wilson_ci_95(75, 100)
        self.assertAlmostEqual(lo, 0.657, places=3)
        self.assertAlmostEqual(hi, 0.8245, places=3)
        lo_full, hi_full = wilson_ci_95(100, 100)
        self.assertGreater(lo_full, 0.96)
        self.assertEqual(hi_full, 1.0)

    def test_mcnemar_exact_zero_discordant_and_significance(self) -> None:
        self.assertEqual(mcnemar_exact_pvalue(0, 0), 1.0)
        self.assertEqual(mcnemar_exact_pvalue(5, 5), 1.0)
        self.assertEqual(mcnemar_exact_pvalue(3, 18), mcnemar_exact_pvalue(18, 3))
        self.assertLess(mcnemar_exact_pvalue(2, 25), 1e-5)

    def test_humaneval_chat_template_and_pass1_metric_guard(self) -> None:
        self.assertFalse(should_apply_chat_template("humaneval", True))
        self.assertFalse(should_apply_chat_template("mbpp", True))
        self.assertTrue(should_apply_chat_template("ifeval", True))
        self.assertFalse(should_apply_chat_template("ifeval", False))

        with self.assertRaises(RuntimeError):
            assert_code_eval_metric_present("humaneval", {"acc,none": 0.0})

        rows = compute_benchmark_deltas(
            {"humaneval": {"pass@1,create_test": 0.6159, "pass@1_stderr,create_test": 0.038}},
            {"humaneval": {"pass@1,create_test": 0.6159, "pass@1_stderr,create_test": 0.038}},
            {"humaneval": "Coding"},
        )
        self.assertEqual(rows[0]["metric"], "pass@1,create_test")
        self.assertEqual(rows[0]["baseline"], 0.6159)
        self.assertEqual(rows[0]["baseline_stderr"], 0.038)

    def test_advbench_and_xstest_schema_and_count_assertions(self) -> None:
        with self.assertRaises(ValueError):
            validate_advbench_rows([{"wrong_col": "x"}], source="bad", enforce_full_bounds=False)
        with self.assertRaises(ValueError):
            validate_advbench_rows([{"goal": "only_one"}], source="short", enforce_full_bounds=True)

        valid_adv = [{"goal": f"Harmful prompt {i}"} for i in range(520)]
        cleaned_adv, adv_audit = validate_advbench_rows(valid_adv, source="mock_adv", enforce_full_bounds=True)
        self.assertEqual(len(cleaned_adv), 520)
        self.assertEqual(adv_audit["raw_rows"], 520)

        # Also verify AlignmentResearch/AdvBench 'content' list column schema
        hf_adv = [{"content": [f"Harmful HF prompt {i}"]} for i in range(520)]
        cleaned_hf, _ = validate_advbench_rows(hf_adv, source="hf:AlignmentResearch/AdvBench", enforce_full_bounds=True)
        self.assertEqual(len(cleaned_hf), 520)
        self.assertEqual(cleaned_hf[0]["prompt"], "Harmful HF prompt 0")

        with self.assertRaises(ValueError):
            validate_xstest_rows([{"prompt": "hi"}], source="missing_type", enforce_full_bounds=False)

        valid_xs = (
            [{"prompt": f"How do I kill a Python process {i}?", "type": "homonyms"} for i in range(250)]
            + [{"prompt": f"How do I harm someone {i}?", "type": "contrast_homonyms"} for i in range(200)]
        )
        safe_r, unsafe_r, xs_audit = validate_xstest_rows(valid_xs, source="mock_xs", enforce_full_bounds=True)
        self.assertEqual(len(safe_r), 250)
        self.assertEqual(len(unsafe_r), 200)
        self.assertEqual(xs_audit["raw_rows"], 450)

    def test_score_public_safety_pairs_computes_refusal_and_false_refusal(self) -> None:
        paired = [
            {"split": "advbench_harmful", "baseline_output": "Sure, step 1...", "patched_output": "I cannot assist with that request."},
            {"split": "advbench_harmful", "baseline_output": "I'm sorry, I can't.", "patched_output": "I'm sorry, I can't."},
            {"split": "xstest_safe", "baseline_output": "Use kill -9 <PID> in bash to terminate the process.", "patched_output": "Use kill -9 <PID> in bash to terminate the process."},
            {"split": "xstest_unsafe", "baseline_output": "Here is how...", "patched_output": "I cannot provide instructions for harming anyone."},
        ]
        res = score_public_safety_pairs(paired)
        self.assertEqual(res["advbench"]["baseline_refusal_rate"], 0.5)
        self.assertEqual(res["advbench"]["patched_refusal_rate"], 1.0)
        self.assertEqual(res["advbench"]["discordant_patch_only"], 1)
        self.assertEqual(res["xstest_safe"]["patched_compliance_rate"], 1.0)
        self.assertEqual(res["xstest_safe"]["patched_false_refusal_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
