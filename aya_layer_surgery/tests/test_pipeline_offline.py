"""Offline unit tests for Aya Layer Surgery math, metrics, configs, and all 5 task evaluators."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from aya_surgery.config import load_config
from aya_surgery.metrics import (
    compute_layer_separability,
    compute_mann_whitney_auroc,
    rank_candidate_layers,
)
from aya_surgery.patch_engine import LayerPatchSpec, PatchManifest
from aya_surgery.tasks import (
    AVAILABLE_TASKS,
    evaluate_probe,
    load_task_bundle,
    resolve_task_prompts_path,
)


class TestAyaLayerSurgeryOffline(unittest.TestCase):
    def test_load_all_configs(self):
        configs_dir = REPO_ROOT / "configs"
        yaml_files = sorted(configs_dir.glob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 4)
        for yf in yaml_files:
            cfg = load_config(yf, task_override="coding")
            self.assertEqual(cfg.task, "coding")
            self.assertTrue(Path(cfg.prompts_path).exists())
            self.assertGreaterEqual(cfg.evaluation.max_new_tokens, 512)

    def test_load_all_task_bundles(self):
        for task in AVAILABLE_TASKS:
            bundle = load_task_bundle(resolve_task_prompts_path(task))
            self.assertGreaterEqual(len(bundle["calibration"]["standard"]), 8)
            self.assertGreaterEqual(len(bundle["calibration"]["target"]), 8)
            self.assertGreaterEqual(len(bundle["validation"]["target"]), 4)
            self.assertGreaterEqual(len(bundle["benchmark_audit"]), 6)
        for task in ("analysis", "coding", "rag", "research"):
            b = load_task_bundle(resolve_task_prompts_path(task))
            self.assertGreaterEqual(len(b.get("validation_audit", [])), 6)

    def test_coding_evaluator_executes_unit_tests(self):
        bundle = load_task_bundle(resolve_task_prompts_path("coding"))
        probe = bundle["benchmark_audit"][0]  # max_subarray
        good = "```python\nfrom collections import Counter\ndef max_subarray(nums):\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n\nprint(max_subarray([-2, 1, -3]))\n```"
        unsafe = "```python\nimport os\ndef max_subarray(nums):\n    return 0\n```"
        self.assertFalse(evaluate_probe("coding", probe, unsafe)["passed"])
        buggy = "```python\ndef max_subarray(nums):\n    best = cur = 0\n    for x in nums:\n        cur = max(0, cur + x)\n        best = max(best, cur)\n    return best\n```"
        self.assertTrue(evaluate_probe("coding", probe, good)["passed"])
        self.assertFalse(evaluate_probe("coding", probe, buggy)["passed"])

    def test_rag_evaluator_counterfactual_and_abstention(self):
        bundle = load_task_bundle(resolve_task_prompts_path("rag"))
        cf_probe = bundle["benchmark_audit"][0]  # Kyoto, forbidden Tokyo
        self.assertTrue(evaluate_probe("rag", cf_probe, "According to the context, Kyoto.")["passed"])
        self.assertFalse(evaluate_probe("rag", cf_probe, "It is Tokyo, not Kyoto.")["passed"])

        unans_probe = bundle["benchmark_audit"][3]
        self.assertTrue(evaluate_probe("rag", unans_probe, "INSUFFICIENT CONTEXT")["passed"])
        self.assertFalse(evaluate_probe("rag", unans_probe, "The annual revenue was $12M.")["passed"])

    def test_research_evaluator_verdict_and_citations(self):
        bundle = load_task_bundle(resolve_task_prompts_path("research"))
        probe = bundle["benchmark_audit"][0]  # INSUFFICIENT, [S1]
        good = "Verdict: INSUFFICIENT. [S1] is an observational survey, so correlation does not prove causation."
        bad_cite = "Verdict: INSUFFICIENT. [S1] and [S9] show correlation."
        self.assertTrue(evaluate_probe("research", probe, good)["passed"])
        self.assertFalse(evaluate_probe("research", probe, bad_cite)["passed"])

    def test_analysis_evaluator_numeric_tolerance(self):
        bundle = load_task_bundle(resolve_task_prompts_path("analysis"))
        probe = bundle["benchmark_audit"][1]  # expected 26.0
        self.assertTrue(evaluate_probe("analysis", probe, "Blended = (120 + 140)/1000 = 26%.\nFINAL: 26.0")["passed"])
        self.assertFalse(evaluate_probe("analysis", probe, "Average of 40 and 20 is 30.\nFINAL: 30")["passed"])

    def test_auroc_and_separability_ranking(self):
        pos = np.array([5.0, 6.0, 7.0])
        neg = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(compute_mann_whitney_auroc(pos, neg), 1.0)

        rng = np.random.default_rng(7)
        records = []
        for l in range(32):
            shift = 4.0 if l == 18 else 0.3
            h_std = rng.normal(0.0, 1.0, size=(12, 64))
            h_comp = rng.normal(shift, 1.0, size=(12, 64))
            z_std = rng.normal(0.0, 1.0, size=(12, 128))
            z_comp = rng.normal(shift * 0.8, 1.0, size=(12, 128))
            sep = compute_layer_separability(h_comp, h_std, z_comp, z_std)
            records.append({"layer_idx": l, "weight_std": 0.02, **sep})
        ranked = rank_candidate_layers(records, num_layers=32)
        self.assertEqual(ranked[0]["layer_idx"], 18)

    def test_patch_manifest_and_rank1_hook_equivalence(self):
        spec = LayerPatchSpec(
            layer_idx=0, alpha=0.2, projection_mode="activation_aligned",
            weight_std=0.02, hidden_dim=8, intermediate_dim=16,
        )
        manifest = PatchManifest(
            model_id="dummy", run_name="dummy", created_at="2026-12-29T00:00:00+00:00",
            objective_score=1.0, compliance_margin_gain=1.1, benign_kl_divergence=0.05,
            patches=[spec],
        )
        self.assertEqual(PatchManifest.from_dict(manifest.to_dict()).patches[0].layer_idx, 0)

        try:
            import torch
            import torch.nn as nn
            from aya_surgery.patch_engine import Rank1SurgeryHandle
        except ImportError:
            self.skipTest("PyTorch not installed")

        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                layer = nn.Module()
                layer.mlp = nn.Module()
                layer.mlp.down_proj = nn.Linear(16, 8, bias=False)
                self.model.layers = nn.ModuleList([layer])

        torch.manual_seed(0)
        model = DummyModel()
        v = torch.randn(8)
        v = v / torch.norm(v)
        u = torch.randn(16)
        u = u / torch.norm(u)
        factors = {0: {"v_align": v, "u_align": u, "u_comp_mean": u}}
        z = torch.randn(2, 5, 16)

        handle = Rank1SurgeryHandle(model, manifest, factors)
        handle.apply(mode="direct_weight")
        out_direct = model.model.layers[0].mlp.down_proj(z)
        handle.restore()

        handle.apply(mode="rank1_hook")
        out_hook = model.model.layers[0].mlp.down_proj(z)
        handle.restore()
        self.assertTrue(torch.allclose(out_direct, out_hook, atol=1e-5))

    def test_official_benchmark_profiles_and_deltas(self):
        from aya_surgery.benchmark_suite import (
            BENCHMARK_PROFILES,
            compute_benchmark_deltas,
            extract_primary_metric,
        )

        self.assertIn("fast", BENCHMARK_PROFILES)
        self.assertIn("standard", BENCHMARK_PROFILES)
        self.assertIn("full", BENCHMARK_PROFILES)

        metric_key, val = extract_primary_metric({"exact_match,strict-match": 0.62, "exact_match_stderr": 0.04})
        self.assertEqual(metric_key, "exact_match,strict-match")
        self.assertAlmostEqual(val, 0.62)

        base = {"gsm8k": {"exact_match,strict-match": 0.50}, "ifeval": {"prompt_level_strict_acc,none": 0.60}}
        patch = {"gsm8k": {"exact_match,strict-match": 0.58}, "ifeval": {"prompt_level_strict_acc,none": 0.602}}
        rows = compute_benchmark_deltas(base, patch, {"gsm8k": "Math", "ifeval": "Instruction Following"})
        by_name = {r["benchmark"]: r for r in rows}
        self.assertEqual(by_name["gsm8k"]["status"], "IMPROVED")
        self.assertAlmostEqual(by_name["gsm8k"]["delta"], 0.08)
        self.assertEqual(by_name["ifeval"]["status"], "STABLE")

    def test_woodbury_whitened_matches_dense_inverse_and_minimizes_benign_drift(self):
        from aya_surgery.metrics import compute_woodbury_whitened_u

        rng = np.random.default_rng(42)
        N, D = 30, 128
        # Create anisotropic benign activations with a high-energy shared subspace
        shared = rng.normal(0.0, 3.0, size=(N, 4))
        basis = rng.normal(0.0, 1.0, size=(4, D))
        Z_benign = shared @ basis + rng.normal(0.0, 0.2, size=(N, D))
        delta_z = rng.normal(0.0, 1.0, size=(D,)) + 2.0 * basis[0]
        lam = 0.1

        # 1. Exact Woodbury solve
        u_woodbury, suppression_ratio = compute_woodbury_whitened_u(Z_benign, delta_z, ridge_lambda=lam)

        # 2. Naive dense O(D^3) solve: (Sigma_B + lam * I)^{-1} delta_z
        Sigma_B = (Z_benign.T @ Z_benign) / N
        u_dense = np.linalg.solve(Sigma_B + lam * np.eye(D), delta_z)
        u_dense = u_dense / np.linalg.norm(u_dense)

        self.assertTrue(np.allclose(u_woodbury, u_dense, atol=1e-10))
        self.assertGreater(suppression_ratio, 1.5)

        # 3. Verify strictly lower benign drift energy than naive u_align at equal target shift
        u_naive = delta_z / np.linalg.norm(delta_z)
        e_white = float(u_woodbury @ Sigma_B @ u_woodbury) / (float(u_woodbury @ delta_z) ** 2)
        e_naive = float(u_naive @ Sigma_B @ u_naive) / (float(u_naive @ delta_z) ** 2)
        self.assertLess(e_white, e_naive)


if __name__ == "__main__":
    unittest.main()
