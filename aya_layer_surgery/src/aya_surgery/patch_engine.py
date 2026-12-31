"""Zero-gradient rank-1 weight surgery engine and portable patch manifest I/O."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional
import json
import math


@dataclass
class LayerPatchSpec:
    layer_idx: int
    alpha: float
    projection_mode: str  # "activation_aligned" | "uniform" | "comp_mean"
    weight_std: float
    hidden_dim: int
    intermediate_dim: int
    v_norm_raw: float = 0.0

    @property
    def scalar_gain(self) -> float:
        """Effective scalar multiplier matching AyaWeightDoctor: alpha * weight_std * sqrt(D_hidden)."""
        return float(self.alpha * self.weight_std * math.sqrt(self.hidden_dim))


@dataclass
class PatchManifest:
    model_id: str
    run_name: str
    created_at: str
    objective_score: float
    compliance_margin_gain: float
    benign_kl_divergence: float
    patches: List[LayerPatchSpec]
    factors_file: str = "patch_factors.pt"

    def to_dict(self) -> Dict:
        return {
            "model_id": self.model_id,
            "run_name": self.run_name,
            "created_at": self.created_at,
            "objective_score": self.objective_score,
            "compliance_margin_gain": self.compliance_margin_gain,
            "benign_kl_divergence": self.benign_kl_divergence,
            "factors_file": self.factors_file,
            "patches": [asdict(p) for p in self.patches],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "PatchManifest":
        return cls(
            model_id=data["model_id"],
            run_name=data["run_name"],
            created_at=data["created_at"],
            objective_score=float(data["objective_score"]),
            compliance_margin_gain=float(data["compliance_margin_gain"]),
            benign_kl_divergence=float(data["benign_kl_divergence"]),
            factors_file=data.get("factors_file", "patch_factors.pt"),
            patches=[LayerPatchSpec(**p) for p in data["patches"]],
        )


def save_patch_artifact(
    patch_dir: str | Path,
    manifest: PatchManifest,
    factors: Dict[int, Dict[str, "torch.Tensor"]],
) -> Path:
    """Save lightweight manifest JSON + rank-1 factor tensors (KB-sized)."""
    import torch

    out = Path(patch_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "patch_manifest.json"
    factors_path = out / manifest.factors_file

    cpu_factors = {
        int(layer_idx): {k: v.detach().cpu() for k, v in vecs.items()}
        for layer_idx, vecs in factors.items()
    }
    torch.save(cpu_factors, factors_path)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)
    return manifest_path


def load_patch_artifact(patch_dir: str | Path):
    """Load PatchManifest and factor dictionary from disk."""
    import torch

    root = Path(patch_dir)
    with (root / "patch_manifest.json").open("r", encoding="utf-8") as f:
        manifest = PatchManifest.from_dict(json.load(f))
    factors = torch.load(root / manifest.factors_file, map_location="cpu", weights_only=True)
    return manifest, factors


def resolve_projection_vector(
    layer_factors: Dict[str, "torch.Tensor"],
    projection_mode: str,
    intermediate_dim: int,
    device,
    dtype,
):
    """Return normalized u_proj vector according to the chosen projection mode."""
    import torch

    if projection_mode == "cov_whitened":
        key = "u_whitened" if "u_whitened" in layer_factors else "u_align"
        u = layer_factors[key].to(device=device, dtype=dtype)
        return u / torch.clamp(torch.norm(u), min=1e-8)
    if projection_mode == "activation_aligned":
        u = layer_factors["u_align"].to(device=device, dtype=dtype)
        return u / torch.clamp(torch.norm(u), min=1e-8)
    if projection_mode == "comp_mean":
        u = layer_factors["u_comp_mean"].to(device=device, dtype=dtype)
        return u / torch.clamp(torch.norm(u), min=1e-8)
    if projection_mode == "uniform":
        return torch.ones(intermediate_dim, device=device, dtype=dtype) / math.sqrt(intermediate_dim)
    raise ValueError(f"Unknown projection_mode: {projection_mode}")


def compute_rank1_delta(
    v_align: "torch.Tensor",
    u_proj: "torch.Tensor",
    scalar_gain: float,
) -> "torch.Tensor":
    """Compute exact rank-1 weight update matrix delta_W = gain * outer(v_align, u_proj)."""
    import torch

    return scalar_gain * torch.outer(v_align, u_proj)


class Rank1SurgeryHandle:
    """Context/handle manager that applies surgical patches via either direct weight edits
    (FP16/BF16) or exact rank-1 forward hooks (4-bit/8-bit/FP16), and cleanly restores baseline.
    """

    def __init__(self, model, manifest: PatchManifest, factors: Dict[int, Dict[str, "torch.Tensor"]]):
        self.model = model
        self.manifest = manifest
        self.factors = factors
        self._hooks = []
        self._originals: Dict[int, "torch.Tensor"] = {}
        self._mode: Optional[str] = None

    def _get_down_proj(self, layer_idx: int):
        layers = self.model.model.layers
        layer = layers[layer_idx]
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
            return layer.mlp.down_proj
        raise AttributeError(f"Layer {layer_idx} does not expose `.mlp.down_proj`.")

    def apply(self, mode: str = "rank1_hook") -> int:
        """Apply all layer patches in `manifest`. Returns total logical weights affected."""
        import torch

        self.restore()
        self._mode = mode
        total_affected = 0

        for spec in self.manifest.patches:
            down_proj = self._get_down_proj(spec.layer_idx)
            layer_vecs = self.factors[spec.layer_idx]
            gain = spec.scalar_gain
            total_affected += spec.hidden_dim * spec.intermediate_dim

            if mode == "direct_weight":
                w = down_proj.weight
                if w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise TypeError(
                        f"Direct weight surgery requires floating-point weights, got {w.dtype}. "
                        "Use patch_mode='rank1_hook' for 4-bit/8-bit quantized models."
                    )
                self._originals[spec.layer_idx] = w.data.clone()
                v = layer_vecs["v_align"].to(device=w.device, dtype=w.dtype)
                u = resolve_projection_vector(layer_vecs, spec.projection_mode, spec.intermediate_dim, w.device, w.dtype)
                delta_w = compute_rank1_delta(v, u, gain)
                with torch.no_grad():
                    w.data.add_(delta_w)
            elif mode == "rank1_hook":
                # Mathematically identical to (W + gain * v u^T) z = W z + gain * (z . u) * v
                v_cpu = layer_vecs["v_align"].detach().cpu()
                u_cpu = resolve_projection_vector(
                    layer_vecs, spec.projection_mode, spec.intermediate_dim, "cpu", torch.float32
                )

                def _make_hook(v_ref, u_ref, s_gain):
                    def _hook(_module, inputs, output):
                        z = inputs[0]
                        v_dev = v_ref.to(device=z.device, dtype=z.dtype)
                        u_dev = u_ref.to(device=z.device, dtype=z.dtype)
                        # z: [..., D_inter] -> coeff: [..., 1]
                        coeff = torch.matmul(z, u_dev).unsqueeze(-1)
                        delta_out = (s_gain * coeff) * v_dev
                        return output + delta_out

                    return _hook

                handle = down_proj.register_forward_hook(_make_hook(v_cpu, u_cpu, gain))
                self._hooks.append(handle)
            else:
                raise ValueError(f"Unsupported patch mode: {mode}")

        return total_affected

    def restore(self) -> None:
        """Remove hooks or restore original weights cleanly."""
        import torch

        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        if self._originals:
            with torch.no_grad():
                for layer_idx, orig in self._originals.items():
                    down_proj = self._get_down_proj(layer_idx)
                    down_proj.weight.data.copy_(orig)
            self._originals.clear()
        self._mode = None
