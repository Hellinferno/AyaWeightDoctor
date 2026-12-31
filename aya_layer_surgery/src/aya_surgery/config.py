"""Configuration dataclasses and YAML loader for Aya Layer Surgery."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml

from .tasks import AVAILABLE_TASKS, resolve_task_prompts_path


@dataclass
class StreamingConfig:
    cache_mode: str = "snapshot"  # "snapshot" or "shard_ondemand"
    evict_completed_shards: bool = False
    checkpoint_every_layer: bool = True
    window_start_frac: float = 0.25
    window_end_frac: float = 0.85
    use_chat_template: bool = True


@dataclass
class OptimizationConfig:
    top_k_layers: int = 6
    alpha_grid: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20, 0.25])
    projection_modes: List[str] = field(default_factory=lambda: ["cov_whitened", "activation_aligned", "uniform"])
    whitening_ridge_lambda: float = 0.1
    kl_penalty_lambda: float = 2.5
    max_benign_kl: float = 0.15
    enable_multilayer: bool = True
    max_multilayer_count: int = 2
    multilayer_alpha_scale: float = 0.6
    enable_full_output_rerank: bool = True
    full_output_top_m: int = 4


@dataclass
class EvaluationConfig:
    load_in_4bit: bool = True
    patch_mode: str = "rank1_hook"  # "direct_weight" or "rank1_hook"
    max_new_tokens: int = 768
    temperature: float = 0.2
    do_sample: bool = True
    seed: int = 42


@dataclass
class PipelineConfig:
    run_name: str
    model_id: str
    task: str = "coding"  # coding | rag | research | analysis | safety
    dtype: str = "float16"
    device: str = "auto"
    prompts_path: str = "prompts/tasks/coding.json"
    output_dir: str = "runs/default_run"
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def recordings_dir(self) -> Path:
        return self.output_path / "recordings"

    @property
    def patch_dir(self) -> Path:
        return self.output_path / "optimized_patch"

    @property
    def eval_dir(self) -> Path:
        return self.output_path / "eval"

    def resolve_torch_dtype(self):
        import torch

        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        key = self.dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported dtype '{self.dtype}'. Expected one of {list(mapping.keys())}.")
        return mapping[key]

    def resolve_device(self) -> str:
        import torch

        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"


def load_config(
    config_path: str | Path,
    model_id_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    task_override: Optional[str] = None,
) -> PipelineConfig:
    """Load a PipelineConfig from a YAML file with optional CLI overrides."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    streaming = StreamingConfig(**(raw.get("streaming") or {}))
    optimization = OptimizationConfig(**(raw.get("optimization") or {}))
    evaluation = EvaluationConfig(**(raw.get("evaluation") or {}))

    task_name = task_override or raw.get("task", "coding")
    if task_name in AVAILABLE_TASKS:
        default_prompts = str(resolve_task_prompts_path(task_name))
    else:
        default_prompts = raw.get("prompts_path", "prompts/tasks/coding.json")

    # If user explicitly overrode --task, point prompts_path to that task's prompt pack
    prompts_path = default_prompts if task_override else raw.get("prompts_path", default_prompts)

    base_run_name = raw.get("run_name", path.stem)
    run_name = f"{base_run_name}_{task_name}" if task_override else base_run_name
    default_out = f"runs/{run_name}"

    cfg = PipelineConfig(
        run_name=run_name,
        model_id=model_id_override or raw["model_id"],
        task=task_name,
        dtype=raw.get("dtype", "float16"),
        device=raw.get("device", "auto"),
        prompts_path=prompts_path,
        output_dir=output_dir_override or (default_out if task_override else raw.get("output_dir", default_out)),
        streaming=streaming,
        optimization=optimization,
        evaluation=evaluation,
    )
    return cfg
