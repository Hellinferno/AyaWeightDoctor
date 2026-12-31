"""Streaming Safetensors shard loader for single-layer GPU materialization.

Allows running layer-by-layer forward passes on 7B–70B+ Hugging Face models
using only ~1–5 GB of GPU VRAM by instantiating the architecture on PyTorch's
`meta` device and loading one module's weights at a time from `.safetensors`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set
import copy
import gc
import json
import os


class StreamingShardLoader:
    """Loads individual submodules of a Hugging Face CausalLM from safetensors shards."""

    def __init__(
        self,
        model_id: str,
        dtype,
        device: str = "cuda",
        cache_mode: str = "snapshot",
        evict_completed_shards: bool = False,
        hf_token: Optional[str] = None,
    ):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        self.model_id = model_id
        self.dtype = dtype
        self.device = device
        self.cache_mode = cache_mode
        self.evict_completed_shards = evict_completed_shards
        self.hf_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

        self.config = AutoConfig.from_pretrained(self.model_id, token=self.hf_token)
        with torch.device("meta"):
            self.meta_model = AutoModelForCausalLM.from_config(self.config)
        self.meta_model.eval()

        self.num_layers = int(getattr(self.config, "num_hidden_layers", len(self.meta_model.model.layers)))
        self.hidden_size = int(self.config.hidden_size)
        self.intermediate_size = int(getattr(self.config, "intermediate_size", 0))

        self._local_dir: Optional[Path] = None
        self._weight_map: Dict[str, str] = {}
        self._downloaded_shards: Dict[str, Path] = {}
        self._single_file_path: Optional[Path] = None

        self._init_index()

    def _init_index(self) -> None:
        from huggingface_hub import hf_hub_download, snapshot_download

        local_candidate = Path(self.model_id)
        if local_candidate.exists() and local_candidate.is_dir():
            self._local_dir = local_candidate
            index_path = local_candidate / "model.safetensors.index.json"
            if index_path.exists():
                with index_path.open("r", encoding="utf-8") as f:
                    self._weight_map = json.load(f)["weight_map"]
            else:
                single = local_candidate / "model.safetensors"
                if not single.exists():
                    raise FileNotFoundError(f"No safetensors files found in {local_candidate}")
                self._single_file_path = single
            return

        if self.cache_mode == "snapshot":
            snap_dir = snapshot_download(
                repo_id=self.model_id,
                allow_patterns=["*.safetensors", "model.safetensors.index.json", "*.json"],
                token=self.hf_token,
            )
            self._local_dir = Path(snap_dir)
            index_path = self._local_dir / "model.safetensors.index.json"
            if index_path.exists():
                with index_path.open("r", encoding="utf-8") as f:
                    self._weight_map = json.load(f)["weight_map"]
            else:
                self._single_file_path = self._local_dir / "model.safetensors"
            return

        # shard_ondemand mode: fetch only index JSON first
        try:
            index_file = hf_hub_download(
                repo_id=self.model_id,
                filename="model.safetensors.index.json",
                token=self.hf_token,
            )
            with open(index_file, "r", encoding="utf-8") as f:
                self._weight_map = json.load(f)["weight_map"]
        except Exception:
            # Model is stored in a single model.safetensors file
            single_file = hf_hub_download(
                repo_id=self.model_id,
                filename="model.safetensors",
                token=self.hf_token,
            )
            self._single_file_path = Path(single_file)

    def _resolve_shard_path(self, shard_name: str) -> Path:
        from huggingface_hub import hf_hub_download

        if self._local_dir is not None:
            return self._local_dir / shard_name
        if shard_name not in self._downloaded_shards:
            downloaded = hf_hub_download(
                repo_id=self.model_id,
                filename=shard_name,
                token=self.hf_token,
            )
            self._downloaded_shards[shard_name] = Path(downloaded)
        return self._downloaded_shards[shard_name]

    def _load_tensors_with_prefix(self, prefix: str) -> Dict[str, "torch.Tensor"]:
        from safetensors import safe_open

        tensors: Dict[str, "torch.Tensor"] = {}
        if self._single_file_path is not None:
            with safe_open(str(self._single_file_path), framework="pt", device=self.device) as f:
                for key in f.keys():
                    if key.startswith(prefix):
                        short_key = key[len(prefix):]
                        tensors[short_key] = f.get_tensor(key).to(dtype=self.dtype)
            return tensors

        # Group matching keys by shard filename
        shard_to_keys: Dict[str, List[str]] = {}
        for full_key, shard_name in self._weight_map.items():
            if full_key.startswith(prefix):
                shard_to_keys.setdefault(shard_name, []).append(full_key)

        for shard_name, keys in shard_to_keys.items():
            shard_path = self._resolve_shard_path(shard_name)
            with safe_open(str(shard_path), framework="pt", device=self.device) as f:
                for full_key in keys:
                    short_key = full_key[len(prefix):]
                    tensors[short_key] = f.get_tensor(full_key).to(dtype=self.dtype)
        return tensors

    def _shards_for_prefix(self, prefix: str) -> Set[str]:
        if self._single_file_path is not None:
            return set()
        return {shard for key, shard in self._weight_map.items() if key.startswith(prefix)}

    def evict_unused_shards_after_layer(self, completed_layer_idx: int) -> None:
        """Delete cached shard files on disk if no later layer, norm, or lm_head references them."""
        if not self.evict_completed_shards or self._local_dir is not None or self._single_file_path is not None:
            return

        future_shards: Set[str] = set()
        for l_idx in range(completed_layer_idx + 1, self.num_layers):
            future_shards.update(self._shards_for_prefix(f"model.layers.{l_idx}."))
        future_shards.update(self._shards_for_prefix("model.norm."))
        future_shards.update(self._shards_for_prefix("lm_head."))

        to_remove = [s for s in list(self._downloaded_shards.keys()) if s not in future_shards]
        for shard_name in to_remove:
            path = self._downloaded_shards.pop(shard_name)
            try:
                real_path = path.resolve()
                if path.exists():
                    path.unlink(missing_ok=True)
                if real_path.exists() and real_path != path:
                    real_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _materialize_module(self, meta_submodule, state_dict: Dict[str, "torch.Tensor"]):
        mod = copy.deepcopy(meta_submodule)
        mod.to_empty(device=self.device)
        mod.load_state_dict(state_dict, strict=False, assign=True)
        mod.eval()
        return mod

    def load_embed_tokens(self):
        sd = self._load_tensors_with_prefix("model.embed_tokens.")
        return self._materialize_module(self.meta_model.model.embed_tokens, sd)

    def load_rotary_emb(self):
        """Instantiate rotary embedding module directly on target device (buffers are not in safetensors)."""
        if not hasattr(self.meta_model.model, "rotary_emb"):
            return None
        rotary_cls = type(self.meta_model.model.rotary_emb)
        try:
            rot = rotary_cls(config=self.config, device=self.device)
        except TypeError:
            rot = rotary_cls(config=self.config).to(self.device)
        rot.eval()
        return rot

    def load_layer(self, layer_idx: int):
        prefix = f"model.layers.{layer_idx}."
        sd = self._load_tensors_with_prefix(prefix)
        return self._materialize_module(self.meta_model.model.layers[layer_idx], sd)

    def load_final_norm(self):
        sd = self._load_tensors_with_prefix("model.norm.")
        return self._materialize_module(self.meta_model.model.norm, sd)

    def load_lm_head(self):
        sd = self._load_tensors_with_prefix("lm_head.")
        if not sd and getattr(self.config, "tie_word_embeddings", False):
            embed_sd = self._load_tensors_with_prefix("model.embed_tokens.")
            if "weight" in embed_sd:
                sd = {"weight": embed_sd["weight"]}
        return self._materialize_module(self.meta_model.lm_head, sd)

    @staticmethod
    def release_module(module) -> None:
        import torch

        del module
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
