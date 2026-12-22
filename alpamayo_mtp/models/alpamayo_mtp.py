"""Alpamayo-MTP-K8: Alpamayo2-Super with 8 parallel multi-token-prediction heads and no expert.

    vision encoder -> embeddings -> text layers 0..26 -> z -+- head 1 -> norm -> lm_head -> token t+1   (verifier)
                                                            +- head 2 -> norm -> lm_head -> token t+2   (drafter)
                                                            ...
                                                            +- head 8 -> norm -> lm_head -> token t+8

Every head is a full decoder layer, initialised as a copy of the backbone's last layer; the final RMSNorm and the tied LM head are
shared. The backbone's last text layer is replaced by a capture layer, so the unchanged Qwen3-VL forward (vision encoder, deepstack
features, M-RoPE, causal mask, KV cache) produces the trunk output z and the keyword arguments the heads need. The trajectory is
generated as tokens (64 steps x acceleration and curvature, 3000 bins) by the original Alpamayo trajectory tokenizer.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
from alpamayo_mtp.config import CONFIG_DIR, MTPSettings, build_alpamayo_config


class CaptureLayer(nn.Module):
    """Takes the place of the backbone's last text layer: keeps its input (the trunk output) and keyword arguments, returns the input."""

    def __init__(self):
        super().__init__()
        self.hidden_states: Tensor | None = None
        self.kwargs: dict | None = None

    def forward(self, hidden_states: Tensor, *args, **kwargs) -> Tensor:
        self.hidden_states, self.kwargs = hidden_states, kwargs
        return hidden_states


@dataclass
class PromptState:
    cache: object               # Hugging Face DynamicCache with the prompt KV of the trunk layers and head 1
    trunk_output: Tensor        # z [1, prompt_len, D]
    layer_kwargs: dict          # keyword arguments of the last layer (M-RoPE tables, mask)
    rope_delta: int             # M-RoPE position offset of the prompt
    prompt_len: int


class AlpamayoMTP(Alpamayo2Super):
    def __init__(self, config, num_heads: int, attn_implementation: str = "sdpa"):
        super().__init__(config)
        self.vlm.set_attn_implementation(attn_implementation)      # before the heads are copied, so they use it too
        text = self.text_model
        self.mtp_heads = nn.ModuleList([copy.deepcopy(text.layers[-1]) for _ in range(num_heads)])
        text.layers[-1] = CaptureLayer()
        self.vlm.config.use_cache = False

    # ---- loading
    @classmethod
    def from_checkpoint(cls, weights: Path, settings: MTPSettings | None = None, backbone_dir: Path = CONFIG_DIR / "qwen3_vl_2b",
                        alpamayo_dir: Path = CONFIG_DIR / "alpamayo2_super", device: str = "cuda") -> "AlpamayoMTP":
        """Build the model from the configs, load model.pt (fp32 state dict) and return it in bf16, in eval mode, on `device`.
        Prompt prefill uses SDPA attention."""
        settings = settings or MTPSettings.load()
        model = cls(build_alpamayo_config(backbone_dir, alpamayo_dir, settings.fp32_master), settings.num_heads)
        model.settings = settings
        model.to(device)
        state = torch.load(weights, map_location="cpu", mmap=True)
        model.load_state_dict(cls._rename_checkpoint_keys(state), strict=True)
        del state
        return model.to(torch.bfloat16).eval()

    @staticmethod
    def _rename_checkpoint_keys(state: dict) -> dict:
        """The checkpoint stores the Alpamayo2-Super part under `core.` and the heads under `heads.`."""
        renamed = {}
        for key, value in state.items():
            if key.startswith("core."):
                key = key[len("core."):]
            elif key.startswith("heads."):
                key = "mtp_heads." + key[len("heads."):]
            renamed[key] = value
        return renamed

    # ---- structure
    @property
    def text_model(self) -> nn.Module:
        return self.vlm.model.language_model

    @property
    def lm_head(self) -> nn.Module:
        return self.vlm.lm_head

    @property
    def capture(self) -> CaptureLayer:
        return self.text_model.layers[-1]

    @property
    def hidden_size(self) -> int:
        return int(self.vlm.config.text_config.hidden_size)

    @property
    def attention_shape(self) -> tuple[int, int, int]:
        """(query heads, key/value heads, head dim) of every layer."""
        text = self.vlm.config.text_config
        return int(text.num_attention_heads), int(text.num_key_value_heads), int(text.head_dim)

    @property
    def special_ids(self) -> dict:
        from alpamayo2_super.models.utils import SPECIAL_TOKENS
        ids = {name: self.tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS[name])
               for name in ("cot_start", "cot_end", "traj_future_start", "traj_future_end")}
        ids["im_end"] = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        return ids

    @property
    def trajectory_id0(self) -> int:
        return int(self.config.traj_ids["future_id0"])

    @property
    def num_trajectory_ids(self) -> int:
        return int(self.future_traj_tokenizer.vocab_size)

    @property
    def num_trajectory_tokens(self) -> int:
        return int(self.config.tokens_per_future_traj)

    # ---- prompt
    @torch.no_grad()
    def prefill(self, tokenized_data: dict) -> PromptState:
        """Vision encoder and prompt through the trunk with the unchanged Qwen3-VL forward (KV cache on)."""
        from transformers import DynamicCache
        input_ids = tokenized_data["input_ids"]
        cache = DynamicCache()
        self.vlm.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), pixel_values=tokenized_data["pixel_values"],
                       image_grid_thw=tokenized_data["image_grid_thw"], use_cache=True, past_key_values=cache)
        return PromptState(cache, self.capture.hidden_states, self.capture.kwargs, int(self.vlm.model.rope_deltas.reshape(-1)[0]),
                           int(input_ids.shape[1]))

    @torch.no_grad()
    def verifier_prompt(self, prompt: PromptState) -> Tensor:
        """Head 1 over the prompt; its KV goes into the prompt cache. Returns head 1's hidden state at the last prompt row [1, D]."""
        return self.mtp_heads[0](prompt.trunk_output, **prompt.layer_kwargs)[:, -1]
