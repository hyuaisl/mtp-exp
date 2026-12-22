"""Configuration of Alpamayo-MTP-K8: the Alpamayo2-Super configuration of the backbone and tokenizers, plus the MTP settings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_DIR / "configs"


@dataclass(frozen=True)
class MTPSettings:
    num_heads: int              # MTP heads in the checkpoint (head 1 verifies, the others draft)
    cameras: str                # camera indices of the input, e.g. "0,1,2,3,5,6"
    frames: str                 # frame indices per camera, e.g. "0,1,2,3"
    fp32_master: bool           # the checkpoint holds fp32 weights

    @classmethod
    def load(cls, path: Path = CONFIG_DIR / "model_args.json") -> "MTPSettings":
        args = json.loads(Path(path).read_text())
        return cls(num_heads=int(args["mtp_heads"]), cameras=args["cameras"], frames=args["frames"], fp32_master=bool(args["fp32_master"]))


def build_alpamayo_config(backbone_dir: Path = CONFIG_DIR / "qwen3_vl_2b", alpamayo_dir: Path = CONFIG_DIR / "alpamayo2_super",
                          fp32_master: bool = True):
    """Alpamayo2SuperConfig for the Qwen3-VL-2B backbone with the original Alpamayo trajectory tokenizers (45 history tokens,
    128 future tokens) and no expert: the trajectory is generated as tokens."""
    from alpamayo2_super.config import Alpamayo2SuperConfig
    alpamayo = Alpamayo2SuperConfig.from_pretrained(str(alpamayo_dir))
    config = Alpamayo2SuperConfig(
        vlm_name_or_path=str(backbone_dir),
        hist_traj_tokenizer_cfg=alpamayo.hist_traj_tokenizer_cfg,
        future_traj_tokenizer_cfg=alpamayo.future_traj_tokenizer_cfg,
        history_vocab_size=alpamayo.history_vocab_size,
        future_vocab_size=alpamayo.future_vocab_size,
        tokens_per_history_traj=alpamayo.tokens_per_history_traj,
        tokens_per_future_traj=alpamayo.tokens_per_future_traj,
        min_pixels=alpamayo.min_pixels,
        max_pixels=alpamayo.max_pixels,
        include_camera_ids=alpamayo.include_camera_ids,
        token_layout=alpamayo.token_layout,
        frame_label=alpamayo.frame_label,
        loss_weights=alpamayo.loss_weights,
        enable_expert=False,
        **({"dtype": "float32"} if fp32_master else {}),
    )
    assert config.tokens_per_history_traj == 45 and config.tokens_per_future_traj == 128
    return config
