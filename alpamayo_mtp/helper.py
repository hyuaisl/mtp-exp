"""Test-set scenes -> Alpamayo inputs.

test72.parquet (built by scripts/build_test_set.py) has one row per scene: the 7 cameras x 4 frames as JPEGs with their timestamps
(the model uses 6 of the cameras), the ego history (16 poses) and the maneuver label. The scenes are validation clips of the NVIDIA
PhysicalAI-Autonomous-Vehicles dataset that were used neither for training nor for choosing the checkpoint. A row is turned into
the data dictionary of the Alpamayo2-Super code and tokenized with its own helper.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

NUM_HISTORY_STEPS, NUM_FUTURE_STEPS, TIME_STEP, NUM_FRAMES = 16, 64, 0.1, 4


@dataclass(frozen=True)
class Scene:
    index: int
    clip_id: str
    t0_us: int
    maneuver: str
    row: dict                   # the parquet row


class TestSet:
    def __init__(self, path: Path, limit: int | None = None):
        self.table = pq.read_table(path)
        n = self.table.num_rows if limit is None else min(limit, self.table.num_rows)
        keys = self.table.select(["clip_id", "t0_us", "maneuver"]).slice(0, n).to_pylist()
        self.keys = [(k["clip_id"], int(k["t0_us"]), k["maneuver"]) for k in keys]

    def __len__(self) -> int:
        return len(self.keys)

    def scene(self, i: int) -> Scene:
        clip_id, t0_us, maneuver = self.keys[i]
        return Scene(i, clip_id, t0_us, maneuver, self.table.slice(i, 1).to_pylist()[0])

    def __iter__(self) -> Iterator[Scene]:
        for i in range(len(self)):
            yield self.scene(i)


def scene_to_data(scene: Scene, cameras: str, frames: str) -> dict:
    """The Alpamayo data dictionary of a scene, restricted to the model's cameras and frames."""
    from alpamayo2_super.common.constants import CAMERA_NAMES_TO_INDICES
    from alpamayo2_super.input_profiles import InputProfile, select_input_profile
    row = scene.row
    images = [torch.from_numpy(np.array(Image.open(io.BytesIO(jpeg)).convert("RGB"))).permute(2, 0, 1) for jpeg in row["jpegs"]]
    num_cameras = len(row["camera_indices"])
    image_frames = torch.stack(images).reshape(num_cameras, NUM_FRAMES, 3, int(row["height"]), int(row["width"]))
    timestamps = torch.tensor(list(row["absolute_timestamps"]), dtype=torch.int64).reshape(num_cameras, NUM_FRAMES)
    first_timestamp, t0 = int(timestamps.min().item()), int(row["t0_us"])
    array = lambda key, shape: torch.tensor(np.array(row[key], dtype=np.float32).reshape(*shape))  # noqa: E731
    data = {
        "image_frames": image_frames,
        "camera_indices": torch.tensor(list(CAMERA_NAMES_TO_INDICES.values()), dtype=torch.int64),
        "camera_names": list(CAMERA_NAMES_TO_INDICES),
        "relative_timestamps": (timestamps - timestamps.min()).float() * 1e-6,
        "absolute_timestamps": timestamps,
        "camera_tmin": first_timestamp,
        "ego_available": torch.tensor(True),
        "ego_t0": torch.tensor([t0], dtype=torch.int64),
        "ego_t0_relative": torch.tensor([(t0 - first_timestamp) * 1e-6], dtype=torch.float32),
        "ego_t0_frame_idx": torch.tensor([NUM_FRAMES - 1], dtype=torch.int64),
        "prediction_start_offset": torch.zeros(1, dtype=torch.float32),
        "ego_history_tvals": torch.arange(-NUM_HISTORY_STEPS + 1, 1, dtype=torch.float32) * TIME_STEP,
        "ego_future_tvals": torch.arange(1, NUM_FUTURE_STEPS + 1, dtype=torch.float32) * TIME_STEP,
        "ego_history_xyz": array("hist_xyz", (NUM_HISTORY_STEPS, 3))[None, None],
        "ego_history_rot": array("hist_rot", (NUM_HISTORY_STEPS, 3, 3))[None, None],
        "ego_t0_xyz": torch.zeros(1, 1, 3),
        "ego_t0_inv_quat": torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4),
        "t0_us": t0,
        "clip_id": row["clip_id"],
    }
    profile = InputProfile(camera_ids=tuple(int(c) for c in cameras.split(",")), frame_indices=tuple(int(f) for f in frames.split(",")))
    return select_input_profile(data, profile)


def prepare_inputs(scene: Scene, model) -> dict:
    """Tokenized prompt of a scene, as Alpamayo2Super.sample_trajectories_from_data prepares it: the Alpamayo2-Super helper builds
    the generation-mode chat messages and tokenizes them, then the ego-history tokens are filled in."""
    from alpamayo2_super import helper
    from alpamayo2_super.models.utils import fuse_traj_tokens
    data = scene_to_data(scene, model.settings.cameras, model.settings.frames)
    inputs = helper.prepare_model_inputs(data, model.config, model.tokenizer)
    tokenized = dict(inputs["tokenized_data"])
    history = {"ego_history_xyz": inputs["ego_history_xyz"], "ego_history_rot": inputs["ego_history_rot"]}
    tokenized["input_ids"] = fuse_traj_tokens(model.history_traj_tokenizer, model.future_traj_tokenizer, tokenized["input_ids"],
                                              history, model.config.traj_ids)
    return tokenized
