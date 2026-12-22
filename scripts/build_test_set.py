#!/usr/bin/env python
"""Build data/test72.parquet from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset.

The 72 test scenes cannot be redistributed (NVIDIA Autonomous Vehicle Dataset License Agreement), so this script rebuilds them from
the official dataset. Accept the dataset license on https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles, log in
with `hf auth login`, install the dataset devkit (`pip install physical-ai-av==0.2.3`), then:

    python scripts/build_test_set.py                       # -> data/test72.parquet
    python scripts/build_test_set.py --scenes configs/test72_scenes.csv --out data/test72.parquet

configs/test72_scenes.csv lists the scenes (clip_id, t0_us, maneuver) in the order of the reported run. For every scene the script
stores, as the reported run's test set did:
  - the 7 cameras x 4 frames at t0 - 0.3 s, ..., t0 (camera-major), resized to the Qwen3-VL input size of the Alpamayo2-Super
    configuration (min/max pixels) and JPEG-encoded at quality 92, with the timestamps of the decoded frames;
  - the ego history (16 poses at 0.1 s, ending at t0) in the local frame at t0.
The model uses 6 of the 7 cameras (configs/model_args.json).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.spatial.transform as spt
from PIL import Image

REPO_DIR = Path(__file__).resolve().parents[1]
NUM_HISTORY_STEPS, TIME_STEP, NUM_FRAMES, JPEG_QUALITY = 16, 0.1, 4, 92
CAMERA_NAMES = ("camera_cross_left_120fov", "camera_front_wide_120fov", "camera_cross_right_120fov", "camera_rear_left_70fov",
                "camera_rear_tele_30fov", "camera_rear_right_70fov", "camera_front_tele_30fov")   # Alpamayo camera indices 0..6

SCHEMA = pa.schema([
    ("clip_id", pa.string()), ("t0_us", pa.int64()), ("maneuver", pa.string()),
    ("camera_indices", pa.list_(pa.int32())), ("width", pa.int32()), ("height", pa.int32()),
    ("jpegs", pa.list_(pa.binary())),                  # 7 x 4, camera-major
    ("absolute_timestamps", pa.list_(pa.int64())),     # 7 x 4, microseconds
    ("hist_xyz", pa.list_(pa.float32())),              # 16 x 3
    ("hist_rot", pa.list_(pa.float32())),              # 16 x 3 x 3
])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", default=str(REPO_DIR / "configs" / "test72_scenes.csv"))
    p.add_argument("--out", default=str(REPO_DIR / "data" / "test72.parquet"))
    p.add_argument("--config", default=str(REPO_DIR / "configs" / "alpamayo2_super" / "config.json"),
                   help="source of min_pixels / max_pixels")
    p.add_argument("--limit", type=int, default=None, help="build only the first LIMIT scenes (for a quick check)")
    return p.parse_args()


def smart_size(w: int, h: int, min_px: int, max_px: int, factor: int = 32) -> tuple[int, int]:
    """The size the Qwen3-VL processor picks: multiples of factor within the pixel range."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_px:
        s = math.sqrt(h * w / max_px)
        hb, wb = max(factor, math.floor(h / s / factor) * factor), max(factor, math.floor(w / s / factor) * factor)
    elif hb * wb < min_px:
        s = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * s / factor) * factor, math.ceil(w * s / factor) * factor
    return wb, hb


def ego_history(egomotion, t0_us: int) -> tuple[np.ndarray, np.ndarray]:
    """The 16 history poses ending at t0, in the local frame at t0 (positions and rotation matrices)."""
    offsets = np.arange(-(NUM_HISTORY_STEPS - 1) * TIME_STEP * 1e6, TIME_STEP * 1e6 / 2, TIME_STEP * 1e6).astype(np.int64)
    poses = egomotion(t0_us + offsets)
    xyz, quat = poses.pose.translation, poses.pose.rotation.as_quat()
    r_inv = spt.Rotation.from_quat(quat[-1]).inv()
    return r_inv.apply(xyz - xyz[-1]), (r_inv * spt.Rotation.from_quat(quat)).as_matrix()


def main():
    a = parse_args()
    import physical_ai_av
    config = json.loads(Path(a.config).read_text())
    with open(a.scenes) as f:
        scenes = sorted(csv.DictReader(f), key=lambda s: int(s["index"]))[:a.limit]
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    cam_features = [getattr(avdi.features.CAMERA, name.upper()) for name in CAMERA_NAMES]
    rows = []
    for n, scene in enumerate(scenes, start=1):
        clip_id, t0_us = scene["clip_id"], int(scene["t0_us"])
        egomotion = avdi.get_clip_feature(clip_id, avdi.features.LABELS.EGOMOTION, maybe_stream=True)
        frame_ts = np.array([t0_us - (NUM_FRAMES - 1 - i) * int(TIME_STEP * 1e6) for i in range(NUM_FRAMES)], dtype=np.int64)
        jpegs, timestamps, size = [], [], None
        for feature in cam_features:
            camera = avdi.get_clip_feature(clip_id, feature, maybe_stream=True)
            images, decoded_ts = camera.decode_images_from_timestamps(frame_ts)          # (4, H, W, 3), (4,)
            if size is None:
                size = smart_size(images.shape[2], images.shape[1], config["min_pixels"], config["max_pixels"])
            for image in images:
                pil = Image.fromarray(np.asarray(image))
                if pil.size != size:
                    pil = pil.resize(size, Image.BICUBIC)
                buf = io.BytesIO()
                pil.save(buf, "JPEG", quality=JPEG_QUALITY)
                jpegs.append(buf.getvalue())
            timestamps.extend(int(t) for t in decoded_ts)
        hist_xyz, hist_rot = ego_history(egomotion, t0_us)
        rows.append({"clip_id": clip_id, "t0_us": t0_us, "maneuver": scene["maneuver"], "camera_indices": list(range(len(CAMERA_NAMES))),
                     "width": size[0], "height": size[1], "jpegs": jpegs, "absolute_timestamps": timestamps,
                     "hist_xyz": hist_xyz.astype(np.float32).ravel().tolist(), "hist_rot": hist_rot.astype(np.float32).ravel().tolist()})
        print(f"[{n}/{len(scenes)}] {clip_id} t0={t0_us / 1e6:.1f}s {scene['maneuver']}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out)
    print(f"wrote {out} ({len(rows)} scenes)")


if __name__ == "__main__":
    main()
