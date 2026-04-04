from typing import Iterator, Tuple, Any

"""mtp_franka_dataset — OpenVLA 파인튜닝용 RLDS 빌더.
 
OpenVLA 액션 스펙:
  action (7-d): [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper]
  state  (7-d): [ee_x, ee_y, ee_z, roll, pitch, yaw, gripper]
  image: 단일 RGB (224x224)
 
원본 데이터 (data_factory.py):
  state_7dof (7-d): [ee_x, ee_y, ee_z, qw, qx, qy, qz]  ← Isaac Sim scalar-first quaternion
  gripper: float (1.0=open, 0.0=close)
  image: (224, 224, 3) uint8
  instruction: str
 
변환:
  quaternion(qw,qx,qy,qz) → euler(roll,pitch,yaw)
  action = next_euler_state - cur_euler_state + gripper
 
Train/Val 분할:
  task 종류(bin, stack, lift)별 비율을 유지하는 stratified split (90/10).
"""
 
import glob
import os
import random
from collections import defaultdict
 
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_hub as hub
 
 
# ═══════════════════════════════════════════════════
# Quaternion → Euler 변환 (scalar-first: qw, qx, qy, qz)
# ═══════════════════════════════════════════════════
def quat_to_euler(qw, qx, qy, qz):
    """
    Isaac Sim scalar-first quaternion (qw, qx, qy, qz) → euler (roll, pitch, yaw).
    Returns: np.array([roll, pitch, yaw], dtype=float32)
    """
    # Roll (x-axis)
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
 
    # Pitch (y-axis)
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)
 
    # Yaw (z-axis)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
 
    return np.array([roll, pitch, yaw], dtype=np.float32)
 
 
def state7dof_to_euler_state(state_7dof, gripper):
    """
    원본 state_7dof [x,y,z, qw,qx,qy,qz] + gripper
    → OpenVLA state [x,y,z, roll,pitch,yaw, gripper] (7-d)
    """
    pos = state_7dof[:3].astype(np.float32)
    qw, qx, qy, qz = state_7dof[3], state_7dof[4], state_7dof[5], state_7dof[6]
    euler = quat_to_euler(qw, qx, qy, qz)
    return np.concatenate([pos, euler, [np.float32(gripper)]])
 
 
def compute_delta_euler(cur_euler, next_euler):
    """
    euler angle 차분 계산. +/-pi 경계를 넘는 경우 wrap-around 처리.
    """
    delta = next_euler - cur_euler
    # wrap to [-pi, pi]
    delta = (delta + np.pi) % (2 * np.pi) - np.pi
    return delta.astype(np.float32)
 
def balance_and_split(episodes_with_meta, val_ratio=0.1, seed=42):
    rng = random.Random(seed)

    by_task = defaultdict(list)
    for item in episodes_with_meta:
        _, _, episode = item
        task_type = get_task_type(episode[0]["instruction"])
        by_task[task_type].append(item)

    min_count = min(len(v) for v in by_task.values())
    stats = {}
    train_eps, val_eps = [], []

    for task_type in sorted(by_task.keys()):
        original = len(by_task[task_type])
        trimmed = by_task[task_type][:min_count]
        discarded = original - min_count

        n_val = max(1, int(min_count * val_ratio))
        n_train = min_count - n_val

        train_eps.extend(trimmed[:n_train])
        val_eps.extend(trimmed[n_train:])

        stats[task_type] = {
            "original": original,
            "used": min_count,
            "discarded": discarded,
            "train": n_train,
            "val": n_val
        }

        print(f"  {task_type:>8s}: Original {original:>4d} → Used {min_count:>4d} "
        f"(Discarded {discarded:>3d}) → train {n_train:>4d} / val {n_val:>3d}")
 
    return train_eps, val_eps, stats

# ═══════════════════════════════════════════════════
# Stratified Split 유틸
# ═══════════════════════════════════════════════════
def get_task_type(instruction: str) -> str:
    """instruction에서 task 종류 추출."""
    if "bin" in instruction:
        return "bin"
    elif "stack" in instruction or "block" in instruction:
        return "stack"
    elif "lift" in instruction:
        return "lift"
    return "unknown"

class MtpFranka(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for OpenVLA dataset."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
      '1.0.0': 'OpenVLA-optimized: 7-d euler action/state, stratified train/val split.',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._embed = hub.load("https://tfhub.dev/google/universal-sentence-encoder-large/5")

    def _info(self) -> tfds.core.DatasetInfo:
        """Dataset metadata (homepage, citation,...)."""
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        'image': tfds.features.Image(
                            shape=(224, 224, 3),
                            dtype=np.uint8,
                            encoding_format='png',
                            doc='Main camera RGB observation (224x224).',
                        ),
                        'state': tfds.features.Tensor(
                            shape=(7,),
                            dtype=np.float32,
                            doc='Robot state: [ee_x, ee_y, ee_z, roll, pitch, yaw, gripper], '
                                'Position in metres, orientation in radians, '
                                'gripper 1.0=open 0.0=close',
                        ),
                    }),
                    'action': tfds.features.Tensor(
                        shape=(7,),
                        dtype=np.float32,
                        doc='Robot action: [delta_x, delta_y, delta_z '
                            'delta_roll, delta_pitch, delta_yaw, gripper].'
                            'Positions deltas in metres, orientation deltas in radians,'
                            'gripper 1.0=open 0.0=close.'
                            'OpenVLA standard 7-d action space.',
                    ),
                    'discount': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Discount if provided, default to 1.'
                    ),
                    'reward': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Reward if provided, 1 on final step for demos.'
                    ),
                    'is_first': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on first step of the episode.'
                    ),
                    'is_last': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode.'
                    ),
                    'is_terminal': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode if it is a terminal step, True for demos.'
                    ),
                    'language_instruction': tfds.features.Text(
                        doc='Language instruction, e.g. "put red cube in the bin".',
                    ),
                    'language_embedding': tfds.features.Tensor(
                        shape=(512,),
                        dtype=np.float32,
                        doc='Kona language embedding. '
                            'See https://tfhub.dev/google/universal-sentence-encoder-large/5'
                    ),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(
                        doc='Path to the source .npy file.'
                    ),
                    'episode_id': tfds.features.Scalar(
                        dtype=np.int32,
                        doc='Episode index within the .npy file.',
                    ),
                    'task_type': tfds.features.Text(
                        doc='Task category: bin, stack, or lift',
                    ),
                }),
            }))

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Define data splits."""
        DATA_DIR = os.path.expanduser("../mtp_dataset")
        VAL_RATIO = 0.1
        SEED=42

        npy_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.npy")))
        if not npy_files:
            raise FileNotFoundError(
                f"No .npy files found in {DATA_DIR}. Check DATA_DIR path..."
            )
        
        all_episodes = []
        for npy_path in npy_files:
            data = np.load(npy_path, allow_pickle=True)
            for local_idx, episode in enumerate(data):
                if len(episode) >= 2:
                    all_episodes.append((npy_path, local_idx, episode))

        print(f"\nThe number of all episodes: {len(all_episodes)}")

        train_eps, val_eps, _ = balance_and_split(all_episodes, VAL_RATIO, SEED)
        
        return {
            'train': self._generate_examples(train_eps),
            'val': self._generate_examples(val_eps),
        }

    def _generate_examples(self, episodes) -> Iterator[Tuple[str, Any]]:
        """Generator of examples for each split."""

        for global_idx, (npy_path, local_idx, episode) in enumerate(episodes):
            n = len(episode) - 1 # The number of samples
            instruction = episode[0]["instruction"]
            task_type = get_task_type(instruction)

            # language embedding
            lang_embed = self._embed([instruction])[0].numpy()

            euler_states = []
            for step in episode:
                es = state7dof_to_euler_state(step["state_7dof"], step["gripper"])
                euler_states.append(es)

            steps = []
            for i in range(n):
                cur_state = euler_states[i] # (7,): [x,y,z,r,p,y,gripper]
                next_state = euler_states[i + 1]

                delta_pos = (next_state[:3] - cur_state[:3]).astype(np.float32)
                delta_euler = compute_delta_euler(cur_state[3:6], next_state[3:6])
                gripper = next_state[6:7]

                action = np.concatenate([delta_pos, delta_euler, gripper])

                steps.append({
                    'observation': {
                        'image': episode[i]["image"],
                        'state': cur_state,
                    },
                    'action': action,
                    'discount': 1.0,
                    'reward': float(i == n - 1),
                    'is_first': i == 0,
                    'is_last': i == n - 1,
                    'is_terminal': i == n - 1,
                    'language_instruction': instruction,
                    'language_embedding': lang_embed,
                })
        
            sample = {
                'steps': steps,
                'episode_metadata': {
                    'file_path': npy_path,
                    'episode_id': np.int32(local_idx),
                    'task_type': task_type,
                }
            }

            yield f"ep_{global_idx:06d}", sample