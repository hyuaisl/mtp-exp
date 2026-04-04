# Describe

This folder consist of files which transforms datasets returned by "data_factory.py" into RLDS format files.
We should make RDSL format files for finetuning by using finetune.py in OpenVLA open source repo.   
mtp_franka_dataset_builder.py code can't be executed by itself. This code is the part of converting pipline. The pipline repo is "https://github.com/kpertsch/rlds_dataset_builder"

# MTP Franka Dataset

Isaac Sim에서 Franka Emika Panda 로봇으로 수집한 multi-task manipulation 데이터셋.

## Tasks
- **put {object} in the bin**
- **stack {object} on the block**
- **lift {object} up**

## Observation
- **image**: 224×224 RGB (The fixed camera)

## Action
- **delta EE position** (3) + **delta EE euler angle** (3) + **gripper** (1) = 7 dementions
- gripper: 1.0 = open, 0.0 = close

## Collection
- Simulator: NVIDIA Isaac Sim
- Robot: Franka Emika Panda (RMPFlow controller)
- Record Frequency: 5 Hz (120 Hz Phycial / 24 per step)
- Image Resolution: 224×224
