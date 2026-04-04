# merge_adapter.py
# This file was made for merging the pretrained OpenVLA model and our finetuned LoRA adapter.

from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics
import json, torch

adapter_dir = "adapter-tmp/openvla-7b+mtp_franka+b16+lr-0.0005+lora-r32+dropout-0.0--image_aug"
output_dir = "runs/best"
base_model = "openvla/openvla-7b"

print("Loading base model...")
vla = AutoModelForVision2Seq.from_pretrained(
    base_model, torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True, trust_remote_code=True
)

print("Loading adapter...")
vla = PeftModel.from_pretrained(vla, adapter_dir)

print("Merging...")
vla = vla.merge_and_unload()

print(f"Saving to {output_dir}...")
vla.save_pretrained(output_dir)

processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
processor.save_pretrained(output_dir)

# dataset_statistics도 복사
import shutil, os
stats_src = os.path.join(adapter_dir, "dataset_statistics.json")
stats_dst = os.path.join(output_dir, "dataset_statistics.json")
if os.path.exists(stats_src):
    shutil.copy2(stats_src, stats_dst)

print("Done!")