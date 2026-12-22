#!/usr/bin/env python
"""Head-count sweep on Jetson Thor: every test scene decoded with every head count H, accepted drafts and latency per (scene, H).

    python run_sweep.py [--heads 1,2,3,4,5,6,7,8] [--out results/head_sweep]      (normally through scripts/run_sweep.sh)

Scenes are processed in order, all head counts of a scene back to back. Before timing, every head count decodes the first scene
once (CUDA-graph capture, GEMM plans), then the first scene is decoded for --precondition-s seconds. A row is kept only if the
clocks are locked and the DRAM is in its nominal refresh state before and after it (alpamayo_mtp/benchmark/thor.py); otherwise the
scene is decoded again, up to --gate-retries times, and the row is flagged.

Output (--out):
  rows.jsonl           one line per (scene, H): tokens, accepted drafts and committed tokens per round, latency of every phase and
                       the end time of every round, measurement checks, and whether the tokens equal those of the first H
  run_meta.json        configuration, software versions, clocks
  cublaslt_plans.json  the GEMM algorithm used for every shape
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from alpamayo_mtp.benchmark.latency import TimedGeneration, VisionTimer
from alpamayo_mtp.benchmark.thor import ThorClocks
from alpamayo_mtp.config import CONFIG_DIR, REPO_DIR, MTPSettings
from alpamayo_mtp.decoding.kernels import CublasLtGemm
from alpamayo_mtp.helper import TestSet, prepare_inputs
from alpamayo_mtp.models.alpamayo_mtp import AlpamayoMTP


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weights", default=str(REPO_DIR / "checkpoints" / "Alpamayo-MTP-K8" / "model.pt"))
    p.add_argument("--test-set", default=str(REPO_DIR / "data" / "test72.parquet"))
    p.add_argument("--out", default=str(REPO_DIR / "results" / "head_sweep"))
    p.add_argument("--heads", default="1,2,3,4,5,6,7,8", help="head counts to decode with (1 = single-token decoding)")
    p.add_argument("--repeats", type=int, default=3, help="timed repeats of the decoding loop; the median is reported")
    p.add_argument("--precondition-s", type=float, default=180.0, help="seconds of decoding before the first timed row")
    p.add_argument("--gate-retries", type=int, default=3)
    p.add_argument("--max-reasoning-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=None, help="decode only the first LIMIT scenes")
    p.add_argument("--model-args", default=str(CONFIG_DIR / "model_args.json"))
    return p.parse_args()


class HeadSweep:
    def __init__(self, args):
        self.args = args
        self.head_counts = [int(h) for h in args.heads.split(",")]
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        start = time.time()
        self.model = AlpamayoMTP.from_checkpoint(Path(args.weights), MTPSettings.load(Path(args.model_args)))
        print(f"[model] loaded in {time.time() - start:.0f}s", flush=True)
        self.test_set = TestSet(Path(args.test_set), args.limit)
        vision_timer = VisionTimer(self.model.vlm.model.visual)
        self.generators = {h: TimedGeneration(self.model, h, vision_timer, args.max_reasoning_tokens, args.repeats) for h in self.head_counts}
        CublasLtGemm.use_top_heuristic()                       # before the first GEMM: one fixed algorithm per shape for every H

    def write_meta(self, clocks):
        import flash_attn
        import transformers
        meta = {"args": vars(self.args), "settings": vars(self.model.settings), "scenes": len(self.test_set),
                "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
                             "flash_attn": flash_attn.__version__, "gpu": torch.cuda.get_device_name(0)},
                "clocks_at_start": clocks.to_json()}
        (self.out / "run_meta.json").write_text(json.dumps(meta, indent=1))

    def warm_up(self):
        inputs = prepare_inputs(self.test_set.scene(0), self.model)
        for h in self.head_counts:
            self.generators[h].generate(inputs)
        start, count = time.time(), 0
        while time.time() - start < self.args.precondition_s:
            for h in self.head_counts:
                self.generators[h].generate(inputs)
                count += 1
        print(f"[warm-up] {count} generations, clocks {ThorClocks.snapshot().to_json()}", flush=True)

    def measure(self, h, inputs):
        """One generation measured with locked clocks and nominal DRAM refresh before and after."""
        for attempt in range(self.args.gate_retries + 1):
            before = ThorClocks.snapshot()
            generation = self.generators[h].generate(inputs)
            after = ThorClocks.snapshot()
            if before.dram_nominal and after.dram_nominal and before.gpu_locked and after.gpu_locked:
                return generation, before, after, attempt, True
        return generation, before, after, attempt, False

    def run(self):
        self.write_meta(ThorClocks.assert_locked())
        self.warm_up()
        with open(self.out / "rows.jsonl", "w") as f:
            for scene in self.test_set:
                inputs = prepare_inputs(scene, self.model)
                reference = None
                for h in self.head_counts:
                    generation, before, after, attempt, gate_ok = self.measure(h, inputs)
                    reference = generation.tokens if reference is None else reference
                    trace = generation.trace()
                    row = {"window": scene.index, "clip_id": scene.clip_id, "t0_us": scene.t0_us, "maneuver": scene.maneuver, "heads": h,
                           "prefix_len": int(inputs["input_ids"].shape[1]), "tokens": generation.tokens, "trace": trace,
                           "latency": generation.latency.to_json(), "identical_to_first_H": generation.tokens == reference,
                           "gate_ok": gate_ok, "gate_attempts": attempt + 1, "clocks_before": before.to_json(), "clocks_after": after.to_json()}
                    f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())
                    print(f"[{scene.index + 1}/{len(self.test_set)}] {scene.maneuver:17s} H={h} rounds {trace['n_rounds']:3d} "
                          f"tokens/round {trace['tokens_per_round']:.2f} decode {generation.latency.decode_ms:7.1f} ms "
                          f"same={row['identical_to_first_H']} gate={'ok' if gate_ok else 'FLAG'}", flush=True)
        (self.out / "cublaslt_plans.json").write_text(json.dumps(CublasLtGemm.plans(), indent=1))
        print("DONE", self.out / "rows.jsonl", flush=True)


if __name__ == "__main__":
    HeadSweep(parse_args()).run()
