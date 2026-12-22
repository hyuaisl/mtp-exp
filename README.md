# Alpamayo-MTP head-count sweep on Jetson AGX Thor

Code for the on-device experiment of the paper: multi-token-prediction (MTP) decoding of a vision-language-action model on
Jetson AGX Thor, swept over the number of heads H = 1..8. Every H decodes the same 72 driving scenes; the output records the
tokens committed in each decoding round and the end time of each round. H = 1 is single-token decoding on the same kernels.
The head count H is η in the paper.

## Setup

| | |
|---|---|
| Model | Alpamayo-MTP-K8: Cosmos-Reason2-2B (Qwen3-VL) with 27 text layers as the trunk and 8 MTP heads, each a full decoder layer (head 1 verifies, heads 2..8 draft). Shared final RMSNorm and tied LM head. Original Alpamayo trajectory tokenizers. fp32 checkpoint, run in bf16 |
| Input | 6 cameras x 4 frames (4,320 image tokens), 45 ego-history tokens and the instruction: 4,580 prompt tokens |
| Output | reasoning text, then 128 trajectory tokens (64 steps x acceleration and curvature, 3,000 bins); 140 to 149 tokens |
| Decoding | batch 1, greedy, constrained by the output grammar. A draft is accepted only if it equals the verifier's greedy token, so the output is the same for every H |
| Hardware | Jetson AGX Thor Developer Kit (Blackwell GPU sm_110, 128 GB unified memory), MAXN, GPU 1575 MHz and EMC 4266 MHz locked |
| Software | JetPack 7 (L4T R39.2.0), CUDA 13.2 toolkit, PyTorch 2.12.1 (CUDA 13.0 runtime), Transformers 4.57.1, flash-attn 2.8.3 |
| Data | 72 scenes, 8 per maneuver class, from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset: validation clips that were not used for training or for choosing the checkpoint. Listed in `configs/test72_scenes.csv` |

## Running

On the Thor:
```bash
git clone https://github.com/hyuaisl/mtp-exp.git && cd mtp-exp
bash scripts/setup_thor.sh                      # .venv, pinned requirements, flash-attn 2.8.3 built for sm_110
.venv/bin/hf auth login                         # the checkpoint and the dataset are on the Hugging Face Hub
bash scripts/download.sh                        # checkpoints/Alpamayo-MTP-K8/model.pt (checksum verified)
.venv/bin/pip install physical-ai-av==0.2.3     # devkit of the NVIDIA PhysicalAI-Autonomous-Vehicles dataset
.venv/bin/python scripts/build_test_set.py      # data/test72.parquet from the official dataset (accept its license first)
sudo nvpmodel -q                                # power mode must be 0 (MAXN); if not: sudo nvpmodel -m 0, reboot if asked
sudo bash scripts/install_thor_bench_prep.sh    # once per machine: clock-lock helper and its sudoers rule
bash scripts/run_sweep.sh                       # H = 1..8 on all 72 scenes -> results/head_sweep (DONE or FAILED at the end)
```
Nothing else should run on the Thor during a sweep, since the GPU shares DRAM with the CPU. The script takes `HEADS`, `LIMIT`,
`REPEATS`, `PRECONDITION_S`, `CKPT`, `TEST_SET` and `PY` as environment variables.

Latency per head count, the fastest head count and the joint-survival probability p_k of every head (Table S2 of the paper; also
written to summary.md):
```bash
python summarize.py results/head_sweep
```

The sweep always records every head count; the figure script selects the heads to draw (needs `pdflatex` with the newtx fonts).
The paper's figure (end-to-end progress of H = 1, 2, 6, legend with the latency of every H, prefill and decoding phases of H = 6):
```bash
python plot_stairs.py results/head_sweep --heads 1,2,6 --include-prefill --xtick 0.5 --size 6.1,2.85 --legend-all --phase-arrows 6 \
    --out results/head_sweep/figures/mtp_heads_1_2_6_stairs_graph_e2e
```

## What a round does

One decoding round is one CUDA graph replay followed by one host read of two values:
1. The block of H tokens (the token committed last and the drafts of heads 2..H) goes through the trunk and head 1.
2. Heads 2..H run as one batched layer over the H rows.
3. One LM-head GEMM covers the rows of all heads. On the GPU the verifier's targets are chosen under the grammar, the accepted
   draft prefix k is found, k + 1 tokens are committed, and the drafts for the next block are taken from heads 2..H.

All GEMMs go through cuBLASLt with one fixed algorithm per shape. RMSNorm uses a kernel whose result for a row does not depend
on how many rows are in the launch, so an H-row block and the one-row block of H = 1 give the same values. The field
`identical_to_first_H` in the output checks that every H produces the same tokens.

## Measurement

- The clocks are locked before the run and checked on every row (`alpamayo_mtp/benchmark/thor.py`).
- One process decodes the scenes in order, all head counts of a scene back to back.
- Warm-up: every H decodes scene 0 once (graph capture, GEMM plans), then scene 0 is decoded for 180 s.
- Decode latency on Thor depends on the DRAM temperature state (the EMC refresh interval doubles when the DRAM is cold). A row is
  kept only if the state is "nominal refresh interval" before and after it; otherwise the scene is decoded again, up to 3 times,
  and the row is flagged.
- Prefill phases are timed with a synchronised wall clock. The decode loop is timed with CUDA events, run 3 times from the same
  device snapshot, and the median is reported. One CUDA event after each round gives the round end times.

## Output

`rows.jsonl` has one line per scene and H:

| field | content |
|---|---|
| `tokens` | committed tokens, up to `<|im_end|>` |
| `trace` | `accepted_drafts` and `committed` per round, `n_rounds`, `n_tokens`, `tokens_per_round` |
| `latency` | `vision_ms`, `prefill_lm_ms`, `prefill_head1_ms`, `prefill_extra_heads_ms`, `bootstrap_ms`, `prefill_ms`, `decode_ms`, `decode_reps_ms`, `round_end_ms`, `total_ms` |
| `identical_to_first_H`, `gate_ok`, `clocks_before`, `clocks_after` | correctness and measurement checks |

`run_meta.json` holds the configuration, software versions and clocks; `cublaslt_plans.json` the GEMM algorithm per shape.

## Layout

```
run_sweep.py                  runs the sweep and writes rows.jsonl
plot_stairs.py                stairs figure from rows.jsonl
summarize.py                  latency per head count and survival probability per head (summary.md)
alpamayo_mtp/
  config.py                   Alpamayo2-Super configuration of the model and its MTP settings
  models/alpamayo_mtp.py      AlpamayoMTP: Alpamayo2Super with 8 MTP heads, checkpoint loading, prompt prefill
  helper.py                   test-set scene to Alpamayo inputs (uses the Alpamayo2-Super helper)
  decoding/
    decoder.py                MTPDecoder: decoding round, CUDA graph, decoding loop
    layers.py                 decoder layer over a static KV cache (Qwen3-VL attention, MLP, RMSNorm)
    draft_heads.py            heads 2..H as one batched decoder layer
    grammar.py                output grammar (reasoning, then trajectory tokens) on the GPU
    kv_cache.py               static KV cache
    kernels.py                wrappers of the two CUDA extensions
  benchmark/
    latency.py                timing of every phase of a generation
    thor.py                   clock check and DRAM-temperature gate
kernels/cublaslt_gemm.cpp     cuBLASLt bf16 GEMM extension
kernels/rmsnorm.cu            row-count-invariant RMSNorm extension
third_party/alpamayo2_super/  NVIDIA Alpamayo model code (Apache-2.0, see its LICENSE)
configs/qwen3_vl_2b/          Qwen/Qwen3-VL-2B-Instruct config, tokenizer and processor files (SOURCE.txt; Apache-2.0, see its LICENSE)
configs/alpamayo2_super/      nvidia/Alpamayo2-Super config and tokenizer (SOURCE.txt; OpenMDW-1.1, see its LICENSE)
configs/model_args.json       head count, cameras and frames of the checkpoint
configs/test72_scenes.csv     the 72 test scenes (clip_id, t0_us, maneuver) in the order of the reported run
scripts/                      environment setup, download, test-set build, sweep, clock-lock helper, flash-attn sm_110 patch
results/head_sweep/           the run reported in the paper, with its figures
```

The extensions in `kernels/` are compiled on first use. The checkpoint (`s0nh/Alpamayo-MTP-K8`, fp32 state dict) is on the Hugging
Face Hub.

The test scenes come from the [NVIDIA PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
dataset. Its license (NVIDIA Autonomous Vehicle Dataset License Agreement) does not allow redistribution, so the scenes are not part
of this repository; `configs/test72_scenes.csv` lists them, and `scripts/build_test_set.py` builds `data/test72.parquet` (one row
per scene: 7 cameras x 4 frames as JPEGs with their timestamps, the ego history and the maneuver label) from the official dataset.
