"""Latency of one generation, phase by phase.

Prefill phases run eagerly and are timed with a synchronised wall clock. The decoding loop is timed with CUDA events and run
`repeats` times from the same saved post-prefill state (the rounds are identical); the median is reported. With round timing on,
one CUDA event after every round gives the end time of each round.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import torch

from alpamayo_mtp.decoding.decoder import MTPDecoder


@dataclass
class Latency:
    vision_ms: float = 0.0                 # vision encoder
    prefill_lm_ms: float = 0.0             # prompt through the trunk, without the vision encoder
    prefill_head1_ms: float = 0.0          # head 1 over the prompt
    prefill_extra_heads_ms: float = 0.0    # prompt KV import and heads 2..H over the prompt
    bootstrap_ms: float = 0.0              # first token and first drafts
    decode_ms: float = 0.0                 # decoding rounds, median over repeats
    decode_reps_ms: list = field(default_factory=list)
    round_end_ms: list = field(default_factory=list)     # end of every round since the start of decoding (median repeat)

    @property
    def prefill_ms(self) -> float:
        return self.vision_ms + self.prefill_lm_ms + self.prefill_head1_ms + self.prefill_extra_heads_ms + self.bootstrap_ms

    def to_json(self) -> dict:
        return {**asdict(self), "prefill_ms": self.prefill_ms, "total_ms": self.prefill_ms + self.decode_ms}


@dataclass
class Generation:
    tokens: list               # committed tokens, the first one from the prompt, up to and including <|im_end|>
    accepted_drafts: list      # per round
    latency: Latency

    def trace(self) -> dict:
        """Tokens committed per round (accepted drafts + head 1's token; the last round stops at <|im_end|>)."""
        committed, position = [], 1
        for accepted in self.accepted_drafts:
            n = min(accepted + 1, len(self.tokens) - position)
            committed.append(n)
            position += n
        assert position == len(self.tokens), f"rounds commit {position} tokens, the output has {len(self.tokens)}"
        return {"n_tokens": len(self.tokens), "n_rounds": len(committed), "accepted_drafts": self.accepted_drafts,
                "committed": committed, "tokens_per_round": sum(committed) / len(committed)}


class WallClock:
    """Synchronised wall-clock laps."""

    def __init__(self):
        torch.cuda.synchronize()
        self.last = time.perf_counter()

    def lap_ms(self) -> float:
        torch.cuda.synchronize()
        now = time.perf_counter()
        elapsed, self.last = (now - self.last) * 1e3, now
        return elapsed


class VisionTimer:
    """Time spent in the vision encoder, from forward hooks."""

    def __init__(self, vision_encoder: torch.nn.Module):
        self.ms = 0.0
        vision_encoder.register_forward_pre_hook(self._start)
        vision_encoder.register_forward_hook(self._stop)

    def _start(self, module, inputs):
        torch.cuda.synchronize()
        self.started = time.perf_counter()

    def _stop(self, module, inputs, output):
        torch.cuda.synchronize()
        self.ms += (time.perf_counter() - self.started) * 1e3


class TimedGeneration:
    """Generates with one head count and measures every phase."""

    def __init__(self, model, num_heads: int, vision_timer: VisionTimer, max_reasoning_tokens: int = 256, repeats: int = 3):
        self.model, self.repeats, self.vision_timer = model, repeats, vision_timer
        self.decoder = MTPDecoder(model, num_heads, max_new_tokens=max_reasoning_tokens + model.num_trajectory_tokens + 10,
                                  max_reasoning_tokens=max_reasoning_tokens)
        self.decoder.round_end_events = [torch.cuda.Event(enable_timing=True) for _ in range(self.decoder.max_new_tokens + 8)]

    @torch.no_grad()
    def generate(self, tokenized_data: dict) -> Generation:
        latency = Latency()
        device = self.decoder.device
        inputs = {key: tokenized_data[key].to(device, non_blocking=True) for key in ("input_ids", "pixel_values", "image_grid_thw")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.vision_timer.ms = 0.0
            clock = WallClock()
            prompt = self.model.prefill(inputs)
            latency.vision_ms = self.vision_timer.ms
            latency.prefill_lm_ms = clock.lap_ms() - self.vision_timer.ms
            verifier_last_row = self.model.verifier_prompt(prompt)
            latency.prefill_head1_ms = clock.lap_ms()
            draft_last_rows = self.decoder.import_prompt(prompt)
            latency.prefill_extra_heads_ms = clock.lap_ms()
            self.decoder.start(verifier_last_row, draft_last_rows)
            latency.bootstrap_ms = clock.lap_ms()
            num_rounds = self._timed_decoding(latency)
        tokens, accepted = self.decoder.output(num_rounds, self.model.special_ids["im_end"])
        return Generation(tokens, accepted, latency)

    def _timed_decoding(self, latency: Latency) -> int:
        decoder = self.decoder
        saved = decoder.save_state() if self.repeats > 1 else None
        repeats = []
        for repeat in range(self.repeats):
            if repeat > 0:
                decoder.restore_state(saved)
            decoder.num_recorded_rounds = 0
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            num_rounds = decoder.run()
            end.record()
            torch.cuda.synchronize()
            decode_ms = start.elapsed_time(end)
            round_end_ms = [start.elapsed_time(event) for event in decoder.round_end_events[:num_rounds]]
            repeats.append({"decode_ms": decode_ms, "num_rounds": num_rounds, "round_end_ms": round_end_ms})

        assert len({r["num_rounds"] for r in repeats}) == 1, "repeats from the same state must run the same rounds"
        median = sorted(repeats, key=lambda r: r["decode_ms"])[len(repeats) // 2]
        latency.decode_reps_ms = [r["decode_ms"] for r in repeats]
        latency.decode_ms = median["decode_ms"]
        latency.round_end_ms = median["round_end_ms"]
        return median["num_rounds"]
