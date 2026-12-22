"""Jetson Thor measurement conditions: locked clocks and the DRAM-temperature (EMC refresh) state.

Clocks are locked beforehand by `sudo -n /usr/local/sbin/thor-bench-prep` (MAXN check + jetson_clocks), which also starts the
1 Hz reader of /sys/kernel/debug/bpmp/debug/emc/over_temp_state into /tmp/emc_state. Decode latency on Thor is bimodal with that
state: "nominal refresh interval" (warm DRAM, fast) vs a doubled refresh interval (cold DRAM, slow). Timed rows are taken in the
nominal state only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

GPU = Path("/sys/class/devfreq/gpu-gpc-0")
EMC = Path("/sys/class/devfreq/bwmgr")
EMC_STATE = Path("/tmp/emc_state")


def _read(p: Path) -> str:
    try:
        return p.read_text().strip()
    except OSError:
        return "?"


@dataclass(frozen=True)
class ClockSnapshot:
    gpu_hz: str
    gpu_min_hz: str
    gpu_max_hz: str
    emc_hz: str
    emc_state: str

    @property
    def gpu_locked(self) -> bool:
        return self.gpu_hz == self.gpu_min_hz == self.gpu_max_hz != "?"

    @property
    def dram_nominal(self) -> bool:
        return self.emc_state.lower().startswith("nominal")

    def to_json(self) -> dict:
        return asdict(self)


class ThorClocks:
    @staticmethod
    def snapshot() -> ClockSnapshot:
        return ClockSnapshot(_read(GPU / "cur_freq"), _read(GPU / "min_freq"), _read(GPU / "max_freq"), _read(EMC / "cur_freq"), _read(EMC_STATE))

    @classmethod
    def assert_locked(cls) -> ClockSnapshot:
        s = cls.snapshot()
        if not s.gpu_locked:
            raise RuntimeError(f"GPU clock not locked ({s.gpu_hz} Hz, range {s.gpu_min_hz}-{s.gpu_max_hz}); run sudo -n /usr/local/sbin/thor-bench-prep")
        if s.emc_state == "?":
            raise RuntimeError("/tmp/emc_state missing: the EMC state reader of thor-bench-prep is not running")
        return s
