"""Alpamayo-MTP-K8 and its multi-token-prediction decoder for Jetson Thor.

    config.py                 settings of the model (Alpamayo2-Super configuration + MTP settings)
    models/alpamayo_mtp.py    AlpamayoMTP: Alpamayo2-Super with 8 MTP heads, checkpoint loading, prompt prefill
    helper.py                 test-set scenes -> Alpamayo inputs
    decoding/                 MTPDecoder: static KV cache, CUDA-graph decoding round, grammar, draft heads, CUDA kernels
    benchmark/                latency measurement and Jetson Thor measurement conditions
"""

import os
import sys
from pathlib import Path

_REPO_DIR = Path(__file__).resolve().parents[1]
if str(_REPO_DIR / "third_party") not in sys.path:
    sys.path.insert(0, str(_REPO_DIR / "third_party"))            # NVIDIA alpamayo2_super
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_REPO_DIR / ".torch_extensions"))
