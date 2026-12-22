"""Preallocated (static) key/value cache, so that a decoding round has fixed tensor addresses and can be a CUDA graph."""

from __future__ import annotations

import torch
from torch import Tensor


class StaticKVCache:
    """Keys and values of one attention layer, [*leading, num_kv_heads, max_len, head_dim]; positions are written by slot index.

    The trunk layers and head 1 use leading = (1,). The draft heads share one cache with leading = (num_draft_heads, 1), so all of
    them are written and attended to with single batched operations; `head(i)` is the view of draft head i.
    """

    def __init__(self, leading: tuple[int, ...], num_kv_heads: int, max_len: int, head_dim: int, dtype: torch.dtype, device):
        shape = (*leading, num_kv_heads, max_len, head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)

    @property
    def max_len(self) -> int:
        return self.keys.shape[-2]

    def head(self, i: int) -> "StaticKVCache":
        view = StaticKVCache.__new__(StaticKVCache)
        view.keys, view.values = self.keys[i], self.values[i]
        return view

    def write_slots(self, slots: Tensor, keys: Tensor, values: Tensor) -> None:
        """keys / values [1, num_kv_heads, n, head_dim] at the cache slots `slots` [n] (prompt)."""
        self.keys.index_copy_(2, slots, keys)
        self.values.index_copy_(2, slots, values)

    def write_block(self, slots: Tensor, keys: Tensor, values: Tensor) -> None:
        """keys / values [..., num_kv_heads, block_size, head_dim] at the block's slots `slots` [1, block_size] (decoding round)."""
        shape = [1] * keys.dim()
        shape[-2] = slots.shape[-1]
        index = slots.view(shape).expand_as(keys)
        seq_dim = keys.dim() - 2
        self.keys.scatter_(seq_dim, index, keys.to(self.keys.dtype))
        self.values.scatter_(seq_dim, index, values.to(self.values.dtype))

    def tensors(self) -> tuple[Tensor, Tensor]:
        return self.keys, self.values
