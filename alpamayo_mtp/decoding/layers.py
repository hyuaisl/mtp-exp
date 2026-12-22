"""Decoder layers used inside a decoding round.

They follow the Hugging Face Qwen3-VL text layers (Qwen3VLTextAttention, Qwen3VLTextMLP, Qwen3VLTextDecoderLayer) and share their
weights, with three changes for decoding on Jetson Thor:
    - linear layers run through cuBLASLt with one fixed algorithm per shape,
    - RMSNorm runs through a kernel whose result for a row does not depend on the number of rows,
    - attention reads a static KV cache with flash-attn, so a whole decoding round can be captured as one CUDA graph.
"""

from __future__ import annotations

import torch
from flash_attn import flash_attn_with_kvcache
from torch import nn

from alpamayo_mtp.decoding.kernels import CublasLtGemm, InvariantRMSNorm
from alpamayo_mtp.decoding.kv_cache import StaticKVCache


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """Applies rotary position embedding to the query and key tensors (as in Hugging Face Qwen3-VL)."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class CublasLtLinear(nn.Module):
    """A bias-free nn.Linear computed with cuBLASLt (shares the weight of the original layer)."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.weight = linear.weight.detach().contiguous()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1]).to(torch.bfloat16)
        output = CublasLtGemm.matmul(hidden_states, self.weight)
        return output.view(*input_shape, -1)


class RMSNorm(nn.Module):
    """Qwen3-VL RMSNorm computed with the row-count-invariant kernel (shares the weight of the original norm)."""

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return InvariantRMSNorm.apply(self.norm, hidden_states)


class MTPAttention(nn.Module):
    """Qwen3VLTextAttention over a static KV cache: the keys and values of the block are written into the cache, then the block's
    queries attend to the cache up to the end of the block."""

    def __init__(self, attention: nn.Module, num_key_value_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.q_proj = CublasLtLinear(attention.q_proj)
        self.k_proj = CublasLtLinear(attention.k_proj)
        self.v_proj = CublasLtLinear(attention.v_proj)
        self.o_proj = CublasLtLinear(attention.o_proj)
        self.q_norm = RMSNorm(attention.q_norm)
        self.k_norm = RMSNorm(attention.k_norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache: StaticKVCache,
        cache_slots: torch.Tensor,
        cache_lengths: torch.Tensor,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        cache.write_block(cache_slots, key_states, value_states)

        attn_output = flash_attn_with_kvcache(
            query_states.transpose(1, 2),
            cache.keys.transpose(1, 2),
            cache.values.transpose(1, 2),
            cache_seqlens=cache_lengths,
            causal=True,
            num_splits=1,
        )
        attn_output = attn_output.reshape(*input_shape, -1)
        return self.o_proj(attn_output)


class MTPMLP(nn.Module):
    def __init__(self, mlp: nn.Module):
        super().__init__()
        self.gate_proj = CublasLtLinear(mlp.gate_proj)
        self.up_proj = CublasLtLinear(mlp.up_proj)
        self.down_proj = CublasLtLinear(mlp.down_proj)
        self.act_fn = mlp.act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class MTPDecoderLayer(nn.Module):
    """Qwen3VLTextDecoderLayer over a static KV cache (used for the trunk layers and head 1)."""

    def __init__(self, layer: nn.Module, num_key_value_heads: int, head_dim: int):
        super().__init__()
        self.self_attn = MTPAttention(layer.self_attn, num_key_value_heads, head_dim)
        self.mlp = MTPMLP(layer.mlp)
        self.input_layernorm = RMSNorm(layer.input_layernorm)
        self.post_attention_layernorm = RMSNorm(layer.post_attention_layernorm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache: StaticKVCache,
        cache_slots: torch.Tensor,
        cache_lengths: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states = self.self_attn(hidden_states, position_embeddings, cache, cache_slots, cache_lengths)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
