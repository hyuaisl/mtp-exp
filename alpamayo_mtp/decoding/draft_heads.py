"""The draft heads (heads 2..H) run as one batched decoder layer.

Every draft head is a full Qwen3-VL decoder layer that reads the trunk output. Their weights are stacked along a leading head
dimension, so each projection of all draft heads is one batched GEMM, each norm one kernel launch, and the attention one flash-attn
call over the draft heads' shared KV cache. Every draft head processes every row of the block. Shapes: `num_heads` draft heads,
`block_size` rows, hidden size D, head dim d.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_with_kvcache
from torch import nn

from alpamayo_mtp.decoding.kernels import CublasLtGemm, InvariantRMSNorm
from alpamayo_mtp.decoding.kv_cache import StaticKVCache
from alpamayo_mtp.decoding.layers import RMSNorm, apply_rotary_pos_emb


def stack_weights(weights: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([weight.detach() for weight in weights]).contiguous()


class StackedLinear(nn.Module):
    """One linear layer per draft head, computed as one batched GEMM: [num_heads, rows, in] -> [num_heads, rows, out]."""

    def __init__(self, weights: list[torch.Tensor]):
        super().__init__()
        self.weight = stack_weights(weights)                                    # [num_heads, out, in]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return CublasLtGemm.matmul(hidden_states, self.weight)


class StackedRMSNorm(nn.Module):
    """One RMSNorm per draft head: [num_heads, rows, dim], each head with its own weight."""

    def __init__(self, norms: list[nn.Module]):
        super().__init__()
        self.weight = stack_weights([norm.weight for norm in norms])            # [num_heads, dim]
        self.eps = float(norms[0].variance_epsilon)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return InvariantRMSNorm.per_head(hidden_states, self.weight, self.eps)


class SharedInputRMSNorm(StackedRMSNorm):
    """The input norm of the draft heads: one input [1, rows, D] normalised with every head's weight into [num_heads, rows, D].
    The output buffer is allocated once, so its address is fixed inside the CUDA graph."""

    def __init__(self, norms: list[nn.Module]):
        super().__init__(norms)
        self.output: torch.Tensor | None = None

    def allocate(self, block_size: int) -> None:
        num_heads, dim = self.weight.shape
        self.output = torch.zeros(num_heads, block_size, dim, dtype=torch.bfloat16, device=self.weight.device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        InvariantRMSNorm.shared_input(hidden_states, self.weight, self.eps, self.output)
        return self.output


class StackedAttention(nn.Module):
    def __init__(self, heads: list[nn.Module], num_attention_heads: int, num_key_value_heads: int, head_dim: int):
        super().__init__()
        attentions = [head.self_attn for head in heads]
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.q_proj = StackedLinear([a.q_proj.weight for a in attentions])
        self.kv_proj = StackedLinear([torch.cat((a.k_proj.weight, a.v_proj.weight)) for a in attentions])   # keys and values in one GEMM
        self.o_proj = StackedLinear([a.o_proj.weight for a in attentions])
        self.q_norm = StackedRMSNorm([a.q_norm for a in attentions])
        self.k_norm = StackedRMSNorm([a.k_norm for a in attentions])

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cache: StaticKVCache,
        cache_slots: torch.Tensor,
        cache_lengths: torch.Tensor,
    ) -> torch.Tensor:
        num_heads, block_size, _ = hidden_states.shape
        key_value_size = self.num_key_value_heads * self.head_dim

        key_value_states = self.kv_proj(hidden_states)
        key_states = key_value_states[..., :key_value_size]
        value_states = key_value_states[..., key_value_size:]

        # the norms run over head_dim, on all (row, head) pairs of each draft head at once
        key_states = self.k_norm(key_states.reshape(num_heads, block_size * self.num_key_value_heads, self.head_dim))
        key_states = key_states.view(num_heads, 1, block_size, self.num_key_value_heads, self.head_dim).transpose(2, 3)
        value_states = value_states.reshape(num_heads, 1, block_size, self.num_key_value_heads, self.head_dim).transpose(2, 3)

        query_states = self.q_proj(hidden_states).reshape(num_heads, block_size * self.num_attention_heads, self.head_dim)
        query_states = self.q_norm(query_states)
        query_states = query_states.view(num_heads, 1, block_size, self.num_attention_heads, self.head_dim).transpose(2, 3)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos[None], sin[None])

        cache.write_block(cache_slots, key_states, value_states)

        max_len = cache.max_len
        attn_output = flash_attn_with_kvcache(
            query_states.reshape(num_heads, self.num_attention_heads, block_size, self.head_dim).transpose(1, 2),
            cache.keys.view(num_heads, self.num_key_value_heads, max_len, self.head_dim).transpose(1, 2),
            cache.values.view(num_heads, self.num_key_value_heads, max_len, self.head_dim).transpose(1, 2),
            cache_seqlens=cache_lengths.repeat(num_heads),
            causal=True,
            num_splits=1,
        )
        attn_output = attn_output.reshape(num_heads, block_size, -1)
        return self.o_proj(attn_output)


class StackedMLP(nn.Module):
    def __init__(self, heads: list[nn.Module]):
        super().__init__()
        mlps = [head.mlp for head in heads]
        self.gate_up_proj = StackedLinear([torch.cat((m.gate_proj.weight, m.up_proj.weight)) for m in mlps])
        self.down_proj = StackedLinear([m.down_proj.weight for m in mlps])
        self.act_fn = mlps[0].act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        down_proj = self.down_proj(self.act_fn(gate) * up)
        return down_proj


class StackedDraftLayer(nn.Module):
    """The draft heads as one decoder layer: trunk output [1, block_size, D] -> hidden states [num_heads, block_size, D]."""

    def __init__(self, heads: list[nn.Module], num_attention_heads: int, num_key_value_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.num_heads = len(heads)
        self.self_attn = StackedAttention(heads, num_attention_heads, num_key_value_heads, head_dim)
        self.mlp = StackedMLP(heads)
        self.input_layernorm = SharedInputRMSNorm([head.input_layernorm for head in heads])
        self.post_attention_layernorm = StackedRMSNorm([head.post_attention_layernorm for head in heads])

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


@torch.no_grad()
def prompt_forward(head: nn.Module, cache: StaticKVCache, hidden_states: torch.Tensor, position_embeddings) -> torch.Tensor:
    """One draft head over the whole prompt (causal attention with SDPA), its keys and values written to the cache.
    hidden_states: trunk output [1, prompt_len, D]. Returns the head's output hidden states."""
    attention = head.self_attn
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attention.head_dim)

    residual = hidden_states
    hidden_states = RMSNorm(head.input_layernorm)(hidden_states)

    query_states = RMSNorm(attention.q_norm)(attention.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = RMSNorm(attention.k_norm)(attention.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=True, enable_gqa=True)
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1)
    hidden_states = residual + attention.o_proj(attn_output)

    residual = hidden_states
    hidden_states = RMSNorm(head.post_attention_layernorm)(hidden_states)
    hidden_states = residual + head.mlp(hidden_states)

    prompt_slots = torch.arange(input_shape[-1], device=hidden_states.device)
    cache.write_slots(prompt_slots, key_states.to(torch.bfloat16), value_states.to(torch.bfloat16))
    return hidden_states
