"""Multi-token-prediction decoding with a static KV cache, one CUDA graph per decoding round (batch size 1, greedy).

A decoding round takes a block of H tokens: the token committed last and the drafts of heads 2..H. It
    1. runs the block through the trunk and head 1 (the verifier),
    2. runs the draft heads 2..H as one batched layer over the same rows,
    3. computes the logits of all heads with one LM-head GEMM,
    4. accepts the longest draft prefix that equals head 1's tokens, commits it together with head 1's next token, and takes the
       next drafts from heads 2..H at the last committed row.
Everything happens on the GPU inside one CUDA graph; afterwards the host reads whether decoding is done. With H = 1 the block has
one row and the round is ordinary single-token decoding.

Drafts that are rejected stay in the KV cache: the next block starts right after the committed tokens and overwrites them before
anything attends to them.
"""

from __future__ import annotations

import torch

from alpamayo_mtp.decoding.draft_heads import StackedDraftLayer, prompt_forward
from alpamayo_mtp.decoding.grammar import DONE, TrajectoryGrammar
from alpamayo_mtp.decoding.kv_cache import StaticKVCache
from alpamayo_mtp.decoding.layers import CublasLtLinear, MTPDecoderLayer, RMSNorm


class MTPDecoder:
    def __init__(self, model, num_heads: int, max_new_tokens: int, max_reasoning_tokens: int):
        """model: AlpamayoMTP in bf16 on the GPU. The decoder uses the model's trunk and its heads 1..num_heads."""
        num_attention_heads, num_key_value_heads, head_dim = model.attention_shape
        text_model = model.text_model
        self.block_size = num_heads
        self.max_new_tokens = max_new_tokens
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.device = model.lm_head.weight.device

        self.embed_tokens = text_model.embed_tokens
        self.rotary_emb = text_model.rotary_emb
        self.layers = [MTPDecoderLayer(layer, num_key_value_heads, head_dim) for layer in text_model.layers[:-1]]
        self.verifier = MTPDecoderLayer(model.mtp_heads[0], num_key_value_heads, head_dim)
        self.draft_heads = list(model.mtp_heads[1:num_heads])
        self.draft_layer = StackedDraftLayer(self.draft_heads, num_attention_heads, num_key_value_heads, head_dim) if self.draft_heads else None
        self.norm = RMSNorm(text_model.norm)
        self.lm_head = CublasLtLinear(model.lm_head)
        self.grammar = TrajectoryGrammar(model.special_ids, model.trajectory_id0, model.num_trajectory_ids,
                                         model.num_trajectory_tokens, max_reasoning_tokens, self.device)

        self.max_len = 0
        self.rope_delta = torch.zeros((), dtype=torch.long, device=self.device)
        self.graph = None
        self.graph_pool = None
        self.round_end_events = None           # list of CUDA events, one recorded after every round (round timing)
        self.num_recorded_rounds = 0

    # ------------------------------------------------------------------ caches and decoding state
    def allocate(self, prompt_len: int) -> None:
        """KV caches and decoding state for a prompt of `prompt_len` tokens."""
        self.max_len = prompt_len + 2 + self.max_new_tokens + self.block_size + 2
        self.layer_caches = [self._new_cache(1) for _ in self.layers]
        self.verifier_cache = self._new_cache(1)
        self.draft_cache = None
        if self.draft_layer is not None:
            self.draft_cache = self._new_cache(len(self.draft_heads), 1)
            self.draft_layer.input_layernorm.allocate(self.block_size)

        self.block_tokens = self._zeros(1, self.block_size)        # tokens of the next round's block
        self.next_block_start = self._zeros(1)                     # cache slot of the next block's first token
        self.block_start = self._zeros(1)                          # cache slot of the current block's first token
        self.block_positions = self._zeros(1, self.block_size)     # positions of the current block's tokens (RoPE)
        self.block_slots = self._zeros(1, self.block_size)         # cache slots of the current block's tokens
        self.block_rows = torch.arange(self.block_size, device=self.device)
        self.output_tokens = self._zeros(1, self.max_len)
        self.num_output_tokens = self._zeros(1)
        self.last_verified_token = self._zeros(1)
        self.active = torch.ones(1, dtype=torch.bool, device=self.device)
        self.active_before_round = self.active
        self.max_output_tokens = torch.full((1,), self.max_new_tokens, dtype=torch.long, device=self.device)
        self.max_rounds = self.max_len + 8
        self.accepted_drafts = torch.full((self.max_rounds, 1), -1, dtype=torch.int16, device=self.device)
        self.round_index = self._zeros(1)
        self.unused_slot = self.max_len - 1                        # where rows that are not committed are written
        self.done = self._zeros(2)                                 # (decoding finished, decoding still active) as 0/1; the host reads [0]
        self.done_host = torch.zeros(2, dtype=torch.long, pin_memory=True)
        self.graph = None

    def _new_cache(self, *leading: int) -> StaticKVCache:
        return StaticKVCache(leading, self.num_key_value_heads, self.max_len, self.head_dim, torch.bfloat16, self.device)

    def _zeros(self, *shape: int) -> torch.Tensor:
        return torch.zeros(*shape, dtype=torch.long, device=self.device)

    def decoding_state(self) -> dict:
        """Every tensor a decoding round changes."""
        state = {
            "block_tokens": self.block_tokens,
            "next_block_start": self.next_block_start,
            "block_start": self.block_start,
            "block_positions": self.block_positions,
            "block_slots": self.block_slots,
            "output_tokens": self.output_tokens,
            "num_output_tokens": self.num_output_tokens,
            "last_verified_token": self.last_verified_token,
            "active": self.active,
            "accepted_drafts": self.accepted_drafts,
            "round_index": self.round_index,
            **self.grammar.state_tensors(),
        }
        caches = self.layer_caches + [self.verifier_cache] + ([self.draft_cache] if self.draft_cache is not None else [])
        for i, cache in enumerate(caches):
            state[f"cache{i}.keys"] = cache.keys
            state[f"cache{i}.values"] = cache.values
        return state

    def save_state(self) -> dict:
        torch.cuda.synchronize()
        return {name: tensor.clone() for name, tensor in self.decoding_state().items()}

    def restore_state(self, saved: dict) -> None:
        for name, tensor in self.decoding_state().items():
            tensor.copy_(saved[name], non_blocking=True)
        torch.cuda.synchronize()

    # ------------------------------------------------------------------ prompt
    @torch.no_grad()
    def import_prompt(self, prompt) -> torch.Tensor:
        """Copy the prefill's keys and values (trunk layers and head 1) into the static caches and run the draft heads over the
        prompt. prompt: PromptState from AlpamayoMTP.prefill. Returns the draft heads' hidden states at the last prompt row."""
        if prompt.prompt_len + 2 + self.max_new_tokens + self.block_size + 2 != self.max_len:
            self.allocate(prompt.prompt_len)
        self.rope_delta.fill_(prompt.rope_delta)

        prefill_layers = prompt.cache.layers[: len(self.layers) + 1]          # the trunk layers, then head 1
        for cache, prefill_layer in zip(self.layer_caches + [self.verifier_cache], prefill_layers):
            cache.keys[:, :, : prompt.prompt_len].copy_(prefill_layer.keys.to(torch.bfloat16))
            cache.values[:, :, : prompt.prompt_len].copy_(prefill_layer.values.to(torch.bfloat16))

        last_rows = []
        position_embeddings = prompt.layer_kwargs["position_embeddings"]
        for i, head in enumerate(self.draft_heads):
            hidden_states = prompt_forward(head, self.draft_cache.head(i), prompt.trunk_output, position_embeddings)
            last_rows.append(hidden_states[0, -1])
        self.next_block_start.fill_(prompt.prompt_len)
        return torch.stack(last_rows) if last_rows else None

    @torch.no_grad()
    def start(self, verifier_last_row: torch.Tensor, draft_last_rows: torch.Tensor | None) -> None:
        """The first token (head 1 at the last prompt row) and the first drafts (heads 2..H at that row)."""
        grammar = self.grammar
        grammar.reset()
        first_token = grammar.first_token(self.compute_logits(verifier_last_row).float())
        grammar.load(grammar.advance(grammar.state, first_token))

        self.output_tokens.zero_()
        self.output_tokens[:, 0] = first_token
        self.num_output_tokens.fill_(1)
        self.last_verified_token.copy_(first_token)
        self.block_tokens[:, 0] = first_token
        if draft_last_rows is not None:
            draft_logits = self.compute_logits(draft_last_rows).float()
            self.block_tokens[:, 1:] = grammar.draft_chain(draft_logits[:, None])
        self.active.fill_(True)
        self.max_output_tokens.fill_(self.max_new_tokens)
        self.accepted_drafts.fill_(-1)
        self.round_index.zero_()

    # ------------------------------------------------------------------ one decoding round
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(hidden_states))

    def position_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE tables of the block. The position is the cache slot plus the prompt's M-RoPE offset (the Hugging Face decoding rule);
        the offset is a GPU value, so the captured graph serves every scene."""
        reference = torch.empty(1, self.block_size, 1, dtype=torch.bfloat16, device=self.device)
        return self.rotary_emb(reference, self.block_positions + self.rope_delta)

    def verify_and_commit(self, verifier_logits: torch.Tensor) -> torch.Tensor:
        """Accept the longest draft prefix equal to head 1's tokens and commit it with head 1's next token.
        verifier_logits: [1, block_size, V]. Returns the number of accepted drafts [1]."""
        grammar = self.grammar
        targets, states = grammar.verifier_targets(self.block_tokens, verifier_logits)
        drafts = self.block_tokens[:, 1:]
        if self.block_size > 1:
            matches = (drafts == targets[:, : self.block_size - 1]).long()
            num_accepted = torch.cumprod(matches, dim=1).sum(dim=1)
        else:
            num_accepted = torch.zeros_like(self.num_output_tokens)
        verified_token = targets.gather(1, num_accepted[:, None])

        rows = self.block_rows[None]
        proposed = torch.cat((drafts, targets[:, -1:]), dim=1)
        committed = torch.where(rows == num_accepted[:, None], verified_token, proposed)
        active = self.active.clone()
        self.active_before_round = active
        is_committed = (rows <= num_accepted[:, None]) & active[:, None]
        output_positions = self.num_output_tokens[:, None] + rows
        output_positions = torch.where(is_committed, output_positions, torch.full_like(output_positions, self.unused_slot))
        self.output_tokens.scatter_(1, output_positions, committed)

        num_committed = torch.where(active, num_accepted + 1, torch.zeros_like(num_accepted))
        self.num_output_tokens += num_committed
        self.next_block_start += num_committed
        grammar.commit(states, num_accepted, verified_token[:, 0], active)
        self.last_verified_token.copy_(torch.where(active, verified_token[:, 0], self.last_verified_token))
        accepted = torch.where(active, num_accepted, torch.full_like(num_accepted, -1)).to(torch.int16)
        self.accepted_drafts.index_copy_(0, self.round_index, accepted[None])
        self.round_index += 1

        reached_end = ((committed == grammar.im_end) & is_committed).any(dim=1)
        still_active = active & ~reached_end & (grammar.state.phase != DONE) & (self.num_output_tokens < self.max_output_tokens)
        self.active.copy_(still_active)
        self.done.copy_(torch.stack(((~still_active).all().long(), still_active.sum())))
        return num_accepted

    def decoding_round(self) -> None:
        self.block_start.copy_(self.next_block_start)
        positions = self.next_block_start[:, None] + self.block_rows[None]
        self.block_positions.copy_(positions)
        self.block_slots.copy_(positions)
        position_embeddings = self.position_embeddings()
        cache_lengths = (self.block_start + self.block_size).to(torch.int32)     # the block's rows are the last rows of the cache

        hidden_states = self.embed_tokens(self.block_tokens)
        for layer, cache in zip(self.layers, self.layer_caches):
            hidden_states = layer(hidden_states, position_embeddings, cache, self.block_slots, cache_lengths)
        trunk_output = hidden_states
        verifier_hidden_states = self.verifier(trunk_output, position_embeddings, self.verifier_cache, self.block_slots, cache_lengths)

        if self.draft_layer is None:
            self.verify_and_commit(self.compute_logits(verifier_hidden_states))
            self.block_tokens[:, 0] = self.last_verified_token
            return

        draft_hidden_states = self.draft_layer(trunk_output, position_embeddings, self.draft_cache, self.block_slots, cache_lengths)
        all_hidden_states = torch.cat((verifier_hidden_states, draft_hidden_states))      # [H, block_size, D]
        logits = self.compute_logits(all_hidden_states)                                   # one LM-head GEMM for every head
        num_accepted = self.verify_and_commit(logits[:1])

        num_drafts, vocab_size = logits.shape[0] - 1, logits.shape[-1]
        anchor_row = num_accepted[None, :, None].expand(num_drafts, 1, vocab_size)
        anchor_logits = logits[1:].gather(1, anchor_row)                                  # draft heads at the last committed row
        next_block = torch.cat((self.last_verified_token[:, None], self.grammar.draft_chain(anchor_logits)), dim=1)
        self.block_tokens.copy_(torch.where(self.active_before_round[:, None], next_block, self.block_tokens))

    # ------------------------------------------------------------------ CUDA graph and decoding loop
    def captured_round(self) -> torch.cuda.CUDAGraph:
        """The decoding round as a CUDA graph. On first use the round runs once eagerly from a saved state (cuBLASLt creates its
        plans then, which allocates memory and is not allowed during capture), the state is restored, and the round is captured."""
        if self.graph is None:
            saved = self.save_state()
            self.decoding_round()
            self.restore_state(saved)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.graph_pool):
                self.decoding_round()
            self.graph = graph
            self.graph_pool = graph.pool()
        return self.graph

    def run_round(self) -> bool:
        """Replays one round and returns whether decoding continues."""
        self.captured_round().replay()
        if self.round_end_events is not None:
            self.round_end_events[self.num_recorded_rounds].record()
            self.num_recorded_rounds += 1
        self.done_host.copy_(self.done, non_blocking=True)
        torch.cuda.synchronize()
        all_done = bool(self.done_host[0])
        return not all_done

    def run(self) -> int:
        """Decoding rounds until the output is complete; returns the number of rounds."""
        num_rounds = 0
        while num_rounds < self.max_rounds:
            num_rounds += 1
            if not self.run_round():
                break
        return num_rounds

    def output(self, num_rounds: int, im_end: int) -> tuple[list[int], list[int]]:
        """The output tokens up to and including <|im_end|>, and the accepted drafts of every round."""
        tokens = self.output_tokens[0, : int(self.num_output_tokens[0])].tolist()
        if im_end in tokens:
            tokens = tokens[: tokens.index(im_end) + 1]
        return tokens, self.accepted_drafts[:num_rounds, 0].tolist()
