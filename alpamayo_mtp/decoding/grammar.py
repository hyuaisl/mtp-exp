"""Output grammar of Alpamayo-MTP, applied on the GPU during decoding.

    <|cot_start|> reasoning text (at most `max_reasoning_tokens`) <|cot_end|> <|traj_future_start|>
    128 trajectory tokens <|traj_future_end|> <|im_end|>

Every choice is greedy: the argmax over the whole vocabulary while reasoning, the argmax over the 3000 trajectory token ids in the
trajectory, and the forced token wherever the grammar allows only one. The state lives in GPU tensors and every operation has a
fixed shape, so the grammar runs inside the CUDA graph of a decoding round. Batch size 1: every tensor has a leading dimension of 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

REASONING, TRAJECTORY_START, TRAJECTORY, DONE = 0, 1, 2, 3


@dataclass
class GrammarState:
    phase: Tensor               # REASONING, TRAJECTORY_START (next token is <|traj_future_start|>), TRAJECTORY or DONE
    num_reasoning: Tensor       # reasoning tokens so far
    num_trajectory: Tensor      # trajectory tokens so far
    trajectory_closed: Tensor   # <|traj_future_end|> already emitted

    def as_tuple(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (self.phase, self.num_reasoning, self.num_trajectory, self.trajectory_closed)


class TrajectoryGrammar:
    def __init__(self, special_ids: dict, trajectory_id0: int, num_trajectory_ids: int, num_trajectory_tokens: int,
                 max_reasoning_tokens: int, device):
        token = lambda i: torch.tensor(int(i), device=device)  # noqa: E731
        self.cot_end = token(special_ids["cot_end"])
        self.trajectory_start = token(special_ids["traj_future_start"])
        self.trajectory_end = token(special_ids["traj_future_end"])
        self.im_end = token(special_ids["im_end"])
        self.num_trajectory_tokens = int(num_trajectory_tokens)
        self.max_reasoning_tokens = int(max_reasoning_tokens)
        self.trajectory_ids = torch.arange(trajectory_id0, trajectory_id0 + num_trajectory_ids, device=device)
        zeros = lambda dtype: torch.zeros(1, dtype=dtype, device=device)  # noqa: E731
        self.state = GrammarState(zeros(torch.long), zeros(torch.long), zeros(torch.long), zeros(torch.bool))

    # ---- state
    def reset(self) -> None:
        for t in self.state.as_tuple():
            t.zero_()

    def state_tensors(self) -> dict:
        """The state tensors by name (part of the decoder state that is saved and restored)."""
        return {f"grammar.{name}": t for name, t in vars(self.state).items()}

    def load(self, new: GrammarState, where: Tensor | None = None) -> None:
        """Copy `new` into the state (only where `where` is true, if given)."""
        for dst, src in zip(self.state.as_tuple(), new.as_tuple()):
            dst.copy_(src if where is None else torch.where(where, src, dst))

    def advance(self, state: GrammarState, token: Tensor) -> GrammarState:
        """The state after appending `token`."""
        phase = state.phase
        in_reasoning, in_start, in_trajectory = phase == REASONING, phase == TRAJECTORY_START, phase == TRAJECTORY
        new_phase = torch.where(in_reasoning & (token == self.cot_end), torch.full_like(phase, TRAJECTORY_START),
                    torch.where(in_start, torch.full_like(phase, TRAJECTORY),
                    torch.where(in_trajectory & (token == self.im_end), torch.full_like(phase, DONE), phase)))
        is_trajectory_token = (in_trajectory & (token != self.trajectory_end) & (token != self.im_end)).long()
        return GrammarState(new_phase,
                            state.num_reasoning + in_reasoning.long(),
                            state.num_trajectory + is_trajectory_token,
                            state.trajectory_closed | (in_trajectory & (token == self.trajectory_end)))

    # ---- the rule
    def greedy_candidates(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """logits [1, n, V] -> for every row, the greedy token over the whole vocabulary and over the trajectory ids."""
        any_token = logits.argmax(-1)
        trajectory_token = self.trajectory_ids[logits.index_select(-1, self.trajectory_ids).argmax(-1)]
        return any_token, trajectory_token

    def choose(self, state: GrammarState, any_token: Tensor, trajectory_token: Tensor) -> Tensor:
        """The token of one row in `state`: forced by the grammar, or the greedy candidate of the current phase."""
        reasoning_token = torch.where(state.num_reasoning >= self.max_reasoning_tokens, self.cot_end, any_token)
        trajectory_token = torch.where(state.trajectory_closed, self.im_end,
                                       torch.where(state.num_trajectory >= self.num_trajectory_tokens, self.trajectory_end, trajectory_token))
        return torch.where(state.phase == REASONING, reasoning_token,
                           torch.where(state.phase == TRAJECTORY_START, self.trajectory_start, trajectory_token))

    # ---- uses in a round
    def first_token(self, logits: Tensor) -> Tensor:
        """The token for logits [1, V] in the current state."""
        any_token, trajectory_token = self.greedy_candidates(logits[:, None])
        return self.choose(self.state, any_token[:, 0], trajectory_token[:, 0])

    def verifier_targets(self, block: Tensor, logits: Tensor) -> tuple[Tensor, list[GrammarState]]:
        """Targets of head 1 for a block [1, block_size] (column 0 already committed) from its logits [1, block_size, V]: row i is
        chosen in the state reached by appending block[1..i]. Returns the targets [1, block_size] and the state before each row."""
        any_token, trajectory_token = self.greedy_candidates(logits)
        state, targets, states = self.state, [], []
        for i in range(block.shape[1]):
            if i > 0:
                state = self.advance(state, block[:, i])
            targets.append(self.choose(state, any_token[:, i], trajectory_token[:, i]))
            states.append(state)
        return torch.stack(targets, 1), states

    def draft_chain(self, draft_logits: Tensor) -> Tensor:
        """Drafts [1, num_draft_heads] from the draft heads' logits [num_draft_heads, 1, V] at the anchor row: draft head j proposes
        the token j + 1 positions ahead and is chosen in the state reached by the drafts before it."""
        any_token, trajectory_token = self.greedy_candidates(draft_logits.transpose(0, 1))
        state, drafts = self.state, []
        for j in range(draft_logits.shape[0]):
            token = self.choose(state, any_token[:, j], trajectory_token[:, j])
            drafts.append(token)
            state = self.advance(state, token)
        return torch.stack(drafts, 1)

    def commit(self, states: list[GrammarState], num_accepted: Tensor, verified_token: Tensor, where: Tensor) -> None:
        """State after a round that accepted `num_accepted` drafts and then committed head 1's `verified_token`."""
        stacked = [torch.stack([s.as_tuple()[field] for s in states], 1) for field in range(4)]
        picked = GrammarState(*(t.gather(1, num_accepted[:, None])[:, 0] for t in stacked))
        self.load(self.advance(picked, verified_token), where)
