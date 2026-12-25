# SPDX-License-Identifier: Apache-2.0
"""Generic speculative decoding proposer and lossless target verification for native Metal AR."""

from __future__ import annotations

import torch


class NgramDraftProposer:
    """Stateless N-gram suffix matcher matching vLLM's method='ngram' contract."""

    def __init__(
        self,
        *,
        num_speculative_tokens: int,
        prompt_lookup_max: int = 4,
        prompt_lookup_min: int = 1,
    ):
        if num_speculative_tokens <= 0:
            raise ValueError("num_speculative_tokens must be positive")
        if prompt_lookup_min <= 0 or prompt_lookup_max < prompt_lookup_min:
            raise ValueError("invalid prompt_lookup_min/max bounds")
        self.num_speculative_tokens = int(num_speculative_tokens)
        self.max_n = int(prompt_lookup_max)
        self.min_n = int(prompt_lookup_min)

    def propose(self, token_ids: list[int]) -> list[int]:
        """Return up to num_speculative_tokens draft token IDs from the longest suffix match."""
        n_total = len(token_ids)
        if n_total <= self.min_n:
            return []
        max_window = min(self.max_n, n_total - 1)
        for window in range(max_window, self.min_n - 1, -1):
            suffix = token_ids[-window:]
            # Search from most recent occurrence backwards for recency bias.
            limit = n_total - window - 1
            for start in range(limit, -1, -1):
                if token_ids[start : start + window] == suffix:
                    begin = start + window
                    end = min(begin + self.num_speculative_tokens, n_total)
                    if end > begin:
                        return list(token_ids[begin:end])
        return []


def verify_draft_tokens_greedy(
    logits: torch.Tensor,
    draft_token_ids: list[int],
) -> list[int]:
    """Lossless greedy verification of K draft tokens against K+1 target logit rows.

    Returns 1..K+1 accepted tokens (exact match to sequential greedy decoding).
    """
    k = len(draft_token_ids)
    if logits.ndim != 2 or logits.shape[0] != k + 1:
        raise ValueError(f"expected logits shape ({k + 1}, vocab), got {tuple(logits.shape)}")
    target_tokens = torch.argmax(logits, dim=-1).cpu().tolist()
    accepted: list[int] = []
    for idx, draft_tok in enumerate(draft_token_ids):
        target_tok = int(target_tokens[idx])
        accepted.append(target_tok)
        if target_tok != draft_tok:
            return accepted
    # All K draft tokens matched; emit bonus token from position K.
    accepted.append(int(target_tokens[k]))
    return accepted


def verify_draft_tokens_stochastic(
    logits: torch.Tensor,
    draft_token_ids: list[int],
    *,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = -1,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Exact lossless rejection sampling for deterministic-draft (e.g. ngram) proposals.

    For a deterministic draft distribution q(d) = 1:
      - Accept draft d with probability p_target(d).
      - On rejection, sample correction token from normalize(p_target with p(d) = 0).
      - If all K accepted, sample bonus token from p_target(K).
    """
    k = len(draft_token_ids)
    if logits.ndim != 2 or logits.shape[0] != k + 1:
        raise ValueError(f"expected logits shape ({k + 1}, vocab), got {tuple(logits.shape)}")
    if temperature <= 0:
        return verify_draft_tokens_greedy(logits, draft_token_ids)

    scaled = logits.float() / float(temperature)
    vocab = scaled.shape[-1]
    if 0 < top_k < vocab:
        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = top_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    uniforms = torch.rand(k, device=probs.device, dtype=torch.float32, generator=generator)
    accepted: list[int] = []
    for idx, draft_tok in enumerate(draft_token_ids):
        if draft_tok < 0 or draft_tok >= vocab:
            raise ValueError("draft token outside model vocabulary")
        p_row = probs[idx]
        p_draft = p_row[draft_tok]
        if float(uniforms[idx].item()) < float(p_draft.item()):
            accepted.append(int(draft_tok))
        else:
            residual = p_row.clone()
            residual[draft_tok] = 0.0
            mass = float(residual.sum().item())
            if mass <= 1e-12:
                accepted.append(int(draft_tok))
            else:
                residual = residual / mass
                sampled = int(torch.multinomial(residual, 1, generator=generator).item())
                accepted.append(sampled)
            return accepted

    bonus = int(torch.multinomial(probs[k], 1, generator=generator).item())
    accepted.append(bonus)
    return accepted
