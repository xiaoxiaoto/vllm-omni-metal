# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native Metal speculative decoding (N-gram proposer & lossless verification)."""

from __future__ import annotations

import pytest


def test_ngram_proposer_longest_most_recent_match():
    torch = pytest.importorskip("torch")
    assert torch is not None
    from vllm_omni_metal.native.spec_decode import NgramDraftProposer

    proposer = NgramDraftProposer(
        num_speculative_tokens=4, prompt_lookup_max=3, prompt_lookup_min=2
    )
    # Pattern [10, 20, 30] appears twice; most recent occurrence is followed by [99, 98, 97, 96].
    history = [10, 20, 30, 1, 2, 3, 10, 20, 30, 99, 98, 97, 96, 5, 10, 20, 30]
    assert proposer.propose(history) == [99, 98, 97, 96]

    # No match returns empty list.
    assert proposer.propose([1, 2, 3, 4, 5]) == []


def test_verify_draft_tokens_greedy_all_accept_partial_and_reject():
    torch = pytest.importorskip("torch")
    from vllm_omni_metal.native.spec_decode import verify_draft_tokens_greedy

    # K = 3 drafts -> 4 target logit rows
    logits = torch.full((4, 10), -10.0)
    logits[0, 5] = 10.0
    logits[1, 6] = 10.0
    logits[2, 7] = 10.0
    logits[3, 8] = 10.0

    # All 3 accepted + bonus token 8
    assert verify_draft_tokens_greedy(logits, [5, 6, 7]) == [5, 6, 7, 8]
    # Second draft mismatches -> accept 5, emit correction 6, stop
    assert verify_draft_tokens_greedy(logits, [5, 9, 7]) == [5, 6]
    # First draft mismatches -> emit correction 5, stop
    assert verify_draft_tokens_greedy(logits, [0, 6, 7]) == [5]


def test_verify_draft_tokens_stochastic_exact_endpoints():
    torch = pytest.importorskip("torch")
    from vllm_omni_metal.native.spec_decode import verify_draft_tokens_stochastic

    # Target puts ~100% probability mass on [2, 3, 4]
    logits = torch.full((3, 8), -100.0)
    logits[0, 2] = 100.0
    logits[1, 3] = 100.0
    logits[2, 4] = 100.0
    gen = torch.Generator().manual_seed(42)

    # Matching drafts accepted + bonus
    assert verify_draft_tokens_stochastic(logits, [2, 3], temperature=1.0, generator=gen) == [
        2,
        3,
        4,
    ]
    # Zero-probability draft always rejected with exact target correction
    assert verify_draft_tokens_stochastic(logits, [7, 3], temperature=1.0, generator=gen) == [2]
