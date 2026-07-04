import torch
from unittest.mock import MagicMock, patch


def test_compute_analysis_signals_shape(monkeypatch):
    from verl.workers.actor import dp_actor

    bs, L, K = 2, 3, 4
    fake_log_probs = torch.zeros(bs, L)
    fake_entropy = torch.ones(bs, L)
    fake_kl_inputs = {
        "logits_k": torch.zeros(bs, L, K),
        "logsumexp": torch.zeros(bs, L),
        "topk_indices": torch.zeros(bs, L, K, dtype=torch.long),
    }

    actor = dp_actor.DataParallelPPOActor.__new__(dp_actor.DataParallelPPOActor)
    # mock _forward_micro_batch_with_logits to return (entropy, log_probs, kl_inputs)
    actor._forward_micro_batch_with_logits = MagicMock(
        return_value=(fake_entropy, fake_log_probs, fake_kl_inputs)
    )
    # avoid real micro-batching: feed one micro batch
    fake_micro = {"input_ids": torch.zeros(1, 5, dtype=torch.long)}
    monkeypatch.setattr(dp_actor, "rearrange_micro_batches", lambda **kw: ([fake_micro], [[0]]))

    log_probs, entropys, topk_indices, topk_logprobs = actor.compute_analysis_signals(
        micro_batches=[fake_micro], temperature=1.0, kl_topk_k=K
    )
    assert log_probs.shape == (bs, L)
    assert entropys.shape == (bs, L)
    assert topk_indices.shape == (bs, L, K)
    assert topk_logprobs.shape == (bs, L, K)
