import torch
from verl.utils.analysis_signals import (
    topk_logprobs_from_logits_k,
    topk_intersection_size,
    decode_topk_tokens,
)


class _FakeTokenizer:
    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)  # naive


def test_topk_logprobs_from_logits_k():
    # logits_k = log_probs (already log-softmax) => logsumexp over k = 0
    logits_k = torch.log_softmax(torch.tensor([[1.0, 2.0, 3.0]]), dim=-1)
    logsumexp = torch.tensor([0.0])  # full-vocab logsumexp not needed when logits_k are logprobs
    out = topk_logprobs_from_logits_k(logits_k, logsumexp)
    # When logits_k are already log-probs and logsumexp matches, out == logits_k
    assert torch.allclose(out, logits_k, atol=1e-5)


def test_topk_logprobs_via_logsumexp():
    # logits_k are raw logits at top-k positions; full-vocab logsumexp provided
    logits_k = torch.tensor([[2.0, 1.0]])        # raw logits at 2 positions
    logsumexp = torch.tensor([3.0])              # logsumexp over full vocab
    out = topk_logprobs_from_logits_k(logits_k, logsumexp)
    expected = torch.tensor([[2.0, 1.0]]) - 3.0  # logprob = logit - logsumexp
    assert torch.allclose(out, expected, atol=1e-5)


def test_topk_intersection_size():
    s = torch.tensor([[1, 2, 3], [1, 2, 3]])
    t = torch.tensor([[3, 4, 5], [7, 8, 9]])
    out = topk_intersection_size(s, t)
    assert out.tolist() == [1, 0]


def test_decode_topk_tokens():
    idx = torch.tensor([[0, 1], [2, 3]])
    toks = decode_topk_tokens(idx, _FakeTokenizer())
    assert toks == [["a", "b"], ["c", "d"]]
