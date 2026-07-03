from typing import List
import torch


def topk_logprobs_from_logits_k(logits_k: torch.Tensor, logsumexp: torch.Tensor) -> torch.Tensor:
    """logprob of each top-k candidate = logit - logsumexp(full vocab).

    Args:
        logits_k: (..., K) raw logits at the top-k positions.
        logsumexp: (...,) logsumexp over the full vocabulary.
    Returns:
        (..., K) log-probabilities.
    """
    return logits_k - logsumexp.unsqueeze(-1)


def topk_intersection_size(student_topk_indices: torch.Tensor, teacher_topk_indices: torch.Tensor) -> torch.Tensor:
    """Count shared token ids between student and teacher top-k at each position.

    Args:
        student_topk_indices: (..., K) long
        teacher_topk_indices: (..., K) long
    Returns:
        (...,) long tensor of intersection sizes.
    """
    K = student_topk_indices.shape[-1]
    s = student_topk_indices.unsqueeze(-1)  # (..., K, 1)
    t = teacher_topk_indices.unsqueeze(-2)  # (..., 1, K)
    eq = (s == t).any(dim=-1)               # (..., K) is each student cand in teacher set
    return eq.sum(dim=-1)


def decode_topk_tokens(topk_indices: torch.Tensor, tokenizer) -> List[List[str]]:
    """Decode each top-k candidate token id to text.

    Args:
        topk_indices: (L, K) long, single sequence.
    Returns:
        (L, K) list of decoded strings.
    """
    L, K = topk_indices.shape
    out = []
    for i in range(L):
        out.append([tokenizer.decode([int(tid)]) for tid in topk_indices[i].tolist()])
    return out
