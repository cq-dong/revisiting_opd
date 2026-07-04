"""Pure-logic helpers for run_analysis() orchestration.

These functions contain NO dependency on verl rollout internals, ray, or GPU —
only on torch tensors, the tokenizer (duck-typed via .decode/.encode), and the
Task 1/2/4 utils. They are unit-testable in isolation. The rollout-coupled part
(calling traj_collector.multi_turn_loop, splitting DataProto by trajectory) lives
directly in RayPPOTrainer.run_analysis and is statically-verified only.

Stage B of the analysis (teacher scoring per trajectory x condition) is driven by
these helpers: given a target trajectory's token ids + a pool of same-question
trajectories, they pick a reference trajectory, build the teacher input, and pack
the teacher's per-token signals + top-K intersection into the parquet row schema.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional

import torch

from verl.utils.analysis_signals import (
    decode_topk_tokens,
    topk_intersection_size,
    topk_logprobs_from_logits_k,
)
from verl.utils.privileged_prefix import applicable_conditions, build_privileged_prefix
from verl.utils.teacher_input import build_teacher_dataproto_fields


def _seed_for(question_uid: str, traj_uid: str, condition: str, base_seed: int) -> int:
    """Deterministic seed for reference-trajectory sampling (stable across runs).

    Uses hashlib (not built-in hash, which is PYTHONHASHSEED-unstable).
    """
    key = f"{question_uid}|{traj_uid}|{condition}|{base_seed}"
    return int(hashlib.md5(key.encode()).hexdigest(), 16)


def sample_ref_trajectory(
    target_uid: Any,
    pool: List[Dict[str, Any]],
    want_correct: bool,
    question_uid: str,
    traj_uid: Any,
    condition: str,
    base_seed: int,
) -> Optional[Dict[str, Any]]:
    """Pick one reference trajectory from `pool` (same-question trajectories),
    excluding the target itself, filtered by correctness.

    Args:
        target_uid: uid of the trajectory being scored (excluded from sampling).
        pool: list of same-question trajectory dicts, each with at least
              "traj_uid", "correctness" (0/1), "student_full_traj".
        want_correct: True for success_traj, False for failure_traj.
        question_uid, traj_uid, condition, base_seed: for the deterministic seed.

    Returns:
        The chosen trajectory dict, or None if the filtered pool is empty
        (caller records defined=False and skips teacher scoring for this condition).
    """
    candidates = [
        r for r in pool
        if r.get("traj_uid") != target_uid
        and int(r.get("correctness", 0)) == (1 if want_correct else 0)
    ]
    if not candidates:
        return None
    seed = _seed_for(str(question_uid), str(traj_uid), condition, base_seed)
    return random.Random(seed).choice(candidates)


def pack_condition(
    teacher_logprobs: torch.Tensor,      # (L,) teacher per-token logprob
    teacher_entropys: torch.Tensor,      # (L,)
    teacher_topk_indices: torch.Tensor,  # (L, K) teacher own top-k token ids
    teacher_topk_logprobs: torch.Tensor, # (L, K)
    student_topk_indices: torch.Tensor,  # (L, K) student own top-k token ids
    tokenizer,
    k: int,
    ref_traj_uid: Optional[Any] = None,
    ref_traj_correct: Optional[bool] = None,
    ref_traj_truncated: bool = False,
) -> Dict[str, Any]:
    """Pack a teacher's per-token signals + top-K intersection into the
    conditions[cond] dict (spec §5.3). `defined` is always True here; the
    undefined case is handled by the caller (it stores {"defined": False}).
    """
    lp = teacher_logprobs.tolist()
    ent = teacher_entropys.tolist()
    t_idx = teacher_topk_indices
    t_lp = teacher_topk_logprobs.tolist()
    inter = topk_intersection_size(student_topk_indices, t_idx).tolist()

    return {
        "defined": True,
        "teacher_logprob_mean": float(sum(lp) / max(len(lp), 1)),
        "teacher_entropy_mean": float(sum(ent) / max(len(ent), 1)),
        "topk_intersection_ratio_mean": float(sum(inter) / max(len(inter) * k, 1)),
        "ref_traj_uid": ref_traj_uid,
        "ref_traj_correct": ref_traj_correct,
        "ref_traj_truncated": ref_traj_truncated,
        "logprob": lp,
        "topk_token_ids": t_idx.tolist(),
        "topk_token_strs": decode_topk_tokens(t_idx, tokenizer),
        "topk_logprobs": t_lp,
        "entropy": ent,
        "topk_intersection_size": inter,
        "topk_intersection_ratio": [x / k for x in inter],
    }


def pack_student_tokens(
    student_logprobs: torch.Tensor,      # (L,)
    student_entropys: torch.Tensor,      # (L,)
    student_topk_indices: torch.Tensor,  # (L, K)
    student_topk_logprobs: torch.Tensor, # (L, K)
    tokenizer,
) -> Dict[str, Any]:
    """Pack the student's own per-token signals (spec §5.3 student_tokens)."""
    return {
        "logprob": student_logprobs.tolist(),
        "entropy": student_entropys.tolist(),
        "topk_token_ids": student_topk_indices.tolist(),
        "topk_token_strs": decode_topk_tokens(student_topk_indices, tokenizer),
        "topk_logprobs": student_topk_logprobs.tolist(),
    }


def build_teacher_input_for_condition(
    condition: str,
    task_type: str,
    ground_truth: Optional[str],
    ref_traj_text: Optional[str],
    student_prompt_ids: List[int],
    student_response_ids: List[int],
    tokenizer,
) -> Optional[Dict[str, List[int]]]:
    """Build the teacher forced-decode input fields for one condition.

    Returns the {input_ids, attention_mask, position_ids, responses} dict (response
    tokens are the student's, unchanged — per-token alignment holds), or None if
    the condition is N/A for this task (caller skips it).
    """
    prefix = build_privileged_prefix(condition, task_type, ground_truth, ref_traj_text)
    if prefix is None:
        return None
    return build_teacher_dataproto_fields(
        prefix or "", student_prompt_ids, student_response_ids, tokenizer=tokenizer,
    )


def truncate_ref_text(ref_text: str, max_chars: int = 2048) -> tuple:
    """Truncate a reference trajectory text to bound the privileged-prefix length.

    Keeps the head (task framing) and tail (final actions) — the middle is dropped.
    Returns (truncated_text, was_truncated).
    """
    if len(ref_text) <= max_chars:
        return ref_text, False
    keep_head = max_chars // 4
    keep_tail = max_chars - keep_head - len("\n...(truncated)...\n")
    return (ref_text[:keep_head] + "\n...(truncated)...\n" + ref_text[-keep_tail:], True)


def assemble_row(
    task_type: str,
    question_uid: Any,
    traj_uid: Any,
    correctness: int,
    student_full_traj: str,
    response_length: int,
    teacher_type: str,
    student_tokens: Dict[str, Any],
    conditions: Dict[str, Any],
    config_snapshot: Dict[str, Any],
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble one parquet row (spec §5.3)."""
    return {
        "task_type": task_type,
        "question_uid": question_uid,
        "traj_uid": traj_uid,
        "correctness": correctness,
        "student_full_traj": student_full_traj,
        "response_length": response_length,
        "teacher_type": teacher_type,
        "ground_truth": ground_truth,
        "student_tokens": student_tokens,
        "conditions": conditions,
        "config_snapshot": config_snapshot,
    }
