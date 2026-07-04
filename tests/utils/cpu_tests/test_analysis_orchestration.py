"""Unit tests for verl.utils.analysis_orchestration (pure-logic Stage B helpers).

These helpers depend only on torch + the Task 1/2/4 utils (no verl ray cascade),
so they can be verified via isolated module load when the verl package __init__
(which imports ray) is unavailable in the dev env.
"""
import torch

from verl.utils.analysis_orchestration import (
    assemble_row,
    build_teacher_input_for_condition,
    pack_condition,
    pack_student_tokens,
    sample_ref_trajectory,
    truncate_ref_text,
)


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 200 for c in text]

    def decode(self, ids):
        return "".join(chr(97 + (i % 26)) for i in ids)


def _traj(uid, correct, text="T"):
    return {"traj_uid": uid, "correctness": correct, "student_full_traj": text}


# ---- sample_ref_trajectory ----

def test_sample_ref_excludes_target_and_filters_correctness():
    pool = [
        _traj("t0", 1, "A"),
        _traj("t1", 1, "B"),
        _traj("t2", 0, "C"),
    ]
    # success_traj: exclude t0, correct only -> {t1}
    r = sample_ref_trajectory("t0", pool, True, "q0", "t0", "success_traj", 42)
    assert r["traj_uid"] == "t1"

    # failure_traj: exclude t0, incorrect only -> {t2}
    r = sample_ref_trajectory("t0", pool, False, "q0", "t0", "failure_traj", 42)
    assert r["traj_uid"] == "t2"


def test_sample_ref_empty_pool_returns_none():
    pool = [_traj("t0", 1)]
    # no other incorrect trajectory
    assert sample_ref_trajectory("t0", pool, False, "q0", "t0", "failure_traj", 42) is None
    # target excluded leaves empty pool
    assert sample_ref_trajectory("t0", pool, True, "q0", "t0", "success_traj", 42) is None


def test_sample_ref_deterministic_same_seed():
    pool = [_traj(f"t{i}", 1, chr(65 + i)) for i in range(5)]
    a = sample_ref_trajectory("t0", pool, True, "q0", "t0", "success_traj", 42)
    b = sample_ref_trajectory("t0", pool, True, "q0", "t0", "success_traj", 42)
    assert a["traj_uid"] == b["traj_uid"]


def test_sample_ref_different_target_different_choice():
    pool = [_traj(f"t{i}", 1, chr(65 + i)) for i in range(5)]
    a = sample_ref_trajectory("t0", pool, True, "q0", "t0", "success_traj", 42)
    b = sample_ref_trajectory("t1", pool, True, "q0", "t1", "success_traj", 42)
    # different target -> different seed -> (very likely) different choice; at minimum both valid & not self
    assert a["traj_uid"] != "t0"
    assert b["traj_uid"] != "t1"


# ---- build_teacher_input_for_condition ----

def test_build_teacher_input_none_condition_for_alfworld_answer():
    # answer is N/A for alfworld -> None
    out = build_teacher_input_for_condition(
        "answer", "alfworld", None, None, [10, 11], [20, 21], _FakeTokenizer()
    )
    assert out is None


def test_build_teacher_input_math_success_traj_has_prefix_and_aligned_responses():
    out = build_teacher_input_for_condition(
        "success_traj", "math", "42", "TRAJ", [10, 11], [20, 21], _FakeTokenizer()
    )
    assert out is not None
    # responses are the student's, at the tail, unchanged
    assert out["responses"] == [20, 21]
    # prefix is non-empty -> input_ids longer than prompt+response
    assert len(out["input_ids"]) > len([10, 11, 20, 21])
    assert out["input_ids"][-2:] == [20, 21]
    assert out["attention_mask"] == [1] * len(out["input_ids"])
    assert out["position_ids"] == list(range(len(out["input_ids"])))


def test_build_teacher_input_none_condition_empty_prefix():
    out = build_teacher_input_for_condition(
        "none", "math", "42", None, [10, 11], [20, 21], _FakeTokenizer()
    )
    assert out["input_ids"] == [10, 11, 20, 21]
    assert out["responses"] == [20, 21]


# ---- pack_condition / pack_student_tokens ----

def test_pack_condition_shape_and_intersection():
    L, K = 2, 3
    t_lp = torch.zeros(L)
    t_ent = torch.ones(L)
    t_idx = torch.tensor([[10, 11, 12], [13, 14, 15]])
    t_lp_k = torch.zeros(L, K)
    s_idx = torch.tensor([[10, 99, 99], [99, 99, 99]])  # 1 shared in row0, 0 in row1
    cond = pack_condition(t_lp, t_ent, t_idx, t_lp_k, s_idx, _FakeTokenizer(), K,
                          ref_traj_uid="r1", ref_traj_correct=True)
    assert cond["defined"] is True
    assert cond["topk_intersection_size"] == [1, 0]
    assert cond["topk_intersection_ratio"] == [1 / K, 0.0]
    assert len(cond["topk_token_strs"]) == L and len(cond["topk_token_strs"][0]) == K
    assert cond["ref_traj_uid"] == "r1" and cond["ref_traj_correct"] is True
    assert "logprob" in cond and len(cond["logprob"]) == L


def test_pack_student_tokens_shape():
    L, K = 2, 2
    s = pack_student_tokens(
        torch.zeros(L), torch.ones(L),
        torch.zeros(L, K, dtype=torch.long), torch.zeros(L, K), _FakeTokenizer()
    )
    assert set(s.keys()) == {"logprob", "entropy", "topk_token_ids", "topk_token_strs", "topk_logprobs"}
    assert len(s["topk_token_strs"]) == L


# ---- truncate_ref_text ----

def test_truncate_ref_text_short_unchanged():
    t, truncated = truncate_ref_text("short", 2048)
    assert t == "short" and truncated is False


def test_truncate_ref_text_long_truncated():
    long_text = "x" * 5000
    t, truncated = truncate_ref_text(long_text, 2048)
    assert truncated is True
    assert len(t) < len(long_text)
    assert "...(truncated)..." in t


# ---- assemble_row ----

def test_assemble_row_fields():
    row = assemble_row(
        task_type="math", question_uid="q0", traj_uid="t1", correctness=1,
        student_full_traj="p+r", response_length=3, teacher_type="self",
        student_tokens={"logprob": [-1.0]}, conditions={"none": {"defined": True}},
        config_snapshot={"teacher_type": "self"}, ground_truth="42",
    )
    assert row["task_type"] == "math"
    assert row["correctness"] == 1
    assert row["ground_truth"] == "42"
    assert row["conditions"]["none"]["defined"] is True
    assert row["student_tokens"]["logprob"] == [-1.0]
