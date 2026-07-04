import os
import tempfile
import pandas as pd
from verl.utils.analysis_io import write_analysis_parquet, selfcheck_parquet


def _sample_row(defined=True):
    cond = {
        "defined": defined,
        "teacher_logprob_mean": -1.0 if defined else None,
        "teacher_entropy_mean": 0.5 if defined else None,
        "topk_intersection_ratio_mean": 0.3 if defined else None,
        "ref_traj_uid": "t0" if defined else None,
        "ref_traj_correct": True if defined else None,
        "logprob": [[-1.0, -2.0]] if defined else None,
        "topk_token_ids": [[1, 2]] if defined else None,
        "topk_token_strs": [["a", "b"]] if defined else None,
        "topk_logprobs": [[-1.0, -2.0]] if defined else None,
        "entropy": [[0.5, 0.6]] if defined else None,
        "topk_intersection_size": [[1, 0]] if defined else None,
        "topk_intersection_ratio": [[0.5, 0.0]] if defined else None,
    }
    return {
        "task_type": "math",
        "question_uid": "q0",
        "traj_uid": "t1",
        "correctness": 1,
        "student_full_traj": "prompt+resp",
        "response_length": 2,
        "teacher_type": "self",
        "conditions": {"none": cond},
        "student_tokens": {"logprob": [[-1.0, -2.0]], "entropy": [[0.5, 0.6]],
                           "topk_token_ids": [[1, 2]], "topk_token_strs": [["a", "b"]],
                           "topk_logprobs": [[-1.0, -2.0]]},
        "config_snapshot": {"teacher_type": "self", "topk_k": 2},
    }


def test_write_and_selfcheck():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "out.parquet")
        write_analysis_parquet([_sample_row(True), _sample_row(False)], p)
        df = pd.read_parquet(p)
        assert len(df) == 2
        sc = selfcheck_parquet(p)
        assert sc["n_rows"] == 2
        assert "none" in sc["defined_counts"]
        assert sc["defined_counts"]["none"]["defined"] == 1
        assert sc["defined_counts"]["none"]["undefined"] == 1
