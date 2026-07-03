from verl.utils.privileged_prefix import build_privileged_prefix, applicable_conditions


def test_applicable_conditions_math():
    assert set(applicable_conditions("math")) == {"none", "answer", "success_traj", "failure_traj"}


def test_applicable_conditions_alfworld():
    assert set(applicable_conditions("alfworld")) == {"none", "success_traj", "failure_traj"}


def test_none_prefix_empty():
    assert build_privileged_prefix("none", "math", "42", None) == ""


def test_math_answer_prefix():
    p = build_privileged_prefix("answer", "math", "42", None)
    assert "42" in p
    assert "成功" not in p and "失败" not in p  # answer-only, no traj line


def test_math_success_traj_prefix_has_answer_and_traj():
    p = build_privileged_prefix("success_traj", "math", "42", "TRAJTEXT")
    assert "42" in p
    assert "TRAJTEXT" in p
    assert "成功" in p


def test_alfworld_success_traj_prefix_no_answer():
    p = build_privileged_prefix("success_traj", "alfworld", None, "TRAJTEXT")
    assert "TRAJTEXT" in p
    assert "成功" in p
    assert "答案" not in p  # alfworld has no answer line


def test_alfworld_answer_is_na():
    assert build_privileged_prefix("answer", "alfworld", None, None) is None


def test_math_answer_with_none_ground_truth_is_na():
    # answer condition for math with no ground_truth -> None (N/A), not an empty string
    assert build_privileged_prefix("answer", "math", None, None) is None
