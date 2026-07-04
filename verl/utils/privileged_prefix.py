from typing import List, Optional


def applicable_conditions(task_type: str) -> List[str]:
    if task_type == "math":
        return ["none", "answer", "success_traj", "failure_traj"]
    if task_type == "alfworld":
        return ["none", "success_traj", "failure_traj"]
    raise ValueError(f"unknown task_type {task_type}")


def build_privileged_prefix(
    condition: str,
    task_type: str,
    ground_truth: Optional[str],
    ref_traj_text: Optional[str],
) -> Optional[str]:
    """Build the privileged prefix text. Returns None if the condition is N/A for the task."""
    if condition not in applicable_conditions(task_type):
        return None
    if condition == "none":
        return ""

    has_answer = task_type == "math" and ground_truth is not None
    answer_line = f"[特权] 正确答案:{ground_truth}" if has_answer else None

    if condition == "answer":
        return answer_line  # math only

    # success_traj / failure_traj
    label = "成功" if condition == "success_traj" else "失败"
    traj_line = f"[特权] 同题{label}轨迹参考:{ref_traj_text}"

    if answer_line is not None:
        return answer_line + chr(10) + traj_line
    return traj_line
