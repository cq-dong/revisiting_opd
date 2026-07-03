from typing import List


def build_teacher_dataproto_fields(
    prefix_text: str,
    student_prompt_ids: List[int],
    student_response_ids: List[int],
    tokenizer=None,
) -> dict:
    if prefix_text:
        assert tokenizer is not None, "tokenizer required when prefix_text is non-empty"
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    else:
        prefix_ids = []
    input_ids = prefix_ids + list(student_prompt_ids) + list(student_response_ids)
    n = len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * n,
        "position_ids": list(range(n)),
        "responses": list(student_response_ids),
    }
