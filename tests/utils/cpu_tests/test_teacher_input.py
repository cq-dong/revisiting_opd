from verl.utils.teacher_input import build_teacher_dataproto_fields


def _tok(text):
    return [ord(c) for c in text]  # naive char->int tokenizer


def test_build_no_prefix():
    f = build_teacher_dataproto_fields("", [10, 11], [20, 21])
    assert f["input_ids"] == [10, 11, 20, 21]
    assert f["responses"] == [20, 21]
    assert f["attention_mask"] == [1, 1, 1, 1]
    assert f["position_ids"] == [0, 1, 2, 3]


def test_build_with_prefix():
    # pretend tokenizer maps "AB" -> [1,2]
    class T:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]
    f = build_teacher_dataproto_fields("AB", [10, 11], [20, 21], tokenizer=T())
    assert f["input_ids"] == [65, 66, 10, 11, 20, 21]
    assert f["responses"] == [20, 21]
    assert f["position_ids"] == [0, 1, 2, 3, 4, 5]


def test_response_alignment_unchanged_by_prefix():
    # response ids are byte-identical and at the tail regardless of prefix
    base = build_teacher_dataproto_fields("", [10], [20, 21])
    withp = build_teacher_dataproto_fields("X", [10], [20, 21], tokenizer=_Tok())
    assert base["responses"] == withp["responses"] == [20, 21]


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]
