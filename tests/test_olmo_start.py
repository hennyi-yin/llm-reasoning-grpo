import pytest

from src import olmo_start as s


def test_format_and_answer_reading():
    row = {"question": "Q?", "human": "1 + 1 = 2\nSo two.\nThe final answer is \\boxed{2}.", "gold": "2"}
    assert s.example(row) == "<question>\nQ?\n</question>\n<think>\n1 + 1 = 2\nSo two.\n</think>\n#### 2\n\n"
    assert s.answers("a\n#### 5\nb #### 1,000 \nend") == {"last": "1,000", "first": "5"}
    assert s.answers("no marker") == {"last": None, "first": None}


def test_pass_at_k():
    assert s.pass_at(0, 32, 32) == 0 and s.pass_at(1, 32, 32) == 1
    assert s.pass_at(8, 32, 1) == pytest.approx(.25) and s.pass_at(1, 32, 2) == pytest.approx(2 / 32)


def test_summary():
    def group(right):
        return {"gold": "2", "samples": [{"last": "2" if i < right else None, "first": None, "finish_reason": "stop"}
                                         for i in range(32)]}
    result = s.summarize([group(0), group(32), group(16)])
    assert result["last"]["pass@1"] == pytest.approx(50) and result["last"]["pass@32"] == pytest.approx(200 / 3)
    assert result["first"]["pass@32"] == 0 and .32 < result["last"]["mixed_groups_of_8"] < 1 / 3
