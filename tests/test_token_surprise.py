import math

import pytest

from src import token_surprise as t


def test_surprises_align_with_reply_tokens_and_ignore_padding():
    torch = pytest.importorskip("torch")

    class Model:
        """Gives the next token (previous + 1) probability 1/2, spread evenly otherwise."""
        device = "cpu"

        def __call__(self, input_ids, attention_mask, use_cache):
            size = 10
            p = torch.full((*input_ids.shape, size), .5 / (size - 1))
            p.scatter_(2, ((input_ids + 1) % size).unsqueeze(2), .5)
            return type("Out", (), {"logits": p.log()})()

    encoded = [([1, 2, 3, 4], 2), ([1, 2, 3, 4, 5, 9], 3), ([5, 7], 1)]
    low, high = round(math.log(2), 4), round(-math.log(.5 / 9), 4)
    result = t.surprises(Model(), encoded, max_tokens=12)
    assert result == [pytest.approx([low, low], abs=1e-3), pytest.approx([low, low, high], abs=1e-3),
                      pytest.approx([high], abs=1e-3)]


def test_descriptions_and_pairing():
    human = {"a": [3.0, 0.0], "b": [0.0, 0.0], "c": [9.0]}
    own = {"a": [0.0, 0.0], "b": [3.0, 0.0, 0.0, 0.0]}
    assert t.describe(list(human.values()))["surprising_token_share"] == 2 / 5
    result = t.compare(human, own)
    assert result == {"questions": 2, "left_larger": .5, "similar_length_questions": 1,
                      "left_larger_at_similar_length": 1.0}


def test_token_kinds():
    assert [t.kind(x) for x in (".\n", "7", " +", " cats")] == ["line break", "digit", "symbol", "word"]
