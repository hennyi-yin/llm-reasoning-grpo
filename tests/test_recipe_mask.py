import random

import pytest

from src import recipe_mask as m


def test_masks_remove_equal_counts_from_opposite_groups():
    surprise = [0.1, 5.0, 0.2, 3.0, 0.3, 0.4]
    assert m.dropped(surprise, "M", random.Random(0)) == {1, 3}
    control = m.dropped(surprise, "R", random.Random(0))
    assert len(control) == 2 and not control & {1, 3}


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
        ids = [ord(c) for c in messages[0]["content"]] + [1]
        return ids if add_generation_prompt else ids + [ord(c) for c in messages[1]["content"]] + [2]


def test_labels_cover_only_kept_reply_tokens():
    row = {"id": "a", "question": "q", "human": "xyz"}
    scores = {"a": {"tokens": [ord(c) for c in "xyz"] + [2], "surprise": [0, 9, 0, 0]}}
    example, = m.examples(Tokenizer(), [row], scores, "M")
    assert len(example["labels"]) == len(example["input_ids"])
    assert example["labels"][-4:] == [ord("x"), -100, ord("z"), 2]
    assert set(example["labels"][:-4]) == {-100}
    scores["a"]["tokens"][0] = 7
    with pytest.raises(ValueError):
        m.examples(Tokenizer(), [row], scores, "M")


def test_mask_runs_before_the_long_part():
    from src.recipe_seeds import stages
    names = [s[0] for s in stages()]
    assert names.index("report_mask") < names.index("sft-43") and len(names) == len(set(names))
