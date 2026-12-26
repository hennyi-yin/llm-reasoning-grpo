import pytest

from src import length_signal_writer as w


def rows(right, wrong):
    """32 samples per question: half right with one length, half wrong with another."""
    return [{"id": i, "samples": [{"n_tokens": n, "right": ok, "finish_reason": "stop"}
                                  for ok, n in ((True, right), (False, wrong)) for _ in range(16)]} for i in range(5)]


def test_compare_pairs_the_two_writers(monkeypatch):
    monkeypatch.setattr(w.signal, "DRAWS", 200)
    data = {"H-43": rows(80, 100), "S-43": rows(120, 100), "H-44": rows(100, 100), "S-44": rows(100, 100)}
    data |= {"E-43": rows(120, 100), "E-44": rows(80, 100)}
    data["H-43"][0]["samples"] = [{"n_tokens": 90, "right": True, "finish_reason": "stop"}] * 32  # no push here
    result = w.compare(rows(200, 200), data)
    first = result["S_minus_H"]["43"]["push"]
    assert first["questions"] == 4 and first["mean"] == pytest.approx(0.4055, abs=1e-3)  # log(1.2) - log(0.8)
    assert result["S_minus_H"]["44"]["push_finished_only"]["mean"] == 0
    assert result["S_minus_E"]["43"]["push"]["mean"] == 0 < result["S_minus_E"]["44"]["push"]["mean"]
    assert result["models"]["H-43"]["questions_with_right_and_wrong"] == .8
    assert result["models"]["S-43"]["longer_is_rewarded"] and not result["models"]["H-43"]["longer_is_rewarded"]
    assert result["models"]["S-43"]["groups_with_a_long_answer"] == 0


def test_e_is_h_at_the_epoch_of_s(monkeypatch, tmp_path):
    monkeypatch.setattr(w.r37, "better_epoch", lambda work, name: 1 if name.startswith("H") else 2)
    monkeypatch.setattr(w.r35, "checkpoints", lambda name, work: [f"{name}/1", f"{name}/2"])
    found = w.adapters(tmp_path)
    assert (found["H-43"], found["S-43"], found["E-43"]) == ("H-43/1", "S-43/2", "H-43/2")
