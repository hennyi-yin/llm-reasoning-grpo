import pytest

from src import recipe_shorten as r
from src.common import load_config

QUESTION = "Natalia sold clips to 48 friends in April, and half as many in May. How many in total?"
ANSWER = ("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
          "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72")


def test_both_cuts_share_the_last_sentence():
    steps, words, merged = r.cuts(QUESTION, ANSWER)
    assert steps == 2
    assert words == "48 / 2 = 24\nNatalia sold 48 + 24 = 72 clips altogether in April and May."
    assert merged == "Natalia sold 48 + (48 / 2) = 72 clips altogether in April and May."


def test_currency_and_zeros():
    _, words, merged = r.cuts("Pay is $12 an hour, for 50 minutes.",
                              "A minute is 12/60 = $<<12/60=0.2>>0.2.\nThat is 0.2 x 50 = $<<0.2*50=10>>10.\n#### 10")
    assert words == "12 / 60 = 0.2\nThat is 0.2 * 50 = $10." and merged == "That is (12 / 60) * 50 = $10."
    assert r.compute("05*(2+1)") == 15 and r.compute("1,000/.5") == 2000


@pytest.mark.parametrize("question,answer", [
    (QUESTION + " There were 24 days.", ANSWER),                    # the result is also a given number
    (QUESTION, ANSWER.replace("48+24=72", "48+30=78").replace("48+24 ", "48+30 ")),  # an earlier result is not used
    (QUESTION, ANSWER.replace("48/2=24", "48/2=25")),               # a wrong calculation
    (QUESTION, ANSWER.replace("48/2=24", "24=24")),                 # a mark that calculates nothing
    (QUESTION, ANSWER.replace("in May.", "in May, so 2*24 = 48 more.")),       # a calculation without a mark
    (QUESTION.replace("48", "some"), ANSWER),                       # a number that nobody explains
    (QUESTION, ANSWER.replace("Natalia sold 48+24", "With 24 in May, she sold 48+24")),
    (QUESTION, ANSWER.replace("Natalia sold 48+24", "She sold 72 clips because 48+24")),   # the answer comes first
    (QUESTION, ANSWER.replace("72 clips", "72").replace("#### 72", "Twice is 24+72 = <<24+72=96>>96.\n#### 96")),  # used twice
    (QUESTION, ANSWER.replace("#### 72", "#### 73")),               # another final answer
    (QUESTION, ANSWER.replace("Natalia sold 48+24", "Natalia sold 24+48")),  # the text differs from the mark
    (QUESTION, ANSWER.replace("\n#### 72", "\nWell done.\n#### 72"))])       # no calculation in the last line
def test_unsafe_cuts_are_left_out(question, answer):
    assert r.cuts(question, answer) is None


def test_only_arithmetic_is_computed():
    for text in ("__import__('os')", "2**9", "a+1", "True"):
        with pytest.raises((ValueError, SyntaxError)):
            r.compute(text)


def test_select_keeps_the_longest_within_each_number_of_steps():
    config = load_config(r.CFG)
    rows = [{"id": i, "question": QUESTION, "gold": "72", "human": "h", "human_tokens": i, "self": "s"} for i in range(10)]
    kept = r.select(rows, {i: ANSWER for i in range(10)}, lambda q, a: (0, len(a.split())), config)
    assert sorted(x["id"] for x in kept) == [4, 5, 6, 7, 8, 9]
    assert kept[0]["fewer_steps"].endswith("\nThe final answer is \\boxed{72}.") and "self" not in kept[0]


def test_same_sft_and_final_settings_as_round_42():
    config, earlier = load_config(r.CFG), load_config(r.r42.CFG)
    assert all(config[k] == earlier[k] for k in ("learning_rate", "final", "seeds", "bootstrap_draws"))


def test_stages():
    jobs = r.stages()
    names, outputs = [j[0] for j in jobs], [j[3] for j in jobs]
    assert len(set(names)) == len(names) == 1 + 9 * 4 + 3 and len(set(outputs)) == len(outputs)
    assert names[0] == "final_base" and outputs[-1].name == "summary.json"


@pytest.mark.parametrize("scores,steps,words,worse", [
    ({"H": 800, "W": 780, "T": 680}, "does harm", "does harm", "steps"),
    ({"H": 800, "W": 680, "T": 670}, "does harm", "does harm", "words"),
    ({"H": 800, "W": 800, "T": 800}, "no harm above the margin", "no harm above the margin", "unclear"),
    ({"H": 780, "W": 800, "T": 700}, "does harm", "helps", "steps")])
def test_report(tmp_path, monkeypatch, scores, steps, words, worse):
    monkeypatch.setattr(r, "WORK", tmp_path / "work")
    monkeypatch.setattr(r, "REPORT", tmp_path / "report")
    monkeypatch.setattr(r.r37, "better_epoch", lambda work, name: 1)
    r.write_json(tmp_path / "report/data.json", {"config": {}, "kept": 1500})
    for arm, right in ({"base": 830} | scores).items():
        for name in ["base"] if arm == "base" else [f"{arm}-{s}" for s in (42, 43, 44)]:
            r.write_json(r.WORK / "final" / f"{name}.json", {"rows": [
                {"id": str(i), "strict": i < right, "clear": i < right, "truncated": False, "source": "boxed",
                 "n_tokens": 5} for i in range(1201)]})
    r.report([42, 43, 44], tmp_path / "summary.json")
    s = load_config(tmp_path / "summary.json")
    assert s["complete"] and s["readings"] == {"leaving_out_steps": steps, "leaving_out_words": words, "worse_cut": worse}
