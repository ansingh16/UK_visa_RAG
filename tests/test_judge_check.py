import math

import pandas as pd
import pytest

from uk_visa_rag.judge_check import agreement, cohen_kappa, stratified_sample


def test_kappa_known_values():
    assert cohen_kappa(["y", "n", "y", "n"], ["y", "n", "y", "n"]) == pytest.approx(1.0)
    # agreement no better than chance
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "n", "y", "n"]) == pytest.approx(0.0)
    # textbook example: po = 0.7, pe = 0.5 -> 0.4
    a = ["y"] * 5 + ["n"] * 5
    b = ["y"] * 4 + ["n"] + ["y"] * 2 + ["n"] * 3
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert math.isnan(cohen_kappa(["y", "y"], ["y", "y"]))


def test_stratified_sample_keeps_every_type():
    df = pd.DataFrame({"type": ["a"] * 80 + ["b"] * 20, "x": range(100)})
    s = stratified_sample(df, 10, seed=1)
    assert s.type.value_counts().to_dict() == {"a": 8, "b": 2}
    assert s.equals(stratified_sample(df, 10, seed=1))


def test_agreement_table():
    m = pd.DataFrame(
        {
            "human_correct": ["yes", "partial", "no", "yes"],
            "judge_correct": ["yes", "yes", "no", "yes"],
            "human_faithful": ["yes", "yes", "no", ""],
            "judge_faithful": ["yes", "yes", "yes", "yes"],
            "human_declined": ["no", "no", "yes", "no"],
            "judge_declined": ["no", "no", "yes", "no"],
        }
    )
    t = agreement(m).set_index("label")
    assert t.loc["correct 3-way", "agreement"] == 0.75
    assert t.loc["correct yes vs not yes", "agreement"] == 0.75
    assert t.loc["faithful", "n"] == 3  # the blank human label is skipped
    assert t.loc["declined", "kappa"] == 1.0
