"""The scoring math: if these are wrong, every number in the README is wrong."""
import pytest

from eval import match, prf


def test_prf_matches_hand_calculation():
    # 4 predicted, 5 in the gold set, 3 correct
    precision, recall, f1 = prf(hits=3, n_pred=4, n_gold=5)
    assert (precision, recall) == (0.75, 0.6)
    assert f1 == pytest.approx(0.667, abs=0.001)


def test_prf_never_divides_by_zero():
    assert prf(hits=0, n_pred=0, n_gold=0) == (0.0, 0.0, 0.0)


def test_match_uses_brand_cleanup():
    hits, false_alarms, misses = match(gold=["AG1", "Eight Sleep"],
                                       pred=["DrinkAG1.com/Tim", "Squarespace"])
    assert hits == 1
    assert false_alarms == ["Squarespace"]
    assert misses == ["Eight Sleep"]


def test_match_is_one_to_one():
    # the same brand predicted twice counts once; the copy is a false alarm
    assert match(gold=["AG1"], pred=["AG1", "AG1"]) == (1, ["AG1"], [])
