"""Paid coverage breaks Auto ties without changing standalone manual trials."""
import numpy as np
import pytest

from loto_enterprise.core.lr_chrono import _auto_tie, _nominate, chronological_selection
from loto_enterprise.core.lr_joint_selection import JointSelection, covered


def _rows(game):
    width = 6 if game == "6/49" else 5
    return [tuple(range(1, width + 1)), tuple(range(width + 1, 2 * width + 1))]


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
def test_paid_coverage_precedes_three_hits_and_type_preference(game):
    rows = _rows(game)
    seen = []
    def at(key, cut):
        seen.append((key, cut))
        return rows if key == "reduced" else rows[:1]
    result, counts = _auto_tie(game, {"simple": 70, "reduced": 42}, 167, at, {"simple"})
    assert result == "reduced" and counts["simple"] < counts["reduced"]
    assert seen == [("simple", 167), ("reduced", 167)]


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
def test_equal_coverage_type_preference_for_nominee_and_final_ticket(game):
    rows = _rows(game)
    counts = tuple(covered(game, rows, k) for k in (4, 5))
    expected = "reduced" if game == "joker" else "simple"
    name, _ = _auto_tie(game, {"reduced": 9, "simple": 3}, 15, lambda k, i: rows, {"simple"})
    assert name == expected
    other, _ = _auto_tie(game, {"simple": 9, "reduced": 3}, 15, lambda k, i: rows, {"simple"})
    assert other == "simple"
    series = [4, 0, 0, 5, 0, 4]
    race = JointSelection(game, "reduced", series, counts, 3, 5, reduced_keys={"reduced"})
    assert race.choose([("simple", series)], lambda k: rows) == expected
    # A late reduced entry cannot displace a simple incumbent on an exact tie.
    race = JointSelection(game, "simple", series, counts, 3, 5, reduced_keys={"reduced"})
    assert race.choose([("reduced", series)], lambda k: rows) == "simple"


@pytest.mark.parametrize("game", ["6/49", "5/40"])
def test_type_preference_never_bypasses_control_or_coverage(game):
    rows = _rows(game)
    counts = tuple(covered(game, rows, k) for k in (4, 5))
    old = [0, 0, 4, 5, 0, 4]
    race = JointSelection(game, "lr", old, counts, 3, 5, reduced_keys={"lr"})
    assert race.choose([("simple", [5, 5, 4, 5, 0, 0])], lambda k: rows) == "lr"
    assert race.choose([("simple", old)], lambda k: rows[:1]) == "lr"


def test_only_history_leaders_reach_coverage_comparison():
    scores = {"first": np.array([4, 4, 5, 0]), "late": np.array([3, 3, 5, 5]),
              "no_five": np.array([4, 4, 4, 4])}
    def unexpected(*args):
        pytest.fail("A worse candidate must not win on coverage")
    assert _nominate(scores, 3, tie_break=unexpected) == "first"


def test_paid_coverage_can_change_auto_nomination_without_changing_manual_or_active_ticket():
    rows = _rows("joker")
    counts = [covered("joker", rows, k) for k in (4, 5)]
    cal = dict(selected="ref", selected_counts=counts, selected_hits=[1, 0])
    before = [0, 0, 0, 0, 4, 0, 0, 0]
    proof = dict(control_start=4, recent_start=6, selected="live", selected_series=before,
                 selected_counts=counts, validation=dict(calibration=cal, selected_series=[0, 0]))
    candidates = {"a": [3, 3, 3, 3, 4, 3, 5, 5], "b": [0, 0, 0, 0, 4, 0, 0, 0]}
    days = list(range(8))
    def at(key, i):
        assert i in (2, 4, 6, -1)
        return rows if key == "b" else rows[:1]
    args = ("joker", proof, candidates, {"ref": before}, days, at)
    manual = chronological_selection(*args)
    assert manual["proposed"] == "a" and "auto_policy" not in manual["chronological"]
    result = chronological_selection(*args, reduced_keys={"b"})
    assert result["proposed"] == "b" and result["selected"] == "live"
    assert result["chronological"]["auto_policy"]["ties"]["6"]["covered_5"] == {"a": 1, "b": 2}
    assert [r["selected"] for r in result["chronological"]["rolling"]] == ["b"] * 3
    candidates["b"][-1] = 5
    new = chronological_selection(*args, reduced_keys={"b"})
    assert new["proposed"] == "b" and new["selected"] == "b"
    assert new["validation"]["calibration"] == result["validation"]["calibration"]


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
def test_final_tie_recognizes_an_incumbent_outside_the_nominees(game):
    rows = _rows(game)
    counts = [covered(game, rows, k) for k in (4, 5)]
    cal = dict(selected="ref", selected_counts=counts, selected_hits=[1, 0])
    series = [0, 0, 0, 0, 4, 0, 5, 0]
    proof = dict(control_start=4, recent_start=6, selected="previous", selected_series=series,
                 selected_counts=counts, validation=dict(calibration=cal, selected_series=[0, 0]))
    result = chronological_selection(game, proof, {"new": series}, {"ref": series}, list(range(8)),
                                       lambda key, at: rows, reduced_keys={"previous"})
    assert result["chronological"]["gained_five"]
    assert result["selected"] == ("previous" if game == "joker" else "new")
