"""Tests for the long Joker replay and its vetoes on the active ticket."""
from copy import deepcopy

import numpy as np
import pytest

from loto_enterprise.core.lr_joker_extended import (
    compare_extended, consensus_routes, extended_orders, has_warmup,
)


def test_one_complete_day_lead_and_expiry():
    dates = [0, 0, 1, 1, *range(2, 29)]
    result = consensus_routes(dates, [0]*len(dates), [3, 0, 5, 0]+[0]*27)
    # Half a point is insufficient. Neither draw can influence its own date.
    assert result[:5] == [False, False, False, False, True]
    assert result[dates.index(26)] and not result[dates.index(27)]
    assert len(result) == len(dates)+1
    assert consensus_routes([0, 0, 0, 1, 1, 1], [0]*6, [3, 3, 0, 3, 0, 0])[-1]


def test_daily_choice_matches_every_truncated_prefix():
    dates = [0, 0, *range(1, 45), 45, 45]
    a = [i % 6 for i in range(len(dates))]
    b = [(i*3+2) % 6 for i in range(len(dates))]
    full = consensus_routes(dates, a, b)
    for i, d in enumerate(dates):
        cutoff = dates.index(d)
        assert consensus_routes(dates[:cutoff], a[:cutoff], b[:cutoff])[-1] == full[i]
        changed = b[:cutoff]+[5]*(len(b)-cutoff)
        assert consensus_routes(dates, a, changed)[i] == full[i]


@pytest.mark.parametrize("dates,a,b", [
    ([2, 1], [0, 4], [3, 2]), ([0], [], [4]), ([0], [-1], [4]),
    ([0], [1], [6]), ([0], [False], [5]), ([0], [5], [2.4]),
])
def test_bad_streams(dates, a, b):
    with pytest.raises(ValueError):
        consensus_routes(dates, a, b)


def test_warmups_respect_double_draw_dates():
    dates = list(range(253))
    dates[150] = 149
    assert not has_warmup(dates, 250)
    assert has_warmup(dates, 251)
    matrix = np.tile([1, 2, 3, 4, 5], (253, 1))
    dates[251] = 250
    with pytest.raises(ValueError):
        extended_orders(None, matrix, dates, 251)
    dates[170] = 167
    with pytest.raises(ValueError):
        extended_orders(None, matrix, dates, 252)
    matrix[0, 4] = 1
    with pytest.raises(ValueError):
        extended_orders(None, matrix, range(253), 252)


def inputs():
    proof = dict(selected="old", selected_series=[4, 0, 0, 0, 0, 5],
                 evaluated=6, control_start=3, recent_start=4, selected_hits=[2, 1],
                 selected_counts=[80, 5])
    evidence = dict(suffix=[0, 4, 0, 0, 5, 0], comparisons={"rule": [41, 2]},
                    start=250, evaluated=1969, after=[46, 3], vote26=[41, 2],
                    next_source="paid_consensus")
    return proof, evidence


@pytest.mark.parametrize("case,status", [
    ("pass", "activated"), ("unknown", "unmatched"), ("loss4", "extended"),
    ("flat5", "extended"), ("recent", "history"), ("middle", "history"),
    ("full", "history"), ("geometry4", "coverage"), ("geometry5", "coverage"),
])
def test_only_strict_long_progress_can_replace_auto(case, status):
    proof, evidence = inputs()
    original = deepcopy(proof)
    counts = [80, 5]
    if case == "loss4":
        evidence["after"] = [40, 4]
    elif case == "flat5":
        evidence["after"] = [52, 2]
    elif case == "recent":
        evidence["suffix"] = [4, 0, 0, 5, 4, 0]
    elif case == "middle":
        proof["selected_series"] = [0, 0, 0, 4, 0, 5]
        original = deepcopy(proof)
    elif case == "full":
        evidence["suffix"] = [0, 0, 0, 0, 5, 0]
    elif case.startswith("geometry"):
        counts[int(case[-1])-4] -= 1
    arm = "other" if case == "unknown" else "rule"
    out = compare_extended(proof, "new", evidence["suffix"], evidence, arm, counts)
    assert out["joker_extended"]["status"] == status
    assert proof == original
    if status == "activated":
        assert out["selected"] == "new" and out["reference"] == "old"
        assert out["reference_series"] == original["selected_series"]
        assert out["selected_series"] == evidence["suffix"]
    else:
        assert not out.pop("joker_extended")["promoted"]
        assert out == original


def test_reject_mismatch_with_actual_paid_hits():
    proof, evidence = inputs()
    with pytest.raises(ValueError):
        compare_extended(proof, "new", [0]*6, evidence, "rule", [80, 5])
