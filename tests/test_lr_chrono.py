"""Causal selection, validation isolation, and exact identity of promoted rules."""
import numpy as np
import pytest

from loto_enterprise.core.lr_chrono import (ARMS, CHRONO_NAMES, daily_orders, rolling_scores,
                                            chronological_selection)
from loto_enterprise.core.lr_joint_selection import covered


def _data():
    rng = np.random.default_rng(349)
    days = np.array([0, 1, 2, 2, 4, 5, 6, 6, 6, 9, 10, 11])
    pos = np.r_[days, len(days)]
    orders = {k: (rng.random((len(pos), 45)).argsort(axis=1)[pos]+1).tolist() for k in ARMS}
    hits = {k: rng.integers(0, 6, len(days)) for k in ARMS}
    return days, orders, hits


def test_forecast_does_not_depend_on_the_current_day_or_the_future():
    days, orders, hits = _data()
    full = daily_orders(orders, hits, days)
    assert set(full) == set(CHRONO_NAMES)
    for end in np.r_[np.unique(days), len(days)]:
        truncated = daily_orders({k: o[:end+1] for k, o in orders.items()},
                                 {k: h[:end] for k, h in hits.items()}, days[:end])
        for method in full:
            assert truncated[method] == full[method][:end+1]
    for values in full.values():
        assert values[2] == values[3]
        assert values[6] == values[7] == values[8]
        assert sorted(values[-1]) == list(range(1, 46))
    hits[ARMS[1]][6:] = 5
    changed = daily_orders(orders, hits, days)
    assert all(changed[k][:9] == full[k][:9] for k in full)


@pytest.mark.parametrize("defect", ["missing", "interval", "duplicate", "double"])
def test_invalid_or_same_day_changes_are_rejected(defect):
    days, orders, hits = _data()
    if defect == "missing":
        hits[ARMS[0]][4] = -1
    elif defect == "interval":
        days[6] = 4
    elif defect == "duplicate":
        orders[ARMS[0]][0][1] = orders[ARMS[0]][0][0]
    else:
        orders[ARMS[0]][7].reverse()
    with pytest.raises(ValueError):
        daily_orders(orders, hits, days)


def _check(end, *, previous=(4, 0), coverage_loss=False):
    # The second rule is a perfect post-hoc alternative in the last two
    # draws. It is never allowed to displace the prefix nominee.
    rows = [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)]
    counts = [covered("joker", rows, k) for k in (4, 5)]
    cal = dict(selected="old frozen", selected_counts=counts, selected_hits=[1, 0])
    before = [4, 0, 0, 0, 0, 0, *previous]
    proof = dict(control_start=4, recent_start=6, selected="live", selected_series=before,
                 selected_counts=counts, selected_hits=[sum(v>=k for v in before) for k in (4, 5)],
                 validation=dict(calibration=cal, selected_series=list(previous)))
    trials = {"early": [5, 4, 0, 0, 0, 0, *end], "late": [4, 0, 0, 0, 0, 0, 5, 5]}
    def materialize(key, i):
        assert key == "early"
        return rows[:1] if coverage_loss and i == -1 else rows
    return chronological_selection("joker", proof, trials, {"direct": before}, list(range(8)),
                                   materialize)


def test_control_can_only_approve_the_nominee():
    accepted = _check([5, 0])
    assert accepted["chronological"]["promoted"] and accepted["selected"] == "early"
    assert accepted["validation"]["calibration"]["selected"] == "early"
    assert accepted["selected_series"][-2:] == accepted["validation"]["selected_series"]
    for result in [_check([4, 4]), _check([0, 0]), _check([5, 0], previous=(4, 4)),
                   _check([5, 0], coverage_loss=True)]:
        assert result["validation"]["calibration"] == accepted["validation"]["calibration"]
        assert not result["chronological"]["promoted"]
        assert result["selected"] == "live"
        assert result["reference_series"] == result["selected_series"]


def test_rolling_tests_keep_whole_days():
    days, _, hits = _data()
    reports = rolling_scores(hits, hits, days)
    assert len(reports) == 3
    for report in reports:
        lo, hi = report["start"], report["stop"]
        assert days[lo] != days[lo-1]
        assert hi == len(days) or days[hi] != days[hi-1]
        assert report["previous_series"] == report["selected_series"]
        altered = {k: v.copy() for k, v in hits.items()}
        for k in ARMS:
            altered[k][lo:] = 5 - altered[k][lo:]
        replay = rolling_scores(altered, hits, days)
        assert replay[reports.index(report)]["selected"] == report["selected"]
