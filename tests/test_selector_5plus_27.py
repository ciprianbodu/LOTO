"""Regression checks for the paid 4+ floor, delayed decisions, and refit."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from loto_enterprise.core import dynamic_winner as dw
from loto_enterprise.core import lr_chrono as chrono
from loto_enterprise.core.lr_joint_selection import covered
from loto_enterprise.core.lr_slip_exchange import dynamic_slips


def test_dynamic_priority_never_undercuts_frequency_or_control():
    samples = np.array([[8, 0, 0], [9, 3, 0], [12, 0, 0], [7, 6, 2], [6, 0, 0]])
    args = (samples, dw.MIN_DAYS, (4, 5, 6))
    assert dw._winner(*args, prioritize_five=False)[0] == 2
    assert dw._winner(*args, prioritize_five=True)[0] == 1
    samples[-1, 0] = 9
    assert dw._winner(*args, prioritize_five=True)[0] == 2
    samples[-1, 0] = 12
    assert dw._winner(*args) == (0, "no_gain_over_random")
    assert dw._winner(samples, dw.MIN_DAYS - 1, (4, 5, 6)) == (0, "insufficient_history")


@pytest.mark.parametrize("candidate,expected", [((9, 3), 3), ((8, 2), 3), ((7, 3), None), ((9, 1), None)])
def test_frozen_calibration_requires_matching_complete_prefix(monkeypatch, candidate, expected):
    matrix = np.arange(20, dtype="<i8").reshape(4, 5)
    bounds = np.array([0, 0, 2, 3], dtype="<i8")
    sha = hashlib.sha256(matrix[:3].tobytes() + bounds[:3].tobytes()).hexdigest()
    scheme = SimpleNamespace(game="unit", code=8)
    monkeypatch.setitem(dw.POLICY, "unit", dict(n=3, sha256=sha, hits={8: ((8, 2), candidate)}))
    assert dw.five_start(matrix[:2], bounds[:2], scheme) is None
    assert dw.five_start(matrix[:3], bounds[:3], scheme) == expected
    matrix[-1] += 3
    assert dw.five_start(matrix, bounds, scheme) == expected
    assert dw.five_start(matrix, [0, 0, 2, 2], scheme) is None
    matrix[0, 0] += 1
    assert dw.five_start(matrix, bounds, scheme) is None


def test_delayed_rankings_ignore_supplemental_draws_of_the_same_day():
    n = dw.WINDOW_DAYS + 7
    dates = np.arange(n)
    dates[-2] = dates[-3]
    orders = {k: np.tile(np.roll(np.arange(1, 46), i), (n + 1, 1)) for i, k in enumerate(chrono.ARMS)}
    hits = {k: np.zeros(n, dtype=int) for k in chrono.ARMS}
    hits[chrono.ARMS[0]][:n - 3] = 4
    hits[chrono.ARMS[1]][-5] = 5
    old = chrono.daily_orders(orders, hits, dates)
    hits[chrono.ARMS[0]][-3:] = 5
    new = chrono.daily_orders(orders, hits, dates)
    for k in chrono.DYNAMIC_NAMES:
        assert old[k][:-2] == new[k][:-2]
        assert old[k][-4] == old[k][-3]
    assert new["paid_floor"][-1] == orders[chrono.ARMS[0]][-1].tolist()


@pytest.mark.parametrize("tail,promote", [([5, 0], True), ([5, 5], True), ([4, 0], True), ([0, 0], False)])
def test_whole_history_gain_requires_protected_control(tail, promote):
    rows = [(1, 2, 3, 4, 5)]
    counts = [covered("joker", rows, k) for k in (4, 5)]
    old = [4, 0, 0, 0, 0, 0, 4, 0]
    proof = dict(selected="installed", selected_series=old, selected_counts=counts,
                 control_start=4, recent_start=6,
                 validation=dict(calibration=dict(selected="earlier", selected_counts=counts,
                                                  selected_hits=[1, 0]), selected_series=[4, 0]))
    new = [5, 0, 0, 0, 0, 0, *tail]
    result = chrono.chronological_selection("joker", proof, {"old": old, "dynamic": new}, {"ref": old},
                                            list(range(8)), lambda key, at: rows, dynamic_keys={"dynamic"})
    assert result["selected_series"] == (new if promote else old)
    assert result["chronological"]["promoted"] == promote
    assert result["validation"]["calibration"]["selected"] == "dynamic"


def test_reduced_layout_cannot_be_broken_into_slips():
    rows = [(1, 2, 3, 4, 5)]
    counts = [covered("joker", rows, k) for k in (4, 5)]
    choices = SimpleNamespace(game="joker", split=4, recent=6, inner=5, n=20, book=SimpleNamespace(zones=2))
    proof = dict(selected="LR 12", selected_series=[4, 0, 0, 0, 0, 0, 4, 0], selected_hits=[2, 0],
                 selected_counts=counts, chronological=dict(promoted=False, version=3),
                 previous_validation=dict(calibration=dict(selected="LR 12"), selected_series=[4, 0]))
    result = dynamic_slips(choices, proof, {"balanced/paid_floor"})
    assert result["selected"] == "LR 12"
    assert not result["dynamic_slips"]["promoted"]
    assert result["dynamic_slips"]["candidates"] == 0


def test_two_outer_substitutions_preserve_exact_paid_rows():
    from loto_enterprise.core.lr_simple_auto import SimpleChoices, tickets_for
    from loto_enterprise.core.lr_simple_mix import SlipReplays

    orders = {name: [np.roll(np.arange(1, 50), i * 6).tolist()]
              for i, name in enumerate(("online", "pairs_55", "paid_floor"))}
    choices = SimpleChoices(SlipReplays(3), 15, orders, {}, 2, None, "6/49")
    key, layout = "balanced/online", "balanced"
    for i, method in enumerate(("pairs_55", "paid_floor")):
        start = i * 3
        layout = dict(block=[start, start+3], source_offset=start+3, placement=layout,
                      alternate="balanced", ranking=orders[method][0])
        key = f"{start}-{start+3}@{start+3}|balanced/{method}|{key}"
    slips = tickets_for("6/49", orders["online"][0], [], 15, layout)
    assert [tuple(z["numbers"]) for s in slips for z in s] == list(choices.rows(key))
    for invalid in [dict(layout, placement=layout), dict(layout, source_offset=1)]:
        with pytest.raises(ValueError):
            tickets_for("6/49", orders["online"][0], [], 15, invalid)
