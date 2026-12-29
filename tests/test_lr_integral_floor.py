"""Independent checks for the prefix gate, including Joker double-draw dates."""
from unittest.mock import MagicMock

import pytest

from loto_enterprise.core.lr_integral_floor import (
    compare_floor, joker_rankings, joker_routes, nominate,
)
from loto_enterprise.core.lr_joint_selection import covered


def test_window_counts_whole_days_with_one_average_each():
    days = [0, 0, *range(1, 28)]
    ref = [0, 0, 4] + [0]*26
    votes = [4, 4, 0] + [0]*26
    # The first date's two +2 results balance one -2 date.
    assert joker_routes(days, ref, votes)[:4] == [False, False, True, False]
    votes[0] = votes[1] = 5
    decisions = joker_routes(days, ref, votes)
    assert decisions[27] and not decisions[28] and not decisions[-1]
    assert len(decisions) == len(days)+1


def test_all_joker_decisions_equal_prefix_replay():
    days = [0, 0, *range(1, 40), 40, 40]
    ref = [(i*3+1) % 6 for i in range(len(days))]
    votes = [(i*5+2) % 6 for i in range(len(days))]
    order = joker_routes(days, ref, votes)
    for i, d in enumerate(days):
        start = days.index(d)
        assert joker_routes(days[:start], ref[:start], votes[:start])[-1] == order[i]
        altered = votes[:start]+[5]*(len(votes)-start)
        assert joker_routes(days, ref, altered)[i] == order[i]
    rows = joker_rankings(days, ref, votes, ["ref"]*len(order), ["alt"]*len(order))
    assert rows == ["alt" if flag else "ref" for flag in order]


def test_three_draw_dates_preserve_an_exact_tie():
    # Equal votes over three dates: 1 - 2/3 - 1/3 = 0.
    assert not joker_routes([1,2,2,2,3,3,3], [0,4,0,0,3,0,0], [3,0,0,0,0,0,0])[-1]


@pytest.mark.parametrize("days,reference,votes", [
    ([1, 0], [1, 1], [1, 3]), ([1], [], [4]), ([0], [6], [1]),
    ([1], [True], [4]), ([0], [1], [-1]), ([1], [4], [3.2]),
])
def test_invalid_input_rejected(days, reference, votes):
    with pytest.raises(ValueError):
        joker_routes(days, reference, votes)


@pytest.mark.parametrize("geometry,hits,old,expected", [
    ([99, 10], [4, 1], [3, 0], "integral"),
    ([120, 9], [6, 2], [3, 0], "reference"),
    ([110, 10], [4, 0], [3, 0], "reference"),
    ([100, 10], [4, 0], [3, 0], "adaptive"),
    ([100, 10], [4, 1], [5, 0], "integral"),
    ([100, 10], [4, 1], [6, 0], "votes"),
])
def test_frozen_policy_depends_only_on_prefix_and_coverage(geometry,hits,old,expected):
    assert nominate([100,10], geometry, hits, [100,10], old) == expected
    assert nominate([100,10], [100,10], [4,1], [99,10], [6,0]) == "integral"


def fixture():
    rows = [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)]
    counts = [covered("joker", rows, k) for k in (4,5)]
    cal = dict(selected="whole", evaluated=6, previous_counts=counts, selected_counts=counts,
               selected_hits=[1, 0])
    proof = dict(evaluated=8, selected="live", selected_series=[4,0,0,0,4,0,0,0],
                 selected_counts=counts, control_start=4, recent_start=6,
                 validation=dict(calibration=cal), previous_validation=dict(selected_series=[0,0]),
                 chronological=dict(incumbent=dict(candidate="share")), residual_test={},
                 integral_adaptive=dict(sources=["frozen","whole","bayes"]))
    values = dict(whole=[4]+[0]*7, share=[4,4]+[0]*6, bayes=[0]*8,
                  joker26=[4,4,0,0,4,0,0,5])
    return rows, proof, values


def test_activation_binds_to_paid_ticket_and_retains_previous_proof():
    rows, proof, values = fixture()
    run = compare_floor("joker", proof, values, lambda *args: rows, {"share":"joker26"})
    assert run["integral_floor"]["promoted"] and run["selected"] == "joker26"
    assert run["selected_series"] == values["joker26"] and run["selected_hits"] == [4,1]
    assert proof["selected"] == "live" and run["reference_series"] == proof["selected_series"]
    assert run["integral_floor"]["after"] == [1,1]
    assert run["validation"] == proof["validation"]


@pytest.mark.parametrize("loss", ["history","control","coverage"])
def test_any_live_regression_or_no_gain_vetoes_replacement(loss):
    rows, proof, values = fixture()
    if loss == "history":
        proof["selected_series"][4:6] = [4,5]
        values["joker26"][4] = 0
    elif loss == "control":
        values["joker26"][-1] = 4
    def at(k, i):
        return rows[:1] if i == -1 and loss == "coverage" else rows
    run = compare_floor("joker", proof, values, at, {"share":"joker26"})
    assert run["integral_floor"]["status"] == loss
    assert not run["integral_floor"]["promoted"] and run["selected"] == "live"


def test_changing_future_can_veto_but_cannot_rename_the_proposal(monkeypatch):
    import ui_lr_budget as screen
    rows, proof, values = fixture()
    messages = []
    monkeypatch.setattr(screen.ui, "label", lambda msg: messages.append(msg) or MagicMock())
    proof["validation"].update(before=[0,0], after=[0,0], rows=2)
    for result in (0,5):
        values["joker26"][-1] = result
        data = compare_floor("joker", proof, values, lambda *args: rows, {"share":"joker26"})
        assert data["integral_floor"]["next_key"] == "joker26"
        data.pop("integral_adaptive")
        screen._show_chronological_checks(data)
    assert any("Selector integral optimizat" in s and "5+ 0 → 1" in s for s in messages)
