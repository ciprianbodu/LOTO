"""Day-level non-anticipation and real ticket checks for the combined gate."""
from unittest.mock import MagicMock

import pytest

from loto_enterprise.core.lr_integral_adaptive import combined_test, compare_combined
from loto_enterprise.core.lr_joint_selection import covered


def test_duplicate_dates_are_one_decision_and_next_choice_uses_completed_days():
    days = [0, 0, 1, 2, 2, 4, 5]
    streams = ([4, 4, 0, 5, 0, 0, 1], [1, 1, 5, 5, 5, 4, 4], [4, 5, 0, 5, 5, 4, 0])
    full = combined_test(days, *streams)
    assert full["choice"][:3] == [1, 1, 2]
    assert full["adaptive_choice"][:3] == [0, 0, 2]
    for i, d in enumerate(days):
        if i and d != days[i-1]:
            prefix = combined_test(days[:i], *(seq[:i] for seq in streams))
            assert prefix["next_choice"] == full["choice"][i]
            assert prefix["next_adaptive"] == full["adaptive_choice"][i]
            assert prefix["steady"]["next_choice"] == full["steady"]["choice"][i]
        for rule in (full, full["steady"]):
            if i and d == days[i-1]:
                assert rule["choice"][i] == rule["choice"][i-1]
            assert rule["selected_series"][i] == streams[rule["choice"][i]][i]
    for n in range(1, len(days)+1):
        changed = combined_test(days, *(seq[:n-1]+[6]*(len(days)-n+1) for seq in streams))
        for field in ("choice", "adaptive_choice"):
            assert changed[field][:n] == full[field][:n]
        assert changed["steady"]["choice"][:n] == full["steady"]["choice"][:n]


def test_two_rules_differ_after_one_isolated_disagreement():
    result = combined_test([0, 1, 2], [4, 4, 0], [1, 0, 5], [0, 0, 0])
    assert result["choice"] == [1, 0, 0]
    assert result["steady"]["choice"] == [1, 1, 0]
    assert result["adaptive_hits"] == result["before"] == [2, 0]
    assert result["whole_hits"] == [1, 1]


@pytest.mark.parametrize("dates,values", [
    ([], []), ([1], []), ([1], [True]), ([2], [-1]), ([1], [7]), ([1], [0.2]), ([2, 1], [0, 1])
])
def test_bad_streams_fail_closed(dates, values):
    with pytest.raises(ValueError):
        combined_test(dates, [0]*len(dates), values, [0]*len(dates))


def example():
    paid = [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)]
    counts = [covered("joker", paid, k) for k in (4, 5)]
    def test(name, seq):
        return dict(calibration=dict(selected=name, evaluated=6), selected_series=seq,
                    previous_series=[0, 4], before=[1, 0], after=[1, 1], rows=2)
    proof = dict(selected="installed", selected_series=[4, 0, 0, 0, 0, 0, 0, 4],
                 selected_counts=counts, selected_hits=[2, 0], control_start=4, recent_start=6,
                 evaluated=8, previous_validation=test("baseline", [0, 4]), chronological={},
                 validation=test("whole", [5, 0]), residual_test=dict(validation=test("bayes", [0, 0])))
    candidates = dict(whole=[4, 0, 0, 0, 0, 0, 5, 0], bayes=[0]*8)
    return proof, candidates, paid


def test_upgrade_routes_next_key_and_preserves_original_validation():
    proof, candidates, paid = example()
    out = compare_combined("joker", proof, range(8), candidates, lambda k, i: paid)
    assert out["integral_adaptive"]["promoted"] and out["selected"] == "whole"
    assert out["selected_series"] == candidates["whole"]
    assert out["selected_hits"] == [2, 1]
    assert proof["selected"] == "installed" and "integral_adaptive" not in proof
    assert out["validation"] == proof["validation"]


@pytest.mark.parametrize("loss", ["history", "coverage", "control"])
def test_no_trade_off_against_old_auto(loss):
    proof, candidates, paid = example()
    if loss == "coverage":
        paid.pop()
    elif loss == "history":
        candidates["whole"][0] = 0
    else:
        proof["validation"]["selected_series"][0] = candidates["whole"][6] = 4
    out = compare_combined("joker", proof, range(8), candidates, lambda k, i: paid)
    assert out["integral_adaptive"]["status"] == loss
    assert out["selected"] == "installed"
    assert out["selected_series"] == proof["selected_series"]


def test_consistency_and_no_partial_day():
    proof, candidates, paid = example()
    with pytest.raises(ValueError):
        compare_combined("joker", proof, [0,1,2,3,4,5,5,6], candidates, lambda k, i: paid)
    candidates["whole"][6] = 4
    with pytest.raises(ValueError):
        compare_combined("joker", proof, range(8), candidates, lambda k, i: paid)


def test_integral_nomination_survives_other_promotions_and_ui_shows_both_rules(monkeypatch):
    import ui_lr_budget as screen
    proof, candidates, paid = example()
    proof["chronological"]["original_test"] = proof["validation"]
    proof["validation"] = dict(other=True)
    out = compare_combined("joker", proof, range(8), candidates, lambda k, i: paid)
    messages = []
    monkeypatch.setattr(screen.ui, "label", lambda msg: messages.append(msg) or MagicMock())
    screen._show_chronological_checks(out)
    assert any("Selecție zilnică adaptivă" in s for s in messages)
    assert sum("Integral + adaptiv" in s for s in messages) == 2
