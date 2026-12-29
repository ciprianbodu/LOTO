"""Regression tests for matching fitted exchanges to a real WFV portfolio."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from loto_enterprise.core import lr_extended_slips as ext
from loto_enterprise.core.lr_simple_auto import SimpleChoices, SlipReplays, tickets_for
from loto_enterprise.core.lr_simple_mix import encode_rows


def inputs():
    base = tuple(tuple(range(i, i + 6)) for i in range(1, 37, 6))
    alt = (tuple(range(37, 43)), tuple(range(43, 49)), (1, 3, 5, 7, 9, 11))
    moved = alt + base[3:]
    draws = [base[4], base[1], alt[0], base[3], base[4], base[5]]
    key = "balanced/pairs_55"
    name = "orthogonal/consensus"
    exchange = f"0-3@0|{name}|"
    book = SlipReplays(3)
    array = np.array([encode_rows(alt + base[3:]) for _ in draws])
    def hits(rows):
        return np.array([[len(set(draw).intersection(r)) for r in rows] for draw in draws], dtype=np.uint8)
    alt_hits = hits(moved)
    book.add(name, array, alt_hits, alt_hits >= 3, np.zeros_like(alt_hits))
    choices = SimpleChoices(book, 6, {}, {}, 3, None, "6/49", draws=draws, results={},
                            days=np.arange(310, 316))
    choices.rows = lambda k, i=-1: base if k == key else moved
    proof = dict(selected=key, selected_series=hits(base).max(axis=1).tolist(),
                 selected_hits=[5, 5], selected_counts=[100, 10], control_start=3, recent_start=4)
    model = dict(key=key, before=[10, 2], options=[[exchange, [10, 3]]])
    return choices, proof, model


def test_exchange_can_improve_on_older_history_with_equal_short_counts(monkeypatch):
    choices, proof, model = inputs()
    monkeypatch.setattr(ext, "covered", lambda g, r, k: 100 if k == 4 else 10)
    result = ext._assess(choices, proof, model, 310)
    assert result["selected"] == model["options"][0][0] + proof["selected"]
    assert result["reference_series"] == proof["selected_series"]
    assert result["selected_series"] == [6, 3, 6, 6, 6, 6]
    assert result["extended_slip"]["before"] == [15, 7]
    assert result["extended_slip"]["after"] == [15, 8]
    assert "extended_slip" not in proof


@pytest.mark.parametrize("cut", [4, 5])
def test_either_coverage_loss_blocks_exchange(monkeypatch, cut):
    choices, proof, model = inputs()
    monkeypatch.setattr(ext, "covered", lambda g, rows, k: (100 if k == 4 else 10) - int(k == cut))
    result = ext._assess(choices, proof, model, 310)
    assert result["extended_slip"]["status"] == "coverage"
    assert result["selected"] == proof["selected"]


def test_last_quarter_veto_even_when_totals_hold():
    choices, proof, model = inputs()
    # Reverse the two dates so the compensating hit falls outside the recent window.
    choices.draws[1:3] = choices.draws[2:0:-1]
    proof["selected_series"][1:3] = [0, 6]
    choices.book._row_hits["orthogonal/consensus"][[1, 2]] = (
        choices.book._row_hits["orthogonal/consensus"][[2, 1]])
    proof.update(control_start=1, recent_start=2)
    result = ext._assess(choices, proof, model, 310)
    assert result["extended_slip"]["status"] == "history"
    assert result["selected_series"] == proof["selected_series"]


@pytest.mark.parametrize("bad", [
    "0-2@0|orthogonal/consensus|", "0-3@4|orthogonal/consensus|",
    "3-6@6|orthogonal/consensus|", "0-3@0|orthogonal/unknown|",
    "0-3@0|orthogonal/consensus|extra",
])
def test_exchange_requires_one_complete_available_slip(bad):
    choices, _, _ = inputs()
    with pytest.raises(ValueError):
        ext._proposal(choices, bad)


@pytest.mark.parametrize("after", [[9, 3], [11, 2], [62, 3], [11, 12], [10, True]])
def test_bad_fitted_scores_rejected(after):
    choices, proof, model = inputs()
    model["options"][0][1] = after
    with pytest.raises(ValueError):
        ext._assess(choices, proof, model, 310)


def test_wrong_recipe_changed_history_or_overlap_disables_fit(monkeypatch, tmp_path):
    choices, proof, model = inputs()
    x = np.tile(np.arange(1, 7), (316, 1))
    dates = np.arange(316)
    choices.extended_input = (x, dates)
    model["control"] = dict(rows=2, before=[1, 0], after=[1, 0])
    g = dict(end=310, fitted_rows=315, fitted_sha256=ext.history_id(x, dates, 315), models={"6": model})
    file = tmp_path / "policy.json"
    file.write_text(json.dumps(dict(version=2, games={"6/49":g})))
    monkeypatch.setattr(ext, "POLICY", file)
    assess = Mock(return_value={"extended_slip": {}})
    monkeypatch.setattr(ext, "_assess", assess)
    assert ext.compare_extended_slips(choices, proof)["extended_slip"]["control"] == model["control"]
    x[-1, 0] = 9
    assert "extended_slip" in ext.compare_extended_slips(choices, proof)
    x[-2, 0] = 9
    assert ext.compare_extended_slips(choices, proof) is proof
    x[-2, 0] = 1
    choices.extended_input = (x[:314], dates[:314])
    assert ext.compare_extended_slips(choices, proof) is proof
    choices.extended_input = (x, dates)
    changed = dict(proof, selected="other")
    assert ext.compare_extended_slips(choices, changed) is changed
    x[0, 0] = 8
    assert ext.compare_extended_slips(choices, proof) is proof
    x[0, 0] = 1
    dates[2] = 1
    assert ext.compare_extended_slips(choices, proof) is proof
    dates[2] = 2
    choices.days[0] = 309
    assert ext.compare_extended_slips(choices, proof) is proof
    assert assess.call_count == 2


@pytest.mark.parametrize("after", [[2, 1], [4, 0]])
def test_held_out_loss_vetoes_even_a_strong_retrospective_fit(tmp_path, monkeypatch, after):
    choices, proof, model = inputs()
    x = np.tile(np.arange(1, 7), (316, 1))
    dates = np.arange(316)
    choices.extended_input = (x, dates)
    model["control"] = dict(rows=4, before=[3, 1], after=after)
    g = dict(end=310, fitted_rows=316, fitted_sha256=ext.history_id(x, dates, 316), models={"6": model})
    file = tmp_path / "policy.json"
    file.write_text(json.dumps(dict(version=2, games={"6/49": g})))
    monkeypatch.setattr(ext, "POLICY", file)
    result = ext.compare_extended_slips(choices, proof)
    assert result.pop("extended_slip")["status"] == "control"
    assert result == proof


def test_three_outer_slips_materialize_but_four_are_rejected():
    ranks = list(range(1, 50))
    layout = "balanced"
    for i in range(3):
        layout = dict(placement=layout, block=[3*i, 3*i+3], source_offset=0,
                      alternate="orthogonal", ranking=ranks[i+1:]+ranks[:i+1])
    out = tickets_for("6/49", ranks, [], 12, layout)
    assert len({tuple(v["numbers"]) for ticket in out for v in ticket}) == 12
    with pytest.raises(ValueError):
        tickets_for("6/49", ranks, [], 12, dict(layout, placement=layout))
