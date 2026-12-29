from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from loto_enterprise.core import lr_fusion as fusion, lr_fusion_auto as auto
from loto_enterprise.core.lr_extended_slips import history_id
from loto_enterprise.core.lr_simple_auto import simple_label, tickets_for


POOLS = [[2, 3, 10, 11, 16, 20, 21, 24, 25, 27, 37, 40],
         [1, 8, 14, 20, 22, 26, 29, 30, 33, 34, 36, 37]]
SPEC = dict(version=1, code=26, pools=POOLS, share=True)


def test_delay_and_whole_day_choice():
    days = [*range(105), 104, 105]
    first, second = fusion._donors("5/40", 26, POOLS)
    neutral = [4, 5, 6, 7, 9, 12]
    share = [*second[0], 4]
    standard = [*first[0], 4]
    history = [neutral] * 104
    routes = fusion.routes("5/40", 26, days, [*history, share, share, neutral], [POOLS]*107)
    assert routes[:104] == [None]*104
    assert routes[104] == routes[105] and not routes[104]["share"]
    assert routes[106]["share"]
    other = fusion.routes("5/40", 26, days, [*history, standard, standard, standard], [POOLS]*107)
    assert other[:106] == routes[:106]
    assert not other[106]["share"]


@pytest.mark.parametrize("cut", [4, 5])
def test_one_exact_union_can_veto_the_proposal(monkeypatch, cut):
    rows = [(1, 3, 5, 7, 9), (2, 4, 6, 8, 10)]
    monkeypatch.setattr(fusion, "_proposal", lambda old, a, b: [(0, a[0])])
    monkeypatch.setattr(fusion, "covered", lambda game, r, k: 100 - int(r != rows and k == cut))
    assert fusion.combine("5/40", rows, SPEC) == rows


def test_replay_preserves_price_shape_and_coverage():
    order = list(range(1, 41))
    def rows(layout):
        tickets = tickets_for("5/40", order, [], 110, layout)
        assert [len(t) for t in tickets] == [4]*27 + [2]
        return [tuple(z["numbers"]) for ticket in tickets for z in ticket]
    initial = rows("balanced")
    mixed = rows(dict(fusion=SPEC, placement="balanced"))
    assert mixed == fusion.combine("5/40", initial, SPEC)
    assert len(set(mixed)) == 110 and mixed != initial
    for threshold in (4, 5):
        assert fusion.covered("5/40", mixed, threshold) >= fusion.covered("5/40", initial, threshold)
    assert "Fixed Share" in simple_label("fusion:balanced/pairs_55")


@pytest.mark.parametrize("bad", [[], [[0]*12]*2, [[1]*12]*2, [list(range(1, 13))]*2])
def test_reject_invalid_pools(bad):
    with pytest.raises(ValueError):
        fusion.combine("5/40", [(1, 3, 5, 7, 9)], dict(SPEC, pools=bad))


def test_appended_days_are_rebuilt_from_prior_observations_only(monkeypatch):
    x = np.arange(48).reshape(8, 6)
    bounds = np.array([0, 1, 2, 3, 4, 5, 5, 7])
    source = "input.csv", pd.DataFrame(x)
    model = dict(start=2, fitted=5, game="5/40", code=26, methods={},
                 pools=[POOLS]*3, digest=history_id(x, bounds, 5))
    compute = Mock(return_value=tuple(POOLS))
    monkeypatch.setattr(auto, "latest_pair", compute)
    assert auto._pairs(model, source, x[:4], bounds[:4], 2) is None
    assert auto._pairs(model, source, x+1, bounds, 2) is None
    assert auto._pairs(model, source, x, bounds, 3) == [POOLS]*5
    assert [len(call.args[2][1]) for call in compute.call_args_list] == [5, 7, 8]


@pytest.mark.parametrize("after,expected", [([5, 2], False), ([6, 1], False), ([6, 2], True), ([8, 0], False)])
def test_control_gate(after, expected):
    assert auto.improves([6, 1], after, strict=True) is expected
