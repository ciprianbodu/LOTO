from types import SimpleNamespace
from unittest.mock import patch

import pytest

from loto_enterprise.core import lr_fixed_share_649 as fs, lr_fusion
from loto_enterprise.core.lr_simple_auto import simple_label


ROWS = [(1, 4, 7, 10, 13, 16), (2, 5, 8, 11, 14, 17)]
ANCHOR = [3, 6, 9, 12, 15, 18]
SPEC = dict(version=2, rule="close", anchor=ANCHOR)
IDENTITY = list(range(50))


def test_wide_cycles_are_bijective_and_must_span_a_row():
    order = IDENTITY.copy()
    order[1:7] = [2, 3, 4, 5, 6, 1]
    assert fs.wide_order(order) == order
    order[7:9] = [8, 7]
    assert fs.wide_order(order) == IDENTITY
    with pytest.raises(ValueError):
        fs.wide_order([0] * 50)


def test_control_permutation_and_warmup():
    order = IDENTITY.copy()
    order[1], order[3] = 3, 1
    with patch.object(fs, "_assignment", return_value=order):
        assert fs.cyclic_649(ROWS, IDENTITY[1:], ANCHOR, 103) == IDENTITY
        result = fs.cyclic_649(ROWS, IDENTITY[1:], ANCHOR, 104)
    assert result == order
    replacement = [tuple(sorted(result[n] for n in row)) for row in ROWS]
    for k in (4, 5):
        assert fs.covered("6/49", replacement, k) == fs.covered("6/49", ROWS, k)


def test_entire_day_shares_one_projection_and_one_decision():
    days = [*range(105), 104, 105]
    size = fs.resolve_lr_scheme(fs.require_lottery("6/49", "RO").geometry, 50).n
    choices = SimpleNamespace(rankings={"paid_floor": [IDENTITY[1:]] * 108}, rows=lambda key, i: ROWS)
    pairs = [[[], list(range(1, size + 1))] for _ in range(107)]
    data = fs.projections(choices, days, 50, pairs)
    route = fs.route_for(data, [0, "close", False])
    assert route[:104] == [None] * 104
    assert route[104] == route[105] and route[104] is not None
    pairs[-1][1] = list(range(50 - size, 50))
    other = fs.projections(choices, days, 50, pairs)
    assert other[:-1] == data[:-1] and other[-1] != data[-1]
    with pytest.raises(ValueError):
        fs.projections(choices, days, 50, pairs[:-1])
    with pytest.raises(ValueError):
        fs.route_for(data, [2, "close", True])


@pytest.mark.parametrize("threshold", [4, 5])
def test_one_exact_union_lost_cancels_the_exchange(threshold):
    def counts(game, rows, k):
        return 10 if rows == ROWS else (9 if k == threshold else 11)

    with patch.object(fs, "covered", side_effect=counts):
        assert lr_fusion.combine("6/49", ROWS, SPEC) == ROWS


@pytest.mark.parametrize("rule", ["close", "diverse"])
def test_paid_count_legality_and_unique_rows(rule):
    offer = lr_fusion.combine("6/49", ROWS, dict(SPEC, rule=rule))
    assert tuple(ANCHOR) in offer and len(set(offer)) == len(ROWS)
    assert lr_fusion.combine("6/49", offer, SPEC) == offer
    assert "Auto cu Fixed Share" in simple_label(lr_fusion.PREFIX + "fs649:" + fs.TEMPLATE)


def test_bad_proposals_cannot_be_applied():
    for anchor in ([1, 2, 3, 5, 6, 9], [1, 1, 4, 6, 7, 8], [1, 2, 4, 6, 8, 50]):
        with pytest.raises(ValueError):
            fs.insert(ROWS, dict(SPEC, anchor=anchor))
    with pytest.raises(ValueError):
        lr_fusion.combine("5/40", ROWS, SPEC)


def test_window_can_slide_beyond_saved_days_but_cannot_split_a_day():
    import numpy as np
    import pandas as pd
    from loto_enterprise.core import lr_fusion_auto as auto

    x = np.arange(60).reshape(10, 6)
    bounds = np.array([0, 1, 2, 3, 4, 5, 5, 7, 7, 9])
    source = "input.csv", pd.DataFrame(x)
    model = dict(
        start=2,
        fitted=5,
        game="6/49",
        code=50,
        methods={},
        pools=[[[], ANCHOR]] * 3,
        digest=auto.history_id(x, bounds, 5),
    )
    with patch.object(auto, "latest_pair", return_value=([], ANCHOR)) as compute:
        assert auto._pairs(model, source, x, bounds, 8) is None
        assert auto._pairs(model, source, x, bounds, 7) == [[[], ANCHOR]] * 3
        assert [len(call.args[2][1]) for call in compute.call_args_list] == [7, 9, 10]
