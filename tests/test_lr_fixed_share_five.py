import numpy as np
import pytest
from loto_enterprise.core import lr_fixed_share_five as five, lr_fixed_share_joker as joker
from loto_enterprise.core.lr_fusion import combine, _masks
from loto_enterprise.core.lr_joint_selection import covered

LINES = [(1, 4, 7, 10, 13), (1, 4, 7, 10, 15), (10, 15, 19, 25, 31), (2, 5, 11, 16, 19)]
DONOR = [3, 6, 9, 12, 15]


@pytest.mark.parametrize("i", range(len(LINES)))
def test_exclusive_counts_equal_exact_union_differences(i):
    others = LINES[:i] + LINES[i + 1 :]
    result = five._exclusive(_masks(LINES)[i], _masks(others))
    assert result == tuple(covered("5/40", LINES, k) - covered("5/40", others, k) for k in (4, 5))


@pytest.mark.parametrize("rule", ["close", "diverse"])
def test_one_or_two_transfers_protect_both_thresholds(rule):
    item = dict(rule=rule, anchor=DONOR)
    spec = dict(version=3, edits=[item, dict(rule=rule, anchor=[4, 8, 12, 16, 20])])
    rows = combine("5/40", LINES, spec)
    assert rows != LINES and len(set(rows)) == len(LINES)
    assert all(covered("5/40", rows, k) >= covered("5/40", LINES, k) for k in (4, 5))
    assert five.transfer("5/40", LINES, dict(item, anchor=list(LINES[0]))) == LINES
    with pytest.raises(ValueError):
        combine("joker", LINES, spec)
    with pytest.raises(ValueError):
        combine("5/40", LINES, dict(version=3, edits=[item] * 3))


@pytest.mark.parametrize("bad", [[1, 2, 3, 7, 9], [1, 2, 5, 5, 8], [1, 2, 4, 5, 41], [1, 2, 5, 7, True]])
def test_invalid_five_number_line(bad):
    with pytest.raises(ValueError):
        five.transfer("5/40", LINES, dict(anchor=bad, rule="close"))


def test_cycle_filter_and_two_slots():
    assert five._cycles([0, 2, 1, 3, 5, 6, 4]) == 2
    entry = ([tuple(DONOR), LINES[0]], 2)
    result = five.route_for([None, entry], [[0, "close"], [1, "diverse"]])
    assert result[0] is None and result[1]["edits"][0]["anchor"] == DONOR
    with pytest.raises(ValueError):
        five.route_for([entry], [[0, "close"], [0, "diverse"]])


def test_joker_whole_days_warmup_and_changed_future():
    days = [*range(105), 104, 105]
    orders = [list(range(1, 46)) for _ in range(len(days) + 1)]
    entry = dict(fit=[0, 0, "always"], shares=[[14, 19, 22, 26, 32] for _ in range(107)])
    first = joker.replay(orders, days, 5, entry)
    assert first[:104] == orders[:104]
    assert first[104] == first[105] and first[104] != orders[104]
    assert sorted(first[-1]) == list(range(1, 46))
    entry["shares"][-1][0] = 15
    later = joker.replay(orders, days, 5, entry)
    assert first[:-1] == later[:-1] and first[-1] != later[-1]
    entry["shares"][-1][0] = 19
    with pytest.raises(ValueError):
        joker.replay(orders, days, 5, entry)


def test_quartile_uses_only_previous_distinct_days():
    old = np.tile([1, 4, 7, 10, 13], (108, 1))
    share = old.copy()
    share[:, 0] = np.arange(108) % 3 + 1
    index = np.r_[np.arange(105), 104, 105, 106]
    share[105] = share[104]
    flag = joker._filter(old, share, index, 0, 0, "recent_support")
    assert not flag[:104].any() and flag[104] == flag[105]
    unique = np.r_[True, index[1:] != index[:-1]]
    gaps = np.abs(old[:, 0] - share[:, 0])
    for i in range(104, len(old)):
        prior = gaps[unique & (index < index[i])][-104:]
        assert flag[i] == (gaps[i] > np.quantile(prior, 0.25))
    with pytest.raises(ValueError):
        joker._filter(old, share, index, 0, 0, "unknown")
