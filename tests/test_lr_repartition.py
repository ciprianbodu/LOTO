"""Cross-check accelerated 5+ selection against actual paid zones."""
from collections import Counter

import numpy as np
import pytest

from covering.lr_repartition import repartition
from covering.lr_simple_rows import simple_rows, _valid
from loto_enterprise.core.lr_simple_auto import SimpleChoices, simple_scores, tickets_for
from loto_enterprise.core.lr_simple_mix import SlipReplays, decode_block
from loto_enterprise.core.lr_joint_selection import covered


@pytest.mark.parametrize("game,maximum,pick,zones,n", [
    ("5/40", 40, 6, 4, 97), ("joker", 45, 5, 2, 45), ("6/49", 49, 6, 3, 73)])
def test_block_and_swap_replay(game, maximum, pick, zones, n):
    rng = np.random.default_rng(763)
    draws = [list(range(1, pick+1)) for _ in range(12)]
    bonus = [([8, 6], 6)] * len(draws)
    book = SlipReplays(zones)
    ranks = {}
    for layout, name in (("balanced", "frequency_100"), ("focused", "pairs_55"), ("transversal", "pairs_100")):
        ranks[name] = [(rng.permutation(maximum)+1).tolist() for _ in draws]
        simple_scores(game, ranks[name], draws, bonus, n, layout, replays=book, key=layout + "/" + name)
    choices = SimpleChoices(book,n,ranks,{},6,None,game,9,7,{},draws,bonus,{})
    key = f"balanced/frequency_100+focused/pairs_55@{zones*7}"
    parent = lambda i: dict(mix=key, second_ranking=ranks["pairs_55"][i])
    for stop in (9, None):
        for label, series in book.blocks_for(n, key, stop):
            a, b, other, original = decode_block(label)
            assert original == key
            method, rank = other.split("/")
            for i in [0,len(series)-1]:
                placed = dict(placement=parent(i),block=[a,b],ranking=ranks[rank][i],alternate=method)
                slips = tickets_for(game,ranks["frequency_100"][i],[8,6],n,placed)
                rows = tuple(tuple(z["numbers"]) for slip in slips for z in slip)
                assert rows == choices.rows(label, i)
                assert len(set(rows)) == n
                assert max(len(set(row).intersection(draws[i])) for row in rows) == series[i]
    for reverse in [False, True]:
        old = choices.rows(key, 0)
        new = repartition(old, zones, reverse=reverse)
        assert len(new) == len(set(new)) == n
        assert all(_valid(row) and len(set(row)) == len(row) for row in new)
        for start in range(0,n,zones):
            assert Counter(x for row in old[start:start+zones] for x in row) == Counter(
                x for row in new[start:start+zones] for x in row)
        name = ("reverse:" if reverse else "swap:") + key
        actual = choices._refined(name)
        for i in range(len(draws)):
            replay = choices.rows(name,i)
            assert actual[i] == max(len(set(row).intersection(draws[i])) for row in replay)


def test_swapping_zones_recovers_coverage_without_adding_rows():
    rows = simple_rows("5/40", list(range(1,41)), 129, layout="focused")
    upgraded = repartition(rows, 4)
    for k in (4,5):
        assert covered("5/40",upgraded,k) > covered("5/40",rows,k)


def test_split_must_be_a_whole_ticket():
    ranking = list(range(1,41))
    bad = dict(block=[2,18], placement="balanced", ranking=ranking, alternate="focused")
    with pytest.raises(ValueError):
        tickets_for("5/40",ranking,[],40,bad)
