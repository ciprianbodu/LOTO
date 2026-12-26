from math import comb

import numpy as np
import pytest

from loto_enterprise.core.lr_joint_selection import JointSelection, covered
from loto_enterprise.core.lr_simple_auto import four_plus_coverage, simple_scores, tickets_for, stats
from loto_enterprise.core.lr_simple_mix import SlipReplays, whole_cuts


@pytest.mark.parametrize("game,n,p,d", [("6/49", 49, 6, 6), ("5/40", 40, 5, 6), ("joker", 45, 5, 5)])
def test_exact_union_counts_shared_rows_and_a_sixth_ball(game, n, p, d):
    a = tuple(range(1, p + 1))
    b = (*a[:-1], p + 1)
    rows = [a, b, a]
    assert covered(game, rows, 4) == four_plus_coverage(game, rows)[0]
    single = sum(comb(p, i) * comb(n - p, d - i) for i in range(5, p + 1))
    overlap = 1 if game == "5/40" else 0
    if game == "6/49":
        # Five shared balls plus any other, or four shared balls plus both others.
        overlap = n - 5 + 5
    assert covered(game, rows, 5) == 2 * single - overlap
    with pytest.raises(ValueError):
        covered(game, [a[:-1]], 5)


def test_histories_and_exact_counts_are_separate_floors(monkeypatch):
    from loto_enterprise.core import lr_joint_selection as joint
    counts = dict(lose4=(99, 14), lose5=(120, 9), good=(100, 11), superior=(101, 12))
    monkeypatch.setattr(joint, "covered", lambda game, name, k: counts[name][k-4])
    race = JointSelection("5/40", "old", [4, 4, 0, 5], (100, 10), 2)
    trials = dict(incomplete=[5, 5, -1, 5], short=[5, 5, 5], tail=[5, 5, 4, 4],
                  fewer=[5, 0, 5, 0], lose4=[5, 5, 5, 5], lose5=[5, 5, 4, 5],
                  good=[5, 4, 0, 5], superior=[4, 5, 0, 5])
    assert race.choose(trials.items(), lambda key: key) == "superior"
    assert race.evidence()["selected_counts"] == [101, 12]
    assert race.evidence()["selected_hits"] == [3, 2]


@pytest.mark.parametrize("game,maximum,pick,zones,n", [("joker",45,5,2,13), ("5/40",40,6,4,91), ("6/49",49,6,3,32)])
def test_frozen_contest_and_exact_reconstruction(game, maximum, pick, zones, n):
    rng = np.random.default_rng(451)
    draws = [list(range(1, pick+1))] * 8
    bonus = [([8, 6], 6)] * 8
    book = SlipReplays(zones)
    ranks = {}
    for layout in ("balanced", "focused", "transversal"):
        key = layout + "/frequency_100"
        ranks[layout] = [rng.permutation(maximum)+1 for _ in draws]
        simple_scores(game, ranks[layout], draws, bonus, n, layout, replays=book, key=key)
    for cut in whole_cuts(n, zones):
        key = f"transversal/frequency_100+balanced/frequency_100@{cut}"
        actual = []
        for i, draw in enumerate(draws):
            slips = tickets_for(game, ranks["transversal"][i], [8, 6], n,
                                dict(mix=key, second_ranking=ranks["balanced"][i]))
            assert len(slips) == (n+zones-1)//zones
            rows = [q for slip in slips for q in slip]
            assert len({tuple(q["numbers"]) for q in rows}) == n
            actual.append([len(set(q["numbers"]).intersection(draw)) for q in rows])
        hits = np.asarray(actual)
        extra = np.zeros_like(hits, dtype=bool)
        if game == "joker":
            extra[:, 1::2] = True
        prizes = hits >= 4 if game == "5/40" else (hits >= 3) | ((hits >= 1) & extra)
        assert np.array_equal(book.replay(n, key), hits.max(axis=1))
        assert stats(hits, prizes, extra) == book.replay(n, key, score=True)
    frozen = dict(book.challenge(n, {"frequency_100"}, stop=4))
    assert all(len(v) == 4 for v in frozen.values())
    assert key in frozen


def test_recent_decline_cannot_be_hidden_by_earlier_wins():
    old = [0, 0, 0, 0, 0, 4, 5, 0]
    challenger = [4, 4, 4, 4, 5, 5, 0, 0]
    race = JointSelection("5/40", "old", old, (100, 10), 4, recent=6)
    assert race.choose([("earlier", challenger)], lambda _: pytest.fail("ineligible")) == "old"
    assert race.evidence()["recent_start"] == 6
    assert race.evidence()["checked"] == 0
    with pytest.raises(ValueError):
        JointSelection("5/40", "old", old, (100, 10), 4, recent=8)


@pytest.mark.parametrize("before,after,ok", [
    ([4, 5], [5, 5], True), ([4, 5], [4, 4], False),
    ([4, 4], [5, 3], False), ([4, 5], [4, -1], False),
])
def test_last_block_is_only_a_veto(before, after, ok):
    from loto_enterprise.core.lr_joint_selection import validation_result
    race = JointSelection("joker", "old", [4, 4, 4, 4], (1, 0), 2)
    race.choose([("best", [5, 5, 5, 5])], lambda _: [(1, 2, 3, 4, 5)])
    assert race.selected == "best"
    assert race.activate(validation_result({}, before, after)) == ("best" if ok else "old")
    assert race.evidence()["selected_hits"] == ([4, 4] if ok else [4, 0])
