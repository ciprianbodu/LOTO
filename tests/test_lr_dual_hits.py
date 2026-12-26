"""Verify the comparison floor, complete slips and strictly earlier-day rankings."""
from math import ceil

import numpy as np
import pytest

from loto_enterprise.core.lr_dual_hits import day_split, dual_winner, promotion_check
from loto_enterprise.core.lr_pattern_auto import _daily_rankings, RANKING_NAMES
from loto_enterprise.core.lr_simple_auto import simple_scores, stats, tickets_for
from loto_enterprise.core.lr_simple_mix import SlipReplays, candidate_cuts, mixed_rows, primary_for


def grade(four, five, three=15):
    return dict(ticket_4plus=four, ticket_5plus=five, ticket_3plus=three, ticket_6plus=0)


def test_five_may_only_improve_above_the_old_four_floor():
    scores = dict(old=grade(8, 1), loss=grade(7, 5), tied=grade(8, 3), more=grade(10, 2))
    assert dual_winner(scores, ["old"]) == ("tied", "old")
    assert dual_winner(scores, ["old"], other_floor=9) == ("more", "old")
    assert dual_winner(scores, ["old"], other_floor=12) == ("tied", "old")
    assert dual_winner(scores, ["old", "more"]) == ("more", "more")
    assert dual_winner({"a":grade(4, 1), "b":grade(4, 1, 7)}, ["a"], preferred={"b"}) == ("b", "a")
    with pytest.raises(ValueError):
        dual_winner(scores, [])


def test_new_rankings_never_consume_the_test_day_or_its_second_draw():
    rng = np.random.default_rng(42)
    data = np.array([rng.choice(40, 6, replace=False) + 1 for _ in range(121)])
    bounds = np.arange(len(data))
    bounds[30] = 29
    bounds[112] = 111
    before = _daily_rankings(data, 40, bounds, 111)
    assert len(before) == 10 and set(before) == set(RANKING_NAMES)
    changed = data.copy()
    changed[111:] = 41 - changed[111:]
    after = _daily_rankings(changed, 40, bounds, 111)
    prefix = _daily_rankings(data[:111], 40, bounds[:111], 110)
    for k in before:
        assert list(before[k][0]) == list(before[k][1]) == list(after[k][0]) == list(after[k][1])
        assert list(before[k][0]) == list(prefix[k][-1])
        assert all(sorted(row) == list(range(1, 41)) for row in before[k])


def test_veto_protects_both_counts_and_freezes_choices_before_following_draws():
    assert day_split([1, 1, 2, 3, 3, 4]) == 3
    old = (True, False, [4, 3, 3, 5, 4, 0])
    for tail, allowed in [([5,4,0], True), ([5,3,3], False), ([4,4,4], False), ([5,4,-1], False)]:
        rows = dict(prior=old, better=(False, False, [5,4,0] + tail),
                    incomplete=(False, False, [5,5,-1,5,5,5]))
        guard = promotion_check(rows, 3)
        assert guard["previous"] == "prior" and guard["candidate"] == "better"
        assert guard["accepted"] is allowed
    assert not promotion_check(rows, 0)["accepted"]


def test_primary_is_frozen_from_the_original_rankings():
    scores = {"balanced/a": grade(5, 0), "focused/b": grade(6, 0),
              "transversal/b": grade(8, 2), "balanced/c": grade(7, 1)}
    assert primary_for(scores, {"a", "b"}) == "focused/b"
    first = ((1, 2), (3, 4), (5, 6))
    assert mixed_rows(first, ((1, 2),), 2) == first
    assert mixed_rows(first, ((2, 4),), 2) == first[:2] + ((2, 4),)


@pytest.mark.parametrize("game,maximum,zones,width", [("6/49",49,3,6), ("5/40",40,4,6), ("joker",45,2,5)])
def test_mixed_scores_match_physical_tickets_including_draw_specific_duplicates(game, maximum, zones, width):
    rng = np.random.default_rng(42)
    n = 29
    ranks = [list(map(int, rng.permutation(maximum)+1)) for _ in range(21)]
    others = [r if i % 2 == 0 else list(reversed(r)) for i,r in enumerate(ranks)]
    draws = [r[:width] for r in ranks]
    bonus = [((3, 7), j) if game=="joker" else ((), None) for j in range(len(draws))]
    book = SlipReplays(zones)
    for key, arr in [("balanced/a", ranks), ("balanced/b", others)]:
        simple_scores(game, arr, draws, bonus, n, "balanced", replays=book, key=key)
    computed = book.compare(n, "balanced/a")
    for cut in candidate_cuts(n, zones):
        key = f"balanced/a+balanced/b@{cut}"
        hits, extra = [], []
        for i, draw in enumerate(draws):
            slips = tickets_for(game, ranks[i], bonus[i][0], n, dict(mix=key, second_ranking=others[i]))
            assert len(slips) == ceil(n / zones)
            rows = [z for slip in slips for z in slip]
            assert len({tuple(z["numbers"]) for z in rows}) == n
            if not i % 2:
                assert slips == tickets_for(game, ranks[i], bonus[i][0], n, "balanced")
            hits.append([len(set(draw).intersection(z["numbers"])) for z in rows])
            extra.append([game=="joker" and z["joker"]==bonus[i][1] for z in rows])
        h, j = np.asarray(hits), np.asarray(extra)
        prizes = (h >= (4 if game=="5/40" else 3)) | ((h >= 1) & j)
        assert computed[key] == stats(h, prizes, j)
    with pytest.raises(ValueError):
        tickets_for(game, ranks[0], bonus[0][0], n, dict(mix="balanced/a+balanced/b@1", second_ranking=ranks[1]))
