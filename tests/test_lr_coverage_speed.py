from itertools import combinations
from math import comb
from random import Random
from types import SimpleNamespace

import pytest

from covering.lr_schemes import complete_lr_schemes, scheme_numerators
from loto_enterprise.core import lr_joint_selection as joint


@pytest.mark.parametrize(
    "game,pick,draw", [("6/49", 6, 6), ("5/40", 5, 6), ("joker", 5, 5)]
)
def test_extension_collisions_match_every_draw_on_small_board(monkeypatch, game, pick, draw):
    """Count directly, including draws shared by several different four-subsets."""
    board = range(1, 13)
    lot = SimpleNamespace(max_n=len(board), pick_n=pick, draw_n=draw)
    monkeypatch.setattr(joint, "require_lottery", lambda game, country: lot)
    draws = list(map(set, combinations(board, draw)))
    rng = Random(501)
    for count in (1, 2, 5, 9, 25):
        rows = [rng.sample(board, pick) for _ in range(count)]
        hits = [
            max(len(numbers.intersection(row)) for row in rows) for numbers in draws
        ]
        rows.extend([rows[0], rows[0][::-1]])
        for threshold in (4, 5):
            expected = sum(hit >= threshold for hit in hits)
            assert joint.covered(game, rows, threshold) == expected
            assert joint.covered(game, rows[::-1], threshold) == expected


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
def test_dense_ticket_at_high_ball_numbers_matches_closed_form(game):
    lot = joint.require_lottery(game, "RO")
    pool = range(lot.max_n - 12, lot.max_n + 1)
    rows = list(combinations(pool, lot.pick_n))
    # Every draw hitting the pool at least k times contains a qualifying subset.
    for k in (4, 5):
        expected = sum(
            comb(len(pool), h) * comb(lot.max_n - len(pool), lot.draw_n - h)
            for h in range(k, lot.draw_n + 1)
        )
        assert joint.covered(game, rows, k) == expected


@pytest.mark.parametrize("game", ["6/49", "5/40", "joker"])
def test_all_reduced_tickets_match_official_position_profiles(game):
    for scheme in complete_lr_schemes(game):
        counts = scheme_numerators(scheme)
        for k in (4, 5):
            actual = joint.covered(game, scheme.variants, k)
            assert actual == counts[k], (scheme.code, k)
