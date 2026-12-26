"""The previous Auto choice is the floor even when the new class wins on 5+."""

import numpy as np
import pytest

from covering.lr_orthogonal import supports_orthogonal
from loto_enterprise.core.lr_joint_selection import covered
from loto_enterprise.core.lr_simple_auto import SimpleChoices, tickets_for, simple_scores
from loto_enterprise.core.lr_simple_mix import SlipReplays


@pytest.mark.parametrize("game,maximum,limit,zones", [
    ("6/49", 49, 130, 3), ("5/40", 40, 918, 4), ("joker", 45, 115, 2)
])
def test_mixed_orthogonal_slips_reconstruct_at_every_prefix(game, maximum, limit, zones):
    assert supports_orthogonal(game, limit)
    assert not supports_orthogonal(game, limit + 1)
    n = zones * 5 + 1
    book = SlipReplays(zones)
    rng = np.random.default_rng(349)
    methods = ["online", "pairs_55", "online_pairs", "online_patterns", "online_bayes"]
    rankings = {name: (rng.random((9, maximum)).argsort(axis=1) + 1).tolist() for name in methods}
    picks = 5 if game == "joker" else 6
    draws = (rng.random((8, maximum)).argsort(axis=1)[:, :picks] + 1).tolist()
    bonus = [([8, 1], 8)] * 8
    for name in methods:
        layout = "balanced" if name == "pairs_55" else "orthogonal"
        simple_scores(game, rankings[name], draws, bonus, n, layout, key=layout + "/" + name, replays=book)
    choices = SimpleChoices(book, n, rankings, {}, 4, None, game)
    mix = f"orthogonal/online+balanced/pairs_55@{zones}"
    key = mix
    for i, method in enumerate(methods[2:]):
        key = f"{i*zones}-{(i+1)*zones}|orthogonal/{method}|{key}"
    for day in range(len(draws) + 1):
        placement = dict(mix=mix, second_ranking=rankings["pairs_55"][day])
        for i, method in enumerate(methods[2:]):
            placement = dict(block=[i*zones, (i+1)*zones], placement=placement,
                             alternate="orthogonal", ranking=rankings[method][day])
        slips = tickets_for(game, rankings["online"][day], [8, 1], n, placement)
        actual = [tuple(z["numbers"]) for slip in slips for z in slip]
        assert tuple(actual) == tuple(choices.rows(key, day))
        assert len(set(actual)) == n
        if day < len(draws):
            peak = max(len(set(row).intersection(draws[day])) for row in choices.rows(mix, day))
            assert peak == book.replay(n, mix)[day]
    with pytest.raises(ValueError):
        tickets_for(game, rankings["online"][0], [8, 1], n,
                    dict(block=[0, zones], placement=placement, alternate="orthogonal", ranking=rankings["online"][0]))


@pytest.mark.parametrize("control_loss", [True, False])
def test_hybrid_control_can_veto_an_apparent_full_history_improvement(control_loss):
    # The prefix winner and the full-history winner can be different. The veto
    # applies to the whole policy. It must not choose a runner-up on test days.
    book = SlipReplays(3)
    old = "balanced/frequency_100"
    new = "balanced/online"
    other = "balanced/online_pairs"
    raw = {old: [4, 0, 0, 0, 0, 0, 4, 0],
           new: [5, 5, 0, 0, 0, 0, 0 if control_loss else 4, 0],
           other: [5, 0, 0, 0, 0, 0, 5, 5]}
    order = list(range(1, 50))
    rankings = {key.split("/")[1]: [order] * 9 for key in raw}
    for key, values in raw.items():
        grades = np.asarray(values, dtype=np.uint8)[:, None]
        book.add(key, np.ones_like(grades, dtype=np.int64), grades, grades >= 3, grades == 0)
    choices = SimpleChoices(book, 1, rankings, {}, 4, None, "6/49", recent=6, inner=5)
    counts = [covered("6/49", choices.rows(old), k) for k in (4, 5)]
    cal = dict(selected=old, selected_counts=counts, selected_hits=[1, 0])
    proof = dict(selected=old, selected_counts=counts, selected_hits=[2, 0],
                 discovery={}, validation=dict(calibration=cal))
    result = choices._compare(proof, {}, {}, {new, other})
    assert result["validation"]["calibration"]["selected"] == new
    assert result["validation"]["accepted"] is not control_loss
    assert result["proposed"] == other
    assert result["selected"] == (old if control_loss else other)
    assert result["selected_series"] == raw[result["selected"]]
    assert result["validation"]["selected_series"] == raw[new][-2:]
