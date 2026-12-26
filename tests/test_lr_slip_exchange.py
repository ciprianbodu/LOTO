"""Independent per-row oracle for cross-position whole-slip substitutions."""

from types import SimpleNamespace

import numpy as np
import pytest

from loto_enterprise.core.lr_simple_auto import SimpleChoices, simple_label, tickets_for
from loto_enterprise.core.lr_simple_mix import SlipReplays
from loto_enterprise.core.lr_slip_exchange import (_placements, decode_exchange, exchange_rows,
                                                   optimize_slips)


@pytest.mark.parametrize("width,n", [(2, 9), (3, 12), (4, 17), (4, 918)])
def test_every_destination_and_duplicate_rollback(width, n):
    rng = np.random.default_rng(755)
    size = 9
    pool = np.arange(2 * n)
    codes = np.array([rng.choice(pool, n, replace=False) for _ in range(size)])
    alt = np.array([rng.choice(pool, width, replace=False) for _ in range(size)])
    alt[0] = codes[0, :width]  # acceptable only if the first slip leaves
    alt[1, :2] = codes[1, [0, width]]
    values = rng.integers(0, 6, (size, len(pool)), dtype=np.uint8)
    scores = np.take_along_axis(values, codes, axis=1)
    evaluate = _placements(codes, scores, width, scores.max(axis=1))
    ids = alt + (np.arange(size, dtype=np.int64) << 36)[:, None]
    result = evaluate(ids, np.take_along_axis(values, alt, axis=1))
    for j in range(n // width):
        start = j * width
        for day in range(size):
            base = codes[day].tolist()
            trial = base[:start] + alt[day].tolist() + base[start+width:]
            if len(set(trial)) != n:
                trial = base
            assert result[j, day] == values[day, trial].max()
            assert exchange_rows(base, alt[day].tolist(), start, start+width, 0) == trial


def test_materialized_fourth_block_reproduces_the_replay():
    rng = np.random.default_rng(512)
    rankings = {name: [(rng.permutation(49)+1).tolist()] for name in
                ("online", "online_patterns", "pairs_55", "online_pairs", "online_multiscale")}
    base = "balanced/online"
    layout = "balanced"
    for j, method in enumerate(list(rankings)[1:]):
        bounds = [j*3, j*3+3]
        spec = f"{bounds[0]}-{bounds[1]}"
        layout = dict(placement=layout, block=bounds, ranking=rankings[method][0], alternate="orthogonal")
        if j == 3:
            layout["source_offset"] = 3
            spec += "@3"
        base = f"{spec}|orthogonal/{method}|{base}"
    choices = SimpleChoices(SlipReplays(3), 14, rankings, {}, 2, None, "6/49")
    assert decode_exchange(base)[-1] == 3
    assert "4–6" in simple_label(base)
    slips = tickets_for("6/49", rankings["online"][0], [], 14, layout)
    assert [len(s) for s in slips] == [3, 3, 3, 3, 2]
    assert [tuple(z["numbers"]) for s in slips for z in s] == list(choices.rows(base))
    for offset in (-3, 1, 12, 4.0, False, None):
        with pytest.raises(ValueError):
            tickets_for("6/49", rankings["online"][0], [], 14, dict(layout, source_offset=offset))


def test_bad_baseline_and_short_history():
    scores = np.array([[2, 4, 5, 0]], dtype=np.uint8)
    with pytest.raises(ValueError):
        _placements(np.array([[1, 2, 3, 4]]), scores, 2, np.array([4]))
    proof = dict(hybrid={"balanced/online": [0, 0]}, validation=None)
    assert optimize_slips(SimpleNamespace(), proof) is proof
