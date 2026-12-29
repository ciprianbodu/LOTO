"""Mix two reduced-scheme projections into a fixed number of paid simple lines."""
from collections import deque
from functools import lru_cache
from itertools import groupby, product
from math import comb

import numpy as np

from covering.lr_schemes import scheme_tickets
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_joint_selection import covered

WINDOW = 104
PREFIX = "fusion:"


@lru_cache(maxsize=2)
def _penalty(pick):
    """Count simultaneous successes of two rows with a given intersection."""
    maximum = {6: 49, 5: 40}[pick]

    def common(shared, k):
        total = 0
        sides = range(pick - shared + 1)
        for inside, a, b in product(range(shared + 1), sides, sides):
            rest = 6 - inside - a - b
            if inside + min(a, b) >= k and rest >= 0:
                total += (comb(shared, inside) * comb(pick - shared, a)
                          * comb(pick - shared, b) * comb(maximum - 2*pick + shared, rest))
        return total

    # Heuristic priority for 5+. Both unions are checked exactly afterwards.
    return np.array([common(s, 4) + common(s, 5)*100000 for s in range(pick + 1)], dtype=np.int64)


def _masks(rows):
    return np.left_shift(np.int64(1), np.asarray(rows, dtype=np.int64)).sum(axis=1)


def _proposal(auto, first, second):
    known = set(auto)
    donors = list(dict.fromkeys(r for batch in (first, second) for r in batch if r not in known))
    if not donors:
        return []
    source, extra = _masks(auto), _masks(donors)
    weight = _penalty(len(auto[0]))

    def losses(a, b):
        return weight[np.bitwise_count(a[:, None] & b)]

    inside = losses(source, source)
    np.fill_diagonal(inside, 0)
    cost = inside.sum(axis=1)
    cross = losses(extra, source)
    donor_cost = cross.sum(axis=1)
    changes = []
    for _ in range(min(len(extra), max(1, len(auto) // 8))):
        worst = int(cost.argmax())
        marginal = donor_cost - cross[:, worst]
        take = int(marginal.argmin())
        if marginal[take] > cost[worst]:
            break
        changes.append((worst, donors[take]))
        cost += cross[take] - inside[worst]
        cost[worst] = -10**15
        donor_cost += weight[np.bitwise_count(extra & extra[take])] - cross[:, worst]
        donor_cost[take] = 10**15
    return changes


def _donors(game, code, pools):
    if game not in ("6/49", "5/40") or type(code) is not int or len(pools) != 2:
        raise ValueError("Sunt necesare cele două selecții directe pentru același cod.")
    lot = require_lottery(game, "RO")
    scheme = resolve_lr_scheme(lot.geometry, code)
    for pool in pools:
        if (len(pool) != scheme.n or any(type(v) is not int or not 1 <= v <= lot.max_n for v in pool)
                or sorted(set(pool)) != list(pool) or any(b-a <= 2 for a, b in zip(pool, pool[2:]))):
            raise ValueError("Selecție directă nevalidă pentru schema redusă.")
    return [list(map(tuple, scheme_tickets(scheme, pool))) for pool in pools]


def combine(game, rows, spec):
    """The selected rows are reconstructed from the pools, never from hit numbers."""
    if spec is None:
        return rows
    if spec["version"] == 5 and game in ("6/49", "5/40"):
        from loto_enterprise.core.lr_distinct_auto import apply_edits
        prior = spec["prior"]
        if prior is not None and prior["version"] != (2 if game == "6/49" else 3):
            raise ValueError("Proiecția de referință nu corespunde jocului.")
        return apply_edits(game, combine(game, rows, prior), spec["edits"])
    if spec["version"] == 4 and game == "joker":
        from loto_enterprise.core.lr_fixed_share_five import transfer
        return transfer(game, rows, spec)
    if spec["version"] == 2 and game == "6/49":
        from loto_enterprise.core.lr_fixed_share_649 import insert
        return insert(rows, spec)
    if spec["version"] == 3 and game == "5/40":
        from loto_enterprise.core.lr_fixed_share_five import transfer
        if not 1 <= len(spec["edits"]) <= 2:
            raise ValueError("Număr nevalid de schimburi Fixed Share.")
        for edit in spec["edits"]:
            rows = transfer(game, rows, edit)
        return rows
    if spec["version"] != 1 or type(spec["share"]) is not bool:
        raise ValueError("Regulă de combinare necunoscută.")
    first, second = _donors(game, spec["code"], spec["pools"])
    if spec["share"]:
        first, second = second, first
    changes = _proposal(rows, first, second)
    if not changes:
        return rows
    candidate = list(rows)
    for idx, row in changes:
        candidate[idx] = row
    if len(set(candidate)) != len(rows):
        raise ValueError("Variante duplicate după combinare.")
    for threshold in (5, 4):
        if covered(game, candidate, threshold) < covered(game, rows, threshold):
            return rows
    return candidate


def routes(game, code, days, draws, pairs):
    """One common pre-draw choice per day. The last entry is for the next ticket."""
    if (len(days) != len(draws) or any(a > b for a, b in zip(days, days[1:]))
            or len(pairs) != len(set(days)) + 1):
        raise ValueError("Seria zilnică este incompletă.")
    recent = deque(maxlen=WINDOW)
    out = []

    def next_spec(pair):
        if len(recent) < WINDOW:
            return None
        def score(j):
            return tuple(sum(row[j] >= k for group in recent for row in group) for k in (4, 5, 3))
        return dict(version=1, code=code, pools=pair, share=score(1) > score(0))

    for j, (_, group) in enumerate(groupby(range(len(days)), key=days.__getitem__)):
        pair = pairs[j]
        lines = _donors(game, code, pair)
        indices = list(group)
        out.extend([next_spec(pair)] * len(indices))
        grades = []
        for i in indices:
            actual = set(draws[i])
            grades.append([max(len(actual.intersection(r)) for r in rows) for rows in lines])
        recent.append(grades)
    out.append(next_spec(pairs[-1]))
    return out
