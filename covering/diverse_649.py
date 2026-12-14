"""Twelve simple Loto 6/49 rows in four slips of three disjoint rows."""

from collections.abc import Sequence
from functools import cache
from math import comb
from numbers import Integral


DIVERSE_MODE = "diverse_simple_649"


# A repeated number belongs to one row in each half. Four cyclic matchings
# minus one edge give 23 distinct overlaps. Consecutive ranks are paired in
# a row whenever possible. Fill the missing edge with two separate numbers.
_EDGES = tuple(
    (i, 6 + (i + offset) % 6)
    for start in (0, 2)
    for i in range(6)
    for offset in (start, start + 1)
)
_SHARED = _EDGES[:-1]
_SINGLE = (
    (_EDGES[-1][0],),
    *((i,) for i in reversed(range(12)) for _ in range(2)),
    (_EDGES[-1][1],),
)


def _forms_run(row, x):
    return (
        (x - 2 in row and x - 1 in row)
        or (x - 1 in row and x + 1 in row)
        or (x + 1 in row and x + 2 in row)
    )


def _place(rows, slots, values):
    """Repair runs within one tier while preserving every row intersection."""
    for owners, x in zip(slots, values, strict=True):
        for i in owners:
            rows[i].add(x)

    for k, owners in enumerate(slots):
        x = values[k]
        if not any(_forms_run(rows[i], x) for i in owners):
            continue
        # At most three rows can contain a pair completing a run with x,
        # since every pair occurs at most once. Exchange only disjoint slots.
        # For shared labels this excludes at most 4 rows x 4 edges, and each
        # old row's three other numbers forbid at most two replacements.
        # For singles at most 3 x 3 slots and 2 x 5 replacements are blocked.
        for j in sorted(range(len(slots)), key=lambda t: abs(t - k)):
            other, y = slots[j], values[j]
            if any(i in owners or _forms_run(rows[i], x) for i in other):
                continue
            if any(_forms_run(rows[i] - {x}, y) for i in owners):
                continue
            for i in owners:
                rows[i].remove(x)
                rows[i].add(y)
            for i in other:
                rows[i].remove(y)
                rows[i].add(x)
            values[k], values[j] = y, x
            break
        else:
            raise RuntimeError("Nu se poate elimina seria de trei numere consecutive.")


def diverse_rows(ranked: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Use each of the first 23 ranked balls twice and each remaining ball once."""
    if (
        len(ranked) != 49
        or any(isinstance(x, bool) or not isinstance(x, Integral) for x in ranked)
        or set(ranked) != set(range(1, 50))
    ):
        raise ValueError("Clasamentul trebuie să conțină o singură dată fiecare număr de la 1 la 49.")
    numbers = list(map(int, ranked))
    rows = [set() for _ in range(12)]
    _place(rows, _SHARED, numbers[:len(_SHARED)])
    _place(rows, _SINGLE, numbers[len(_SHARED):])
    return tuple(tuple(sorted(row)) for row in rows)


def simple_tickets(ranked):
    """Keep A, B and C in order. A simple zone has no reduced-scheme code."""
    zones = [
        {"code": None, "pool_size": 6, "numbers": list(row), "joker": None}
        for row in diverse_rows(ranked)
    ]
    return [zones[i:i + 3] for i in range(0, len(zones), 3)]


def _one_hit_count():
    """Six balls give at most one hit per row iff their row masks are disjoint."""
    masks = [[] for _ in range(12)]
    for slot in _SHARED + _SINGLE:
        masks[slot[0]].append(sum(1 << i for i in slot))

    @cache
    def choose(free, needed):
        if not needed:
            return 1
        if free.bit_count() < needed:
            return 0
        # Skip the first remaining row or choose one of its available balls.
        bit = free & -free
        return choose(free ^ bit, needed) + sum(
            choose(free ^ mask, needed - 1)
            for mask in masks[bit.bit_length() - 1]
            if free & mask == mask
        )

    return choose((1 << 12) - 1, 6)


@cache
def coverage_counts() -> tuple[int, ...]:
    """Count all C(49, 6) draws by the best hit count in the twelve rows."""
    # No two rows can both score 4+. Three rows share at most two balls
    # (the graph is bipartite), so three 3+ results would require seven balls.
    high = tuple(12 * comb(6, h) * comb(43, 6 - h) for h in range(4, 7))
    three = 12 * comb(6, 3) * comb(43, 3)
    # A pair of rows with 3+ each either misses the shared ball, or hits it
    # with 2+2 other balls and one outside the union, or hits it with 2+3.
    shared = comb(5, 3)**2 + comb(5, 2)**2 * (49 - 11) + 2 * comb(5, 2) * comb(5, 3)
    three -= len(_SHARED) * shared + (comb(12, 2) - len(_SHARED)) * comb(6, 3)**2
    one = _one_hit_count()
    two = comb(49, 6) - one - three - sum(high)
    return (0, one, two, three, *high)
