"""Simple Loto 6/49 rows in four slips with disjoint zones on each slip."""

from collections.abc import Sequence
from functools import cache
from math import comb
from numbers import Integral


DIVERSE_MODE = "diverse_simple_649"

# Loteria Română, https://www.loto.ro/?page_id=1068 (special draw only).
SPECIAL_PRICES_BANI = {"2026-12-24": 900, "2026-12-31": 1600}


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


# Two matchings on a 5+5 bipartite graph plus a single chord.
_TEN_SHARED = tuple(
    (i, 5 + (i + offset) % 5) for i in range(5) for offset in (0, 1)
) + ((0, 7),)
_TEN_SINGLE = tuple(
    (i,) for i in reversed(range(10))
    for _ in range(6 - sum(i in edge for edge in _TEN_SHARED))
)


def _slots(variants):
    if variants == 10:
        return _TEN_SHARED, _TEN_SINGLE
    if variants == 12:
        return _SHARED, _SINGLE
    raise ValueError("Repartizarea simplă cere 10 sau 12 variante.")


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


def diverse_rows(ranked: Sequence[int], variants=12) -> tuple[tuple[int, ...], ...]:
    """Repeat the top 11 or 23 balls, and use every other ball once."""
    if (
        len(ranked) != 49
        or any(isinstance(x, bool) or not isinstance(x, Integral) for x in ranked)
        or set(ranked) != set(range(1, 50))
    ):
        raise ValueError("Clasamentul trebuie să conțină o singură dată fiecare număr de la 1 la 49.")
    numbers = list(map(int, ranked))
    shared, single = _slots(variants)
    rows = [set() for _ in range(variants)]
    # In the ten-row layout only rows 0 and 7 have three shared slots.
    # Even for their common edge at most five incident slots and four
    # replacements are blocked, leaving at least two of the eleven.
    _place(rows, shared, numbers[:len(shared)])
    _place(rows, single, numbers[len(shared):])
    return tuple(tuple(sorted(row)) for row in rows)


def simple_tickets(ranked, variants=12):
    """Keep A, B and C in order. A simple zone has no reduced-scheme code."""
    zones = [
        {"code": None, "pool_size": 6, "numbers": list(row), "joker": None}
        for row in diverse_rows(ranked, variants)
    ]
    half = variants // 2
    return [zones[:3], zones[3:half], zones[half:half + 3], zones[half + 3:]]


def _one_hit_count(variants):
    """Six balls give at most one hit per row iff their row masks are disjoint."""
    masks = [[] for _ in range(variants)]
    shared, single = _slots(variants)
    for slot in shared + single:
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

    return choose((1 << variants) - 1, 6)


@cache
def coverage_counts(variants=12) -> tuple[int, ...]:
    """Count all C(49, 6) draws by the best hit count in the paid rows."""
    # No two rows can both score 4+. Three rows share at most two balls
    # (the graph is bipartite), so three 3+ results would require seven balls.
    edges = len(_slots(variants)[0])
    high = tuple(variants * comb(6, h) * comb(43, 6 - h) for h in range(4, 7))
    three = variants * comb(6, 3) * comb(43, 3)
    # A pair of rows with 3+ each either misses the shared ball, or hits it
    # with 2+2 other balls and one outside the union, or hits it with 2+3.
    shared = comb(5, 3)**2 + comb(5, 2)**2 * (49 - 11) + 2 * comb(5, 2) * comb(5, 3)
    three -= edges * shared + (comb(variants, 2) - edges) * comb(6, 3)**2
    one = _one_hit_count(variants)
    two = comb(49, 6) - one - three - sum(high)
    return (0, one, two, three, *high)
