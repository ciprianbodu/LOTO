"""Rank-based simple 6/49, 5/40 and Joker main-urn rows for Auto."""

from functools import cache
from itertools import combinations
from numbers import Integral
from operator import itemgetter
from random import Random

from covering.diverse_649 import diverse_rows


MAX_ROWS = 930
# Universe, balls per zone, zones per physical ticket, focused ranking width.
_GAMES = {"6/49": (49, 6, 3, 29), "5/40": (40, 5, 4, 29), "joker": (45, 5, 2, 24)}


@cache
def _templates(width, pick, zones):
    """Build a reproducible schedule of ranking positions, independent of the draw.

    Choose the least-served positions for each ticket. The top quarter gets
    five turns for every four of the remaining positions. Break equal loads
    in shuffled order to avoid repeating the same rows every cycle.
    """
    rng = Random(649)
    load = [0] * width
    positions = list(range(width))
    rows = []
    used = set()
    while len(rows) < MAX_ROWS:
        if rows:
            rng.shuffle(positions)
            positions.sort(key=load.__getitem__)
        selected = positions[:pick * zones]
        for n in selected:
            load[n] += 4 if n < width // 4 else 5
        for _ in range(12):
            ticket = [tuple(sorted(selected[i::zones])) for i in range(zones)]
            if used.isdisjoint(ticket):
                break
            rng.shuffle(selected)
        # Any duplicate still present is handled like a consecutive run at placement.
        used.update(ticket)
        rows.extend(itemgetter(*row) for row in ticket)
    return tuple(rows)


def _valid(row):
    # The input is sorted and distinct, with five or six balls.
    return (row[2] - row[0] > 2 and row[3] - row[1] > 2 and row[4] - row[2] > 2
            and (len(row) == 5 or row[5] - row[3] > 2))


def _repair(row, eligible, occupied, used):
    """Prefer a one-ball replacement without changing any other zone."""
    vacant = [n for n in eligible if n not in occupied]
    for i, n in enumerate(row):
        rest = row[:i] + row[i + 1:]
        if row not in used and not any(a <= n <= c and c - a == 2 for a, c in zip(row, row[2:])):
            continue
        for replacement in vacant:
            trial = tuple(sorted((*rest, replacement)))
            if _valid(trial) and trial not in used:
                return trial
    # Even the narrowest 5/40 pool leaves at least 14 eligible balls after
    # reserving the other three zones. At least C(14,5)-12*C(11,2) = 1342
    # rows avoid triples. For 6/49 and Joker this lower bound is larger.
    available = [n for n in eligible if n not in occupied or n in row]
    for candidate in combinations(available, len(row)):
        trial = tuple(sorted(candidate))
        if _valid(trial) and trial not in used:
            return trial
    raise RuntimeError("Nu există o variantă simplă distinctă pentru această zonă.")


def simple_rows(game, ranking, count, *, layout="balanced"):
    """Return unique, sorted main-urn rows. Balanced and focused are prefix-stable.

    For legacy and columns use the 6/49 slip split from diverse_649. Otherwise
    split by the game's usual zones per slip. Joker numbers are attached later.
    """
    if game not in _GAMES:
        raise ValueError("Joc necunoscut pentru variante simple.")
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= MAX_ROWS:
        raise ValueError(f"Numărul de variante trebuie să fie între 1 și {MAX_ROWS}.")
    maximum, pick, zones, focused = _GAMES[game]
    ranks = tuple(ranking)
    if (len(ranks) != maximum or any(isinstance(n, bool) or not isinstance(n, Integral) for n in ranks)
            or set(ranks) != set(range(1, maximum + 1))):
        raise ValueError("Clasamentul trebuie să conțină o singură dată fiecare număr al urnei.")
    ranks = tuple(map(int, ranks))
    if layout == "transversal":
        from covering.lr_transversal import transversal_rows
        return transversal_rows(game, ranks, count)
    if game == "6/49" and count in (10, 12) and layout == "legacy":
        return diverse_rows(ranks, count)
    if game == "6/49" and count == 10 and layout == "columns":
        ordered = [n for tier in (ranks[:11], ranks[11:]) for i in range(6) for n in tier[i::6]]
        return diverse_rows(ordered, 10)
    if layout not in ("balanced", "focused"):
        raise ValueError("Repartizare incompatibilă cu jocul sau cu numărul de variante.")

    eligible = ranks[:focused] if layout == "focused" else ranks
    templates = _templates(len(eligible), pick, zones)
    rows = []
    used = set()
    # Reserve the complete ticket even for an incomplete final group. A later
    # request for more rows will therefore preserve the exact same prefix.
    for start in range(0, count, zones):
        ticket = [tuple(sorted(getter(eligible))) for getter in templates[start:start + zones]]
        occupied = None
        for i, row in enumerate(ticket):
            if not _valid(row) or row in used:
                if occupied is None:
                    occupied = set().union(*ticket)
                fixed = _repair(row, eligible, occupied, used)
                occupied.difference_update(row)
                occupied.update(fixed)
                ticket[i] = fixed
                row = fixed
            used.add(row)
        rows.extend(ticket)
    return tuple(rows[:count])
