"""Experimental, draw-independent packing of simple main-urn rows."""

from functools import cache
from numbers import Integral
from operator import itemgetter
from random import Random

from covering.lr_simple_rows import _GAMES, _valid


_LIMIT = {"6/49": 130, "5/40": 918, "joker": 115}
# Incremental counts of shared 4+ draws for a second and third common ball.
# Joker forbids even triples, so pair reuse there is only a tie breaker.
_COST = {"6/49": (36, 369), "5/40": (9, 130), "joker": (1, 0)}


@cache
def _design(game):
    """Build on rank positions. Each index entry is a bitset of incident rows."""
    size, pick, zones, _ = _GAMES[game]
    pair, triple = _COST[game]
    joker = game == "joker"
    rng = Random(649_540)
    index = [0] * size
    design = []
    for i in range(_LIMIT[game]):
        if i % zones == 0:
            available = list(range(size))
        if i < zones:
            slots = tuple(range(i, pick * zones, zones))
        else:
            best = None
            for _ in range(6):
                rng.shuffle(available)
                chosen = []
                one = two = three = cost = load = 0
                for _ in range(pick):
                    forbidden = two if joker else three
                    winner = None
                    for pos in available:
                        mask = index[pos]
                        if mask & forbidden or pos in chosen:
                            continue
                        delta = pair * (mask & one).bit_count() + triple * (mask & two).bit_count()
                        key = delta, mask.bit_count()
                        if winner is None or key < winner:
                            winner, ball = key, pos
                    if winner is None:
                        break
                    cost += winner[0]
                    load += winner[1]
                    chosen.append(ball)
                    mask = index[ball]
                    three |= mask & two
                    two |= mask & one
                    one |= mask
                else:
                    if best is None or (cost, load) < best:
                        best = cost, load
                        slots = tuple(chosen)
            if best is None:
                raise RuntimeError("Nu s-a putut construi șablonul de variante.")
        for pos in slots:
            available.remove(pos)
            index[pos] |= 1 << i
        design.append((slots, itemgetter(*slots)))
    return tuple(design), tuple(index)


def _repair(slots, index, ranks, i, game):
    """Replace a run locally while reserving every other zone, even future ones."""
    size, pick, zones, _ = _GAMES[game]
    pair, triple = _COST[game]
    joker = game == "joker"
    bit = 1 << i
    ticket = ((1 << zones) - 1) << (i - i % zones)
    for pos in slots:
        index[pos] ^= bit

    def commit(chosen):
        for pos in chosen:
            index[pos] |= bit
        return tuple(sorted(ranks[pos] for pos in chosen))

    for j in range(pick):
        keep = slots[:j] + slots[j + 1:]
        values = sorted(ranks[pos] for pos in keep)
        if any(a + 2 == b for a, b in zip(values, values[2:])):
            continue
        one = two = three = 0
        for pos in keep:
            mask = index[pos]
            three |= two & mask
            two |= one & mask
            one |= mask
        forbidden = ticket | (two if joker else three)
        best = None
        for pos, mask in enumerate(index):
            if mask & forbidden or pos in slots:
                continue
            cost = pair * (mask & one).bit_count() + triple * (mask & two).bit_count()
            if (best is None or cost < best) and _valid(sorted((*values, ranks[pos]))):
                best, replacement = cost, pos
                if not best:
                    break
        if best is not None:
            return commit((*keep, replacement))

    # Two separate runs in one 6/49 row can require more than one change.
    free = [pos for pos in range(size) if not index[pos] & ticket]

    def search(start, chosen, one, two, three):
        if len(chosen) == pick:
            return chosen if _valid(sorted(ranks[pos] for pos in chosen)) else None
        forbidden = two if joker else three
        for k in range(start, len(free) - (pick - len(chosen)) + 1):
            pos = free[k]
            mask = index[pos]
            if not mask & forbidden:
                found = search(k + 1, (*chosen, pos), one | mask,
                               two | (one & mask), three | (two & mask))
                if found is not None:
                    return found
        return None

    found = search(0, (), 0, 0, 0)
    if found is None:
        raise RuntimeError("Nu există o variantă compatibilă cu acoperirea solicitată.")
    return commit(found)


def supports_orthogonal(game, n):
    """The templates cover a finite number of paid rows per lottery."""
    return game in _LIMIT and isinstance(n, Integral) and not isinstance(n, bool) and 1 <= n <= _LIMIT[game]


def orthogonal_rows(game, ranking, n):
    """Return n sorted, prefix-stable rows of disjoint zones on each slip.

    No two rows share four balls (three at Joker). This makes the sets of
    draws hitting 5+ disjoint, and at Joker the same holds for 4+ main balls.
    The ranking must be a permutation of the whole main urn.
    """
    if game not in _LIMIT:
        raise ValueError("Joc necunoscut pentru variante simple.")
    if not supports_orthogonal(game, n):
        raise ValueError(f"Numărul de variante trebuie să fie între 1 și {_LIMIT[game]}.")
    ranks = tuple(ranking)
    size = _GAMES[game][0]
    if (len(ranks) != size or any(isinstance(v, bool) or not isinstance(v, Integral) for v in ranks)
            or set(ranks) != set(range(1, size + 1))):
        raise ValueError("Clasamentul trebuie să conțină o singură dată fiecare număr al urnei.")
    ranks = tuple(map(int, ranks))
    design, incidence = _design(game)
    # Reserve the full schedule on all calls, including a partial final slip.
    index = list(incidence)
    result = []
    for i, (slots, get) in enumerate(design[:n]):
        row = tuple(sorted(get(ranks)))
        result.append(row if _valid(row) else _repair(slots, index, ranks, i, game))
    return tuple(result)
