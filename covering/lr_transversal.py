"""Transversal designs for simple main-urn rows in 6/49, 5/40 and Joker."""
from functools import cache
from itertools import combinations
from operator import itemgetter
from random import Random


def _mul(a, b):
    # Polynomial multiplication on eight symbols modulo x^3 + x + 1.
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a & 8:
            a ^= 11
        b >>= 1
    return v


@cache
def _transversal():
    rows = []
    for i in range(932):
        a, b, c, d = i % 8, (i // 8) % 8, (i // 64) % 8, i // 512
        # First 64 linear, first 512 quadratic, then cubic as a safe reserve.
        slots = [8*x + (a ^ _mul(x, b ^ _mul(x, c ^ _mul(x, d)))) for x in range(5)]
        rows.append(itemgetter(*slots))
    return tuple(rows)


@cache
def _mixed_tickets():
    # A row using three groups cannot share four balls with a transversal.
    # Among mixed rows, reserve each possible 4-subset at most once.
    rng = Random(540)
    seen = set()
    tickets = []
    for _ in range(4000):
        i, j, k = rng.sample(range(5), 3)
        a, b, c = [rng.sample(range(g*8, g*8+8), 8) for g in (i, j, k)]
        rows = [tuple(sorted((a[t], a[t+4], b[t], b[t+4], c[t]))) for t in range(4)]
        fours = [sub for row in rows for sub in combinations(row, 4)]
        if seen.isdisjoint(fours):
            seen.update(fours)
            tickets.append(tuple(itemgetter(*row) for row in rows))
            if len(tickets) == 160:
                break
    return tuple(tickets)


def transversal_540(ranking, count):
    """Use a validated 1..40 ranking. Return 1..930 rows in groups of four."""
    groups = [[] for _ in range(5)]
    for n in ranking:
        groups[(n - 1) // 8].append(n)
    labels = sum(groups, [])
    # Each transversal uses only one ball from each consecutive eight-number
    # block. It is already sorted and cannot contain three consecutive balls.
    pure = _transversal()
    rows = [get(labels) for get in pure[:min(count, 512)]]
    if count > 512:
        for ticket in _mixed_tickets():
            candidate = [tuple(sorted(get(labels))) for get in ticket]
            if any(r[2] == r[0]+2 or r[3] == r[1]+2 or r[4] == r[2]+2 for r in candidate):
                continue
            rows.extend(candidate)
            if len(rows) >= count:
                break
        if len(rows) < count:
            rows.extend(get(labels) for get in pure[512:512+count-len(rows)])
    return tuple(rows[:count])



def _plus9(a, b):
    # A symbol u + 3v represents u + v*t with t^2 = -1 modulo 3.
    return (a % 3 + b % 3) % 3 + 3*((a // 3 + b // 3) % 3)


def _times9(a, b):
    u, v = a % 3, a // 3
    x, y = b % 3, b // 3
    return (u*x - v*y) % 3 + 3*((u*y + v*x) % 3)


@cache
def _other_rows(game):
    # Use six or eight intercepts per polynomial, which makes the period an
    # exact multiple of the ticket width. Rotate the missing intercept so no
    # symbol is permanently excluded from a block.
    rows = []
    for i in range(930):
        if game == "6/49":
            a, b, c, d = i % 6, (i // 6) % 7, (i // 42) % 7, i // 294
            a = (a + b*b) % 7
            # One of the seven blocks is left out in each six-number ticket.
            omitted = (i // 3 + 6) % 7
            slots = [7*x + (a + x*(b + x*(c + x*d))) % 7 for x in range(7) if x != omitted]
        elif game == "joker":
            a, b, c, d = i % 8, (i // 8) % 9, (i // 72) % 9, i // 648
            a = _plus9(a, _times9(b, b))
            slots = []
            for x in range(5):
                y = _plus9(c, _times9(x, d))
                y = _plus9(b, _times9(x, y))
                slots.append(x*9 + _plus9(a, _times9(x, y)))
        else:
            raise ValueError("Joc necunoscut pentru repartizarea transversală.")
        rows.append(itemgetter(*slots))
    return tuple(rows)


def transversal_rows(game, ranking, count):
    """Call from simple_rows after normalizing the complete ranking and checking count."""
    if not 1 <= count <= 930:
        raise ValueError("Sunt permise între 1 și 930 de variante.")
    if game == "5/40":
        return transversal_540(ranking, count)
    width = 7 if game == "6/49" else 9
    groups = [[] for _ in range(7 if game == "6/49" else 5)]
    for n in ranking:
        groups[(n - 1) // width].append(n)
    labels = sum(groups, [])
    return tuple(get(labels) for get in _other_rows(game)[:count])
