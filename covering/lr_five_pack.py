"""Local packing of simple LR rows by one-ball substitutions from the unused urn."""

from math import comb
from numbers import Integral

from covering.lr_repartition import _levels, _without
from covering.lr_simple_rows import MAX_ROWS, _GAMES, _valid


def _joint_four(maximum, pick, draw, shared):
    """Count draws hitting both lines at 4+ by partitioning the urn in four."""
    private = pick - shared
    outside = maximum - 2 * pick + shared
    return sum(
        comb(shared, s) * comb(private, x) * comb(private, y) * comb(outside, draw - s - x - y)
        for s in range(shared + 1)
        for x in range(max(0, 4 - s), private + 1)
        for y in range(max(0, 4 - s), private + 1)
        if s + x + y <= draw
    )


def _weights(game, maximum, pick):
    # A row with m common balls contributes cost[m]. When one ball is
    # removed, its marginal cost is cost[m] - cost[m - 1].
    draw = 5 if game == "joker" else 6
    cost = [_joint_four(maximum, pick, draw, i) for i in range(6)]
    return tuple(cost[i] - cost[i - 1] for i in range(2, 6))


_WEIGHTS = {g: _weights(g, size, pick) for g, (size, pick, _, _) in _GAMES.items()}


def optimize_rows(game, rows, ranking):
    """Preserve the slip split and cardinality of an ordinary simple package.

    Two 5+ hits in a six-ball draw require at least four common balls.
    Replacements never create a new pair with such an overlap. For Joker
    distinct main rows already cover disjoint 5+ sets. The secondary
    objective reduces pairwise 4+ intersections, a surrogate for the
    union that the selector subsequently checks exactly.
    """
    if game not in _GAMES:
        raise ValueError("Joc necunoscut pentru variante simple.")
    maximum, pick, zones, _ = _GAMES[game]
    ranks = tuple(ranking)
    if (len(ranks) != maximum
            or any(isinstance(v, bool) or not isinstance(v, Integral) for v in ranks)
            or set(ranks) != set(range(1, maximum + 1))):
        raise ValueError("Clasament incomplet pentru optimizarea biletelor.")
    ranks = tuple(map(int, ranks))
    lines = [tuple(row) for row in rows]
    n = len(lines)
    if not 1 <= n <= MAX_ROWS or len(set(lines)) != n:
        raise ValueError("Pachet de variante simple nevalid.")
    index = [0] * (maximum + 1)
    for i, row in enumerate(lines):
        if len(row) != pick:
            raise ValueError("Lungime nevalidă pentru varianta simplă.")
        if i % zones == 0:
            previous = 0
        bit = 1 << i
        last = 0
        normalize = False
        for ball in row:
            if type(ball) is not int:
                if isinstance(ball, bool) or not isinstance(ball, Integral):
                    raise ValueError("Număr nevalid pentru varianta simplă.")
                normalize = True
            if ball <= last or ball > maximum or index[ball] & previous:
                raise ValueError("Numere neordonate sau repetate pe bilet.")
            index[ball] |= bit
            last = ball
        if normalize:
            lines[i] = tuple(map(int, row))
        if not _valid(lines[i]):
            raise ValueError("Trei numere consecutive pe varianta simplă.")
        previous |= bit
    if n <= zones:
        return tuple(lines)

    w2, w3, w4, w5 = _WEIGHTS[game]
    # Above this scale give priority to resolving the sparse 5+ conflicts.
    threshold = 3 if game == "joker" else 4 if n > 160 else 2
    for i in range(n - 1, -1, -1):
        row = lines[i]
        bit = 1 << i
        levels = _levels(index, row, ~bit)
        if not levels[threshold - 1]:
            continue

        # Remove a ball shared by every peer with >=4 overlaps. This
        # breaks all four-overlaps and reduces any five-overlap to four.
        # At 6/49, for a row T changed by x -> y, only a peer T-a+z
        # with five old matches can still intersect its 5+ draw set.
        # Its shared draws are T, T-a+y, T-x+z and T-x-a+y+z. The first
        # three were already shared. The last maps injectively to T-a+z,
        # an old shared draw distinct from the first three for every peer.
        best = None
        gain = 0
        for pos, ball in enumerate(row):
            mask = index[ball]
            if levels[3] & ~mask:
                continue
            delta = (w2 * (levels[1] & mask).bit_count()
                     + w3 * (levels[2] & mask).bit_count()
                     + w4 * (levels[3] & mask).bit_count()
                     + w5 * (levels[4] & mask).bit_count())
            if delta > gain:
                gain = delta
                best = pos, ball
        if best is None:
            continue
        pos, ball = best
        rest = row[:pos] + row[pos + 1:]
        one, two, three, _ = _without(levels, index[ball])
        # Every bit in the current physical slip is forbidden, including
        # the current row. Partial last slips simply have no higher bits.
        forbidden = three | (((1 << zones) - 1) << (i - i % zones))
        chosen = None
        for reserve in ranks:
            mask = index[reserve]
            if mask & forbidden:
                continue
            cost = w2 * (mask & one).bit_count() + w3 * (mask & two).bit_count()
            if cost >= gain:
                continue
            trial = tuple(sorted((*rest, reserve)))
            if _valid(trial):
                gain = cost
                chosen = reserve, trial
                if not cost:
                    break
        if chosen:
            replacement, lines[i] = chosen
            index[ball] ^= bit
            index[replacement] |= bit
    return tuple(lines)
