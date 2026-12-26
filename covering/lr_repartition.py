"""Within-slip exchanges on simple rows. The draw never enters the search."""
from covering.lr_simple_rows import _valid


_PAIR_COST = 55
_TRIPLE_COST = 8000


def _levels(index, row, exclude):
    """Each bitset marks zones sharing at least k balls, for k from 1 to 5."""
    # Combine two pairs at once, then add the last one or two balls.
    a, b, c, d = row[:4]
    ab, cd = index[a] | index[b], index[c] | index[d]
    both_ab, both_cd = index[a] & index[b], index[c] & index[d]
    one = ab | cd
    two = both_ab | both_cd | (ab & cd)
    three = (both_ab & cd) | (both_cd & ab)
    four = both_ab & both_cd
    five = 0
    for ball in row[4:]:
        mask = index[ball]
        five |= four & mask
        four |= three & mask
        three |= two & mask
        two |= one & mask
        one |= mask
    return one & exclude, two & exclude, three & exclude, four & exclude, five & exclude


def _penalty(levels, mask):
    # A fifth match would duplicate a 5-ball line. Also exclude 5-overlaps
    # at 6/49 to avoid double counting the same winning draws.
    a, b, c, d = levels
    if mask & d:
        return 10**12
    return ((mask & a).bit_count() + _PAIR_COST * (mask & b).bit_count()
            + _TRIPLE_COST * (mask & c).bit_count())


def _without(levels, mask):
    """Removing a ball decreases only the counts of zones containing it."""
    a, b, c, d, e = levels
    keep = ~mask
    return (a & keep) | b, (b & keep) | c, (c & keep) | d, (d & keep) | e


def repartition(rows, zones, *, reverse=False):
    """Reduce overlaps without changing the numbers or multiplicities on any slip.

    A pair of rows must share >=4 numbers to cover the same 5+ draw at
    6/49 or 5/40. For smaller packages try to separate 4+ events too.
    Keep the final partial slip and avoid runs of three consecutive balls.
    The caller checks both exact unions before promoting a new layout.
    """
    rows = list(rows)
    n = len(rows)
    if n <= zones:
        return tuple(rows)
    index = [0] * 50
    for i, row in enumerate(rows):
        bit = 1 << i
        for x in row:
            index[x] |= bit
    threshold = (3 if zones == 2 else 2) if n <= 40 else (3 if n <= 140 else 4)
    indices = range(n-1, -1, -1) if reverse else range(n)
    for i in indices:
        row = rows[i]
        common = _levels(index, row, ~(1 << i))
        clashes = common[threshold-1]
        if not clashes:
            continue
        # The fifth level is used only to compute the cost of removals.
        for level in common[threshold:4]:
            clashes = level or clashes
        # Visit one conflicting pair at a time. Physical zones are disjoint,
        # so a swap has no effect on the pair of zones being exchanged.
        best = None
        gain = 0
        start = i - i % zones
        left = []
        for k, x in enumerate(row):
            mask = index[x]
            if mask & clashes:
                levels = _without(common, mask)
                left.append((x, mask, levels, _penalty(levels, mask), row[:k] + row[k+1:]))
        for j in range(start, min(start + zones, n)):
            if i == j:
                continue
            other = rows[j]
            shared = _levels(index, other, ~(1 << j))
            for k, y in enumerate(other):
                my = index[y]
                right = _without(shared, my)
                base = _penalty(right, my)
                for x, mx, levels, prior, rest in left:
                    # Each new overlap only reduces the gain. Stop as soon
                    # as even the upper bound cannot beat the first best.
                    delta = base + prior
                    if delta <= gain or my & levels[3] or mx & right[3]:
                        continue
                    delta -= _TRIPLE_COST * ((levels[2] & my).bit_count() + (right[2] & mx).bit_count())
                    if delta <= gain:
                        continue
                    delta -= _PAIR_COST * ((levels[1] & my).bit_count() + (right[1] & mx).bit_count())
                    if delta <= gain:
                        continue
                    delta -= (levels[0] & my).bit_count() + (right[0] & mx).bit_count()
                    if delta <= gain:
                        continue
                    a = tuple(sorted((*rest, y)))
                    b = tuple(sorted((*other[:k], *other[k+1:], x)))
                    if _valid(a) and _valid(b):
                        gain = delta
                        best = j, a, b, x, y
        if best:
            j, rows[i], rows[j], x, y = best
            changed = (1 << i) | (1 << j)
            index[x] ^= changed
            index[y] ^= changed
    return tuple(rows)
