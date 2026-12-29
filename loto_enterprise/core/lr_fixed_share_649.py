"""One Fixed Share line in an Auto portfolio. No draw or day is an input."""

from functools import lru_cache
from itertools import combinations

import numpy as np

from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_joint_selection import covered

TEMPLATE = "transversal/paid_floor"
WARMUP = 104


@lru_cache(maxsize=256)
def _neighbors(pos, width, maximum):
    block = range(width) if pos < width else range(width, maximum)
    return tuple(sorted(block, key=lambda i: (abs(i - pos), i)))


def _assignment(incidence, ranking, source):
    """Preserve pool membership, and repair forbidden runs by moving within each group only."""
    width = len(source)
    maximum = len(ranking)
    goal = sorted(ranking, key=lambda j: j not in source)
    desired = [0] * (maximum + 1)
    for pos, value in enumerate(goal):
        desired[value] = pos
    slots = [0] * (maximum + 1)
    used = [False] * maximum
    bypos = [incidence[k] for k in ranking]
    attempts = 0

    def dfs(label, left, right):
        nonlocal attempts
        common = left & right
        for pos in _neighbors(desired[label], width, maximum):
            if used[pos] or common & bypos[pos]:
                continue
            if attempts >= 2048:
                return False
            attempts += 1
            slots[label] = pos
            used[pos] = True
            if label == maximum or dfs(label + 1, right, bypos[pos]):
                return True
            used[pos] = False
        return False

    if not dfs(1, 0, 0):
        return list(range(maximum + 1))
    perm = [0] * (maximum + 1)
    for label in range(1, maximum + 1):
        perm[ranking[slots[label]]] = label
    return perm


def wide_order(permutation):
    """Use one or two cycles, each spanning at least a full row, or retain the identity."""
    p = list(map(int, permutation))
    if len(p) != 50 or p[0] != 0 or sorted(p) != list(range(50)):
        raise ValueError("Expected a 1-based permutation of the 49 numbers.")
    seen = set()
    lengths = []
    for j, k in enumerate(p):
        if j == k or j in seen:
            continue
        i = j
        length = 0
        while i not in seen:
            seen.add(i)
            length += 1
            i = p[i]
        lengths.append(length)
    return p if 0 < len(lengths) <= 2 and min(lengths) >= 6 else list(range(50))


def _project(rows, ranking, pool):
    """Map old labels to new labels using the archived Fixed Share pool, then apply the cycle test."""
    ranking = list(map(int, ranking))
    pool = list(map(int, pool))
    expected = set(range(1, 50))
    if (
        len(ranking) != 49
        or set(ranking) != expected
        or not 0 < len(pool) < 49
        or len(set(pool)) != len(pool)
        or not set(pool) <= expected
    ):
        raise ValueError("Invalid 6/49 ranking or Fixed Share pool.")
    incidence = [0] * 50
    for j, row in enumerate(rows):
        if len(row) != 6 or len(set(row)) != 6 or not set(row) <= expected:
            raise ValueError("Invalid 6/49 row.")
        for number in row:
            incidence[int(number)] |= 1 << j
    return _assignment(incidence, ranking, set(pool)), incidence


def permutation_649(rows, ranking, pool):
    return _project(rows, ranking, pool)[0]


def _separated(rows):
    triples = set()
    for row in rows:
        for triple in combinations(sorted(row), 3):
            if triple in triples:
                return False
            triples.add(triple)
    return True


def cyclic_649(rows, ranking, pool, completed_days):
    """Uniform control. Relabel every row by the same permutation to preserve both unions."""
    if not rows or completed_days < 0:
        raise ValueError("Pachet sau număr de zile nevalid.")
    identity = list(range(50))
    if completed_days < WARMUP:
        return identity
    full, incidence = _project(rows, ranking, pool)

    def valid(order):
        masks = [0] * 50
        for i, k in enumerate(order):
            masks[k] = incidence[i]
        return not any(x & y & z for x, y, z in zip(masks, masks[1:], masks[2:]))

    if (
        wide_order(full) != identity
        and all(mask.bit_count() >= 2 for mask in incidence[1:])
        and _separated(rows)
    ):
        # When there are two cycles, require the same feasibility verdict in isolation.
        statuses = set()
        seen = set()
        for j, k in enumerate(full):
            if j == k or j in seen:
                continue
            cycle = identity.copy()
            while j not in seen:
                seen.add(j)
                cycle[j] = full[j]
                j = full[j]
            statuses.add(valid(cycle))
        if len(statuses) == 1:
            return full

    # Otherwise, raise one pool number's frequency by one with as few edits as possible.
    share = set(pool)
    options = []
    for j, k in enumerate(full):
        if j not in share and k in share and full[k] == j:
            if incidence[j].bit_count() - incidence[k].bit_count() == 1:
                options.append(((incidence[j] ^ incidence[k]).bit_count(), j, k))
    for _, j, k in sorted(options):
        order = identity.copy()
        order[j], order[k] = k, j
        if valid(order):
            return order
    return identity


# Numbers of six-ball draws jointly covered by a pair of rows (0..6 common balls).
# The weight sets the priority of reducing overlaps at 5+ in the heuristic only.
COST = np.array(
    [0, 0, 36, 405, 1668 + 4 * 100000, 5194 + 49 * 100000, 13804 + 259 * 100000], dtype=np.int64
)
BITS = np.left_shift(np.int64(1), np.arange(50, dtype=np.int64))


def codes(rows):
    return BITS[np.asarray(rows)].sum(axis=1)


class Exchange:
    def __init__(self, base):
        self.base = base
        self.original = codes(base)
        self.inside = COST[np.bitwise_count(self.original[:, None] & self.original)]
        np.fill_diagonal(self.inside, 0)
        self.costs = self.inside.sum(axis=1)

    def plan(self, anchor, rule):
        donor = sum(1 << int(v) for v in anchor)
        overlaps = np.bitwise_count(self.original & donor)
        if overlaps.max() == 6:
            return []
        new_cost = COST[overlaps]
        savings = self.costs + new_cost
        if rule == "close":
            best = int((overlaps.astype("int64") * 10**10 + savings).argmax())
        elif rule == "diverse":
            best = int(savings.argmax())
        else:
            raise ValueError("Regula de schimb nu este disponibilă.")
        diff = int(new_cost.sum() - savings[best])
        changed = [(best, tuple(map(int, anchor)))]
        if diff <= 0:
            return changed
        # While holding the new line fixed, use one-ball edits to reduce
        # collisions. The exact union checks are applied to the final set.
        now = self.original.copy()
        now[best] = donor
        tried = {best}
        for _ in range(8):
            forced = COST[np.bitwise_count(now & donor)]
            marginal = forced.copy()
            marginal[list(tried)] = -1
            if marginal.max() == 0:
                break
            j = int(marginal.argmax())
            tried.add(j)
            rest = np.delete(now, j)
            oldcost = int(COST[np.bitwise_count(rest & now[j])].sum())
            # Test every legal single substitution in the colliding line.
            drops = np.asarray([int(x) for x in self.base[j] if donor & (1 << int(x))])
            targets = BITS[1:][(BITS[1:] & (now[j] | donor)) == 0]
            options = ((now[j] ^ BITS[drops, None]) | targets).ravel()
            options = options[(options & (options >> 1) & (options >> 2)) == 0]
            if not len(options):
                continue
            cost = COST[np.bitwise_count(options[:, None] & rest)].sum(axis=1)
            k = int(cost.argmin())
            if cost[k] >= oldcost:
                continue
            now[j] = options[k]
            changed.append((j, tuple((np.flatnonzero(BITS & now[j])).tolist())))
            diff += int(cost[k]) - oldcost
            if diff <= 0:
                break
        return changed


def projections(choices, days, code, pairs):
    """Project the same prequential layout on the two replay paths."""
    if len(pairs) != len(set(days)) + 1 or any(a > b for a, b in zip(days, days[1:])):
        raise ValueError("Calendar Fixed Share incomplet.")
    width = resolve_lr_scheme(require_lottery("6/49", "RO").geometry, code).n
    result = []
    pos = -1
    for i in range(len(days) + 1):
        if 0 < i < len(days) and days[i] == days[i - 1]:
            result.append(result[-1])
            continue
        pos += 1
        pool = pairs[pos][1]
        if len(pool) != width or sorted(set(pool)) != pool or any(type(v) is not int for v in pool):
            raise ValueError("Pool Fixed Share nevalid.")
        base = choices.rows(TEMPLATE, i)
        p = permutation_649(base, choices.rankings["paid_floor"][i], pool)
        rows = [tuple(sorted(p[n] for n in row)) for row in base]
        if any(row[k + 2] - row[k] < 3 for row in rows for k in range(4)):
            raise ValueError("Grup de trei consecutive în proiecția Fixed Share.")
        result.append((rows, wide_order(p) != list(range(50)), pos >= WARMUP))
    return result


def route_for(projected, fit):
    slot, rule, gated = fit
    if (
        type(gated) is not bool
        or type(slot) is not int
        or rule not in ("close", "diverse")
        or not 0 <= slot < len(projected[0][0])
    ):
        raise ValueError("Selecția Fixed Share nu corespunde numărului de variante.")
    return [
        dict(version=2, anchor=list(rows[slot]), rule=rule) if warmed and (wide or not gated) else None
        for rows, wide, warmed in projected
    ]


def insert(rows, spec):
    """Protect both exact unions on every day, including the next one."""
    row = spec["anchor"]
    if (
        len(row) != 6
        or any(type(v) is not int or not 1 <= v <= 49 for v in row)
        or sorted(set(row)) != row
        or any(b - a <= 2 for a, b in zip(row, row[2:]))
    ):
        raise ValueError("Variantă Fixed Share nevalidă.")
    changes = Exchange(rows).plan(row, spec["rule"])
    if not changes:
        return rows
    mixed = list(rows)
    for idx, replacement in changes:
        mixed[idx] = replacement
    if len(set(mixed)) != len(rows):
        return rows
    if any(covered("6/49", mixed, h) < covered("6/49", rows, h) for h in (5, 4)):
        return rows
    return mixed


def _hits(series):
    return [sum(int(v >= k) for v in series) for k in (4, 5)]


def _peak(draw, rows):
    return max(len(draw.intersection(r)) for r in rows)


def challenge_649(choices, proof, key, pairs, code):
    """Keep the uniform chronological test separate from the fitted single-line replay."""
    floor = proof["integral_floor"]
    start = floor["start"]
    if any(floor["sources"][idx] != TEMPLATE for idx in floor["choice"]):
        return None
    projected = projections(choices, choices.days, code, pairs)
    actual = list(map(set, choices.draws))
    baseline = floor["selected_series"]
    if len(actual) != start + len(baseline) or not projected[start][2]:
        return None
    direct = []
    control = []
    day_index = {day: i for i, day in enumerate(dict.fromkeys(choices.days))}
    # The control decision is a whole permutation or identity. No fit or
    # position chosen on these draws enters this path.
    for i in range(start, len(actual)):
        base = choices.rows(TEMPLATE, i)
        if _peak(actual[i], base) != baseline[i - start]:
            return None
        direct.append(_peak(actual[i], projected[i][0]))
        pos = day_index[choices.days[i]]
        order = cyclic_649(base, choices.rankings["paid_floor"][i], pairs[pos][1], pos)
        control.append(_peak(actual[i], ([order[v] for v in row] for row in base)))
    before, after = _hits(baseline), _hits(control)
    if (
        after[0] < before[0]
        or after[1] <= before[1]
        or any(a >= 5 and b < 5 for a, b in zip(direct, control))
    ):
        return None

    # Refit on completed draws only. This score is in-sample. A qualifying
    # position must itself contribute a 5+ on the historical mixed ticket.
    original = proof["selected_series"]
    slots = set()
    for i, draw in enumerate(actual):
        rows, _, warmed = projected[i]
        if warmed and original[i] < 5:
            slots.update(j for j, row in enumerate(rows) if len(draw.intersection(row)) >= 5)
    if not slots:
        return None
    active = [choices.rows(key, i) for i in range(len(actual) + 1)]
    cuts = (0, proof["control_start"], start)
    best = None
    for slot in sorted(slots):
        for rule in ("close", "diverse"):
            for gated in (False, True):
                fit = [slot, rule, gated]
                route = route_for(projected, fit)
                if route[-1] is None:
                    continue
                new = insert(active[-1], route[-1])
                if list(new) == list(active[-1]):
                    continue
                series = list(original)
                retained = True
                for i, draw in enumerate(actual):
                    if route[i] is not None:
                        series[i] = _peak(draw, insert(active[i], route[i]))
                    if (original[i] >= 5 or (i >= start and control[i - start] >= 5)) and series[i] < 5:
                        retained = False
                        break
                windows = [(_hits(original[j:]), _hits(series[j:])) for j in cuts]
                if (
                    not retained
                    or windows[0][1][1] <= windows[0][0][1]
                    or any(x > y for pair in windows for x, y in zip(*pair))
                ):
                    continue
                rank = (
                    windows[0][1][1],
                    windows[0][1][0],
                    covered("6/49", new, 5),
                    covered("6/49", new, 4),
                )
                if best is None or rank > best[0]:
                    best = rank, route, fit
    if best is None:
        return None
    _, route, fit = best
    evidence = dict(
        rows=len(control),
        before=before,
        after=after,
        selected_series=control,
        direct_series=direct,
        fit=fit,
        method="fixed_share_649",
    )
    return route, evidence
