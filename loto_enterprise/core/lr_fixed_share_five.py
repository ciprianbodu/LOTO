"""One-row Fixed Share transfers for the two five-number games."""

from math import comb

import numpy as np

from loto_enterprise.core.lr_fusion import _masks, _penalty
from loto_enterprise.core.lr_joint_selection import covered


def _exclusive(mask, others):
    """6 draws from 40. Count draws covered by this row alone, at both thresholds.

    Partition into the draws that contain all five balls and the five groups
    that omit one. A rival with three hits on a four-ball seed forbids a
    single extension ball; two hits forbid a pair.
    """
    full = int(mask)
    neighbors = others[np.bitwise_count(others & full) >= 2].tolist()
    near4 = near5 = 0
    for other in neighbors:
        hits = (other & full).bit_count()
        if hits >= 4:
            near4 = -1
            near5 |= other & ~full
        elif hits == 3:
            near4 |= other & ~full
    four = 0 if near4 == -1 else 35 - near4.bit_count()
    five = 35 - near5.bit_count()
    bits = full
    while bits:
        drop = bits & -bits
        bits ^= drop
        seed = full ^ drop
        banned = 0
        pairs = set()
        for other in neighbors:
            shared = (other & seed).bit_count()
            if shared == 4:
                break
            extra = other & ~full
            if shared == 3:
                banned |= extra
            elif shared == 2:
                while extra:
                    a = extra & -extra
                    extra ^= a
                    rest = extra
                    while rest:
                        b = rest & -rest
                        pairs.add(a | b)
                        rest ^= b
        else:
            four += comb(35 - banned.bit_count(), 2) - sum(not k & banned for k in pairs)
    return four, five


def transfer(game, rows, spec):
    """Keep slip boundaries and protect the distinct 4+ and 5+ unions, including today."""
    anchor = spec["anchor"]
    upper = {"joker": 45, "5/40": 40}[game]
    if (
        len(anchor) != 5
        or any(type(v) is not int or not 1 <= v <= upper for v in anchor)
        or sorted(set(anchor)) != anchor
        or any(b - a <= 2 for a, b in zip(anchor, anchor[2:]))
    ):
        raise ValueError("Variantă Fixed Share nevalidă.")
    if spec["rule"] not in ("close", "diverse"):
        raise ValueError("Regulă de schimb nevalidă.")
    donor = sum(1 << n for n in anchor)
    old = _masks(rows)
    common = np.bitwise_count(old & donor)
    if common.max() == 5:
        return rows
    # Pair weights only prioritize proposals. The acceptance check is exact.
    weights = _penalty(5) if game == "5/40" else np.array([0, 0, 0, 4, 45, 201])
    scores = weights[np.bitwise_count(old[:, None] & old)].sum(axis=1) + weights[common]
    if spec["rule"] == "close":
        scores += common.astype("int64") * 10**10
    for index in np.argsort(-scores, kind="stable")[:4]:
        mixed = list(rows)
        mixed[index] = tuple(anchor)
        if game == "5/40":
            rest = np.delete(old, index)
            before = _exclusive(old[index], rest)
            after = _exclusive(donor, rest)
            if all(a >= b for a, b in zip(after, before)):
                return mixed
        elif all(covered(game, mixed, k) >= covered(game, rows, k) for k in (5, 4)):
            return mixed
    return rows


def _cycles(perm):
    seen = set()
    count = 0
    for j, k in enumerate(perm):
        if j == k or j in seen:
            continue
        count += 1
        while j not in seen:
            seen.add(j)
            j = perm[j]
    return count


def _primary(key):
    from loto_enterprise.core.lr_simple_auto import decode_exchange, decode_mix

    while "|" in key:
        key = decode_exchange(key)[3]
    key = key.rpartition(":")[-1]
    if "+" in key:
        key = decode_mix(key)[0]
    return key.split("/")[1]


def projections(choices, days, code, pairs, template):
    """Project the fixed calibration template. Only same-day or earlier rankings are needed."""
    from covering.lr_selection import resolve_lr_scheme
    from loto_enterprise.core.lotteries import require_lottery
    from loto_enterprise.core.lr_fixed_share_649 import _assignment, WARMUP

    if (
        choices.game != "5/40"
        or len(pairs) != len(set(days)) + 1
        or any(a > b for a, b in zip(days, days[1:]))
    ):
        raise ValueError("Calendar Fixed Share 5/40 nevalid.")
    width = resolve_lr_scheme(require_lottery("5/40", "RO").geometry, code).n
    ranking = choices.rankings[_primary(template)]
    entries = []
    pos = -1
    for i in range(len(days) + 1):
        if 0 < i < len(days) and days[i] == days[i - 1]:
            entries.append(entries[-1])
            continue
        pos += 1
        if pos < WARMUP:
            entries.append(None)
            continue
        pool = pairs[pos][1]
        if (
            len(pool) != width
            or sorted(set(pool)) != pool
            or any(type(x) is not int or not 1 <= x <= 40 for x in pool)
        ):
            raise ValueError("Pool Fixed Share 5/40 nevalid.")
        order = list(map(int, ranking[i]))
        if sorted(order) != list(range(1, 41)):
            raise ValueError("Clasament 5/40 incomplet.")
        base = choices.rows(template, i)
        incidence = [0] * 41
        for j, row in enumerate(base):
            for ball in row:
                incidence[ball] |= 1 << j
        perm = _assignment(incidence, order, set(pool))
        projected = [tuple(sorted(perm[v] for v in row)) for row in base]
        entries.append((projected, _cycles(perm)))
    return entries


def route_for(entries, fit):
    if (
        not isinstance(fit, list)
        or not 1 <= len(fit) <= 2
        or not entries[-1]
        or any(
            type(slot) is not int or not 0 <= slot < len(entries[-1][0]) or rule not in ("close", "diverse")
            for slot, rule in fit
        )
        or len({slot for slot, _ in fit}) != len(fit)
    ):
        raise ValueError("Poziții Fixed Share 5/40 nevalide.")
    return [
        dict(version=3, edits=[dict(rule=rule, anchor=list(entry[0][slot])) for slot, rule in fit])
        if entry
        else None
        for entry in entries
    ]


def _hits(series):
    return [sum(int(v >= k) for v in series) for k in (4, 5)]


def _peak(draw, rows):
    return max(len(draw.intersection(row)) for row in rows)


def challenge_540(choices, proof, key, pairs, code):
    """Control the complete projection, then refit one or two distinct positions on WFV."""
    floor = proof["integral_floor"]
    template = floor["next_key"]
    start = floor["start"]
    if (
        template.startswith("LR ")
        or any(floor["sources"][j] != template for j in floor["choice"])
        or len(floor["selected_series"]) + start != len(choices.draws)
    ):
        return None
    entries = projections(choices, choices.days, code, pairs, template)
    if not entries[start]:
        return None
    actual = list(map(set, choices.draws))
    baseline = floor["selected_series"]
    direct = []
    compact = []
    for j, i in enumerate(range(start, len(actual))):
        base = choices.rows(template, i)
        if _peak(actual[i], base) != baseline[j]:
            return None
        rows, cycles = entries[i]
        value = _peak(actual[i], rows)
        direct.append(value)
        compact.append(value if cycles <= 2 else baseline[j])
    before = _hits(baseline)
    valid = []
    for name, control in (("full", direct), ("compact", compact)):
        after = _hits(control)
        if (
            after[0] >= before[0]
            and after[1] > before[1]
            and all(x < 5 or y >= 5 for x, y in zip(baseline, control))
        ):
            valid.append((after[::-1], name, control))
    if not valid:
        return None
    _, gate, control = max(valid)
    original = proof["selected_series"]
    slots = set()
    for i, draw in enumerate(actual):
        if entries[i] and original[i] < 5:
            slots.update(j for j, r in enumerate(entries[i][0]) if draw.issuperset(r))
    if not slots:
        return None
    base = [choices.rows(key, i) for i in range(len(actual) + 1)]
    active = base
    selected = list(original)
    fit = []
    for _ in range(2):
        best = None
        for slot in sorted(slots):
            for rule in ("close", "diverse"):
                step = route_for(entries, [[slot, rule]])
                next_rows = transfer("5/40", active[-1], step[-1]["edits"][0])
                if next_rows == active[-1] or next_rows == base[-1]:
                    continue
                series = []
                mixed = []
                for i, draw in enumerate(actual):
                    rows = transfer("5/40", active[i], step[i]["edits"][0]) if step[i] else active[i]
                    mixed.append(rows)
                    value = _peak(draw, rows)
                    series.append(value)
                    if selected[i] >= 5 and value < 5:
                        break
                if len(series) != len(actual) or any(x >= 5 and y < 5 for x, y in zip(selected, series)):
                    continue
                windows = [
                    (_hits(selected[a:]), _hits(series[a:])) for a in (0, proof["control_start"], start)
                ]
                if windows[0][0][1] >= windows[0][1][1] or any(
                    x > y for pair in windows for x, y in zip(*pair)
                ):
                    continue
                counts = [covered("5/40", next_rows, k) for k in (5, 4)]
                rank = (*windows[0][1][::-1], *counts)
                if best is None or rank > best[0]:
                    best = rank, slot, rule, series, [*mixed, next_rows]
        if not best:
            break
        _, slot, rule, selected, active = best
        slots.remove(slot)
        fit.append([slot, rule])
    if not fit or any(x >= 5 and y < 5 for x, y in zip(control, selected[start:])):
        return None
    plan = dict(
        rows=len(control),
        before=before,
        after=_hits(control),
        selected_series=control,
        direct_series=direct,
        method="fixed_share_540",
        template=template,
        gate=gate,
        fit=fit,
    )
    return route_for(entries, fit), plan
