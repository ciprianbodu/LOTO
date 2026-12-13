"""Compare Romanian reduced-scheme suggestions at a user-selected budget."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import comb, gcd, isfinite
from random import Random

import numpy as np

from covering.lr_any_prize_649 import recommend_649
from covering.lr_any_prize_joker import recommend_joker_any_prize
from covering.lr_catalog_cache import catalog_cache, refresh_catalog
from covering.lr_portfolio import cost_bani, recommend_main_hits
from loto_enterprise.core.lotteries import games_for_country
from loto_enterprise.core.ro_text import lei_text

MIN_BUDGET_LEI = 100
DEFAULT_BUDGET_LEI = 200
FOUR_PLUS = "four_plus"
ANY_PRIZE = "any_prize"
SINGLE_SCHEME_MODE = "nearest_single_scheme"
# Several official zones, adopted only when every protected threshold is at
# least as high as the nearest single zone and the typed budget still covers them.
CERTIFIED_PORTFOLIO_MODE = "certified_portfolio"


def single_scheme_mode(mode):
    """True only for the one-zone rule. A certified portfolio is a different layout."""
    if mode is None or mode == CERTIFIED_PORTFOLIO_MODE:
        return False
    if mode != SINGLE_SCHEME_MODE:
        raise ValueError(f"Mod de buget LR necunoscut: {mode!r}.")
    return True


def selects_official_layout(mode):
    """Rebuild the recommendation shown for a typed amount, including a certified portfolio."""
    if mode is None:
        return False
    if mode not in (SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE):
        raise ValueError(f"Mod de buget LR necunoscut: {mode!r}.")
    return True


def official_layout_options(mode):
    """Replay the recorded one-zone or certified multi-zone budget rule."""
    return {"single_scheme": selects_official_layout(mode), "allow_portfolio": mode == CERTIFIED_PORTFOLIO_MODE}


def scheme_price_bani(lot, scheme) -> int:
    """Cost of every variant in one official zone, including its physical ticket fee."""
    return cost_bani(scheme.size, 1, round(lot.price * 100), lot.per_ticket)


def nearest_single_scheme(lot, target_bani):
    """Choose by distance to the full price, then lower cost and official code."""
    from covering.lr_schemes import complete_lr_schemes

    priced = ((scheme, scheme_price_bani(lot, scheme)) for scheme in complete_lr_schemes(lot.game_id))
    return min(priced, key=lambda pair: (abs(pair[1] - target_bani), pair[1], pair[0].code))


def _single_scheme_plan(lot, target_bani, objective):
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators

    scheme, price = nearest_single_scheme(lot, target_bani)
    if objective == ANY_PRIZE and lot.geo.second:
        denominator, attained, _ = _joker_prize_counts(scheme)
    else:
        threshold = 3 if objective == ANY_PRIZE and lot.game_id == "6/49" else 4
        attained = scheme_numerators(scheme)[threshold]
        denominator = comb(lot.max_n, lot.draw_n)
    return {
        "codes": [scheme.code], "example_pools": [list(range(1, scheme.n + 1))],
        "price_bani": price, "variants": scheme.size, "attained": attained,
        "denominator": denominator, "upper": None, "optimal": False, "anchor_size": 0,
    }


@catalog_cache(maxsize=4)
def _catalog_price_bounds() -> tuple[int, int]:
    """The caller refreshes the catalogue revision, which also covers prices and fees."""
    from covering import lr_schemes

    prices = [
        scheme_price_bani(lot, scheme)
        for lot in games_for_country("RO") for scheme in lr_schemes.lr_schemes(lot.game_id)
    ]
    return min(prices, default=MIN_BUDGET_LEI * 100), max(prices, default=MIN_BUDGET_LEI * 100)


def scheme_budget_bounds_bani() -> tuple[int, int]:
    """Prices of the cheapest and most expensive official zones in the active RO catalogue."""
    from covering import lr_schemes
    refresh_catalog(lr_schemes.LR_DIR)
    return _catalog_price_bounds()


def maximum_scheme_budget_bani() -> int:
    return scheme_budget_bounds_bani()[1]


def budget_in_bani(lei: int | float) -> int:
    if type(lei) is int:
        return lei * 100
    if type(lei) is float and isfinite(lei):
        bani = Fraction(str(lei)) * 100
        if bani.denominator == 1:
            return bani.numerator
    raise ValueError("Bugetul trebuie exprimat în lei, cu cel mult două zecimale.")


def budget_in_lei(bani: int) -> int | float:
    return bani // 100 if bani % 100 == 0 else bani / 100


def scoring_width(plan) -> int:
    """How many ranked main numbers the played official zones need."""
    stored = plan.get("played_width")
    if type(stored) is int and stored > 0:
        return stored
    from covering.lr_pool_budget import required_pool_size

    if plan.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
        return required_pool_size(plan)
    from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme

    return budget_plan_scheme(plan).n


def played_joker_slots(plan, requested) -> int:
    """Joker balls required by the zone labels, at least the requested pool."""
    stored = plan.get("catalog_joker_slots")
    if type(stored) is int:
        if stored <= 0:
            return 0
        if type(requested) is not int or requested < 1:
            requested = 1
        return max(requested, stored)
    labels = [
        zone["joker"] for ticket in plan.get("tickets") or () for zone in ticket
        if isinstance(zone.get("joker"), int) and not isinstance(zone.get("joker"), bool)
    ]
    if not labels:
        return 0
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        requested = 1
    return max(requested, *labels)


def _build_pairwise_pools(ns: tuple[int, ...], room: int, p_max: int) -> tuple[int, tuple[tuple[int, ...], ...]] | None:
    """Place zones inside 1..room so every pair of zones shares at most p_max positions."""
    total = sum(ns)
    need_save = max(0, total - room)
    if need_save == 0:
        pools = []
        offset = 0
        for size in ns:
            pools.append(tuple(range(offset + 1, offset + size + 1)))
            offset += size
        return offset, tuple(pools)
    pairs = list(combinations(range(len(ns)), 2))
    if p_max <= 0 or need_save > len(pairs) * p_max:
        return None
    remaining = list(ns)
    allocated = {pair: 0 for pair in pairs}
    for _ in range(need_save):
        available = [
            pair for pair in pairs
            if allocated[pair] < p_max and remaining[pair[0]] > 0 and remaining[pair[1]] > 0
        ]
        if not available:
            return None
        chosen = max(
            available,
            key=lambda p: (min(remaining[p[0]], remaining[p[1]]), remaining[p[0]] + remaining[p[1]], -p[0], -p[1]),
        )
        allocated[chosen] += 1
        remaining[chosen[0]] -= 1
        remaining[chosen[1]] -= 1
    zone_lists: list[list[int]] = [[] for _ in ns]
    position = 1
    for (left, right), shared in allocated.items():
        if shared:
            block = range(position, position + shared)
            position += shared
            zone_lists[left].extend(block)
            zone_lists[right].extend(block)
    for idx, priv_count in enumerate(remaining):
        zone_lists[idx].extend(range(position, position + priv_count))
        position += priv_count
    return position - 1, tuple(tuple(sorted(items)) for items in zone_lists)


def _build_anchor_and_pairwise_pools(ns: tuple[int, ...], room: int, p_max: int):
    """Try pairwise-only sharing first, then 1..p_max global anchors plus remaining pairwise sharing."""
    built = _build_pairwise_pools(ns, room, p_max)
    if built is not None or p_max <= 0:
        return built
    for anchor_count in range(1, p_max + 1):
        if any(size <= anchor_count for size in ns):
            continue
        rem = tuple(size - anchor_count for size in ns)
        sub = _build_pairwise_pools(rem, room - anchor_count, p_max - anchor_count)
        if sub is not None:
            sub_width, sub_pools = sub
            anchor = tuple(range(1, anchor_count + 1))
            pools = tuple(anchor + tuple(pos + anchor_count for pos in pool) for pool in sub_pools)
            return anchor_count + sub_width, pools
    return None


@catalog_cache(maxsize=1024)
def _exact_portfolio_aux(
    game_id: str, codes: tuple[int, ...], pools: tuple[tuple[int, ...], ...],
) -> tuple[int, int | None, int | None]:
    """Exact 3+ numerator (and Joker any_prize, exact 2+J) for concrete positional zones."""
    from covering.lr_any_prize_joker import _convolve, _losing_subsets
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators
    from covering.lr_selection import resolve_lr_scheme
    from loto_enterprise.core.lotteries import require_lottery

    lot = require_lottery(game_id, "RO")
    pieces = [resolve_lr_scheme(game_id, code) for code in codes]
    width = max(max(pool) for pool in pools)
    drawn, max_n = lot.draw_n, lot.max_n
    joker_urn = lot.geo.second.max_n if lot.geo.second else 0
    joker_2j = sum(_joker_prize_counts(piece)[2] for piece in pieces) if joker_urn else None

    if sum(len(pool) for pool in pools) == width:
        if drawn == 6:
            triples = [len({t for row in s.variants for t in combinations(row, 3)}) for s in pieces]
            joint = sum(triples[i] * triples[j] for i, j in combinations(range(len(pieces)), 2))
            three_plus = sum(scheme_numerators(s)[3] for s in pieces) - joint
        else:
            three_plus = sum(scheme_numerators(s)[3] for s in pieces)
        if not joker_urn:
            return three_plus, None, None
        no_three = (1,) + (0,) * drawn
        one_matches = (0,) * (drawn + 1)
        for piece in pieces:
            profile = _losing_subsets(piece, drawn)
            prev_matches = _convolve(one_matches, profile)
            one_matches = tuple(a + b for a, b in zip(prev_matches, no_three))
            no_three = _convolve(no_three, profile)
        outside = max_n - width
        losses = sum(
            ((joker_urn - len(pieces)) * no_three[k] + one_matches[k]) * comb(outside, drawn - k)
            for k in range(drawn + 1) if 0 <= drawn - k <= outside
        )
        return three_plus, joker_urn * comb(max_n, drawn) - losses, joker_2j

    counts, joker_any, joker_2j, _ = _exact_union_numerators(game_id, codes, pools)
    return counts[3], joker_any, joker_2j


@lru_cache(maxsize=64)
def _intersection_masks(width, h):
    """Only enumerate playable draw intersections, never the entire 2**width space."""
    masks = np.fromiter(
        (sum(1 << b for b in combo) for combo in combinations(range(width), h)),
        dtype=np.uint32, count=comb(width, h),
    )
    masks.flags.writeable = False
    return masks


@lru_cache(maxsize=64)
def _zone_hits(size, rows):
    from covering.probability import subset_hit_table

    _, hits = subset_hit_table(size, rows)
    hits.flags.writeable = False
    return hits


_BLOCK_BITS = 12  # Two 4096-entry lookups for the standard 24-position portfolio.
_BLOCK_MASK = (1 << _BLOCK_BITS) - 1


@lru_cache(maxsize=256)
def _projection_tables(pool):
    """Map each block of union positions into the official zone's local order."""
    masks = np.arange(1 << _BLOCK_BITS, dtype=np.uint32)
    tables = []
    for offset in range(0, max(pool), _BLOCK_BITS):
        table = np.zeros_like(masks)
        for index, position in enumerate(pool):
            bit = position - 1 - offset
            if 0 <= bit < _BLOCK_BITS:
                table |= ((masks >> bit) & 1) << index
        table.flags.writeable = False
        tables.append(table)
    return tuple(tables)


def _local_masks(subsets, pool):
    """Reuse the projection across all intersection sizes of this placement."""
    tables = _projection_tables(pool)
    local = tables[0][subsets & _BLOCK_MASK]
    for i, table in enumerate(tables[1:], 1):
        local |= table[(subsets >> (i * _BLOCK_BITS)) & _BLOCK_MASK]
    return local


@catalog_cache(maxsize=512)
def _exact_union_numerators(
    game_id: str, codes: tuple[int, ...], pools: tuple[tuple[int, ...], ...],
) -> tuple[dict[int, int], int | None, int | None, int]:
    """Count each outcome once across the union of complete LR zones.

    Project each intersection onto each zone's local hit table. The largest
    table value is the best single paid row, even when several zones win.
    Each Joker zone has its own distinct Urna 2 ball.
    """
    from covering.lr_schemes import _joker_prize_counts
    from covering.lr_selection import resolve_lr_scheme
    from loto_enterprise.core.lotteries import require_lottery

    lot = require_lottery(game_id, "RO")
    pieces = [resolve_lr_scheme(game_id, code) for code in codes]
    width = max(max(pool) for pool in pools)
    drawn, max_n = lot.draw_n, lot.max_n
    joker_urn = lot.geo.second.max_n if lot.geo.second else 0
    joker_2j = sum(_joker_prize_counts(piece)[2] for piece in pieces) if joker_urn else None
    rows = {
        sum(1 << (pool[p - 1] - 1) for p in row)
        for piece, pool in zip(pieces, pools, strict=True) for row in piece.variants
    }
    distinct_variants = len(rows)
    tables = [_zone_hits(piece.n, piece._position_data[0]) for piece in pieces]
    outside = max_n - width
    counts = {t: 0 for t in range(3, lot.pick_n + 1)}
    joker_any = 0
    for h in range(1, min(width, drawn) + 1):
        if drawn - h > outside or (h < 3 and not joker_urn):
            continue
        weight = comb(outside, drawn - h)
        subsets = _intersection_masks(width, h)
        best_hits = np.zeros(len(subsets), dtype=np.uint8)
        touched = []
        for pool, table in zip(pools, tables, strict=True):
            hits = table[_local_masks(subsets, pool)]
            np.maximum(best_hits, hits, out=best_hits)
            if joker_urn:
                touched.append(hits > 0)
        for t in range(3, lot.pick_n + 1):
            if h >= t:
                counts[t] += int(np.count_nonzero(best_hits >= t)) * weight
        if joker_urn:
            win3 = best_hits >= 3
            c3 = int(np.count_nonzero(win3))
            joker_any += (joker_urn - len(pieces)) * c3 * weight
            for matched in touched:
                joker_any += int(np.count_nonzero(win3 | matched)) * weight
    return counts, (joker_any if joker_urn else None), joker_2j, distinct_variants


def _portfolio_room(lot):
    from covering.lr_pool_ranking import LR_RESTRICTED_RANGE, lr_pool_capacity

    low, high = LR_RESTRICTED_RANGE
    return min(lr_pool_capacity(range(1, lot.max_n + 1)), lr_pool_capacity(range(low, high + 1)))


def _joker_ranks(group):
    """Larger zones receive the first distinct Urna 2 ranks."""
    assigned = [0] * len(group)
    order = sorted(range(len(group)), key=lambda i: (-group[i].size, -group[i].n, i))
    for rank, zone_idx in enumerate(order, start=1):
        assigned[zone_idx] = rank
    return assigned


def _split_placements(sizes, room, pick):
    """Share a position between at most two zones, never enough to repeat a paid row."""
    for limit in range(1, pick):
        built = _build_pairwise_pools(sizes, room, limit)
        if built is not None:
            break
    else:
        return
    width, pools = built
    # Relabel the whole union bijectively. Sorting each zone afterwards preserves
    # the terminal's order while varying which of its positions are shared.
    for step in range(1, width):
        if gcd(width, step) == 1:
            yield tuple(tuple(sorted(1 + (p - 1) * step % width for p in pool)) for pool in pools)


@lru_cache(maxsize=256)
def _balanced_placements(sizes, room):
    """Spread each zone over the least used positions, then limit pair overlaps.

    The fixed tie breaks vary which positions become neighbours in an official
    (sorted) zone. Neither the draw history nor the user's numbers enter here.
    """
    width = min(sum(sizes), room)
    if max(sizes) > width:
        return ()
    if width == sum(sizes):
        return (_build_pairwise_pools(sizes, width, 0)[1],)

    placements = []
    for seed in range(12):
        rng = Random(seed)
        order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
        if seed % 3 == 1:
            rng.shuffle(order)
        owners = [[] for _ in range(width)]
        zones = [[] for _ in sizes]
        for i in order:
            shared = [0] * len(sizes)

            def priority(pos):
                overlap = sum(shared[other] ** 2 for other in owners[pos])
                return len(owners[pos]), overlap, rng.random()

            for _ in range(sizes[i]):
                pos = min((p for p in range(width) if i not in owners[p]), key=priority)
                zones[i].append(pos + 1)
                for other in owners[pos]:
                    shared[other] += 1
                owners[pos].append(i)
        placement = tuple(tuple(sorted(zone)) for zone in zones)
        if placement not in placements:
            placements.append(placement)
    return tuple(placements)


def _split_groups(game_id, variants, first, slots, position_limit):
    """Enumerate equal-size partitions into whole codes, ordered by catalogue code."""
    from covering.lr_schemes import complete_lr_schemes

    schemes = complete_lr_schemes(game_id)
    minimum = min(s.size for s in schemes)
    last = min(slots, variants // minimum)
    if position_limit is not None:
        last = min(last, position_limit // min(s.n for s in schemes))
    for count in range(first, last + 1):
        eligible = [s for s in schemes if s.size + (count - 1) * minimum <= variants]
        for group in combinations_with_replacement(eligible, count):
            if sum(s.size for s in group) != variants:
                continue
            if position_limit is None or sum(s.n for s in group) <= position_limit:
                yield group


@catalog_cache(maxsize=256)
def _same_price_improvement(game_id, codes, pools, objective, rebalance):
    """Protect the exact incumbent profile at each stage of the search."""
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators
    from covering.lr_selection import resolve_lr_scheme
    from loto_enterprise.core.lotteries import require_lottery

    lot = require_lottery(game_id, "RO")
    slips = (len(codes) + lot.per_ticket - 1) // lot.per_ticket
    slots = slips * lot.per_ticket
    if lot.geo.second:
        slots = min(slots, lot.geo.second.max_n)
    # First use free zones as before. Then reconsider even full tickets, with
    # exactly the same number of physical slips (and therefore the same fee).
    first = max(2, (slips - 1) * lot.per_ticket + 1) if rebalance else max(3, len(codes) + 1)
    if first > slots:
        return None
    room = _portfolio_room(lot)
    variants = sum(resolve_lr_scheme(game_id, code).size for code in codes)
    groups = list(_split_groups(game_id, variants, first, slots, None if rebalance else 2 * room))
    if not groups:
        return None

    floor, base_any, base_two, _ = _exact_union_numerators(game_id, codes, pools)
    bonus_objective = objective == ANY_PRIZE and lot.geo.second is not None
    threshold = 3 if objective == ANY_PRIZE and game_id == "6/49" else 4
    previous = base_any if bonus_objective else floor[threshold]
    best = None
    best_rank = ()
    candidates = []
    for group in groups:
        # A union cannot exceed the sum of its individual numerators.
        upper = {t: sum(scheme_numerators(s)[t] for s in group) for t in floor}
        if any(upper[t] < floor[t] for t in floor):
            continue
        if not bonus_objective and upper[threshold] <= previous:
            continue
        if rebalance and upper[4] <= floor[4]:
            continue
        if lot.geo.second and sum(_joker_prize_counts(s)[2] for s in group) < base_two:
            continue
        candidates.append((upper[4], group))

    if rebalance:
        candidates.sort(key=lambda item: -item[0])
    ranked_by_four = rebalance and threshold == 4 and not bonus_objective
    for bound, group in candidates:
        if ranked_by_four and best_rank and bound < best_rank[0]:
            break
        candidate = tuple(s.code for s in group)
        sizes = tuple(s.n for s in group)
        placements = (
            _balanced_placements(sizes, room)
            if rebalance
            else _split_placements(sizes, room, lot.pick_n)
        )
        for placement in placements:
            counts, any_prize, two, distinct = _exact_union_numerators(game_id, candidate, placement)
            if distinct != variants or any(counts[t] < floor[t] for t in floor):
                continue
            if rebalance and counts[4] <= floor[4]:
                continue
            if lot.geo.second and (any_prize < base_any or two < base_two):
                continue
            primary = any_prize if bonus_objective else counts[threshold]
            rank = (primary, counts[4], counts[5], counts.get(6, 0), counts[3], any_prize, two)
            if primary > previous and rank > best_rank:
                best_rank = rank
                jokers = tuple(_joker_ranks(group)) if lot.geo.second else ()
                best = candidate, placement, primary, jokers
    return best


def _expanded_plan(lot, plan, budget_bani, objective):
    """Keep the original split as the floor for a second, less constrained search."""
    if plan["price_bani"] > budget_bani:
        return None
    codes = tuple(plan["codes"])
    pools = tuple(map(tuple, plan["example_pools"]))
    split = _same_price_improvement(lot.game_id, codes, pools, objective, rebalance=False)
    if split is not None:
        codes, pools = split[:2]
    best = _same_price_improvement(lot.game_id, codes, pools, objective, rebalance=True) or split
    if best is None:
        return None
    codes, pools, primary, jokers = best
    return {
        **plan, "codes": list(codes), "example_pools": list(map(list, pools)), "attained": primary,
        **({"joker_numbers": list(jokers)} if jokers else {}),
        "anchor_size": max(len(set(a) & set(b)) for a, b in combinations(pools, 2)),
    }


@catalog_cache(maxsize=32)
def _certified_candidates(game_id: str, budget_bani: int | None = None) -> tuple[dict, ...]:
    """Enumerate all pairwise-disjoint-4+ official LR zone multisets fitting the 5–40 base."""
    from covering.lr_schemes import complete_lr_schemes, scheme_numerators
    from loto_enterprise.core.lotteries import require_lottery

    lot = require_lottery(game_id, "RO")
    room = _portfolio_room(lot)
    schemes = complete_lr_schemes(game_id)
    if not schemes:
        return ()
    unit = round(lot.price * 100)
    if budget_bani is not None:
        cheapest = min(s.size for s in schemes)
        schemes = tuple(s for s in schemes if cost_bani(s.size + cheapest, 2, unit, lot.per_ticket) <= budget_bani)
        if not schemes:
            return ()
    exact = {s.code: scheme_numerators(s) for s in schemes}
    p_max = 2 * 4 - lot.draw_n - 1
    min_n = min(s.n for s in schemes)
    max_zones = min(
        1 + 2 * (room - 1) // max(1, min_n - 1),
        lot.geo.second.max_n if lot.geo.second else 7,
        8,
    )
    thresholds = tuple(range(4, lot.pick_n + 1))
    denominator = comb(lot.max_n, lot.draw_n)
    found = []
    for count in range(2, max_zones + 1):
        for group in combinations_with_replacement(schemes, count):
            variants = sum(s.size for s in group)
            price = cost_bani(variants, count, unit, lot.per_ticket)
            if budget_bani is not None and price > budget_bani:
                continue
            built = _build_anchor_and_pairwise_pools(tuple(s.n for s in group), room, p_max)
            if built is None:
                continue
            width, pools = built
            counts = {t: sum(exact[s.code][t] for s in group) for t in thresholds}
            codes = tuple(s.code for s in group)
            joker_numbers = _joker_ranks(group) if lot.geo.second else None
            found.append({
                "codes": list(codes),
                "codes_key": codes,
                "pools_key": pools,
                "example_pools": [list(p) for p in pools],
                "joker_numbers": joker_numbers,
                "price_bani": price,
                "variants": variants,
                "attained": counts[4],
                "counts": counts,
                "denominator": denominator,
                "upper": None,
                "optimal": False,
                "anchor_size": max((len(set(a) & set(b)) for a, b in combinations(pools, 2)), default=0),
                "width": width,
            })
    return tuple(found)


@catalog_cache(maxsize=32)
def _exact_overlap_candidates(game_id: str, budget_bani: int) -> tuple[dict, ...]:
    """2-zone overlapping LR portfolios inside the 5–40 base with exact union numerators and zero duplicate bets."""
    from covering.lr_schemes import complete_lr_schemes
    from loto_enterprise.core.lotteries import require_lottery

    lot = require_lottery(game_id, "RO")
    room = _portfolio_room(lot)
    schemes = complete_lr_schemes(game_id)
    unit = round(lot.price * 100)
    p_max = 2 * 4 - lot.draw_n - 1
    thresholds = tuple(range(4, lot.pick_n + 1))
    denominator = comb(lot.max_n, lot.draw_n)
    found = []
    for s1, s2 in combinations_with_replacement(schemes, 2):
        if max(s1.n, s2.n) > room:
            continue
        shared = s1.n + s2.n - room
        variants = s1.size + s2.size
        price = cost_bani(variants, 2, unit, lot.per_ticket)
        if shared <= p_max or price > budget_bani:
            continue
        p1 = tuple(range(1, s1.n + 1))
        p2 = tuple(range(1, shared + 1)) + tuple(range(s1.n + 1, s1.n + 1 + s2.n - shared))
        pools = (p1, p2)
        codes = (s1.code, s2.code)
        counts_all, joker_any, joker_2j, distinct_variants = _exact_union_numerators(game_id, codes, pools)
        if distinct_variants != variants:
            continue
        joker_numbers = _joker_ranks((s1, s2)) if lot.geo.second else None
        counts = {t: counts_all[t] for t in thresholds}
        found.append({
            "codes": list(codes),
            "codes_key": codes,
            "pools_key": pools,
            "example_pools": [list(p) for p in pools],
            "joker_numbers": joker_numbers,
            "price_bani": price,
            "variants": variants,
            "attained": counts[4],
            "counts": counts,
            "three_plus": counts_all[3],
            "joker_any": joker_any,
            "joker_2j": joker_2j,
            "denominator": denominator,
            "upper": None,
            "optimal": False,
            "anchor_size": shared,
            "width": room,
        })
    return tuple(found)


def _portfolio_dominates(lot, scheme, portfolio, budget_bani, objective: str = FOUR_PLUS) -> bool:
    """Adopt the portfolio only when it fits the 5–40 base and no threshold from 3 falls."""
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators
    from covering.lr_selection import resolve_lr_scheme

    codes = tuple(portfolio.get("codes") or ())
    if portfolio.get("price_bani", budget_bani + 1) > budget_bani or len(codes) < 2 or codes == (scheme.code,):
        return False
    if lot.geo.second and len(codes) > lot.geo.second.max_n:
        return False
    pools = tuple(tuple(pool) for pool in (portfolio.get("example_pools") or ()))
    pieces = [resolve_lr_scheme(lot.game_id, code) for code in codes]
    variants = sum(piece.size for piece in pieces)
    price = cost_bani(variants, len(codes), round(lot.price * 100), lot.per_ticket)
    if portfolio.get("variants") != variants or portfolio.get("price_bani") != price:
        return False
    if lot.geo.second and portfolio.get("joker_numbers") != _joker_ranks(pieces):
        return False
    if len(pools) != len(codes) or any(
        len(pool) != piece.n or tuple(sorted(set(pool))) != pool for pool, piece in zip(pools, pieces)
    ):
        return False
    width = max(max(pool) for pool in pools)
    room = _portfolio_room(lot)
    if width > room or any(min(pool) < 1 for pool in pools):
        return False
    max_pair_shared = max((len(set(a) & set(b)) for a, b in combinations(pools, 2)), default=0)
    baseline = scheme_numerators(scheme)
    p_max = 2 * 4 - lot.draw_n - 1
    if max_pair_shared <= p_max:
        counts = {}
        for threshold in range(4, lot.pick_n + 1):
            if max_pair_shared >= 2 * threshold - lot.draw_n:
                return False
            counts[threshold] = sum(scheme_numerators(piece)[threshold] for piece in pieces)
        if any(counts[threshold] < baseline[threshold] for threshold in counts):
            return False
        three_plus, joker_any, joker_2j = _exact_portfolio_aux(lot.game_id, codes, pools)
    else:
        counts_all, joker_any, joker_2j, distinct_variants = _exact_union_numerators(lot.game_id, codes, pools)
        if distinct_variants != variants:
            return False
        counts = {t: counts_all[t] for t in range(4, lot.pick_n + 1)}
        if any(counts[threshold] < baseline[threshold] for threshold in counts):
            return False
        three_plus = counts_all[3]
    if three_plus < baseline[3]:
        return False
    base_any = base_2j = None
    if lot.geo.second:
        _, base_any, base_2j = _joker_prize_counts(scheme)
        if joker_any < base_any or joker_2j < base_2j:
            return False
    if objective == ANY_PRIZE and lot.geo.second:
        expected_denom = lot.geo.second.max_n * comb(lot.max_n, lot.draw_n)
        return (
            portfolio.get("denominator") == expected_denom
            and portfolio.get("attained") == joker_any
            and joker_any > base_any
        )
    if objective == ANY_PRIZE and lot.game_id == "6/49":
        return (
            portfolio.get("denominator") == comb(lot.max_n, lot.draw_n)
            and portfolio.get("attained") == three_plus
            and three_plus > baseline[3]
        )
    return (
        portfolio.get("denominator") == comb(lot.max_n, lot.draw_n)
        and counts[4] == portfolio.get("attained")
        and counts[4] > baseline[4]
    )


def _best_certified_portfolio(lot, scheme, budget_bani, objective: str = FOUR_PLUS) -> dict | None:
    """Best affordable multi-zone portfolio strictly dominating the nearest single scheme."""
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators

    baseline = scheme_numerators(scheme)
    base_any, base_2j = (_joker_prize_counts(scheme)[1:] if lot.geo.second else (None, None))
    main_hits = objective == FOUR_PLUS or lot.game_id == "5/40"
    candidates = (*_certified_candidates(lot.game_id, budget_bani), *_exact_overlap_candidates(lot.game_id, budget_bani))
    thresholds = range(4, lot.pick_n + 1)
    if main_hits:
        # One ranking across both geometry families. We can stop at the first viable
        # entry only after ranking all affordable candidates by the same exact counts.
        candidates = sorted(candidates, key=lambda item: (
            tuple(-item["counts"][t] for t in thresholds),
            item["price_bani"], len(item["codes_key"]), item["codes_key"],
        ))
    best_item = None
    best_key = None
    best_attained = 0
    denominator = comb(lot.max_n, lot.draw_n)
    if not main_hits and lot.geo.second:
        denominator *= lot.geo.second.max_n
    for item in candidates:
        counts = item["counts"]
        if any(counts[t] < baseline[t] for t in thresholds) or (main_hits and counts[4] <= baseline[4]):
            continue
        if "three_plus" in item:
            three_plus, joker_any, joker_2j = item["three_plus"], item["joker_any"], item["joker_2j"]
        else:
            three_plus, joker_any, joker_2j = _exact_portfolio_aux(lot.game_id, item["codes_key"], item["pools_key"])
        if three_plus < baseline[3] or (lot.geo.second and (joker_any < base_any or joker_2j < base_2j)):
            continue
        if main_hits:
            best_item, best_attained = item, counts[4]
            break
        if lot.geo.second:
            if joker_any <= base_any:
                continue
            primary = joker_any
            rank = (-primary, -counts[4], -counts[5], -three_plus, -joker_2j)
        else:
            if three_plus <= baseline[3]:
                continue
            primary = three_plus
            rank = (-primary, -counts[4], -counts[5], -counts[6])
        key = (*rank, item["price_bani"], len(item["codes_key"]), item["codes_key"])
        if best_key is None or key < best_key:
            best_key = key
            best_item, best_attained = item, primary
    if best_item is None:
        return None
    return {
        "codes": list(best_item["codes"]),
        "example_pools": [list(p) for p in best_item["pools_key"]],
        **({"joker_numbers": list(best_item["joker_numbers"])} if best_item["joker_numbers"] is not None else {}),
        "price_bani": best_item["price_bani"],
        "variants": best_item["variants"],
        "attained": best_attained,
        "denominator": denominator,
        "upper": None,
        "optimal": False,
        "anchor_size": best_item["anchor_size"],
    }


def recommend_games(
    budget_lei: int | float, objective: str, game_id: str | None = None, *, single_scheme=False, allow_portfolio=True,
) -> list[dict]:
    """Rank plans by exact probability. Manual official selection pins the nearest single zone."""
    from covering import lr_schemes
    refresh_catalog(lr_schemes.LR_DIR)
    budget_bani = budget_in_bani(budget_lei)
    minimum = _catalog_price_bounds()[0] if single_scheme else MIN_BUDGET_LEI * 100
    if budget_bani < minimum:
        raise ValueError(f"Bugetul trebuie să fie de cel puțin {lei_text(budget_in_lei(minimum))}.")
    if objective not in (FOUR_PLUS, ANY_PRIZE):
        raise ValueError(f"Obiectiv necunoscut: {objective!r}")

    games = games_for_country("RO")
    if game_id is not None:
        games = tuple(lot for lot in games if lot.game_id == game_id)
        if not games:
            raise ValueError(f"Joc necunoscut din catalogul românesc: {game_id!r}")

    results = []
    for lot in games:
        mode = None
        if single_scheme:
            plan = _single_scheme_plan(lot, budget_bani, objective)
            mode = SINGLE_SCHEME_MODE
            if allow_portfolio:
                scheme, _price = nearest_single_scheme(lot, budget_bani)
                candidate = _best_certified_portfolio(lot, scheme, budget_bani, objective)
                if candidate is not None and _portfolio_dominates(lot, scheme, candidate, budget_bani, objective):
                    plan = candidate
                    mode = CERTIFIED_PORTFOLIO_MODE
                expanded = _expanded_plan(lot, plan, budget_bani, objective)
                if expanded is not None and _portfolio_dominates(lot, scheme, expanded, budget_bani, objective):
                    plan = expanded
                    mode = CERTIFIED_PORTFOLIO_MODE
        elif objective == ANY_PRIZE and lot.game_id == "6/49":
            plan = recommend_649(budget_bani)
        elif objective == ANY_PRIZE and lot.game_id == "joker":
            plan = recommend_joker_any_prize(budget_bani)
        else:
            plan = recommend_main_hits(lot.game_id, budget_bani, threshold=4)
        if plan is None:
            continue

        codes = plan["codes"]
        joker_numbers = plan.get("joker_numbers")
        if joker_numbers is None:
            joker_numbers = list(range(1, len(codes) + 1)) if lot.game_id == "joker" else [None] * len(codes)
        zones = [
            {"code": code, "pool_size": len(numbers), "numbers": list(numbers), "joker": joker}
            for code, numbers, joker in zip(codes, plan["example_pools"], joker_numbers, strict=True)
        ]
        played_width = max((n for zone in zones for n in zone["numbers"]), default=0)
        catalog_joker_slots = max(
            (zone["joker"] for zone in zones if type(zone["joker"]) is int), default=0,
        )
        results.append({
            "game": lot.game_id,
            "game_name": lot.name,
            "objective": objective,
            "budget_bani": budget_bani,
            **({"budget_mode": mode, "played_width": played_width} if mode else {}),
            "catalog_joker_slots": catalog_joker_slots,
            "price_bani": plan["price_bani"],
            "variants": plan["variants"],
            "attained": plan["attained"],
            "denominator": plan["denominator"],
            "upper": plan.get("upper"),
            "optimal": plan["optimal"],
            "anchor_size": plan["anchor_size"],
            "tickets": [
                zones[start:start + lot.per_ticket]
                for start in range(0, len(zones), lot.per_ticket)
            ],
        })
    return sorted(
        results,
        key=lambda item: (
            -Fraction(item["attained"], item["denominator"]),
            item["price_bani"], item["game"],
        ),
    )
