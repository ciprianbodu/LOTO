"""Bounded-memory covering for pools beyond the local design catalogue.

Construction does not enumerate C(v, pick) tickets or allocate 2**v subsets.
The optional final certification covers pools 20..25 via exact bounded-draw-size
subset counts (at most C(25, 6) = 177,100 subsets). Every construction ticket
covers a previously uncovered target; an uncapped construction therefore
terminates with a verified classical cover, without claiming minimum size.
"""

from __future__ import annotations

import itertools
import logging
import math
import random
from functools import lru_cache

from covering.common import _coverage_ratio_pct, _sorted_pool

logger = logging.getLogger(__name__)

# Existing designs, optimizers and their cache identities remain untouched.
LEGACY_MAX_POOL = 19
MAX_UNCAPPED_FULL_TICKETS = 100_000
MAX_UNCAPPED_TARGETS = 250_000
MAX_BUDGET_TICKETS = 100_000
MAX_CONDITIONAL_TARGETS = 20_000_000
_COVERAGE_BATCH = 32_768
_TARGET_CANDIDATES = 6
_GLOBAL_CANDIDATES = 6
# Rafinarea locala a coverului cu plafon (2026-10-31): schimbari de cate un
# bilet care cresc lexicografic (grupele de g acoperite, grupele de g+1
# acoperite), pastrand numarul de bilete, biletele distincte si pozitiile
# jucate. Determinista (RNG local, seed din geometrie), cu buget de evaluari.
_REFINE_MAX_CAP = 4096
_REFINE_MAX_PASSES = 24
_REFINE_CANDIDATES = 48
_REFINE_MAX_EVALS = 400_000
MAX_CERTIFIED_DRAW = 6
MAX_CERTIFIED_LARGE_POOL = 25
MAX_CERTIFIED_UNCAPPED_TICKETS = 1024


def validate_large_pool_request(v, pick, guarantee, max_variants=0, condition=None):
    """Reject a huge unlimited system before allocating its combinations.

    A finite budget bounds both the returned tickets and the construction's
    memory. The defaults (4-cover of 49/40/45 numbers) fit the unlimited target
    limit. A six-number guarantee on all 49 numbers does not.
    """
    v, pick, guarantee = int(v), int(pick), int(guarantee)
    cap = int(max_variants or 0)
    if pick < 1 or guarantee < 1 or guarantee > pick:
        raise ValueError(f"Invalid covering geometry: pick={pick}, guarantee={guarantee}")
    if cap < 0:
        raise ValueError("Plafonul de variante trebuie să fie zero sau pozitiv.")
    if cap > MAX_BUDGET_TICKETS:
        raise ValueError(
            f"Alege un plafon de cel mult {MAX_BUDGET_TICKETS:,} variante pentru pool-ul extins."
        )
    c = guarantee if condition is None else int(condition)
    if c < guarantee or c > v:
        raise ValueError(f"Invalid condition={c} for guarantee={guarantee}, pool={v}")
    if v < pick:
        return
    count = math.comb(v, guarantee)
    limit = MAX_UNCAPPED_FULL_TICKETS if guarantee == pick else MAX_UNCAPPED_TARGETS
    if cap == 0 and count > limit:
        label = "variante" if guarantee == pick else "grupe de acoperit"
        raise ValueError(
            f"Pool-ul de {v} numere cu garanția {guarantee} cere {count:,} {label}. "
            "Stabilește un plafon pozitiv de variante pentru acest sistem."
        )
    conditional = math.comb(v, c)
    if c != guarantee and conditional > MAX_CONDITIONAL_TARGETS:
        raise ValueError(
            f"Acoperirea exactă «{guarantee} dacă {c}» are {conditional:,} grupe; "
            "alege o condiție mai mică."
        )


def _subset_masks(ticket_bits, guarantee):
    return tuple(sum(part) for part in itertools.combinations(ticket_bits, guarantee))


def _legacy_refine_capped_cover(v, pick, guarantee, cap, tickets):
    """Compatibility search with cached subgroups and unchanged output.

    Deliberately retain the conservative old estimate, including its treatment
    of common groups, to preserve all existing designs outside the certified
    path. It never overestimates a replacement's classical-coverage gain.
    Candidate and selected-ticket subgroups are cached without reordering the
    updates, so the deterministic search follows exactly the previous path.
    """
    g = int(guarantee)
    g1 = g + 1
    if g1 > pick or cap <= 1 or len(tickets) != cap:
        return tuple(tickets)
    rng = random.Random((v << 24) | (pick << 16) | (g << 8) | 0x5EED)
    sel = [tuple(t) for t in tickets]
    sel_set = set(sel)
    cnt_g: dict = {}
    cnt_g1: dict = {}
    pos: dict = {}
    uncovered_g: set = set(itertools.combinations(range(v), g))
    def groups(ticket):
        return (tuple(itertools.combinations(ticket, g)),
                tuple(itertools.combinations(ticket, g1)))

    selected_groups = [groups(t) for t in sel]
    for t, (groups_g, groups_g1) in zip(sel, selected_groups):
        for c in groups_g:
            cnt_g[c] = cnt_g.get(c, 0) + 1
            uncovered_g.discard(c)
        for c in groups_g1:
            cnt_g1[c] = cnt_g1.get(c, 0) + 1
        for p in t:
            pos[p] = pos.get(p, 0) + 1
    universe = range(v)
    evals = 0

    def apply(i, j, candidate_groups):
        ti = sel[i]
        tj = j
        old_g, old_g1 = selected_groups[i]
        new_g, new_g1 = candidate_groups
        sel_set.discard(ti)
        sel_set.add(tj)
        for c in old_g:
            cnt_g[c] -= 1
            if cnt_g[c] == 0:
                del cnt_g[c]
                uncovered_g.add(c)
        for c in new_g:
            if c not in cnt_g:
                uncovered_g.discard(c)
            cnt_g[c] = cnt_g.get(c, 0) + 1
        for c in old_g1:
            cnt_g1[c] -= 1
            if cnt_g1[c] == 0:
                del cnt_g1[c]
        for c in new_g1:
            cnt_g1[c] = cnt_g1.get(c, 0) + 1
        for p in ti:
            pos[p] -= 1
        for p in tj:
            pos[p] = pos.get(p, 0) + 1
        sel[i] = tj
        selected_groups[i] = candidate_groups

    for _pas in range(_REFINE_MAX_PASSES):
        improved = False
        pool_cands = list(uncovered_g)
        rng.shuffle(pool_cands)
        cands = []
        for tgt in pool_cands[: _REFINE_CANDIDATES // 2]:
            rest = [x for x in universe if x not in tgt]
            cands.append(tuple(sorted(tgt + tuple(rng.sample(rest, pick - g)))))
        for _ in range(_REFINE_CANDIDATES - len(cands)):
            cands.append(tuple(sorted(rng.sample(universe, pick))))
        candidates = [(candidate, groups(candidate)) for candidate in cands]
        for i, ti in enumerate(sel):
            old_g, old_g1 = selected_groups[i]
            loss_g = sum(cnt_g[c] == 1 for c in old_g)
            loss_g1 = sum(cnt_g1[c] == 1 for c in old_g1)
            essential = frozenset(p for p in ti if pos[p] == 1)
            best = None
            for j, candidate_groups in candidates:
                evals += 1
                if evals > _REFINE_MAX_EVALS:
                    return tuple(sel)
                if j in sel_set or not essential.issubset(j):
                    continue
                new_g, new_g1 = candidate_groups
                dg = sum(c not in cnt_g for c in new_g) - loss_g
                if dg < 0:
                    continue
                d = (dg, sum(c not in cnt_g1 for c in new_g1) - loss_g1)
                if d > (0, 0) and (best is None or d > best[0]):
                    best = (d, j, candidate_groups)
            if best is not None:
                apply(i, best[1], best[2])
                improved = True
        if not improved:
            break
    return tuple(sel)


def _replacement_gain(counts, unique_old, new_groups):
    """Exact change in covered groups when replacing one ticket.

    ``unique_old`` contains the old ticket's groups covered by no other ticket.
    Groups shared with the replacement remain covered, even when their old
    multiplicity was one; subtracting all unique old groups loses that fact.
    """
    return sum(group not in counts for group in new_groups) - len(
        unique_old.difference(new_groups)
    )


def _refine_capped_cover_exact(v, pick, guarantee, cap, tickets):
    """Deterministic local search on exact classical subgroup coverage.

    A replacement must increase the lexicographic pair of covered g/g+1
    groups. This objective alone is not a certificate of unconditional hit
    probabilities. Ticket count, distinctness and played positions are kept.
    """
    g = int(guarantee)
    g1 = g + 1
    if g1 > pick or cap <= 1 or len(tickets) != cap:
        return tuple(tickets)
    rng = random.Random((v << 24) | (pick << 16) | (g << 8) | 0x5EED)
    sel = [tuple(t) for t in tickets]
    sel_set = set(sel)
    cnt_g: dict = {}
    cnt_g1: dict = {}
    pos: dict = {}
    uncovered_g: set = set(itertools.combinations(range(v), g))

    def groups(ticket):
        return (
            frozenset(itertools.combinations(ticket, g)),
            frozenset(itertools.combinations(ticket, g1)),
        )

    selected_groups = [groups(t) for t in sel]
    for t, (groups_g, groups_g1) in zip(sel, selected_groups):
        for c in groups_g:
            cnt_g[c] = cnt_g.get(c, 0) + 1
            uncovered_g.discard(c)
        for c in groups_g1:
            cnt_g1[c] = cnt_g1.get(c, 0) + 1
        for p in t:
            pos[p] = pos.get(p, 0) + 1
    universe = range(v)
    evals = 0

    def apply(i, tj, candidate_groups):
        ti = sel[i]
        sel_set.discard(ti)
        sel_set.add(tj)
        old_g, old_g1 = selected_groups[i]
        new_g, new_g1 = candidate_groups
        for c in old_g - new_g:
            cnt_g[c] -= 1
            if cnt_g[c] == 0:
                del cnt_g[c]
                uncovered_g.add(c)
        for c in new_g - old_g:
            if c not in cnt_g:
                uncovered_g.discard(c)
            cnt_g[c] = cnt_g.get(c, 0) + 1
        for c in old_g1 - new_g1:
            cnt_g1[c] -= 1
            if cnt_g1[c] == 0:
                del cnt_g1[c]
        for c in new_g1 - old_g1:
            cnt_g1[c] = cnt_g1.get(c, 0) + 1
        for p in ti:
            pos[p] -= 1
        for p in tj:
            pos[p] = pos.get(p, 0) + 1
        sel[i] = tj
        selected_groups[i] = candidate_groups

    for _pas in range(_REFINE_MAX_PASSES):
        improved = False
        pool_cands = list(uncovered_g)
        rng.shuffle(pool_cands)
        cands = []
        for tgt in pool_cands[: _REFINE_CANDIDATES // 2]:
            rest = [x for x in universe if x not in tgt]
            cands.append(tuple(sorted(tgt + tuple(rng.sample(rest, pick - g)))))
        for _ in range(_REFINE_CANDIDATES - len(cands)):
            cands.append(tuple(sorted(rng.sample(universe, pick))))
        # A candidate is compared with many tickets. Construct its subgroups
        # once per pass, rather than twice for every comparison.
        candidates = [(candidate, groups(candidate)) for candidate in cands]
        for i, ti in enumerate(sel):
            old_g, old_g1 = selected_groups[i]
            unique_g = frozenset(c for c in old_g if cnt_g[c] == 1)
            unique_g1 = frozenset(c for c in old_g1 if cnt_g1[c] == 1)
            essential = frozenset(p for p in ti if pos[p] == 1)
            best = None
            for tj, candidate_groups in candidates:
                evals += 1
                if evals > _REFINE_MAX_EVALS:
                    return tuple(sel)
                if tj in sel_set or not essential.issubset(tj):
                    continue
                new_g, new_g1 = candidate_groups
                dg = _replacement_gain(cnt_g, unique_g, new_g)
                if dg < 0:
                    continue
                d = (dg, _replacement_gain(cnt_g1, unique_g1, new_g1))
                if d > (0, 0) and (best is None or d > best[0]):
                    best = (d, tj, candidate_groups)
            if best is not None:
                apply(i, best[1], best[2])
                improved = True
        if not improved:
            break
    return tuple(sel)


def _bounded_hit_profile(v: int, tickets, max_size: int = MAX_CERTIFIED_DRAW):
    """Exact counts[size][target] for 0 <= size <= min(v, max_size) without 2**v allocation."""
    import numpy as np

    limit = min(int(v), int(max_size))
    t_masks = np.array([sum(1 << p for p in t) for t in tickets], dtype=np.uint32)
    counts = [[0] * (v + 1) for _ in range(limit + 1)]
    counts[0][0] = 1
    for size in range(1, limit + 1):
        n_sub = math.comb(v, size)
        subsets = np.fromiter(
            (sum(1 << b for b in combo) for combo in itertools.combinations(range(v), size)),
            dtype=np.uint32,
            count=n_sub,
        )
        best = np.zeros(n_sub, dtype=np.uint8)
        for st in range(0, len(t_masks), 64):
            chunk = t_masks[st : st + 64, None]
            np.maximum(best, np.bitwise_count(chunk & subsets[None, :]).max(axis=0), out=best)
        hist = np.bincount(best, minlength=v + 1)
        row = [0] * (v + 1)
        running = 0
        for target in range(size, -1, -1):
            running += int(hist[target])
            row[target] = running
        counts[size] = tuple(row)
    counts[0] = tuple(counts[0])
    return tuple(counts)


def certified_refinement_applies(v, pick, guarantee, cap, condition=0):
    """Whether the bounded exact-profile improvement can affect this wheel.

    All registered games draw at most six numbers. Larger-pick or conditional
    designs keep their previous algorithm; this is also the cache predicate.
    """
    v, pick, guarantee, cap = int(v), int(pick), int(guarantee), int(cap or 0)
    if not (20 <= v <= MAX_CERTIFIED_LARGE_POOL and 1 <= guarantee < pick <= MAX_CERTIFIED_DRAW):
        return False
    if condition and int(condition) > guarantee:
        return False
    if cap > 0:
        return 1 < cap <= _REFINE_MAX_CAP
    return cap == 0 and guarantee <= pick - 2 and (guarantee <= 3 or v <= 22)


def _refine_higher_targets_exact(v, pick, guarantee, cap, tickets):
    """Second-stage deterministic local search targeting uncovered (g+1)-subsets.

    Particularly effective on uncapped 100% covers and high-coverage capped
    wheels where uncovered g-subsets are already empty or scarce. Certified
    independently against the Stage 1 incumbent via `_bounded_hit_profile`.
    """
    g = int(guarantee)
    g1 = g + 1
    if g1 > pick or cap <= 1 or len(tickets) != cap or math.comb(v, g1) > 60_000:
        return tuple(tickets)
    rng = random.Random((v << 24) | (pick << 16) | (g << 8) | 0x7A11)
    sel = [tuple(t) for t in tickets]
    sel_set = set(sel)
    cnt_g: dict = {}
    cnt_g1: dict = {}
    pos: dict = {}
    uncovered_g: set = set(itertools.combinations(range(v), g))
    uncovered_g1: set = set(itertools.combinations(range(v), g1))

    def groups(ticket):
        return (
            frozenset(itertools.combinations(ticket, g)),
            frozenset(itertools.combinations(ticket, g1)),
        )

    selected_groups = [groups(t) for t in sel]
    for t, (groups_g, groups_g1) in zip(sel, selected_groups):
        for c in groups_g:
            cnt_g[c] = cnt_g.get(c, 0) + 1
            uncovered_g.discard(c)
        for c in groups_g1:
            cnt_g1[c] = cnt_g1.get(c, 0) + 1
            uncovered_g1.discard(c)
        for p in t:
            pos[p] = pos.get(p, 0) + 1
    if not uncovered_g1:
        return tuple(sel)
    universe = range(v)
    evals = 0

    def apply(i, tj, candidate_groups):
        ti = sel[i]
        sel_set.discard(ti)
        sel_set.add(tj)
        old_g, old_g1 = selected_groups[i]
        new_g, new_g1 = candidate_groups
        for c in old_g - new_g:
            cnt_g[c] -= 1
            if cnt_g[c] == 0:
                del cnt_g[c]
                uncovered_g.add(c)
        for c in new_g - old_g:
            if c not in cnt_g:
                uncovered_g.discard(c)
            cnt_g[c] = cnt_g.get(c, 0) + 1
        for c in old_g1 - new_g1:
            cnt_g1[c] -= 1
            if cnt_g1[c] == 0:
                del cnt_g1[c]
                uncovered_g1.add(c)
        for c in new_g1 - old_g1:
            if c not in cnt_g1:
                uncovered_g1.discard(c)
            cnt_g1[c] = cnt_g1.get(c, 0) + 1
        for p in ti:
            pos[p] -= 1
        for p in tj:
            pos[p] = pos.get(p, 0) + 1
        sel[i] = tj
        selected_groups[i] = candidate_groups

    for _pas in range(_REFINE_MAX_PASSES):
        if not uncovered_g1:
            break
        improved = False
        cands = []
        if uncovered_g:
            pool_g = list(uncovered_g)
            rng.shuffle(pool_g)
            for tgt in pool_g[: _REFINE_CANDIDATES // 3]:
                rest = [x for x in universe if x not in tgt]
                cands.append(tuple(sorted(tgt + tuple(rng.sample(rest, pick - g)))))
        pool_g1 = list(uncovered_g1)
        rng.shuffle(pool_g1)
        want_g1 = (_REFINE_CANDIDATES * 3) // 4 - len(cands)
        for tgt1 in pool_g1[: max(0, want_g1)]:
            if pick == g1:
                cands.append(tuple(sorted(tgt1)))
            else:
                rest = [x for x in universe if x not in tgt1]
                cands.append(tuple(sorted(tgt1 + tuple(rng.sample(rest, pick - g1)))))
        for _ in range(_REFINE_CANDIDATES - len(cands)):
            cands.append(tuple(sorted(rng.sample(universe, pick))))
        candidates = [(candidate, groups(candidate)) for candidate in cands]
        for i, ti in enumerate(sel):
            old_g, old_g1 = selected_groups[i]
            unique_g = frozenset(c for c in old_g if cnt_g[c] == 1)
            unique_g1 = frozenset(c for c in old_g1 if cnt_g1[c] == 1)
            essential = frozenset(p for p in ti if pos[p] == 1)
            best = None
            for tj, candidate_groups in candidates:
                evals += 1
                if evals > _REFINE_MAX_EVALS:
                    return tuple(sel)
                if tj in sel_set or not essential.issubset(tj):
                    continue
                new_g, new_g1 = candidate_groups
                dg = _replacement_gain(cnt_g, unique_g, new_g)
                if dg < 0:
                    continue
                d = (dg, _replacement_gain(cnt_g1, unique_g1, new_g1))
                if d > (0, 0) and (best is None or d > best[0]):
                    best = (d, tj, candidate_groups)
            if best is not None:
                apply(i, best[1], best[2])
                improved = True
        if not improved:
            break
    return tuple(sel)


def _dominates_bounded_profile(v: int, pick: int, guarantee: int, before, after) -> bool:
    for target in (guarantee, guarantee + 1):
        if after[target][target] < before[target][target]:
            return False
    strict = False
    for size in range(3, min(v, MAX_CERTIFIED_DRAW) + 1):
        for target in range(3, min(size, pick) + 1):
            if after[size][target] < before[size][target]:
                return False
            strict |= after[size][target] > before[size][target]
    return strict


def _refine_capped_cover(v, pick, guarantee, cap, tickets, *, uncapped: bool = False):
    """Keep legacy geometry unless an exact hit-profile improvement is proved.

    At pools 20..25 the bounded-draw integer profile (size <= 6) is exact and
    compact. Compare against the previous optimizer, not merely its unrefined
    input. Dominance at every intersection size up to six and hit threshold >=3
    proves no loss of 3+/4+/5+/6 odds for uniform draws of at most six numbers,
    while separately protecting the classical guarantee and the next subgroup size.
    Stage 2 subsequently targets uncovered (g+1)-subsets and is certified
    against the Stage 1 winner, guaranteeing monotonic improvement.
    """
    baseline = tuple(tickets) if uncapped else _legacy_refine_capped_cover(v, pick, guarantee, cap, tickets)
    query_cap = 0 if uncapped else cap
    if not certified_refinement_applies(v, pick, guarantee, query_cap) or len(baseline) != cap:
        return baseline
    if uncapped and len(baseline) > MAX_CERTIFIED_UNCAPPED_TICKETS:
        return baseline
    limit = max(MAX_CERTIFIED_DRAW, int(guarantee) + 1)
    incumbent = baseline
    inc_prof = _bounded_hit_profile(v, incumbent, limit)
    stage1 = _refine_capped_cover_exact(v, pick, guarantee, cap, baseline)
    if stage1 != incumbent:
        prof1 = _bounded_hit_profile(v, stage1, limit)
        if _dominates_bounded_profile(v, pick, guarantee, inc_prof, prof1):
            incumbent, inc_prof = stage1, prof1
    stage2 = _refine_higher_targets_exact(v, pick, guarantee, cap, incumbent)
    stage2_moved = False
    if stage2 != incumbent:
        prof2 = _bounded_hit_profile(v, stage2, limit)
        if _dominates_bounded_profile(v, pick, guarantee, inc_prof, prof2):
            incumbent, inc_prof = stage2, prof2
            stage2_moved = True
    if not uncapped and not stage2_moved and incumbent != baseline:
        stage2_alt = _refine_higher_targets_exact(v, pick, guarantee, cap, baseline)
        if stage2_alt != baseline and stage2_alt != incumbent:
            prof2_alt = _bounded_hit_profile(v, stage2_alt, limit)
            if _dominates_bounded_profile(v, pick, guarantee, inc_prof, prof2_alt):
                incumbent = stage2_alt
    return incumbent


@lru_cache(maxsize=64)
def _canonical_cover(v, pick, guarantee, cap, condition=0):
    """Immutable position design, reused for the same geometry in WF steps.

    `condition` > guarantee (design lotto „g dacă c”) nu se rafinează: căutarea
    locală optimizează acoperirea clasică g, iar `counts[c][g]` nu e monotonie
    în numărul de grupe g acoperite.
    """
    n_full = math.comb(v, pick)
    if guarantee == pick and (cap == 0 or cap >= n_full):
        return tuple(itertools.combinations(range(v), pick))

    bits = tuple(1 << i for i in range(v))
    universe = range(v)
    targets = itertools.combinations(universe, guarantee)
    covered = set()
    selected = set()
    tickets = []
    total = math.comb(v, guarantee)
    # A local RNG produces the same position design on every process. It does
    # not touch a scorer's random state, depend on labels, or learn from draws.
    rng = random.Random((v << 24) | (pick << 16) | (guarantee << 8) | 1)

    def add(ticket):
        ticket = tuple(sorted(ticket))
        if ticket in selected:
            return False
        selected.add(ticket)
        tickets.append(ticket)
        covered.update(_subset_masks(tuple(bits[i] for i in ticket), guarantee))
        return True

    # Include every pool position whenever the ticket capacity permits it.
    # In particular cap=1 keeps the best-ranked pick, and a tiny cap never
    # advertises that all v positions were played.
    for start in range(0, v, pick):
        if cap and len(tickets) >= cap:
            break
        add((start + j) % v for j in range(pick))

    target = None
    while len(covered) < total and (cap == 0 or len(tickets) < cap):
        while target is None or sum(bits[i] for i in target) in covered:
            target = next(targets, None)
            if target is None:
                break
        if target is None:
            break
        target_set = set(target)
        remaining = [i for i in universe if i not in target_set]
        candidates = [tuple((*target, *remaining[:pick - guarantee]))]
        for _ in range(_TARGET_CANDIDATES - 1):
            candidates.append(tuple((*target, *rng.sample(remaining, pick - guarantee))))
        for _ in range(_GLOBAL_CANDIDATES):
            candidates.append(tuple(rng.sample(universe, pick)))
        best, best_masks, best_gain = None, (), -1
        for candidate in candidates:
            candidate = tuple(sorted(candidate))
            if candidate in selected:
                continue
            masks = _subset_masks(tuple(bits[i] for i in candidate), guarantee)
            gain = sum(mask not in covered for mask in masks)
            if gain > best_gain:
                best, best_masks, best_gain = candidate, masks, gain
        # The first candidate contains the uncovered target, hence gain >= 1.
        if best is None or best_gain < 1:
            raise RuntimeError("Large-pool construction lost its uncovered target")
        selected.add(best)
        tickets.append(best)
        covered.update(best_masks)
    if (
        cap
        and len(tickets) == cap
        and guarantee < pick
        and cap <= _REFINE_MAX_CAP
        and not (condition and int(condition) > guarantee)
    ):
        # Cover partial (oprit de plafon): rafinare locala pentru mai multe
        # grupe de g si g+1 acoperite la acelasi numar de bilete.
        return _refine_capped_cover(v, pick, guarantee, cap, tuple(tickets))
    if (
        cap == 0
        and 1 < len(tickets) <= MAX_CERTIFIED_UNCAPPED_TICKETS
        and certified_refinement_applies(v, pick, guarantee, 0, condition)
    ):
        return _refine_capped_cover(v, pick, guarantee, len(tickets), tuple(tickets), uncapped=True)
    return tuple(tickets)


def _covered_masks(wheel, pool, guarantee):
    positions = {int(n): 1 << i for i, n in enumerate(pool)}
    covered = set()
    for ticket in wheel:
        bits = tuple(sorted({positions[int(n)] for n in ticket if int(n) in positions}))
        covered.update(_subset_masks(bits, guarantee))
    return covered


def large_pool_coverage_pct(wheel, pool, guarantee, condition=None):
    """Exact coverage without enumerating the classical target universe.

    For ``g if c``, a c-subset is covered iff one of its g-subsets occurs on a
    ticket. A combinadic lookup table and fixed-size NumPy batches count those
    targets exactly; memory is independent of C(v,c). No sampling is used.
    """
    pool = tuple(dict.fromkeys(int(n) for n in pool))
    v, g = len(pool), int(guarantee)
    c = g if condition is None else int(condition)
    if c < g:
        raise ValueError(f"condition={c} < guarantee={g}")
    if not wheel or g < 1 or c > v:
        return 0.0
    covered = _covered_masks(wheel, pool, g)
    n_classical = math.comb(v, g)
    if c == g:
        return _coverage_ratio_pct(len(covered), n_classical)
    if len(covered) == n_classical:
        return 100.0
    n_targets = math.comb(v, c)
    if n_targets > MAX_CONDITIONAL_TARGETS:
        raise ValueError(
            f"Acoperirea exactă «{g} dacă {c}» are {n_targets:,} grupe; "
            "alege o condiție mai mică."
        )
    import numpy as np

    choose = np.array(
        [[math.comb(n, k) if n >= k else 0 for n in range(v)] for k in range(g + 1)],
        dtype=np.int64,
    )
    lookup = np.zeros(n_classical, dtype=bool)
    for mask in covered:
        rank, ordinal = 0, 1
        while mask:
            bit = mask & -mask
            rank += int(choose[ordinal, bit.bit_length() - 1])
            ordinal += 1
            mask ^= bit
        lookup[rank] = True
    targets = itertools.combinations(range(v), c)
    columns = tuple(itertools.combinations(range(c), g))
    count = 0
    while rows := list(itertools.islice(targets, _COVERAGE_BATCH)):
        batch = np.asarray(rows, dtype=np.int16)
        hits = np.zeros(len(rows), dtype=bool)
        for subset in columns:
            ranks = choose[1, batch[:, subset[0]]].copy()
            for ordinal, column in enumerate(subset[1:], 2):
                ranks += choose[ordinal, batch[:, column]]
            hits |= lookup[ranks]
            if hits.all():
                break
        count += int(np.count_nonzero(hits))
    return _coverage_ratio_pct(count, n_targets)


def generate_large_pool_wheel(pool, pick=6, guarantee=4, max_variants=0, scores=None,
                              condition=None):
    """Construct a deterministic wheel for the complete requested pool."""
    pool = _sorted_pool(pool, scores)
    if len(set(pool)) != len(pool):
        raise ValueError("Pool-ul trebuie să conțină numere distincte.")
    pick, guarantee, cap = int(pick), int(guarantee), int(max_variants or 0)
    validate_large_pool_request(len(pool), pick, guarantee, cap, condition)
    if len(pool) < pick:
        return [], 0.0
    positions = _canonical_cover(len(pool), pick, guarantee, cap, int(condition or 0))
    wheel = [sorted(pool[i] for i in ticket) for ticket in positions]
    coverage = large_pool_coverage_pct(wheel, pool, guarantee, condition)
    logger.info(
        "[WHEEL-LARGE] pool=%d pick=%d guarantee=%d condition=%s cap=%d: %d tickets, %.2f%%",
        len(pool), pick, guarantee, condition, cap, len(wheel), coverage,
    )
    return wheel, coverage
