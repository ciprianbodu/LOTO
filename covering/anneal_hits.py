"""Recoacere simulată pe șansa exactă de hituri pe bilete, la buget fix.

Etapa de după hitcover și schimburile de profil, pentru wheel-urile cu plafon
de 1..64 bilete. Pornește de la biletele deja construite și mută câte un
număr al unui bilet pe alt număr din pool, acceptând și mutări care pierd
puțin, ca să iasă din optimul local în care rămân schimburile una câte una.
Obiectivul e probabilitatea EXACTĂ, pe o extragere uniformă de ``draw_n``
numere din ``max_num``, de cel puțin ``t`` hituri pe un bilet, cu ținta
``guarantee`` întâi și celelalte praguri după ea; o scădere sub nivelul
biletelor de plecare la orice prag afișat (3+ și mai sus) sau la acoperirea
garanției e penalizată tare în căutare.

Rezultatul intră în producție numai certificat din nou, exact, cu
``covering.probability``: același număr de bilete distincte, numerele jucate
din pool rămân jucate, P(cel puțin t pe un bilet) nu scade la NICIUN prag de
la 3 la ``draw_n`` și crește strict la cel puțin unul, iar acoperirea clasică
a garanției nu scade. Altfel biletele de plecare rămân neschimbate.

Numai geometrie: pozițiile din pool urmează ordinea canonică a scorurilor;
niciun istoric, nicio valoare de scor și nicio afirmație predictivă nu intră
în căutare. Determinist: buget fix de mutări, generator seedat din geometrie,
rezultat memorat pe geometrie și pe biletele de plecare (în poziții), deci
același pe toți pașii walk-forward cu aceeași construcție.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from math import comb

import numpy as np

from covering.budget_climb import _subsets
from covering.probability import wheel_hit_probabilities, wheel_hit_profile

MAX_POOL = 19
MAX_TICKETS = 64
MIN_THRESHOLD = 3
MOVES = 20000
MIN_MOVES = 4000
WORK_BUDGET = 6_000_000_000  # subseturi × bilete evaluate pe o căutare (~2 s)
PENALTY = 100.0


def _move_budget(n_subsets: int, n_tickets: int) -> int:
    return max(MIN_MOVES, min(MOVES, WORK_BUDGET // max(1, n_subsets * n_tickets)))


def _weights(thresholds: list[int], primary: int) -> dict[int, float]:
    """Ținta întâi, apoi pragurile mai mari, apoi cele mai mici (lexicografic)."""
    out = {}
    for t in thresholds:
        if t == primary:
            out[t] = 1.0
        elif t > primary:
            out[t] = 1e-3 ** (t - primary)
        else:
            out[t] = 1e-4 ** (primary - t)
    return out


def _polish_from(
    v: int,
    draw_n: int,
    max_num: int,
    guarantee: int,
    thresholds: list[int],
    order: list[int],
    masks: np.ndarray,
    prob: np.ndarray,
    guarantee_rows: np.ndarray,
    top: int,
    seed_masks: tuple[int, ...],
    rng: np.random.Generator,
    polish_moves: int,
) -> tuple[tuple[int, ...], int]:
    def column(ticket: int) -> np.ndarray:
        return np.bitwise_count(masks & np.int64(ticket)).astype(np.int8)

    def measure(best_row: np.ndarray):
        tail = np.bincount(best_row.astype(np.intp), weights=prob, minlength=top + 1)
        cum = np.cumsum(tail[::-1])[::-1]
        p = {t: float(cum[t]) for t in thresholds}
        cov = int(np.count_nonzero(best_row[guarantee_rows] >= guarantee))
        return p, cov

    def is_feasible(p, cov, ref_p, ref_cov) -> bool:
        return cov >= ref_cov and all(p[t] >= ref_p[t] - 1e-15 for t in thresholds)

    def lex_key(p, cov):
        return (*tuple(round(p[t], 15) for t in order), cov)

    current = list(seed_masks)
    n_tickets = len(current)
    H = np.stack([column(m) for m in current], axis=0)
    cur_p, cur_cov = measure(H.max(axis=0))
    cur_key = lex_key(cur_p, cur_cov)
    played = [sum((m >> p) & 1 for m in current) for p in range(v)]
    present = set(current)
    gained = 0
    for _ in range(polish_moves):
        i = int(rng.integers(n_tickets))
        mask = current[i]
        inside = [p for p in range(v) if (mask >> p) & 1]
        outside = [p for p in range(v) if not (mask >> p) & 1]
        x = inside[int(rng.integers(len(inside)))]
        y = outside[int(rng.integers(len(outside)))]
        if played[x] == 1:
            continue
        moved = (mask ^ (1 << x)) | (1 << y)
        if moved in present:
            continue
        H[i] = column(moved)
        p, cov = measure(H.max(axis=0))
        if is_feasible(p, cov, cur_p, cur_cov):
            fk = lex_key(p, cov)
            if fk > cur_key:
                present.discard(mask)
                present.add(moved)
                current[i] = moved
                played[x] -= 1
                played[y] += 1
                cur_p, cur_cov, cur_key = p, cov, fk
                gained += 1
                continue
        H[i] = column(mask)
    return tuple(current), gained


def _search(
    v: int,
    pick: int,
    draw_n: int,
    max_num: int,
    guarantee: int,
    start: tuple[int, ...],
) -> tuple[tuple[int, ...], int, int]:
    """(bilete găsite ca măști pe poziții, mutări acceptate, mutări încercate)."""
    masks, sizes, weights, _member = _subsets(v, draw_n, max_num)
    masks = masks.astype(np.int64)
    prob = weights.astype(np.float64) / comb(max_num, draw_n)
    top = min(pick, draw_n)
    thresholds = list(range(MIN_THRESHOLD, top + 1))
    primary = int(guarantee)
    primary = min(max(int(primary), MIN_THRESHOLD), top)
    w = _weights(thresholds, primary)
    order = [
        primary,
        *range(primary + 1, top + 1),
        *range(primary - 1, MIN_THRESHOLD - 1, -1),
    ]
    guarantee_rows = np.flatnonzero(sizes == guarantee)

    def column(ticket: int) -> np.ndarray:
        return np.bitwise_count(masks & np.int64(ticket)).astype(np.int8)

    def measure(best_row: np.ndarray):
        # P(cel mai bun bilet >= t) = suma cozii distribuției celui mai bun bilet.
        tail = np.bincount(best_row.astype(np.intp), weights=prob, minlength=top + 1)
        cum = np.cumsum(tail[::-1])[::-1]
        p = {t: float(cum[t]) for t in thresholds}
        cov = int(np.count_nonzero(best_row[guarantee_rows] >= guarantee))
        return p, cov

    def is_feasible(p, cov, ref_p, ref_cov) -> bool:
        return cov >= ref_cov and all(p[t] >= ref_p[t] - 1e-15 for t in thresholds)

    def lex_key(p, cov):
        return (*tuple(round(p[t], 15) for t in order), cov)

    def objective(p, cov, base_p, base_cov) -> float:
        value = sum(w[t] * p[t] for t in thresholds)
        loss = sum(max(0.0, base_p[t] - p[t]) for t in thresholds)
        loss += max(0, base_cov - cov) / max(1, comb(v, guarantee))
        return value - PENALTY * loss

    current = list(start)
    # Un rând pe bilet: maximul pe bilete e o reducere pe axa 0, contiguă pe
    # subseturi (pe cealaltă așezare costa de ~40 de ori mai mult).
    H = np.stack([column(m) for m in current], axis=0)
    base_p, base_cov = measure(H.max(axis=0))
    cur_f = objective(base_p, base_cov, base_p, base_cov)
    best_f, best_masks = cur_f, tuple(current)
    best_masks_feasible = True
    best_feas_key = lex_key(base_p, base_cov)
    best_feas_masks = tuple(current)
    played = [sum((m >> p) & 1 for m in current) for p in range(v)]
    present = set(current)
    moves = _move_budget(len(masks), len(current))
    t0 = max(0.05 * base_p[primary], 1e-7)
    t1 = t0 / 1000.0
    seed = hashlib.sha256(
        f"anneal-hits|{v}|{pick}|{draw_n}|{max_num}|{guarantee}|{start}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
    accepted = 0
    n_tickets = len(current)
    for k in range(moves):
        temp = t0 * (t1 / t0) ** (k / max(1, moves - 1))
        i = int(rng.integers(n_tickets))
        mask = current[i]
        inside = [p for p in range(v) if (mask >> p) & 1]
        outside = [p for p in range(v) if not (mask >> p) & 1]
        x = inside[int(rng.integers(len(inside)))]
        y = outside[int(rng.integers(len(outside)))]
        if played[x] == 1:
            continue  # numărul ar rămâne fără bilet
        moved = (mask ^ (1 << x)) | (1 << y)
        if moved in present:
            continue
        H[i] = column(moved)
        p, cov = measure(H.max(axis=0))
        f = objective(p, cov, base_p, base_cov)
        delta = f - cur_f
        if delta >= 0.0 or rng.random() < float(np.exp(delta / temp)):
            present.discard(mask)
            present.add(moved)
            current[i] = moved
            played[x] -= 1
            played[y] += 1
            cur_f = f
            accepted += 1
            feas = is_feasible(p, cov, base_p, base_cov)
            if cur_f > best_f + 1e-15:
                best_f, best_masks = cur_f, tuple(current)
                best_masks_feasible = feas
            if feas:
                fk = lex_key(p, cov)
                if fk > best_feas_key:
                    best_feas_key, best_feas_masks = fk, tuple(current)
        else:
            H[i] = column(mask)

    # Pe geometriile unde `final_profile` nu rulează ulterior (`pick==6, v==16`
    # sau `v > 16`), rulează direct finisarea fezabilă la temperatură zero.
    # Pe celelalte geometrii, finisarea rulează după `final_profile` în
    # `generate_wheel`, păstrând contribuția fiecărei etape intermediare.
    if (pick == 6 and v == 16) or v > 16:
        seed_masks = best_masks if best_masks_feasible else best_feas_masks
        polish_moves = min(1500, max(400, moves // 5))
        polished, gained = _polish_from(
            v,
            draw_n,
            max_num,
            guarantee,
            thresholds,
            order,
            masks,
            prob,
            guarantee_rows,
            top,
            seed_masks,
            rng,
            polish_moves,
        )
        return polished, accepted + gained, moves + polish_moves
    return best_masks, accepted, moves


@lru_cache(maxsize=64)
def _polish_cached(
    v: int,
    pick: int,
    draw_n: int,
    max_num: int,
    guarantee: int,
    start: tuple[int, ...],
) -> tuple[tuple[int, ...], int, int]:
    masks, sizes, weights, _member = _subsets(v, draw_n, max_num)
    masks = masks.astype(np.int64)
    prob = weights.astype(np.float64) / comb(max_num, draw_n)
    top = min(pick, draw_n)
    thresholds = list(range(MIN_THRESHOLD, top + 1))
    primary = min(max(int(guarantee), MIN_THRESHOLD), top)
    order = [
        primary,
        *range(primary + 1, top + 1),
        *range(primary - 1, MIN_THRESHOLD - 1, -1),
    ]
    guarantee_rows = np.flatnonzero(sizes == guarantee)
    polish_moves = min(2000, max(600, _move_budget(len(masks), len(start)) // 4))
    seed = hashlib.sha256(
        f"polish-hits|{v}|{pick}|{draw_n}|{max_num}|{guarantee}|{start}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
    polished, gained = _polish_from(
        v,
        draw_n,
        max_num,
        guarantee,
        thresholds,
        order,
        masks,
        prob,
        guarantee_rows,
        top,
        start,
        rng,
        polish_moves,
    )
    return polished, gained, polish_moves


@lru_cache(maxsize=64)
def _anneal(
    v: int,
    pick: int,
    draw_n: int,
    max_num: int,
    guarantee: int,
    start: tuple[int, ...],
) -> tuple[tuple[int, ...], int, int]:
    """Calea motorului cu plafon de variante (ținta întâi)."""
    return _search(v, pick, draw_n, max_num, guarantee, start)


def _check_input(ordered_pool, wheel, guarantee: int, draw_n: int, max_num: int):
    """(pool, bilete, pick, motiv): motivul e gol când intrarea e în limite."""
    pool = [int(n) for n in ordered_pool]
    v = len(pool)
    tickets = [sorted(int(n) for n in t) for t in wheel]
    if not tickets:
        return pool, tickets, 0, "no tickets"
    pick = len(tickets[0])
    distinct = {tuple(t) for t in tickets}
    if not (
        1 <= len(tickets) <= MAX_TICKETS
        and MIN_THRESHOLD <= pick <= v <= MAX_POOL
        and len(set(pool)) == v
        and len(distinct) == len(tickets)
        and all(len(set(t)) == len(t) == pick for t in tickets)
        and 1 <= int(guarantee) <= pick
        and MIN_THRESHOLD <= int(draw_n)
        and v < int(max_num)
    ):
        return pool, tickets, pick, "outside limits"
    if any(n not in set(pool) for t in tickets for n in t):
        return pool, tickets, pick, "ticket outside pool"
    return pool, tickets, pick, ""


def _certify(pool, tickets, candidate, guarantee: int, draw_n: int, max_num: int):
    """(motiv, câștig pe prag, acoperirea garanției după): motivul e gol la
    certificare reușită."""
    pick = len(tickets[0])
    if len({tuple(t) for t in candidate}) != len(tickets):
        return "duplicate tickets", {}, None
    played_before = {n for t in tickets for n in t}
    played_after = {n for t in candidate for n in t}
    if not played_before <= played_after:
        return "pool number dropped", {}, None
    before = wheel_hit_probabilities(pool, tickets, draw_n, max_num)["ticket"]
    after = wheel_hit_probabilities(pool, candidate, draw_n, max_num)["ticket"]
    top = min(pick, draw_n)
    thresholds = range(MIN_THRESHOLD, top + 1)
    if any(after[t] < before[t] - 1e-15 for t in thresholds):
        return "chance falls at a threshold", {}, None
    if not any(after[t] > before[t] + 1e-15 for t in thresholds):
        return "no strict gain", {}, None
    cov_before = wheel_hit_profile(pool, tickets)[guarantee][guarantee]
    cov_after = wheel_hit_profile(pool, candidate)[guarantee][guarantee]
    if cov_after < cov_before:
        return "guarantee coverage falls", {}, None
    return "", {t: after[t] - before[t] for t in thresholds}, cov_after


def _apply(search, ordered_pool, wheel, guarantee: int, draw_n: int, max_num: int, audit: dict):
    pool, tickets, pick, why = _check_input(ordered_pool, wheel, guarantee, draw_n, max_num)
    if why:
        audit["reason"] = why
        return wheel, audit
    v = len(pool)
    index = {n: i for i, n in enumerate(pool)}
    start = tuple(sum(1 << index[n] for n in t) for t in tickets)
    found, accepted, moves = search(v, pick, int(draw_n), int(max_num), int(guarantee), start)
    audit.update(moves=moves, accepted=accepted)
    if found == start:
        audit["reason"] = "no better design"
        return wheel, audit
    candidate = [sorted(pool[p] for p in range(v) if (m >> p) & 1) for m in found]
    why, gain, _cov = _certify(pool, tickets, candidate, int(guarantee), int(draw_n), int(max_num))
    if why:
        audit["reason"] = why
        return wheel, audit
    audit.update(applied=True, reason="", gain=gain)
    return candidate, audit


def improve_ticket_chances(ordered_pool, wheel, guarantee: int, draw_n: int, max_num: int):
    """Return ``(wheel, audit)``; biletele de plecare rămân dacă nu e certificat mai bine.

    ``ordered_pool`` e ordinea canonică a scorurilor (cel mai bun întâi).
    Auditul spune de ce s-a oprit, câte mutări a încercat și a acceptat și, la
    aplicare, câștigul exact pe fiecare prag.
    """
    audit = {"applied": False, "reason": "", "moves": 0, "accepted": 0, "gain": {}}
    return _apply(_anneal, ordered_pool, wheel, guarantee, draw_n, max_num, audit)


def polish_ticket_chances(ordered_pool, wheel, guarantee: int, draw_n: int, max_num: int):
    """Finisare deterministă la temperatură zero, certificată exact cu ``_certify``."""
    audit = {"applied": False, "reason": "", "moves": 0, "accepted": 0, "gain": {}}
    return _apply(_polish_cached, ordered_pool, wheel, guarantee, draw_n, max_num, audit)
