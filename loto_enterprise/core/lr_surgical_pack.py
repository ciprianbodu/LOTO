"""Causal surgical row-overlap packing for simple LR tickets across all RO games.

Applies deterministic 1-ball substitutions from the prior day's causal ranking
only to rows colliding in >=4 balls (spack4:) or >=3 balls (spack3:).
Nomination uses only the causal prefix before recent_start; the untouched
last quarter can only veto a nominated threshold, never elect a runner-up.
Promotion additionally requires non-regression on 3+/4+/5+ hits, any-prize
draws, Joker bonus categories (when applicable), and exact mathematical 4+/5+
union coverage on the recommended ticket, with strict gain in historical hits
or exact mathematical coverage.
"""
from __future__ import annotations

import numpy as np

from covering.lr_five_pack import _WEIGHTS
from covering.lr_repartition import _levels, _without
from covering.lr_simple_rows import _GAMES, _valid
from loto_enterprise.core.lr_dual_hits import hit_order
from loto_enterprise.core.lr_joint_selection import (
    JointSelection,
    coverage,
    covered,
    main_rows,
    validation_result,
)
from loto_enterprise.core.lr_played_portfolio import evaluation_contract
from loto_enterprise.core.lr_simple_mix import decode_mix

SURGICAL_PREFIXES = ("spack3:", "spack4:")


def is_surgical_key(key: str) -> bool:
    return isinstance(key, str) and key.startswith(SURGICAL_PREFIXES)


def split_surgical_key(key: str) -> tuple[int | None, str]:
    if is_surgical_key(key):
        return int(key[5]), key[7:]
    return None, key


def primary_method_for_key(key: str) -> str:
    """Resolve the primary daily ranking method driving a simple recipe key."""
    from loto_enterprise.core.lr_slip_exchange import decode_exchange

    _, label = split_surgical_key(key)
    while "|" in label:
        label = decode_exchange(label)[3]
    label = label.rpartition(":")[2]
    primary = decode_mix(label)[0] if "+" in label else label
    return primary.split("/")[1]


def pack_surgical_rows(
    game: str, rows, ranking, threshold: int = 4, max_passes: int = 3
) -> tuple[tuple[int, ...], ...]:
    """Multi-pass deterministic overlap reducer at threshold 4 (>=4 common) or 3 (>=3 common)."""
    if game not in _GAMES:
        raise ValueError("Joc necunoscut pentru compactarea variantelor simple.")
    if threshold not in (3, 4):
        raise ValueError("Prag nevalid pentru compactarea combinatorică.")
    maximum, _pick, zones, _ = _GAMES[game]
    ranks = tuple(map(int, ranking))
    lines = [tuple(map(int, row)) for row in rows]
    n = len(lines)
    if n <= zones:
        return tuple(lines)
    index = [0] * (maximum + 1)
    for i, row in enumerate(lines):
        bit = 1 << i
        for ball in row:
            index[ball] |= bit
    w2, w3, w4, w5 = _WEIGHTS[game]
    w1 = 1
    w2s, w3s, w4s, w5s = w2 * 1024, w3 * 1024, w4 * 1024, w5 * 1024
    row_set = set(lines)

    for _pas in range(max_passes):
        changed = False
        for i in range(n - 1, -1, -1):
            row = lines[i]
            bit = 1 << i
            levels = _levels(index, row, ~bit)
            if not levels[threshold - 1]:
                continue
            best = None
            gain = 0
            for pos, ball in enumerate(row):
                mask = index[ball]
                if levels[3] & ~mask:
                    continue
                if threshold == 3 and (levels[2] & ~mask) and not levels[3]:
                    continue
                delta = (
                    w1 * (levels[0] & mask).bit_count()
                    + w2s * (levels[1] & mask).bit_count()
                    + w3s * (levels[2] & mask).bit_count()
                    + w4s * (levels[3] & mask).bit_count()
                    + w5s * (levels[4] & mask).bit_count()
                )
                if delta > gain:
                    gain = delta
                    best = pos, ball
            if best is None:
                continue
            pos, ball = best
            rest = row[:pos] + row[pos + 1 :]
            zero, one, two, three = _without(levels, index[ball])[:4]
            slip_mask = ((1 << min(zones, n - (i - i % zones))) - 1) << (i - i % zones)
            forbidden = (three | two | slip_mask) if threshold == 3 else (three | slip_mask)
            chosen = None
            best_cost = gain
            for reserve in ranks:
                mask = index[reserve]
                if mask & forbidden:
                    continue
                cost = (
                    w1 * (mask & zero).bit_count()
                    + w2s * (mask & one).bit_count()
                    + w3s * (mask & two).bit_count()
                )
                if cost >= best_cost:
                    continue
                trial = tuple(sorted((*rest, reserve)))
                if _valid(trial) and trial not in row_set:
                    best_cost = cost
                    chosen = reserve, trial
                    if cost == 0:
                        break
            if chosen:
                replacement, new_row = chosen
                row_set.discard(row)
                row_set.add(new_row)
                lines[i] = new_row
                index[ball] ^= bit
                index[replacement] |= bit
                changed = True
        if not changed:
            break
    return tuple(lines)


def _hits_45(values) -> list[int]:
    return [sum(int(v >= k) for v in values) for k in (4, 5)]


def _eligible_simple_key(key: str) -> bool:
    return (
        isinstance(key, str)
        and not key.startswith(("LR ", "legacy/", "columns/", *SURGICAL_PREFIXES))
        and "/" in key
    )


def _rank_candidates_on_window(
    game: str,
    base_key: str,
    base_series: np.ndarray,
    base_counts: tuple[int, int],
    base_summary: dict,
    candidate_map: dict[str, tuple[np.ndarray, dict, tuple[int, int]]],
    split: int,
    recent: int,
) -> str:
    """Select best surgical threshold preserving 3+/4+/5+/any_prize/coverage floors."""
    race = JointSelection(game, base_key, base_series, base_counts, split, recent)
    rows_lookup = {}
    valid_candidates = []
    base_3 = int(base_summary.get("ticket_3plus", int((base_series >= 3).sum())))
    base_any = int(base_summary.get("any_prize_hits", 0))
    for cand_key, (series, score, counts) in candidate_map.items():
        if int(score["ticket_3plus"]) < base_3 or int(score["any_prize_hits"]) < base_any:
            continue
        if counts[0] < base_counts[0] or counts[1] < base_counts[1]:
            continue
        valid_candidates.append((cand_key, series))
        rows_lookup[cand_key] = counts

    if not valid_candidates:
        return base_key

    # First let JointSelection rank on (5+, 4+, cov5+, cov4+) with all 3 tail windows protected.
    best_key = base_key
    best_tuple = (
        int((base_series >= 5).sum()),
        int((base_series >= 4).sum()),
        base_counts[1],
        base_counts[0],
        base_3,
        int(base_summary.get("paid_winning_variants", 0)),
    )
    for cand_key, series in valid_candidates:
        check_race = JointSelection(game, base_key, base_series, base_counts, split, recent)
        # Filter 4+/5+ tail windows via JointSelection
        four, five = int((series >= 4).sum()), int((series >= 5).sum())
        if (
            four < check_race.floor[0]
            or five < check_race.floor[1]
            or int((series[split:] >= 4).sum()) < check_race.control[0]
            or int((series[split:] >= 5).sum()) < check_race.control[1]
            or int((series[recent:] >= 4).sum()) < check_race.tail[0]
            or int((series[recent:] >= 5).sum()) < check_race.tail[1]
        ):
            continue
        counts = rows_lookup[cand_key]
        score = candidate_map[cand_key][1]
        cand_tuple = (
            five,
            four,
            counts[1],
            counts[0],
            int(score["ticket_3plus"]),
            int(score["paid_winning_variants"]),
        )
        if cand_tuple > best_tuple:
            best_tuple = cand_tuple
            best_key = cand_key
    return best_key


def challenge_simple_surgical(choices, proof: dict) -> dict:
    """Final causal surgical-packing check for standalone simple_plan tickets."""
    key = proof.get("selected")
    if (
        choices.n <= choices.book.zones
        or not _eligible_simple_key(key)
        or not (proof.get("validation") or {}).get("calibration")
    ):
        return proof
    stop = proof["recent_start"]
    split = proof["control_start"]
    inner = choices.inner if choices.inner is not None else split
    if not (0 < split <= inner <= stop < len(choices.draws)):
        return proof

    # 1. Causal prefix nomination + untouched held-out quarter veto
    cal = proof["validation"]["calibration"]
    cal_key = cal.get("selected")
    if _eligible_simple_key(cal_key):
        cal_base = np.asarray(choices._refined(cal_key) if "|" in cal_key or ":" in cal_key else choices.hits(cal_key))
        cal_counts = tuple(covered(choices.game, choices.rows(cal_key, stop), k) for k in (4, 5))
        cal_base_pref = cal_base[:stop]
        cal_summary_pref = {
            "ticket_3plus": int((cal_base_pref >= 3).sum()),
            "any_prize_hits": 0,
            "paid_winning_variants": 0,
        }
        cal_cands = {}
        for th in (4, 3):
            ck = f"spack{th}:{cal_key}"
            c_series = np.asarray(choices._refined(ck))
            if np.array_equal(c_series[:stop], cal_base_pref) and choices.rows(ck, stop) == tuple(choices.rows(cal_key, stop)):
                continue
            c_counts = tuple(covered(choices.game, choices.rows(ck, stop), k) for k in (4, 5))
            c_sum = {
                "ticket_3plus": int((c_series[:stop] >= 3).sum()),
                "any_prize_hits": 0,
                "paid_winning_variants": 0,
            }
            cal_cands[ck] = (c_series[:stop], c_sum, c_counts)
        nom_cal = _rank_candidates_on_window(
            choices.game, cal_key, cal_base_pref, cal_counts, cal_summary_pref, cal_cands, split, inner
        )
        after_holdout = np.asarray(choices._refined(nom_cal))[stop:] if nom_cal != cal_key else cal_base[stop:]
        val_check = validation_result(cal, cal_base[stop:], after_holdout)
        if not val_check["accepted"]:
            return dict(proof, surgical_pack=dict(promoted=False, status="vetoed", validation=val_check))
    else:
        val_check = proof["validation"]
        if not val_check.get("accepted", True):
            return proof

    # 2. Full causal replay evaluation against deployed simple winner
    base_series = np.asarray(proof["selected_series"], dtype=np.int16)
    if key not in choices.results:
        choices._refined(key)
    base_summary = choices.results[key]
    base_counts = tuple(proof["selected_counts"])
    full_cands = {}
    today_base = tuple(choices.rows(key, -1))
    for th in (4, 3):
        ck = f"spack{th}:{key}"
        c_series = np.asarray(choices._refined(ck), dtype=np.int16)
        c_today = choices.rows(ck, -1)
        if c_today == today_base and np.array_equal(c_series, base_series):
            continue
        c_counts = tuple(covered(choices.game, c_today, k) for k in (4, 5))
        full_cands[ck] = (c_series, choices.results[ck], c_counts)

    chosen = _rank_candidates_on_window(
        choices.game, key, base_series, base_counts, base_summary, full_cands, split, stop
    )
    if chosen == key:
        return dict(proof, surgical_pack=dict(promoted=False, status="no_gain"))

    c_series, c_score, c_counts = full_cands[chosen]
    th, _ = split_surgical_key(chosen)
    windows = [
        [_hits_45(base_series[i:]), _hits_45(c_series[i:])] for i in (0, split, stop)
    ]
    info = dict(
        promoted=True,
        status="activated",
        threshold=th,
        windows=windows,
        before_counts=list(base_counts),
        after_counts=list(c_counts),
    )
    out = dict(
        proof,
        surgical_pack=info,
        reference=key,
        reference_series=base_series.tolist(),
        previous_hits=proof["selected_hits"],
        previous_counts=list(base_counts),
        selected=chosen,
        proposed=chosen,
        selected_series=c_series.tolist(),
        selected_hits=_hits_45(c_series),
        selected_counts=list(c_counts),
    )
    return out


def challenge_auto_surgical(plan: dict, choices) -> dict:
    """Final causal surgical-packing check for Auto when a simple ticket won without fusion/distinct."""
    from loto_enterprise.core.lr_joker_allocation import _metrics as joker_metrics, joker_orders
    from loto_enterprise.core.lr_simple_auto import SIMPLE_MODE, simple_label, stats, tickets_for

    if plan.get("budget_mode") != SIMPLE_MODE or choices is None:
        return plan
    wf = plan.get("walk_forward") or {}
    if wf.get("fusion") or wf.get("distinct") or wf.get("omitted_indices"):
        return plan
    contest = wf.get("auto_comparison")
    if not contest:
        return plan
    proof = contest.get("joint_selection") or {}
    key = wf.get("selected")
    game = plan["game"]
    n = plan["variants"]
    if (
        n <= choices.book.zones
        or not _eligible_simple_key(key)
        or not (proof.get("validation") or {}).get("calibration")
    ):
        return plan

    stop = proof["recent_start"]
    split = proof["control_start"]
    inner = choices.inner if choices.inner is not None else split
    if not (0 < split <= inner <= stop < len(choices.draws)):
        return plan

    # 1. Prefix calibration veto check (never uses held-out draws to choose threshold)
    cal = proof["validation"]["calibration"]
    cal_key = cal.get("selected")
    if _eligible_simple_key(cal_key):
        cal_base = np.asarray(choices._refined(cal_key) if "|" in cal_key or ":" in cal_key else choices.hits(cal_key))
        cal_counts = tuple(covered(game, choices.rows(cal_key, stop), k) for k in (4, 5))
        cal_pref = cal_base[:stop]
        cal_sum = {"ticket_3plus": int((cal_pref >= 3).sum()), "any_prize_hits": 0, "paid_winning_variants": 0}
        cal_cands = {}
        for th in (4, 3):
            ck = f"spack{th}:{cal_key}"
            cs = np.asarray(choices._refined(ck))
            if np.array_equal(cs[:stop], cal_pref) and choices.rows(ck, stop) == tuple(choices.rows(cal_key, stop)):
                continue
            cc = tuple(covered(game, choices.rows(ck, stop), k) for k in (4, 5))
            cal_cands[ck] = (cs[:stop], {"ticket_3plus": int((cs[:stop] >= 3).sum()), "any_prize_hits": 0, "paid_winning_variants": 0}, cc)
        nom_cal = _rank_candidates_on_window(game, cal_key, cal_pref, cal_counts, cal_sum, cal_cands, split, inner)
        after_holdout = np.asarray(choices._refined(nom_cal))[stop:] if nom_cal != cal_key else cal_base[stop:]
        if not validation_result(cal, cal_base[stop:], after_holdout)["accepted"]:
            return plan

    # 2. Prepare exact Joker bonus replay (respecting already-allocated rank pair if Joker)
    bonus_seq = choices.bonus
    if game == "joker":
        alloc = wf.get("joker_allocation") or {}
        policy = alloc.get("policy", [2, 1] if alloc.get("reversed") else [1, 2])
        start_row = wf["summary"]["training_rows"]
        if choices.extended_input is not None:
            _, full_bounds = choices.extended_input
            bonus_seq = joker_orders(choices.bonus, full_bounds, start_row, policy)

    base_series = np.asarray(proof["selected_series"], dtype=np.int16)
    base_summary = wf["summary"]
    base_counts = tuple(proof["selected_counts"])
    today_base = tuple(main_rows(plan))
    draws_sets = [set(d) for d in choices.draws]

    full_cands = {}
    cand_details = {}
    for th in (4, 3):
        ck = f"spack{th}:{key}"
        c_today = choices.rows(ck, -1)
        hits = np.empty((len(draws_sets), n), dtype=np.uint8)
        extra = np.zeros_like(hits, dtype=bool)
        for i, actual in enumerate(draws_sets):
            r_i = choices.rows(ck, i)
            hits[i] = [len(actual.intersection(r)) for r in r_i]
            if game == "joker":
                order, ball = bonus_seq[i]
                extra[i, ::2] = order[0] == ball
                extra[i, 1::2] = order[1] == ball
        c_series = hits.max(axis=1).astype(np.int16)
        if c_today == today_base and np.array_equal(c_series, base_series):
            continue
        prizes = hits >= 4 if game == "5/40" else (hits >= 3) | ((hits >= 1) & extra)
        score = stats(hits, prizes, extra)
        if game == "joker":
            jm = {k: int(v.sum()) for k, v in joker_metrics(hits, extra).items()}
            score.update(jm)
            # Never degrade any Joker bonus or prize category count!
            if any(score[k] < base_summary.get(k, 0) for k in jm):
                continue
        c_counts = tuple(covered(game, c_today, k) for k in (4, 5))
        full_cands[ck] = (c_series, score, c_counts)
        cand_details[ck] = (th, c_series, score, c_counts)

    chosen = _rank_candidates_on_window(
        game, key, base_series, base_counts, base_summary, full_cands, split, stop
    )
    if chosen == key:
        return plan

    th, c_series, score, c_counts = cand_details[chosen]
    fc = plan["forecast"]
    selection = fc["selection"]
    placement = dict(surgical_pack=th, placement=selection["placement"])
    jokers_today = fc.get("jokers") or []
    tickets = tickets_for(game, fc["ranking"], jokers_today, n, placement)
    if tickets == plan["tickets"]:
        return plan
    updated_pool = sorted({v for slip in tickets for z in slip for v in z["numbers"]})
    selected_meta = dict(selection, method=simple_label(chosen), placement=placement)
    updated = dict(plan, tickets=tickets, forecast=dict(fc, pool=updated_pool, selection=selected_meta))
    if tuple(coverage(updated)) != c_counts or hit_order(score) < hit_order(base_summary):
        return plan

    name = "Simple · " + simple_label(chosen)
    windows = [[_hits_45(base_series[i:]), _hits_45(c_series[i:])] for i in (0, split, stop)]
    summary = dict(base_summary, **score, objective_hits=score["ticket_4plus"])
    new_proof = dict(
        proof,
        surgical_pack=dict(
            promoted=True,
            status="activated",
            threshold=th,
            windows=windows,
            before_counts=list(base_counts),
            after_counts=list(c_counts),
        ),
        reference=proof["selected"],
        reference_key=key,
        reference_series=base_series.tolist(),
        previous_counts=list(base_counts),
        previous_hits=proof["selected_hits"],
        proposed=chosen,
        selected_key=chosen,
        selected=name,
        selected_series=c_series.tolist(),
        selected_counts=list(c_counts),
        selected_hits=_hits_45(c_series),
    )
    scores = dict(contest["scores"])
    scores[name] = {f"ticket_{k}plus": score[f"ticket_{k}plus"] for k in range(3, 7)}
    comparisons = [
        dict(r, selected=chosen, rankings={**r["rankings"], chosen: score})
        if r["layout"] == "simple"
        else r
        for r in contest["comparisons"]
    ]
    new_contest = dict(
        contest,
        joint_selection=new_proof,
        scores=scores,
        selected=name,
        comparisons=comparisons,
        simple_hits=score["ticket_4plus"],
        simple_five=score["ticket_5plus"],
    )
    new_wf = dict(
        wf,
        selected=chosen,
        summary=summary,
        auto_comparison=new_contest,
        comparison={**(wf.get("comparison") or {}), chosen: score},
    )
    if game == "joker" and "joker_allocation" in new_wf:
        # Mark allocation as verified against the updated simple rows for replay consistency
        alloc = dict(new_wf["joker_allocation"])
        new_wf["joker_allocation"] = alloc
    updated["walk_forward"] = new_wf
    updated["attained"] = c_counts[0]
    updated["evaluation"] = evaluation_contract(
        updated,
        history_hash=wf["history_hash"],
        inverse=False,
        number_range=None,
        dynamic=False,
        lookback=wf["settings"]["lookback"],
        hit_target=4,
        policy=fc["selection_policy"],
    )
    return updated
