"""Joker Auto. A projection nominated jointly across budgets, rechecked on paid tickets.

The frozen scores of the former portfolio are used solely for validation.
They never enter the ranking or the construction of any line.
"""

import json

import numpy as np

from covering.lr_pool_ranking import select_ranked_lr_pool
from covering.lr_schemes import scheme_tickets
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_blend import BLEND_NAMES, blended_rankings
from loto_enterprise.core.lr_extended_slips import history_id
from loto_enterprise.core.lr_fusion import PREFIX, WINDOW, combine
from loto_enterprise.core.lr_fusion_auto import _hits
from loto_enterprise.core.lr_joint_selection import coverage, main_rows
from loto_enterprise.core.lr_joker_allocation import _metrics
from loto_enterprise.core.lr_played_portfolio import evaluation_contract
from loto_enterprise.core.lr_simple_auto import simple_label, stats, tickets_for
from runtime_paths import PROJECT_ROOT

POLICY = PROJECT_ROOT / "decisions" / "lr_joker_distinct.json"


def projections(rankings, days, code, fit):
    """Emit the official base and challenger rows and the optional simple transfer.

    A row sees only the rankings as of the preceding day, including for double
    draws. Use the same rule for the unobserved, next-draw row.
    """
    scheme = resolve_lr_scheme(require_lottery("joker", "RO").geometry, code)
    if not isinstance(fit, list) or len(fit) != 4:
        raise ValueError("Lipsește regula de proiecție Joker.")
    retain, add, slot, rule = fit
    if (
        retain not in ("pairs_55", "pairs_55_patterns", "consensus")
        or add != "recent_pairs"
        or type(slot) is not int
        or not 0 <= slot < scheme.size
        or rule not in ("diverse", "close")
    ):
        raise ValueError("Proiecție Joker nevalidă.")
    blended = blended_rankings(rankings)["blend_pairs"]
    if len(blended) != len(days) + 1 or any(a > b for a, b in zip(days, days[1:])):
        raise ValueError("Clasamentele Joker nu corespund zilelor de joc.")
    base, candidate, route = [], [], []
    closed = 0
    for i, ranking in enumerate(blended):
        if i and i < len(days) and days[i] == days[i - 1]:
            base.append(base[-1])
            candidate.append(candidate[-1])
            route.append(route[-1])
            continue
        if i:
            closed += 1
        pool = sorted(select_ranked_lr_pool(ranking, scheme.n))
        rows = scheme_tickets(scheme, pool)
        base.append(rows)
        spec = None
        if closed >= WINDOW:
            keep = [int(x) for x in rankings[retain][i] if x in pool][:-2]
            extra = [int(x) for x in rankings[add][i] if x not in pool][:2]
            proposal = sorted(keep + extra)
            if all(b - a > 2 for a, b in zip(proposal, proposal[2:])):
                # Relabelling the same scheme preserves both unions exactly.
                rows = scheme_tickets(scheme, proposal)
                spec = dict(version=4, rule=rule, anchor=list(rows[slot]))
        candidate.append(rows)
        route.append(spec)
    return base, candidate, route


def additions(before, after, baseline, stop):
    """Count draw indices, never successful budgets, tariffs or calendar days.

    Align the saved union at its absolute end in the history. Draws newer
    than the benchmark cannot be counted as new cross-budget events.
    """
    if len(before) != len(after) or not 0 < stop <= len(after):
        return set()
    if any(x >= k > y for x, y in zip(before, after) for k in (4, 5)):
        return set()
    start = stop - len(baseline)
    return {i for i in range(max(start, 0), stop) if baseline[i - start] < 5 and before[i] < 5 <= after[i]}


def challenge(plan, choices, bonus):
    wf = plan["walk_forward"]
    contest = wf["auto_comparison"]
    proof = contest.get("joint_selection") or {}
    floor = proof.get("integral_floor")
    if (
        not floor
        or choices.extended_input is None
        or wf["settings"].get("requested_lookback") != 100
        or proof.get("fusion")
        or wf.get("fusion")
        or plan["game"] != "joker"
    ):
        return plan
    try:
        model = json.loads(POLICY.read_bytes())
    except FileNotFoundError:
        return plan
    key, n = wf["selected"], plan["variants"]
    if (
        model.get("version") != 1
        or key != model["key"]
        or [plan["budget_bani"], plan["price_bani"], n] not in model["profiles"]
    ):
        return plan
    matrix, bounds = choices.extended_input
    start = wf["summary"]["training_rows"]
    code, fit, fitted = model["code"], model["fit"], model["fitted"]
    offset = floor["start"]
    if (
        not start + offset < fitted <= len(matrix)
        or history_id(matrix, bounds, fitted) != model["digest"]
        or any(floor["sources"][j] != f"LR {code} · {BLEND_NAMES['blend_pairs']}" for j in floor["choice"])
    ):
        return plan
    base, candidate, route = projections(choices.rankings, choices.days, code, fit)
    if not route[-1]:
        return plan
    draws = [set(row) for row in choices.draws]

    def trial(layout):
        return [
            max(len(actual.intersection(r)) for r in rows)
            for actual, rows in zip(draws, layout[:-1], strict=True)
        ]

    reference = trial(base)
    proposed = trial(candidate)
    if reference[offset:] != floor["selected_series"] or any(
        x >= k > y for x, y in zip(reference, proposed) for k in (4, 5)
    ):
        return plan
    stop = fitted - start
    new = additions(reference[offset:], proposed[offset:], model["control"], stop - offset)
    if not new:
        return plan
    original = proof["selected_series"]
    hits = np.empty((len(draws), n), dtype=np.uint8)
    match = np.empty_like(hits, dtype=bool)
    for i, actual in enumerate(draws):
        rows = choices.rows(key, i)
        if max(len(actual.intersection(r)) for r in rows) != original[i]:
            return plan
        mixed = combine("joker", rows, route[i])
        hits[i] = [len(actual.intersection(r)) for r in mixed]
        order, ball = bonus[i]
        match[i] = [order[j % 2] == ball for j in range(n)]
    values = hits.max(axis=1).tolist()
    active = additions(original, values, model["active"], stop)
    shared = {i + offset for i in new} & active
    if not shared:
        return plan
    score = stats(hits, (hits >= 3) | (match & (hits >= 1)), match)
    score.update({k: int(v.sum()) for k, v in _metrics(hits, match).items()})
    if any(v < wf["summary"].get(k, 0) for k, v in score.items()):
        return plan
    game = "joker"
    fc = plan["forecast"]
    selection = fc["selection"]
    placement = dict(fusion=route[-1], placement=selection["placement"])
    tickets = tickets_for(game, fc["ranking"], fc["jokers"], n, placement)
    if tickets == plan["tickets"]:
        return plan
    label = PREFIX + "distinct:" + key
    name = "Simple · " + simple_label(label)
    pool = sorted({v for ticket in tickets for z in ticket for v in z["numbers"]})
    selected = dict(selection, method=simple_label(label), placement=placement)
    updated = dict(plan, tickets=tickets, forecast=dict(fc, pool=pool, selection=selected))
    geometry = list(coverage(updated))
    if any(x > y for x, y in zip(proof["selected_counts"], geometry, strict=True)):
        return plan
    changed = sum(a != b for a, b in zip(main_rows(plan), main_rows(updated), strict=True))
    if changed != 1 or [z["joker"] for t in tickets for z in t] != [
        z["joker"] for t in plan["tickets"] for z in t
    ]:
        return plan
    windows = [
        [_hits(original[j:]), _hits(values[j:])] for j in (0, proof["control_start"], proof["recent_start"])
    ]
    control = dict(
        rows=len(proposed) - offset,
        before=_hits(reference[offset:]),
        after=_hits(proposed[offset:]),
        selected_series=proposed[offset:],
        method="joker_distinct",
        promoted=True,
        windows=windows,
        code=code,
        changed=changed,
        new_draws=len(shared),
        retrospective=True,
    )
    recipe = dict(code=code, fit=fit)
    summary = dict(wf["summary"], **score, objective_hits=score["ticket_4plus"])
    new_proof = dict(
        proof,
        distinct_control=control,
        reference=proof["selected"],
        reference_key=key,
        reference_series=original,
        previous_counts=proof["selected_counts"],
        previous_hits=proof["selected_hits"],
        proposed=label,
        selected_key=label,
        selected=name,
        selected_series=values,
        selected_counts=geometry,
        selected_hits=_hits(values),
    )
    scores = dict(contest["scores"])
    scores[name] = {f"ticket_{k}plus": score[f"ticket_{k}plus"] for k in range(3, 7)}
    comparisons = [
        dict(r, selected=label, rankings={**r["rankings"], label: score}) if r["layout"] == "simple" else r
        for r in contest["comparisons"]
    ]
    result = dict(
        contest,
        joint_selection=new_proof,
        scores=scores,
        selected=name,
        comparisons=comparisons,
        simple_hits=score["ticket_4plus"],
        simple_five=score["ticket_5plus"],
    )
    updated["walk_forward"] = dict(
        wf,
        joker_allocation=dict(wf["joker_allocation"], before_projection=True),
        selected=label,
        summary=summary,
        auto_comparison=result,
        comparison={**wf["comparison"], label: score},
        fusion=recipe,
    )
    updated["attained"] = geometry[0]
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
