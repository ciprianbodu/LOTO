"""Recheck the fitted shortlist against the actual Auto recipe before each use."""
import json
from functools import lru_cache

import numpy as np

from loto_enterprise.core.lr_extended_slips import history_id
from loto_enterprise.core.lr_fusion import PREFIX, combine, routes
from loto_enterprise.core.lr_fusion_pools import latest_pair
from loto_enterprise.core.lr_joint_selection import coverage, main_rows
from loto_enterprise.core.lr_played_portfolio import evaluation_contract
from loto_enterprise.core.lr_simple_auto import simple_label, stats, tickets_for
from runtime_paths import PROJECT_ROOT

POLICY = PROJECT_ROOT / "decisions" / "lr_fusion.json"


@lru_cache(maxsize=2)
def _load(path, stamp, size):
    policy = json.loads(path.read_bytes())
    if policy["version"] != 1:
        raise ValueError("Format necunoscut pentru combinațiile Auto.")
    return policy["models"]


def _hits(values):
    return [sum(int(v >= k) for v in values) for k in (4, 5)]


def improves(before, after, *, strict=False):
    return after[0] >= before[0] and after[1] >= before[1] + int(strict)


def _pairs(model, source, matrix, bounds, start):
    fitted, origin = model["fitted"], model["start"]
    if (not 0 < origin < fitted <= len(matrix) or not origin <= start < len(matrix)
            or bounds[origin] != origin or bounds[start] != start
            or history_id(matrix, bounds, fitted) != model["digest"]):
        return None
    # Keep the original day boundaries even when the 10% WFV window slides.
    saved = dict(zip(dict.fromkeys(bounds[origin:fitted]), model["pools"], strict=True))
    days = [*dict.fromkeys(bounds[start:]), len(matrix)]
    if len(source[1]) != len(matrix):
        return None
    pairs = []
    for day in days:
        if day in saved:
            pairs.append(saved[day])
        else:
            prefix = source[0], source[1].iloc[:day]
            pairs.append(list(latest_pair(model["game"], model["code"], prefix, origin, model["methods"])))
    return pairs


def _test(choices, floor, route):
    """Use the chronological selector's actual decision at each step, before refitting."""
    start = floor["start"]
    old, new = [], []
    for i, index in enumerate(floor["choice"], start):
        key = floor["sources"][index]
        if key.startswith("LR "):
            return None
        rows = choices.rows(key, i)
        candidate = combine(choices.game, rows, route[i])
        actual = set(choices.draws[i])
        old.append(max(len(actual.intersection(r)) for r in rows))
        new.append(max(len(actual.intersection(r)) for r in candidate))
    if old != floor["selected_series"] or len(old) + start != len(choices.draws):
        return None
    before, after = _hits(old), _hits(new)
    if not improves(before, after, strict=True):
        return None
    return dict(rows=len(old), before=before, after=after, selected_series=new)


def challenge(plan, choices, source):
    """Only alter Auto. Keep manual tickets and the original control evidence intact."""
    wf = plan["walk_forward"]
    contest = wf["auto_comparison"]
    proof = contest.get("joint_selection") or {}
    floor = proof.get("integral_floor")
    game, n, key = plan["game"], plan["variants"], wf["selected"]
    if (not floor or choices.extended_input is None or wf["settings"].get("requested_lookback") != 100
            or key.startswith(PREFIX) or game not in ("6/49", "5/40")):
        return plan
    try:
        st = POLICY.stat()
    except FileNotFoundError:
        return plan
    models = _load(POLICY, st.st_mtime_ns, st.st_size)
    model = next((m for m in models if game == m["game"] and [plan["budget_bani"], n] in m["profiles"]), None)
    if not model:
        return plan
    matrix, bounds = choices.extended_input
    start = wf["summary"]["training_rows"]
    # A user import can be reversed or have invalid rows. Before slicing more
    # than one prefix, use the same normalized frame as the Auto engine.
    if len(matrix) > model["fitted"]:
        from loto_enterprise.core.lotteries import require_lottery
        from loto_enterprise.core.lr_budget_forecast import _forecast_engine
        engine = _forecast_engine(require_lottery(game, "RO"), source, 0,
                                  expected_hash=wf["history_hash"])
        source = wf["source"], engine.data
    pairs = _pairs(model, source, matrix, bounds, start)
    if not pairs:
        return plan
    recipe = dict(code=model["code"], pairs=pairs)
    if game == "6/49":
        from loto_enterprise.core.lr_fixed_share_649 import challenge_649
        proposal = challenge_649(choices, proof, key, pairs, model["code"])
        if proposal is None:
            return plan
        route, control = proposal
        recipe["fit"] = control["fit"]
    elif model.get("projection"):
        from loto_enterprise.core.lr_fixed_share_five import challenge_540
        proposal = challenge_540(choices, proof, key, pairs, model["code"])
        if proposal is None:
            return plan
        route, control = proposal
        recipe.update(fit=control["fit"], template=control["template"])
    else:
        route = routes(game, model["code"], bounds[start:], choices.draws, pairs)
        if route[-1] is None:
            return plan
        control = _test(choices, floor, route)
        if not control:
            return plan

    # Apply the same rule to the separately refitted recipe and require
    # non-regression on the complete replay, the last half and the last quarter.
    original = proof["selected_series"]
    hits = np.empty((len(choices.draws), n), dtype=np.uint8)
    for i, draw in enumerate(choices.draws):
        base = choices.rows(key, i)
        mixed = combine(game, base, route[i])
        actual = set(draw)
        if max(len(actual.intersection(r)) for r in base) != original[i]:
            return plan
        hits[i] = [len(actual.intersection(r)) for r in mixed]
    tag = "fs649:" if game == "6/49" else "fs540:" if model.get("projection") else ""
    return promote(plan, PREFIX + tag + key, recipe, control, route[-1], hits)


def promote(plan, label, recipe, control, next_step, hits, *, distinct=False):
    """Rebuild the paid slips and keep Auto, the forecast and WFV in sync."""
    wf = plan["walk_forward"]
    contest = wf["auto_comparison"]
    proof = contest["joint_selection"]
    game, n, key = plan["game"], plan["variants"], wf["selected"]
    original = proof["selected_series"]
    values = hits.max(axis=1).tolist()
    windows = [[_hits(original[i:]), _hits(values[i:])]
               for i in (0, proof["control_start"], proof["recent_start"])]
    if not all(improves(*pair) for pair in windows):
        return plan

    fc = plan["forecast"]
    selection = fc["selection"]
    base = selection["placement"]
    if distinct and wf.get("fusion"):
        if next_step["prior"] != base["fusion"]:
            return plan
        base = base["placement"]
    placement = dict(fusion=next_step, placement=base)
    tickets = tickets_for(game, fc["ranking"], [], n, placement)
    if tickets == plan["tickets"]:
        return plan
    name = "Simple · " + simple_label(label)
    pool = sorted({v for ticket in tickets for z in ticket for v in z["numbers"]})
    selected = dict(selection, method=simple_label(label), placement=placement)
    updated = dict(plan, tickets=tickets, forecast=dict(fc, pool=pool, selection=selected))
    geometry = list(coverage(updated))
    if not improves(proof["selected_counts"], geometry):
        return plan
    changed = sum(a != b for a, b in zip(main_rows(plan), main_rows(updated), strict=True))
    control.update(promoted=True, windows=windows, code=recipe["code"], changed=changed)
    score = stats(hits, hits >= (4 if game == "5/40" else 3), np.zeros_like(hits, dtype=bool))
    summary = dict(wf["summary"], **score, objective_hits=score["ticket_4plus"])
    new_proof = dict(proof, reference=proof["selected"], reference_key=key,
                     reference_series=original, previous_counts=proof["selected_counts"],
                     previous_hits=proof["selected_hits"], proposed=label, selected_key=label,
                     selected=name, selected_series=values, selected_counts=geometry, selected_hits=_hits(values))
    new_proof["distinct_control" if distinct else "fusion"] = control
    scores = dict(contest["scores"])
    scores[name] = {f"ticket_{k}plus": score[f"ticket_{k}plus"] for k in range(3, 7)}
    comparisons = [dict(r, selected=label, rankings={**r["rankings"], label: score})
                   if r["layout"] == "simple" else r for r in contest["comparisons"]]
    result = dict(contest, joint_selection=new_proof, scores=scores, selected=name, comparisons=comparisons,
                  simple_hits=score["ticket_4plus"], simple_five=score["ticket_5plus"])
    updated["walk_forward"] = dict(wf, selected=label, summary=summary, auto_comparison=result,
                                   comparison={**wf["comparison"], label: score})
    updated["walk_forward"]["distinct" if distinct else "fusion"] = recipe
    updated["attained"] = geometry[0]
    updated["evaluation"] = evaluation_contract(
        updated, history_hash=wf["history_hash"], inverse=False, number_range=None, dynamic=False,
        lookback=wf["settings"]["lookback"], hit_target=4, policy=fc["selection_policy"])
    return updated
