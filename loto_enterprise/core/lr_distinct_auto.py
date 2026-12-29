"""Cross-budget nomination for simple Auto plans, including previously fused plans.

Daily projections never consume draw outcomes. A separate retrospective check
compares their maxima with the frozen benchmark before activating a rule.
"""

import json

import numpy as np

from covering.lr_pool_ranking import select_ranked_lr_pool
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_blend import BLEND_NAMES, blended_rankings
from loto_enterprise.core.lr_extended_slips import history_id
from loto_enterprise.core.lr_fusion import WINDOW, combine
from loto_enterprise.core.lr_fusion_auto import _hits, promote
from loto_enterprise.core.lr_joker_distinct import additions
from runtime_paths import PROJECT_ROOT

POLICY = PROJECT_ROOT / "decisions" / "lr_distinct_auto.json"


def apply_edits(game, rows, edits):
    """Retain the two exact coverage checks after each transfer."""
    if game == "6/49" and len(edits) == 1:
        from loto_enterprise.core.lr_fixed_share_649 import insert

        return insert(rows, edits[0])
    if game == "5/40" and 1 <= len(edits) <= 3:
        from loto_enterprise.core.lr_fixed_share_five import transfer

        for edit in edits:
            rows = transfer(game, rows, edit)
        return rows
    raise ValueError("Număr de transferuri incompatibil cu jocul.")


def routes(game, rankings, days, recipe, prior):
    """Rebuild the same selection for every draw on one day and for the next ticket."""
    code, fit = recipe["code"], recipe["fit"]
    if (
        game not in ("6/49", "5/40")
        or type(code) is not int
        or not isinstance(fit, list)
        or not 1 <= len(fit) <= (1 if game == "6/49" else 3)
        or any(not isinstance(item, list) or len(item) != 4 for item in fit)
    ):
        raise ValueError("Regulă de selecție nevalidă.")
    scheme = resolve_lr_scheme(require_lottery(game, "RO").geometry, code)
    if (
        len(prior) != len(days) + 1
        or any(a > b for a, b in zip(days, days[1:]))
        or len(rankings["consensus"]) != len(prior)
    ):
        raise ValueError("Seriile zilnice ale proiecției nu coincid.")
    orders = dict(rankings)
    if any(entry[0] in BLEND_NAMES for entry in fit):
        orders.update(blended_rankings(rankings))
    for method, mode, slot, rule in fit:
        if (
            method not in orders
            or len(orders[method]) != len(prior)
            or mode not in ("base", "pairs")
            or type(slot) is not int
            or not 0 <= slot < scheme.size
            or rule not in ("close", "diverse")
        ):
            raise ValueError("Proiecția nu corespunde schemei.")
    result = []
    closed = 0
    for i, base in enumerate(prior):
        if i and i < len(days) and days[i] == days[i - 1]:
            if base != prior[i - 1]:
                raise ValueError("Selecții diferite în aceeași zi.")
            result.append(result[-1])
            continue
        if i:
            closed += 1
        if closed < WINDOW:
            result.append(base)
            continue
        edits = []
        for method, mode, slot, rule in fit:
            pool = sorted(select_ranked_lr_pool(orders[method][i], scheme.n))
            if mode == "pairs":
                keep = [int(x) for x in orders["consensus"][i] if x in pool][:-2]
                extra = [int(x) for x in orders["recent_pairs"][i] if x not in pool][:2]
                proposed = sorted(keep + extra)
                if len(proposed) == scheme.n and all(b - a > 2 for a, b in zip(proposed, proposed[2:])):
                    pool = proposed
            edits.append(dict(rule=rule, anchor=[int(pool[j - 1]) for j in scheme.variants[slot]]))
        result.append(dict(version=5, prior=base, edits=edits))
    return result


def _previous(choices, wf, proof):
    """Control uses the original pre-refit geometry. WFV uses the paid recipe."""
    days = choices.days
    floor = proof["integral_floor"]
    start = floor["start"]
    template = floor["next_key"]
    if template.startswith("LR ") or any(floor["sources"][j] != template for j in floor["choice"]):
        return None

    def rows(i):
        return choices.rows(template, i)

    recipe = wf.get("fusion")
    if not recipe:
        return wf["selected"], [None] * (len(days) + 1), rows
    label = proof["fusion"].get("method")
    code, pairs = recipe["code"], recipe["pairs"]
    if label == "fixed_share_649":
        from loto_enterprise.core import lr_fixed_share_649 as six

        if template != six.TEMPLATE:
            return None
        forecast = six.projections(choices, days, code, pairs)
        old_route = six.route_for(forecast, recipe["fit"])
        indices = {day: j for j, day in enumerate(dict.fromkeys(days))}

        def control(i):
            base = rows(i)
            j = indices[days[i]]
            perm = six.cyclic_649(base, choices.rankings["paid_floor"][i], pairs[j][1], j)
            return [tuple(sorted(perm[v] for v in row)) for row in base]
    elif label == "fixed_share_540":
        from loto_enterprise.core import lr_fixed_share_five as five

        if template != recipe["template"]:
            return None
        forecast = five.projections(choices, days, code, pairs, template)
        old_route = five.route_for(forecast, recipe["fit"])
        if any(entry is None for entry in forecast[start:]):
            return None

        def control(i):
            proposed, cycles = forecast[i]
            return proposed if proof["fusion"]["gate"] == "full" or cycles <= 2 else rows(i)
    else:
        return None
    return proof["reference_key"], old_route, control


def challenge_distinct(plan, choices):
    wf = plan["walk_forward"]
    proof = (wf.get("auto_comparison") or {}).get("joint_selection") or {}
    game = plan["game"]
    if (
        not proof.get("integral_floor")
        or wf.get("distinct")
        or choices.extended_input is None
        or wf["settings"].get("requested_lookback") != 100
    ):
        return plan
    try:
        book = json.loads(POLICY.read_bytes())
    except FileNotFoundError:
        return plan
    model = book.get("games", {}).get(game)
    if book.get("version") != 1 or not model:
        return plan
    recipe = next(
        (
            m
            for m in model["models"]
            if m["budget"] == plan["budget_bani"]
            and m["price"] == plan["price_bani"]
            and m["n"] == plan["variants"]
            and m["key"] == wf["selected"]
        ),
        None,
    )
    if not recipe:
        return plan
    matrix, bounds = choices.extended_input
    fitted = model["fitted"]
    start = wf["summary"]["training_rows"]
    offset = proof["integral_floor"]["start"]
    if not start + offset < fitted <= len(matrix) or history_id(matrix, bounds, fitted) != model["digest"]:
        return plan
    previous = _previous(choices, wf, proof)
    if previous is None:
        return plan
    key, prior, control_rows = previous
    recipe = dict(code=recipe["code"], fit=recipe["fit"])
    route = routes(game, choices.rankings, choices.days, recipe, prior)
    if not route[-1] or route[-1]["version"] != 5:
        return plan
    draws = list(map(set, choices.draws))
    baseline = (proof.get("fusion") or proof["integral_floor"])["selected_series"]
    if len(baseline) + offset != len(draws):
        return plan
    control = []
    for i in range(offset, len(draws)):
        rows = control_rows(i)
        if max(len(draws[i].intersection(row)) for row in rows) != baseline[i - offset]:
            return plan
        if route[i] and route[i]["version"] == 5:
            rows = apply_edits(game, rows, route[i]["edits"])
        control.append(max(len(draws[i].intersection(row)) for row in rows))
    stop = fitted - start
    new = additions(baseline, control, model["control"], stop - offset)
    if not new:
        return plan
    original = proof["selected_series"]
    hits = np.empty((len(draws), plan["variants"]), dtype=np.uint8)
    for i, draw in enumerate(draws):
        rows = combine(game, choices.rows(key, i), prior[i])
        if max(len(draw.intersection(row)) for row in rows) != original[i]:
            return plan
        if route[i] and route[i]["version"] == 5:
            rows = apply_edits(game, rows, route[i]["edits"])
        hits[i] = [len(draw.intersection(row)) for row in rows]
    active = additions(original, hits.max(axis=1).tolist(), model["active"], stop)
    shared = {i + offset for i in new} & active
    if not shared:
        return plan
    evidence = dict(
        rows=len(control),
        before=_hits(baseline),
        after=_hits(control),
        selected_series=control,
        method="cross_budget",
        game=game,
        new_draws=len(shared),
        retrospective=True,
    )
    return promote(plan, "distinct:" + wf["selected"], recipe, evidence, route[-1], hits, distinct=True)
