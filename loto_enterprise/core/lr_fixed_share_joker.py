"""Fixed Share substitutions on a single official Joker scheme.

Each swap is a permutation of the main labels. The secondary order, official
positions, slip cost and all theoretical category probabilities are fixed.
"""

from collections import OrderedDict
import numpy as np

from covering.lr_budget import (
    FOUR_PLUS,
    SINGLE_SCHEME_MODE,
    official_layout_options,
    recommend_games,
    scheme_price_bani,
)
from covering.lr_pool_ranking import select_ranked_lr_pool
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.lr_extended_slips import history_id
from loto_enterprise.core.lr_fixed_share_649 import WARMUP
from loto_enterprise.core.lr_joint_selection import coverage
from loto_enterprise.core.lr_played_portfolio import evaluation_contract

RULES = ("always", "distance", "support", "recent_support")


def _shares(model, lot, scheme, frame, matrix, bounds, start):
    """Reuse only closed days. A new day is forecast from the normalized prefix."""
    from loto_enterprise.core.lr_ticket_experts import online_ticket_forecast

    origin, fitted = model["start"], model["fitted"]
    if (
        not 0 < origin <= start < len(matrix)
        or not origin < fitted <= len(matrix)
        or bounds[start] != start
        or bounds[origin] != origin
    ):
        return None
    joined = np.column_stack((matrix[:fitted], frame["joker"].iloc[:fitted]))
    if history_id(joined, bounds, fitted) != model["digest"]:
        return None
    stored = dict(zip(dict.fromkeys(bounds[origin:fitted]), model["shares"], strict=True))
    days = [*dict.fromkeys(bounds[start:]), len(matrix)]
    result = []
    (layout,) = recommend_games(
        scheme_price_bani(lot, scheme) / 100,
        FOUR_PLUS,
        "joker",
        **official_layout_options(SINGLE_SCHEME_MODE),
    )
    memo = OrderedDict()
    for day in days:
        if day in stored:
            result.append(stored[day])
        else:
            plan = online_ticket_forecast(
                lot,
                layout,
                scheme,
                frame.iloc[:day],
                inverse=False,
                number_range=None,
                lookback=100,
                joker_size=2,
                objective=FOUR_PLUS,
                replay_grades=memo,
            )
            result.append(plan["forecast"]["pool"])
    return result


def _inputs(orders, days, shares, width):
    if (
        len(orders) != len(days) + 1
        or len(shares) != len(set(days)) + 1
        or any(a > b for a, b in zip(days, days[1:]))
        or any(
            len(pool) != width
            or sorted(set(pool)) != pool
            or any(type(v) is not int or not 1 <= v <= 45 for v in pool)
            for pool in shares
        )
    ):
        raise ValueError("Selecție zilnică Joker nevalidă.")
    _, index = np.unique(days, return_inverse=True)
    index = np.r_[index, len(shares) - 1]
    raw = np.array([sorted(select_ranked_lr_pool(order, width)) for order in orders], dtype=np.int16)
    same = np.flatnonzero(index[1:] == index[:-1])
    if not np.array_equal(raw[same], raw[same + 1]):
        raise ValueError("Selecție Joker diferită în aceeași zi.")
    return raw, np.asarray(shares, dtype=np.int16)[index], index


def _changes(old, share, index, drop, take):
    width = old.shape[1]
    if any(type(x) is not int or not 0 <= x < width for x in (drop, take)):
        raise ValueError("Poziții Fixed Share Joker nevalide.")
    changed = old.copy()
    changed[:, drop] = share[:, take]
    changed.sort(axis=1)
    legal = (
        (index >= WARMUP)
        & (old != share[:, take, None]).all(axis=1)
        & (changed[:, 2:] - changed[:, :-2] > 2).all(axis=1)
    )
    return changed, legal


def _filter(old, share, index, drop, take, rule):
    gap = np.abs(old[:, drop] - share[:, take])
    if rule == "always":
        return np.ones(len(index), bool)
    if rule == "distance":
        return gap * old.shape[1] > np.abs(old - share).sum(axis=1)
    support = (old[:, :, None] == share[:, None, :]).any(axis=2).sum(axis=1) >= old.shape[1] // 2
    if rule == "support":
        return support
    if rule != "recent_support":
        raise ValueError("Filtru Fixed Share Joker nevalid.")
    # Each complete day contributes exactly one gap to the lower quartile.
    once = gap[np.r_[True, index[1:] != index[:-1]]]
    limits = np.full(len(once), np.inf)
    if len(once) > WARMUP:
        windows = np.lib.stride_tricks.sliding_window_view(once[:-1], WARMUP)
        limits[WARMUP:] = np.quantile(windows, 0.25, axis=1)
    return support & (gap > limits[index])


def replay(orders, days, width, entry):
    """Reconstruct only the saved rule, without seeing the drawn numbers."""
    old, share, index = _inputs(orders, days, entry["shares"], width)
    i, j, rule = entry["fit"]
    changed, legal = _changes(old, share, index, i, j)
    apply = legal & _filter(old, share, index, i, j, rule)
    out = []
    for order, pool, active in zip(orders, changed.tolist(), apply, strict=True):
        out.append([*pool, *(x for x in order if x not in pool)] if active else order)
    return out


def _fit(inputs, scheme, draws, match, proof):
    """Choose positions on completed WFV only. This selection is retrospective."""
    old, share, index = inputs
    positions = np.asarray(scheme.variants, dtype=np.intp) - 1
    indicator = np.zeros((len(draws), 46), dtype=np.int8)
    np.put_along_axis(indicator, np.asarray(draws, dtype=np.intp), 1, axis=1)
    cuts = [0, proof["control_start"], proof["recent_start"]]

    def metrics(pools):
        hits = np.take_along_axis(indicator, pools[:-1], axis=1)[:, positions].sum(axis=2)
        best = hits.max(axis=1)
        extra = (hits >= 1) & match[:, None]
        prizes = (hits >= 3) | extra
        return np.column_stack((best >= 4, best >= 5, extra.any(1), prizes.any(1), prizes.sum(1))), best

    base, original = metrics(old)
    if original.tolist() != proof["selected_series"]:
        return None
    best = None
    for i in range(scheme.n):
        for j in range(scheme.n):
            changed, legal = _changes(old, share, index, i, j)
            if not legal[-1]:
                continue
            updated, values = metrics(changed)
            if not np.any(legal[:-1] & (original < 5) & (values >= 5)):
                continue
            for rule in RULES:
                allowed = legal & _filter(old, share, index, i, j, rule)
                if not allowed[-1] or np.any(allowed[:-1] & (original >= 5) & (values < 5)):
                    continue
                delta = ((updated - base) * allowed[:-1, None])[::-1].cumsum(axis=0)[::-1][cuts]
                if delta[0, 1] <= 0 or (delta[:, :2] < 0).any() or (delta[:, 2:] < 0).any():
                    continue
                rank = tuple(map(int, delta[0, [1, 0, 2, 3, 4]]))
                if best is None or rank > best[0]:
                    best = rank, [i, j, rule], np.where(allowed[:-1], values, original).tolist()
    return best


def challenge(plan, lot, engine, bounds, recipe, orders, bonus):
    from loto_enterprise.core import lr_pattern_auto as pattern
    from loto_enterprise.core.lr_fusion_auto import POLICY, _load, _hits
    from loto_enterprise.core.lr_joker_allocation import _metrics

    wf = plan["walk_forward"]
    contest = wf.get("auto_comparison") or {}
    proof = contest.get("joint_selection") or {}
    code = wf["scheme_code"]
    if (
        plan["budget_mode"] != SINGLE_SCHEME_MODE
        or not proof.get("integral_floor")
        or wf["settings"]["objective"] != FOUR_PLUS
        or len(plan["tickets"]) != 1
        or len(plan["tickets"][0]) != 1
        or wf.get("fusion")
    ):
        return plan
    try:
        stat = POLICY.stat()
    except FileNotFoundError:
        return plan
    model = next(
        (
            m
            for m in _load(POLICY, stat.st_mtime_ns, stat.st_size)
            if m["game"] == "joker"
            and m["code"] == code
            and [plan["budget_bani"], plan["variants"]] in m["profiles"]
        ),
        None,
    )
    if not model:
        return plan
    scheme = resolve_lr_scheme(lot.geometry, code)
    if scheme.n != recipe.width or scheme.size != plan["variants"]:
        return plan
    start = wf["summary"]["training_rows"]
    matrix = engine._draw_matrix
    draws = matrix[start:].tolist()
    days = bounds[start:]
    shares = _shares(model, lot, scheme, engine.data, matrix, bounds, start)
    if not shares:
        return plan
    inputs = _inputs(orders, days, shares, scheme.n)
    match = np.array([order[0] == ball for order, ball in bonus[:-1]])
    best = _fit(inputs, scheme, draws, match, proof)
    if not best:
        return plan
    _, fit, series = best
    entry = dict(code=code, fit=fit, shares=shares)
    projected = replay(orders, days, scheme.n, entry)
    labels = pattern.history_dates(engine.data).dt.strftime("%Y-%m-%d").tolist()[start:]
    audit = []
    score = pattern._replay_ranking(recipe, projected, bonus, labels, draws, wf, (), audit=audit)
    if [r["ticket_hits"] for r in audit] != series:
        return plan
    final, pool, _ = pattern._place(recipe, projected[-1], bonus[-1][0])
    pattern._check_price(final, wf)
    if (
        final["tickets"] == plan["tickets"]
        or final["tickets"][0][0]["joker"] != plan["tickets"][0][0]["joker"]
    ):
        return plan
    forecast = plan["forecast"]
    selection = dict(forecast["selection"], method=forecast["selection"]["method"] + " · Fixed Share")
    updated = dict(
        plan,
        tickets=final["tickets"],
        forecast_pool=pool,
        forecast=dict(forecast, pool=pool, selection=selection),
    )
    if list(coverage(updated)) != proof["selected_counts"]:
        return plan
    masks = np.zeros((len(draws), 46), dtype=np.int8)
    np.put_along_axis(masks, np.asarray(draws, dtype=np.intp), 1, axis=1)
    pools = np.asarray([sorted(select_ranked_lr_pool(o, scheme.n)) for o in projected[:-1]])
    grades = np.take_along_axis(masks, pools, axis=1)[:, np.asarray(scheme.variants) - 1].sum(axis=2)
    extra = np.broadcast_to(match[:, None], grades.shape)
    metrics = {k: int(v.sum()) for k, v in _metrics(grades, extra).items()}
    if any(
        metrics[k] != score[k] for k in ("ticket_joker_hits", "paid_winning_variants", "any_prize_hits")
    ):
        return plan
    score.update(metrics)
    for k in ("paid_winning_variants_min", "paid_winning_variants_max"):
        if k in score:
            score[k] = metrics["paid_winning_variants"]

    old = proof["selected_series"]
    windows = [
        [_hits(old[j:]), _hits(series[j:])] for j in (0, proof["control_start"], proof["recent_start"])
    ]
    # Only the refitted recipe changes. The independent Integral series remains the reference.
    control = proof["integral_floor"]
    info = dict(
        code=code,
        promoted=True,
        method="fixed_share_joker",
        fit=fit,
        windows=windows,
        changed=1,
        rows=len(control["selected_series"]),
        before=control["after"],
        after=control["after"],
        selected_series=control["selected_series"],
    )
    name = proof["selected"] + " · Fixed Share"
    joint = dict(
        proof,
        fusion=info,
        reference=proof["selected"],
        reference_key=proof["selected_key"],
        previous_hits=proof["selected_hits"],
        previous_counts=proof["selected_counts"],
        reference_series=old,
        proposed=name,
        selected_key=name,
        selected=name,
        selected_hits=_hits(series),
        selected_series=series,
    )
    compact = {f"ticket_{k}plus": score[f"ticket_{k}plus"] for k in range(3, 7)}
    contest = dict(
        contest,
        selected=name,
        joint_selection=joint,
        scores={**contest["scores"], name: compact},
        reduced_hits=score["ticket_4plus"],
        reduced_five=score["ticket_5plus"],
    )
    updated["walk_forward"] = dict(wf, summary=score, auto_comparison=contest, fusion=entry)
    updated["evaluation"] = evaluation_contract(
        updated,
        history_hash=wf["history_hash"],
        inverse=False,
        number_range=None,
        dynamic=False,
        lookback=wf["settings"]["lookback"],
        hit_target=4,
        policy=forecast["selection_policy"],
    )
    return updated
