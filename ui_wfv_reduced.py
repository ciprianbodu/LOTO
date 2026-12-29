"""Reproduce the *saved* reduced-system WFV before looking up any prizes."""

from pathlib import Path

import pandas as pd

from loto_enterprise.core import lr_pattern_auto as pattern
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lr_joker_allocation import joker_orders
from loto_enterprise.core.lr_played_portfolio import ticket_codes
from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward
from runtime_paths import PROJECT_ROOT


def _orders(method, recipe, matrix, maximum, bounds, start, bonus, labels, numbers, evidence):
    """Rebuild only the selected ranking and any rankings on which it depends."""
    if method == pattern.EXTENDED:
        orders, audit = pattern.extended_orders(recipe, matrix, bounds, start)
        if audit != evidence.get("extended_replay"):
            raise ValueError("Istoricul extins Joker nu reproduce validarea salvată.")
        return orders
    if method == pattern.RESIDUAL:
        return pattern.residual_orders(matrix, bounds, maximum, start)
    ranks = pattern._daily_rankings(matrix, maximum, bounds, start)
    if method in pattern.BLEND_NAMES:
        return pattern.blended_rankings(ranks)[method]
    if method in pattern.DISCOVERY:
        return pattern.reduced_rankings(recipe, matrix, maximum, bounds, start, ranks)[method]
    if method in pattern.HYBRID_NAMES or method in pattern.CHRONO_NAMES or method in pattern.JOKER_BASE:
        ranks.update(pattern.hybrid_rankings(matrix, maximum, bounds, start, ranks))
    if method in pattern.CHRONO_NAMES or method in pattern.JOKER_BASE:
        return pattern.replay_daily(method, recipe, ranks, bounds[start:], bonus, numbers)
    return ranks[method]


def _ranked(record, evidence, lot, engine, bounds, labels):
    settings = evidence["settings"]
    start = evidence["summary"]["training_rows"]
    matrix = engine._draw_matrix
    numbers = matrix[start:].tolist()
    bonus = pattern._joker_series(engine.data, lot, bounds, start)
    if bonus is None or lot.geo.second and any(ball is None for _, ball in bonus[:-1]):
        raise ValueError("Istoricul nu confirmă toate bilele Joker.")
    recipe = pattern._recipe(record["game"], settings, evidence)
    if allocation := evidence.get("joker_allocation"):
        if record["game"] != "joker" or recipe.slots != 2:
            raise ValueError("Repartizarea Joker nu corespunde schemei.")
        bonus = joker_orders(bonus, bounds, start, allocation["policy"])
    orders = _orders(settings["selection_policy"], recipe, matrix, lot.max_n, bounds, start,
                     bonus, labels, numbers, evidence)
    entry = evidence.get("fusion")
    saved = ((evidence.get("auto_comparison") or {}).get("joint_selection") or {}).get("fusion") or {}
    if bool(entry) != (saved.get("method") == "fixed_share_joker"):
        raise ValueError("Regula Fixed Share Joker nu corespunde validării.")
    if entry:
        from loto_enterprise.core.lr_fixed_share_joker import replay
        if (record["game"] != "joker" or entry.get("code") != evidence["scheme_code"]
                or saved.get("fit") != entry.get("fit")):
            raise ValueError("Selecția Fixed Share nu corespunde schemei Joker.")
        orders = replay(orders, bounds[start:], recipe.width, entry)
    # Even identical summary scores do not prove that the correct method was used.
    final = pattern._place(recipe, orders[-1], bonus[-1][0])[0]
    pattern._check_price(final, evidence)

    def zones(tickets):
        return [[(z["code"], tuple(z["numbers"]), z.get("joker")) for z in ticket] for ticket in tickets]

    if zones(final["tickets"]) != zones(record["tickets"]):
        raise ValueError("Variantele reproduse diferă de recomandarea salvată.")
    rows = []
    summary = pattern._replay_ranking(recipe, orders, bonus, labels, numbers, evidence, (), audit=rows)
    for row, (_, ball) in zip(rows, bonus[:-1], strict=True):
        row["joker_drawn"] = ball
    return summary, rows


def _standard(evidence, source):
    settings = evidence["settings"]
    s = evidence["summary"]
    # Auto's calibrated catalogue may persist the validation window without a
    # depth. Use the same day-boundary convention as lr_auto_catalog._recompute.
    depth = min(100, 100 * (s["rows"] + .5) / len(source[1]))
    params = {name: settings[name] for name in (
        "budget_lei", "objective", "scheme", "inverse", "restricted", "dynamic", "lookback",
        "hit_target", "joker_size", "budget_mode",
    )}
    result = validate_lr_walk_forward(
        evidence["game"], source, **params, depth=settings.get("depth", depth),
        selection_policy=settings.get("selection_policy"), replay_policy=settings.get("replay_policy", "fixed"),
    )
    if (result.get("profile_reference_mismatch") or any(result[k] != evidence[k] for k in (
            "history_hash", "scheme_code", "variants", "price_bani"))
            or result.get("ticket_codes", [[result["scheme_code"]]]) != evidence["ticket_codes"]):
        raise ValueError("Validarea nu reproduce codurile, costul sau istoricul recomandării.")
    return result["summary"], result["draws"]


def _replay(record, source):
    game = record["game"]
    lot = pattern.require_lottery(game, "RO")
    evidence = record["walk_forward"]
    summary, settings = evidence["summary"], evidence["settings"]
    codes = ticket_codes(record["tickets"])
    if (evidence["game"] != game or not evidence["history_hash"] or not codes or not all(codes)
            or evidence.get("ticket_codes", [[evidence["scheme_code"]]]) != codes
            or settings["scheme"] != evidence["scheme_code"] or not evidence["scheme_code"]
            or record.get("paid_variants", evidence["variants"]) != evidence["variants"]
            or summary.get("provisional_draws") or evidence.get("omitted_indices")
            or summary["rows"] != summary["evaluated"]):
        raise ValueError("Validare incompletă sau schemă diferită de cea înregistrată.")
    evidence = dict(evidence, ticket_codes=codes)
    start = summary["training_rows"]
    size = start + summary["rows"]
    if source is None:
        path = Path(PROJECT_ROOT) / lot.csv
        source = path.name, pd.read_csv(path)
    if source[0] != evidence["source"] or not 0 < start < size <= len(source[1]):
        raise ValueError("Sursa sau intervalul salvat nu mai este disponibil.")
    # Re-opening a previous recommendation after a later draw is legitimate
    # only if its entire original training and validation prefix still matches.
    name, data = source
    source = name, data.iloc[:size].copy()
    try:
        engine = pattern._forecast_engine(lot, source, 0, expected_hash=evidence["history_hash"])
    except ValueError:
        if len(data) == size:
            raise
        source = name, data.iloc[-size:].copy()
        engine = pattern._forecast_engine(lot, source, 0, expected_hash=evidence["history_hash"])
    saved = record.get("history") or {}
    dates, bounds = history_dates(engine.data), training_cutoffs(engine.data)
    if (dates is None or len(engine.data) != size or bounds[start] != start
            or saved.get("rows", size) != size
            or saved.get("engine_hash", evidence["history_hash"]) != evidence["history_hash"]
            or saved.get("sha256") and saved["sha256"] != engine.audit.get("history_sha256")):
        raise ValueError("Istoricul diferă de cel folosit la validare.")
    labels = dates.iloc[start:].dt.strftime("%Y-%m-%d").tolist()
    if labels[0] != summary["first_date"] or labels[-1] != summary["last_date"]:
        raise ValueError("Perioada validării diferă de cea înregistrată.")
    if settings.get("selection_policy") in pattern.ALL_NAMES:
        score, rows = _ranked(record, evidence, lot, engine, bounds, labels)
    else:
        score, rows = _standard(evidence, source)
    fields = ("training_rows", "rows", "days", "evaluated", "total_cost_bani", "paid_variants",
              "paid_winning_variants", "any_prize_hits", "any_prize_evaluated", "ticket_joker_hits",
              "ticket_3plus", "ticket_4plus", "ticket_5plus", "ticket_6plus")
    if (score.get("provisional_draws") or [r["date"] for r in rows] != labels
            or any(score[k] != summary[k] for k in fields)
            or any(r.get("error") or r["paid_variants"] != evidence["variants"]
                   or r["price_bani"] != evidence["price_bani"] for r in rows)):
        raise ValueError("Scorurile sau costurile nu coincid cu validarea salvată.")
    joint = (evidence.get("auto_comparison") or evidence).get("joint_selection") or {}
    if "selected_series" in joint and joint["selected_series"] != [row["ticket_hits"] for row in rows]:
        raise ValueError("Rezultatele pe extrageri diferă de selecția Auto.")
    return rows


def reduced_draws(record, source=None):
    """Return verified WFV rows at the simulation tariff, never the next draw's price."""
    try:
        return _replay(record, source)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Date insuficiente pentru a reproduce schema redusă salvată.") from exc
