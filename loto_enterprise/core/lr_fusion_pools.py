"""Rebuild the direct Standard and Fixed Share pools for a single fixed scheme."""
from math import isfinite

from covering.lr_budget import FOUR_PLUS, SINGLE_SCHEME_MODE, official_layout_options, recommend_games, scheme_price_bani
from covering.lr_selection import resolve_lr_scheme
from loto_enterprise.core.history import training_cutoffs
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine, budget_plan_scheme
from loto_enterprise.core.lr_ticket_experts import online_ticket_forecast


def _check_fit(methods, key, start):
    """Use only the original direct fit from the Standard walk-forward."""
    profile = methods.get("tested") if isinstance(methods, dict) else None
    if (not isinstance(profile, dict) or set(profile) != {key} or methods.get("direct") != profile
            or not isinstance(profile[key], dict)):
        raise ValueError("Profilul standard nu corespunde jocului.")
    fit = profile[key]
    members = fit.get("members")
    if (fit.get("source") != "training_rebench" or fit.get("history_rows") != start
            or fit.get("target") != 4 or not isinstance(members, list) or not members
            or any(not isinstance(m, dict) or not isinstance(m.get("method"), str) or not m["method"]
                   or type(m.get("weight")) not in (int, float)
                   or not isfinite(m["weight"]) or m["weight"] <= 0 for m in members)):
        raise ValueError("Profil standard incomplet sau calibrat pe alt interval.")


def latest_pair(game, code, source, start, methods):
    """Return Standard and Fixed Share pools on the supplied completed history.

    start is the absolute first validation row. The caller must bind the saved
    Standard fit to the original training prefix and the exact fixed scheme.
    No inversion, range restriction or second urn is permitted here.
    """
    from loto_enterprise.core.lr_walk_forward import _day_forecast

    if game not in ("6/49", "5/40") or type(code) is not int or type(start) is not int:
        raise ValueError("Este necesară o schemă fixă 6/49 sau 5/40.")
    lot = require_lottery(game, "RO")
    scheme = resolve_lr_scheme(lot.geometry, code)
    _check_fit(methods, lot.bench_key, start)
    engine = _forecast_engine(lot, source, 0)
    bounds = training_cutoffs(engine.data)
    size = len(bounds)
    if not 0 < start <= size or (start < size and bounds[start] != start):
        raise ValueError("Fereastra de validare trebuie să înceapă la o zi întreagă.")

    budget = scheme_price_bani(lot, scheme) / 100
    layout, = recommend_games(budget, FOUR_PLUS, game, **official_layout_options(SINGLE_SCHEME_MODE))
    if budget_plan_scheme(layout).code != code or layout["variants"] != scheme.size:
        raise ValueError("Schema nu corespunde bugetului nominal.")
    standard = _day_forecast(lot, engine._draw_matrix, bounds, size, 100, scheme, set(), False,
                             methods, None, (), 0, 2, width=scheme.n, joker_slots=0)
    share = online_ticket_forecast(lot, layout, scheme, engine.data, inverse=False,
                                   number_range=None, lookback=100, joker_size=2, objective=FOUR_PLUS)
    return list(standard["pool"]), list(share["forecast"]["pool"])
