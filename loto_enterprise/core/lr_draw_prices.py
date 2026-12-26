"""Romanian Auto tariff conversion. All prices are in bani unless noted."""

from covering.diverse_649 import SPECIAL_PRICES_BANI
from covering.lr_portfolio import FEE_BANI
from covering.lr_schemes import complete_lr_schemes
from loto_enterprise.core.lotteries import require_lottery


# Loteria Română, https://www.loto.ro/?p=24290 and https://www.loto.ro/?page_id=1068
SPECIAL_DAY = "2026-12-24"
NEW_YEAR_DAY = "2026-12-31"
_SPECIAL_UNITS = {
    SPECIAL_DAY: {"6/49": SPECIAL_PRICES_BANI[SPECIAL_DAY], "5/40": 600, "joker": 800},
    NEW_YEAR_DAY: {"6/49": SPECIAL_PRICES_BANI[NEW_YEAR_DAY], "5/40": 1000, "joker": 1400},
}


def is_special_day(target_day):
    return target_day in _SPECIAL_UNITS


def unit_price_bani(game, target_day):
    if is_special_day(target_day):
        return _SPECIAL_UNITS[target_day][game]
    return round(require_lottery(game, "RO").price * 100)


def minimum_simple_budget_bani(game, target_day):
    """Cover one paid variant in each requested game, with one ticket fee."""
    games = _SPECIAL_UNITS[SPECIAL_DAY] if game == "all" else (game,)
    return max(unit_price_bani(g, target_day) for g in games) + FEE_BANI


def maximum_draw_budget_bani(target_day, standard_maximum):
    """Keep the full one-zone catalogue selectable on special draws."""
    if not is_special_day(target_day):
        return standard_maximum
    prices = (scheme.size * unit + FEE_BANI for game, unit in _SPECIAL_UNITS[target_day].items()
              for scheme in complete_lr_schemes(game))
    return max(standard_maximum, max(prices, default=0))


def double_reference_bani(amount_bani):
    """Keep the one-zone fee unchanged while scaling a double-draw budget."""
    from covering.lr_budget import scheme_budget_bounds_bani
    minimum, _ = scheme_budget_bounds_bani()
    # Every doubled row price is an even number of lei. Hence any tie
    # ends in .50 lei. Preserve a single ban above or below a tie instead
    # of rounding it into the tie (and selecting the cheaper code).
    delta = amount_bani - FEE_BANI
    amount = delta // 2 + FEE_BANI
    if delta % 100 == 1:
        amount += 1
    return max(minimum, amount)


def auto_reference_bani(game, amount_bani, target_day, *, auto=True):
    """Translate the live reference into the single-draw catalogue's price units."""
    units = _SPECIAL_UNITS.get(target_day, {})
    if not auto or game not in units:
        return amount_bani
    if type(amount_bani) is not int:
        raise ValueError("Suma trebuie exprimată în bani întregi.")
    if target_day == NEW_YEAR_DAY:
        # A double draw charges each row twice but the slip fee only once.
        # Use the draw price even when it coincides with another code's normal
        # price (6/49, code 56 at 1,056.50 vs standard code 58).
        return double_reference_bani(amount_bani)
    standard = round(require_lottery(game, "RO").price * 100)
    matched = amount_bani
    for scheme in complete_lr_schemes(game):
        reference = scheme.size * standard + FEE_BANI
        if amount_bani == reference:
            return amount_bani
        if amount_bani == scheme.size * units[game] + FEE_BANI:
            matched = reference
    return matched


def auto_reference_lei(game, amount_lei, target_day, *, auto=True):
    """UI adapter preserving the typed amount when no conversion is needed."""
    from covering.lr_budget import budget_in_bani, budget_in_lei

    amount = budget_in_bani(amount_lei)
    reference = auto_reference_bani(game, amount, target_day, auto=auto)
    return amount_lei if reference == amount else budget_in_lei(reference)


def effective_price_bani(plan, target_day):
    """Price the actual paid variants, charging a single fee per physical ticket."""
    price = plan["price_bani"]
    game = plan["game"]
    if game not in _SPECIAL_UNITS.get(target_day, {}):
        return price
    variants, tickets = plan["variants"], plan["tickets"]
    if type(variants) is not int or variants < 1 or not tickets:
        raise ValueError("Planul trebuie să conțină variante și bilete.")
    fees = len(tickets) * FEE_BANI
    standard = variants * round(require_lottery(game, "RO").price * 100) + fees
    special = variants * unit_price_bani(game, target_day) + fees
    # Simple 6/49 layouts can already carry the draw price.
    if price not in (standard, special):
        raise ValueError("Costul planului nu corespunde variantelor și biletelor.")
    return special
