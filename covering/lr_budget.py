"""Compare Romanian reduced-scheme suggestions at a user-selected budget."""

from __future__ import annotations

from fractions import Fraction
from math import comb, isfinite

from covering.lr_any_prize_649 import recommend_649
from covering.lr_any_prize_joker import recommend_joker_any_prize
from covering.lr_catalog_cache import catalog_cache, refresh_catalog
from covering.lr_portfolio import cost_bani, recommend_main_hits
from loto_enterprise.core.lotteries import games_for_country
from loto_enterprise.core.ro_text import lei_text

MIN_BUDGET_LEI = 100
DEFAULT_BUDGET_LEI = 200
FOUR_PLUS = "four_plus"
ANY_PRIZE = "any_prize"
SINGLE_SCHEME_MODE = "nearest_single_scheme"
# Several official zones, adopted only when every protected threshold is at
# least as high as the nearest single zone and the typed budget still covers them.
CERTIFIED_PORTFOLIO_MODE = "certified_portfolio"


def single_scheme_mode(mode):
    """True only for the one-zone rule. A certified portfolio is a different layout."""
    if mode is None or mode == CERTIFIED_PORTFOLIO_MODE:
        return False
    if mode != SINGLE_SCHEME_MODE:
        raise ValueError(f"Mod de buget LR necunoscut: {mode!r}.")
    return True


def selects_official_layout(mode):
    """Rebuild the recommendation shown for a typed amount, including a certified portfolio."""
    if mode is None:
        return False
    if mode not in (SINGLE_SCHEME_MODE, CERTIFIED_PORTFOLIO_MODE):
        raise ValueError(f"Mod de buget LR necunoscut: {mode!r}.")
    return True


def scheme_price_bani(lot, scheme) -> int:
    """Cost of every variant in one official zone, including its physical ticket fee."""
    return cost_bani(scheme.size, 1, round(lot.price * 100), lot.per_ticket)


def nearest_single_scheme(lot, target_bani):
    """Choose by distance to the full price, then lower cost and official code."""
    from covering.lr_schemes import complete_lr_schemes

    priced = ((scheme, scheme_price_bani(lot, scheme)) for scheme in complete_lr_schemes(lot.game_id))
    return min(priced, key=lambda pair: (abs(pair[1] - target_bani), pair[1], pair[0].code))


def _single_scheme_plan(lot, target_bani, objective):
    from covering.lr_schemes import _joker_prize_counts, scheme_numerators

    scheme, price = nearest_single_scheme(lot, target_bani)
    if objective == ANY_PRIZE and lot.geo.second:
        denominator, attained, _ = _joker_prize_counts(scheme)
    else:
        threshold = 3 if objective == ANY_PRIZE and lot.game_id == "6/49" else 4
        attained = scheme_numerators(scheme)[threshold]
        denominator = comb(lot.max_n, lot.draw_n)
    return {
        "codes": [scheme.code], "example_pools": [list(range(1, scheme.n + 1))],
        "price_bani": price, "variants": scheme.size, "attained": attained,
        "denominator": denominator, "upper": None, "optimal": False, "anchor_size": 0,
    }


@catalog_cache(maxsize=4)
def _catalog_price_bounds() -> tuple[int, int]:
    """The caller refreshes the catalogue revision, which also covers prices and fees."""
    from covering import lr_schemes

    prices = [
        scheme_price_bani(lot, scheme)
        for lot in games_for_country("RO") for scheme in lr_schemes.lr_schemes(lot.game_id)
    ]
    return min(prices, default=MIN_BUDGET_LEI * 100), max(prices, default=MIN_BUDGET_LEI * 100)


def scheme_budget_bounds_bani() -> tuple[int, int]:
    """Prices of the cheapest and most expensive official zones in the active RO catalogue."""
    from covering import lr_schemes
    refresh_catalog(lr_schemes.LR_DIR)
    return _catalog_price_bounds()


def maximum_scheme_budget_bani() -> int:
    return scheme_budget_bounds_bani()[1]


def budget_in_bani(lei: int | float) -> int:
    if type(lei) is int:
        return lei * 100
    if type(lei) is float and isfinite(lei):
        bani = Fraction(str(lei)) * 100
        if bani.denominator == 1:
            return bani.numerator
    raise ValueError("Bugetul trebuie exprimat în lei, cu cel mult două zecimale.")


def budget_in_lei(bani: int) -> int | float:
    return bani // 100 if bani % 100 == 0 else bani / 100


def scoring_width(plan) -> int:
    """How many ranked main numbers the played official zones need."""
    stored = plan.get("played_width")
    if type(stored) is int and stored > 0:
        return stored
    from covering.lr_pool_budget import required_pool_size

    if plan.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
        return required_pool_size(plan)
    from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme

    return budget_plan_scheme(plan).n


def played_joker_slots(plan, requested) -> int:
    """Joker balls required by the zone labels, at least the requested pool."""
    stored = plan.get("catalog_joker_slots")
    if type(stored) is int:
        if stored <= 0:
            return 0
        if type(requested) is not int or requested < 1:
            requested = 1
        return max(requested, stored)
    labels = [
        zone["joker"] for ticket in plan.get("tickets") or () for zone in ticket
        if isinstance(zone.get("joker"), int) and not isinstance(zone.get("joker"), bool)
    ]
    if not labels:
        return 0
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        requested = 1
    return max(requested, *labels)


def _portfolio_dominates(lot, scheme, portfolio, budget_bani) -> bool:
    """Adopt the portfolio only when it fits the 5–40 base and no threshold from 4 falls."""
    from covering.lr_pool_ranking import LR_RESTRICTED_RANGE, lr_pool_capacity
    from covering.lr_portfolio import _example_pools
    from covering.lr_schemes import scheme_numerators
    from covering.lr_selection import resolve_lr_scheme

    codes = list(portfolio.get("codes") or [])
    if portfolio.get("price_bani", budget_bani + 1) > budget_bani or len(codes) < 2 or codes == [scheme.code]:
        return False
    pools = portfolio.get("example_pools") or []
    if len(pools) != len(codes) or any(not pool for pool in pools):
        return False
    width = max(max(pool) for pool in pools)
    room = min(
        lr_pool_capacity(range(1, lot.max_n + 1)),
        lr_pool_capacity(range(LR_RESTRICTED_RANGE[0], LR_RESTRICTED_RANGE[1] + 1)),
    )
    if width > room:
        return False
    pieces = [resolve_lr_scheme(lot.game_id, code) for code in codes]
    shared, _ = _example_pools(pieces, lot.max_n)
    baseline = scheme_numerators(scheme)
    counts = {}
    for threshold in range(4, lot.pick_n + 1):
        # Overlap below this size makes two zones unable to reach the threshold together,
        # so the union numerator is the sum.
        if shared >= 2 * threshold - lot.draw_n:
            return False
        counts[threshold] = sum(scheme_numerators(piece)[threshold] for piece in pieces)
    return counts[4] == portfolio.get("attained") and counts[4] > baseline[4] and all(
        counts[threshold] >= baseline[threshold] for threshold in counts
    )


def recommend_games(
    budget_lei: int | float, objective: str, game_id: str | None = None, *, single_scheme=False,
) -> list[dict]:
    """Rank playable Romanian LR plans by their exact per-draw probability."""
    from covering import lr_schemes
    refresh_catalog(lr_schemes.LR_DIR)
    budget_bani = budget_in_bani(budget_lei)
    minimum = _catalog_price_bounds()[0] if single_scheme else MIN_BUDGET_LEI * 100
    if budget_bani < minimum:
        raise ValueError(f"Bugetul trebuie să fie de cel puțin {lei_text(budget_in_lei(minimum))}.")
    if objective not in (FOUR_PLUS, ANY_PRIZE):
        raise ValueError(f"Obiectiv necunoscut: {objective!r}")

    games = games_for_country("RO")
    if game_id is not None:
        games = tuple(lot for lot in games if lot.game_id == game_id)
        if not games:
            raise ValueError(f"Joc necunoscut din catalogul românesc: {game_id!r}")

    results = []
    for lot in games:
        mode = None
        if single_scheme:
            plan = _single_scheme_plan(lot, budget_bani, objective)
            mode = SINGLE_SCHEME_MODE
            if objective == FOUR_PLUS:
                candidate = recommend_main_hits(lot.game_id, budget_bani, threshold=4)
                scheme, _price = nearest_single_scheme(lot, budget_bani)
                if candidate is not None and _portfolio_dominates(lot, scheme, candidate, budget_bani):
                    plan = candidate
                    mode = CERTIFIED_PORTFOLIO_MODE
        elif objective == ANY_PRIZE and lot.game_id == "6/49":
            plan = recommend_649(budget_bani)
        elif objective == ANY_PRIZE and lot.game_id == "joker":
            plan = recommend_joker_any_prize(budget_bani)
        else:
            plan = recommend_main_hits(lot.game_id, budget_bani, threshold=4)
        if plan is None:
            continue

        codes = plan["codes"]
        joker_numbers = plan.get("joker_numbers")
        if joker_numbers is None:
            joker_numbers = list(range(1, len(codes) + 1)) if lot.game_id == "joker" else [None] * len(codes)
        zones = [
            {"code": code, "pool_size": len(numbers), "numbers": list(numbers), "joker": joker}
            for code, numbers, joker in zip(codes, plan["example_pools"], joker_numbers, strict=True)
        ]
        played_width = max((n for zone in zones for n in zone["numbers"]), default=0)
        catalog_joker_slots = max(
            (zone["joker"] for zone in zones if type(zone["joker"]) is int), default=0,
        )
        results.append({
            "game": lot.game_id,
            "game_name": lot.name,
            "objective": objective,
            "budget_bani": budget_bani,
            **({"budget_mode": mode, "played_width": played_width} if mode else {}),
            "catalog_joker_slots": catalog_joker_slots,
            "price_bani": plan["price_bani"],
            "variants": plan["variants"],
            "attained": plan["attained"],
            "denominator": plan["denominator"],
            "upper": plan.get("upper"),
            "optimal": plan["optimal"],
            "anchor_size": plan["anchor_size"],
            "tickets": [
                zones[start:start + lot.per_ticket]
                for start in range(0, len(zones), lot.per_ticket)
            ],
        })
    return sorted(
        results,
        key=lambda item: (
            -Fraction(item["attained"], item["denominator"]),
            item["price_bani"], item["game"],
        ),
    )
