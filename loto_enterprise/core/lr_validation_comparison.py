"""Pair historical objective hits from two completed LR layouts on the same draws."""

from covering.lr_budget import ANY_PRIZE, FOUR_PLUS
from loto_enterprise.core.lr_played_portfolio import ticket_codes


def _layout_and_hits(result):
    draws = result["draws"]
    summary = result["summary"]
    objective = result.get("objective")
    if (not draws or result.get("error") or objective not in (FOUR_PLUS, ANY_PRIZE)
            or (result.get("portfolio_refinement") or {}).get("complete") is not True
            or summary.get("evaluated") != len(draws) or summary.get("provisional_draws") != 0):
        return None
    codes = ticket_codes(draws[0]["tickets"])
    cost = result["price_bani"]
    if not codes or not all(codes) or type(cost) is not int or cost <= 0:
        return None
    hits = set()
    if objective == ANY_PRIZE:
        if summary.get("any_prize_evaluated") != len(draws):
            return None
        for i, draw in enumerate(draws):
            won = draw.get("any_prize")
            if (draw.get("error") or type(won) is not bool
                    or draw.get("price_bani") != cost or ticket_codes(draw["tickets"]) != codes):
                return None
            if won:
                hits.add(i)
        if len(hits) != summary.get("any_prize_hits"):
            return None
    else:
        for i, draw in enumerate(draws):
            maximum = draw["ticket_hits"]
            if (draw.get("error") or type(maximum) is not int or not 0 <= maximum <= 6
                    or draw.get("price_bani") != cost or ticket_codes(draw["tickets"]) != codes):
                return None
            if maximum >= 4:
                hits.add(i)
        if len(hits) != summary.get("ticket_4plus"):
            return None
    return {"codes": codes, "price_bani": cost}, hits


def _paired_comparison(previous, current):
    if (not previous.get("history_hash") or previous["history_hash"] != current.get("history_hash")
            or previous.get("game") != current.get("game")
            or previous.get("objective") != current.get("objective")
            or len(previous["draws"]) != len(current["draws"])):
        return None
    before = _layout_and_hits(previous)
    after = _layout_and_hits(current)
    if not before or not after or before[0]["codes"] == after[0]["codes"]:
        return None
    # Match the saved draw order, including both official draws on a special day.
    # Position six matters at 5/40, and Joker has its own secondary urn.
    event_fields = ("date", "numbers", "joker_drawn", "official_id", "draw_order", "supplementary")
    for left, right in zip(previous["draws"], current["draws"], strict=True):
        if (not left.get("date") or not left.get("numbers")
                or any(left.get(key) != right.get(key) for key in event_fields)):
            return None
    old_hits, new_hits = before[1], after[1]
    return {"previous": before[0], "current": after[0], "evaluated": len(current["draws"]),
            "both": len(old_hits & new_hits), "previous_only": len(old_hits - new_hits),
            "current_only": len(new_hits - old_hits)}


def compare_validation_layouts(previous_report, current_report):
    """Omit comparisons lacking complete, matching evidence, including legacy reports."""
    previous = {e["game"]: e.get("result") for e in (previous_report or {}).get("entries", ())
                if isinstance(e, dict) and e.get("game") and not e.get("error")}
    comparisons = {}
    for entry in current_report["entries"]:
        game = entry["game"]
        if not previous.get(game) or not entry.get("result") or entry.get("error"):
            continue
        try:
            comparison = _paired_comparison(previous[game], entry["result"])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            continue  # An older or incomplete report cannot establish a paired comparison.
        if comparison:
            comparisons[game] = comparison
    return comparisons
