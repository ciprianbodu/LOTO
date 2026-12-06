"""Cross-run counts must describe the same events on each paid layout."""

from copy import deepcopy

import pytest

from loto_enterprise.core.lr_validation_comparison import compare_validation_layouts


def _report(codes, hits, price):
    draws = [
        {"date": "2026-04-12", "numbers": [1, 2, 3, 4, 5, n], "ticket_hits": h,
         "tickets": [[{"code": code} for code in codes]], "price_bani": price}
        for n, h in zip((6, 7, 8, 9), hits, strict=True)
    ]
    return {"entries": [{"game": "5/40", "result": {
        "game": "5/40", "history_hash": "shared", "objective": "four_plus", "price_bani": price,
        "portfolio_refinement": {"complete": True}, "draws": draws,
        "summary": {"evaluated": 4, "ticket_4plus": sum(h >= 4 for h in hits), "provisional_draws": 0},
    }}]}


def test_two_equal_totals_compare_paid_hits_draw_by_draw_on_a_double_day():
    previous = _report([25, 26], [3, 4, 5, 0], 89550)
    current = _report([27], [4, 4, 2, 3], 86550)
    saved = deepcopy(previous)
    paired = compare_validation_layouts(previous, current)["5/40"]
    assert paired == {
        "previous": {"codes": [[25, 26]], "price_bani": 89550}, "current": {"codes": [[27]], "price_bani": 86550},
        "evaluated": 4, "both": 1, "previous_only": 1, "current_only": 1,
    }
    assert previous == saved


@pytest.mark.parametrize("difference", ["history", "sixth_ball", "joker", "omitted", "incomplete", "identity",
                                        "terms", "same_codes", "changed_layout", "inconsistent_summary", "legacy"])
def test_omit_unpaired_or_incomplete_validation(difference):
    before = _report([25, 26], [3, 4, 5, 0], 89550)
    after = _report([27], [4, 4, 2, 3], 86550)
    result = after["entries"][0]["result"]
    first = result["draws"][0]
    if difference == "history":
        result["history_hash"] = "corrected"
    elif difference == "sixth_ball":
        first["numbers"][-2:] = [6, 5]
    elif difference == "joker":
        first["joker_drawn"] = 17
    elif difference == "omitted":
        first["error"] = "Configurație imposibilă"
    elif difference == "incomplete":
        result["portfolio_refinement"]["complete"] = False
    elif difference == "identity":
        first["supplementary"] = True
    elif difference == "terms":
        result["draws"].pop()
    elif difference == "same_codes":
        after = deepcopy(before)
    elif difference == "changed_layout":
        first["tickets"][0][0]["code"] = 25
    elif difference == "inconsistent_summary":
        result["summary"]["ticket_4plus"] = 3
    elif difference == "legacy":
        del first["tickets"]
    assert compare_validation_layouts(before, after) == {}


def test_any_prize_layouts_compare_paired_wins_and_reject_mismatched_objectives():
    def any_report(codes, wins, price):
        draws = [
            {"date": "2026-04-12", "numbers": [1, 2, 3, 4, 5, n], "any_prize": w,
             "tickets": [[{"code": code} for code in codes]], "price_bani": price}
            for n, w in zip((6, 7, 8, 9), wins, strict=True)
        ]
        return {"entries": [{"game": "6/49", "result": {
            "game": "6/49", "history_hash": "shared", "objective": "any_prize", "price_bani": price,
            "portfolio_refinement": {"complete": True}, "draws": draws,
            "summary": {"evaluated": 4, "any_prize_evaluated": 4, "any_prize_hits": sum(wins), "provisional_draws": 0},
        }}]}

    previous = any_report([50], [True, False, False, False], 24050)
    current = any_report([49, 49], [True, True, False, True], 24050)
    paired = compare_validation_layouts(previous, current)["6/49"]
    assert paired == {
        "previous": {"codes": [[50]], "price_bani": 24050},
        "current": {"codes": [[49, 49]], "price_bani": 24050},
        "evaluated": 4, "both": 1, "previous_only": 0, "current_only": 2,
    }
    assert compare_validation_layouts(_report([27], [4, 4, 2, 3], 86550), current) == {}
