"""Cross-game replay of bought variants, chronology and official same-day ordering."""

from copy import deepcopy

from covering.lr_budget import ANY_PRIZE, FOUR_PLUS, recommend_games
from covering.lr_pool_budget import restrict_to_pool
from loto_enterprise.core.lr_played_portfolio import expand_plan, grade_draw
from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme, recommend_playable_games
from loto_enterprise.core.lr_walk_forward import validate_lr_walk_forward
import numpy as np
import pandas as pd


def test_grade_counts_duplicate_cost_and_respects_540_sixth():
    plan, = recommend_games(100, ANY_PRIZE, "5/40")
    scheme = budget_plan_scheme(plan)
    pool = tuple(range(1, scheme.n + 1))
    played = restrict_to_pool(plan, ANY_PRIZE, pool)
    actual = expand_plan(played)
    first = actual.variants[0][0]
    sixth = next(n for n in range(1, 41) if n not in first)
    draw = (*first, sixth)
    grade = grade_draw(actual, draw)
    assert grade["hit5"] and grade["hit6"] is None and grade["prize_counts"]["I"] >= 1
    swapped = (*first[:4], sixth, first[-1])
    assert grade_draw(actual, swapped)["max_hits"] == 5
    doubled = deepcopy(played)
    doubled["tickets"] *= 2
    doubled["price_bani"] *= 2
    doubled["budget_bani"] *= 2
    twice = grade_draw(expand_plan(doubled), draw)
    assert twice["distinct_variants"] == grade["distinct_variants"]
    assert twice["duplicates"] == 2 * grade["paid_variants"] - grade["distinct_variants"]
    assert twice["winning_variants"] == 2 * grade["winning_variants"]
    assert twice["price_bani"] == 2 * grade["price_bani"]


def test_wf_potential_gross_values_all_paid_winners_at_official_units():
    from dataclasses import replace
    from loto_enterprise.core.official_prizes import PrizeCategory, PrizeDraw
    from ui_prizes import PrizeView, walk_forward_prize_text

    numbers = (28, 12, 6, 3, 5, 2)
    day = "2026-06-28"
    category = PrizeCategory("III", "4/6", 12, 53231, None, 53231)
    draw = PrizeDraw("loto_5_40", day, numbers, None, (category,), "https://www.loto.ro/test")
    row = dict(date=day, numbers=numbers, prize_counts={"III": 5}, paid_variants=128,
               winning_variants=5, any_prize=True)
    ready = PrizeView("ready", draw)
    shown = walk_forward_prize_text("5/40", row, ready)
    assert shown.text == "2.661,55 lei" and shown.source_url == draw.source_url
    assert "5 × 532,31 lei" in shown.detail
    assert "indisponibil" in walk_forward_prize_text("5/40", row, PrizeView("missing")).text.lower()
    assert walk_forward_prize_text("5/40", dict(row, winning_variants=0, any_prize=False,
                                                 prize_counts={}), PrizeView()).text == "0,00 lei"
    assert "neconfirmate" in walk_forward_prize_text("5/40", dict(row, prize_counts=None), ready).text
    assert "neconfirmate" in walk_forward_prize_text("5/40", dict(row, paid_variants=3), ready).text
    assert "Neevaluabil" in walk_forward_prize_text("5/40", dict(row, error="pool imposibil"), ready).text
    report = replace(category, amount_bani=None, winners=0, note="Premiu în natură")
    shown = walk_forward_prize_text("5/40", row, PrizeView("ready", replace(draw, categories=(report,))))
    assert "report" in shown.text and report.note in shown.detail
    assert "indisponibil" in walk_forward_prize_text("5/40", row,
        PrizeView("ready", replace(draw, numbers=(1, 2, 3, 4, 5, 6)))).text.lower()
    assert "confirmată" in walk_forward_prize_text("5/40", dict(row, supplementary=True),
        PrizeView("ready", replace(draw, supplementary=False))).text


def test_wf_prize_lookup_keeps_sixth_and_actual_joker_and_skips_zero():
    from dataclasses import replace
    from loto_enterprise.core.official_prizes import PrizeCategory, PrizeDraw
    from ui_prizes import PrizeView, WalkForwardPrizeHistoryLookup, walk_forward_prize_text

    day = "2026-11-15"
    numbers = (6, 4, 5, 2, 1, 3)
    category = PrizeCategory("I", "5/5", 1, 123, None, 123)
    draw = PrizeDraw("loto_5_40", day, numbers, None, (category,), "https://www.loto.ro/test")
    row = dict(date=day, numbers=numbers, prize_counts={"I": 1})
    requested = []

    class Cache:
        def get_draws(self, game, keys):
            requested.extend(keys)
            return [draw] * len(keys)

    lookup = WalkForwardPrizeHistoryLookup("5/40", cache_factory=Cache)
    lookup.request([row, dict(row, numbers=(1, 2, 3, 4, 5, 6), prize_counts={})])
    lookup.wait_idle()
    assert requested == [(day, numbers, None)]
    assert walk_forward_prize_text("5/40", row, lookup.view(row)).text == "1,23 lei"
    wrong_sixth = dict(row, numbers=(6, 4, 5, 2, 3, 1))
    assert "I/II neconfirmată" in walk_forward_prize_text("5/40", wrong_sixth, lookup.view(row)).text
    assert "I/II neconfirmată" in walk_forward_prize_text("5/40", row,
        PrizeView("ready", replace(draw, order_known=False))).text
    lookup.close()

    bonus_row = dict(row, numbers=numbers[:5], joker_drawn=7, prize_counts={"VII": 2})
    bonus_lookup = WalkForwardPrizeHistoryLookup("joker", cache_factory=Cache)
    bonus_lookup.request([bonus_row])
    bonus_lookup.wait_idle()
    assert requested[-1] == (day, numbers[:5], 7)
    bonus_draw = replace(draw, game="joker", numbers=numbers[:5], joker=7,
                         categories=(replace(category, category="VII", matches_label="2/5+J"),))
    assert walk_forward_prize_text("joker", bonus_row, PrizeView("ready", bonus_draw)).text == "2,46 lei"
    assert "indisponibil" in walk_forward_prize_text("joker", bonus_row,
        PrizeView("ready", replace(bonus_draw, joker=8))).text.lower()
    assert "neconfirmată" in walk_forward_prize_text("joker", dict(bonus_row, joker_drawn=None),
        PrizeView("ready", bonus_draw)).text
    bonus_lookup.close()


def test_daily_policy_replays_real_generator_and_ignores_later_draws():
    rng = np.random.default_rng(82)
    frame = pd.DataFrame([rng.choice(range(1, 50), 6, replace=False) for i in range(23)],
                         columns=["n1", "n2", "n3", "n4", "n5", "n6"])
    frame.insert(0, "date", pd.date_range("2025-01-01", periods=23).strftime("%d-%m-%Y"))
    frame.loc[21, "date"] = frame.loc[20, "date"]
    plan, = recommend_games(100, FOUR_PLUS, "6/49")
    code = budget_plan_scheme(plan).code
    options = dict(budget_lei=100, objective=FOUR_PLUS, scheme=code, inverse=True, restricted=True,
                   dynamic=True, lookback=100, hit_target=4, joker_size=3, depth=12,
                   replay_policy="daily")
    report = validate_lr_walk_forward("6/49", ("sample.csv", frame), **options)
    first = report["draws"][0]
    assert first["training_rows"] == 20
    assert first["tickets"] == report["draws"][1]["tickets"]
    changed = frame.copy()
    changed.loc[22, ["n1", "n2", "n3", "n4", "n5", "n6"]] = [1, 2, 3, 4, 5, 6]
    rerun = validate_lr_walk_forward("6/49", ("sample.csv", changed), **options)
    assert first["tickets"] == rerun["draws"][0]["tickets"]
    generated, = recommend_playable_games(
        100, FOUR_PLUS, "6/49", {"6/49": ("sample.csv", frame.iloc[:20])},
        inverse=True, dynamic=True, number_range=(5, 40), pool_codes={"6/49": code}, hit_target=4)
    assert first["tickets"] == generated["tickets"]
    assert generated["evaluation"]["version"] == 2
    assert generated["evaluation"]["layout"] == first["layout_id"]


def test_joker_paid_scoring_requires_one_bonus_in_the_prefix_and_reports_hit6_unavailable():
    import numpy as np
    import pandas as pd

    from covering.lr_budget import FOUR_PLUS, recommend_games
    from loto_enterprise.benchmark.lr_budget_scoring import evaluate_budget_recipes
    from loto_enterprise.benchmark.lr_hypotheses import GameDef
    from loto_enterprise.core.lotteries import require_lottery
    from loto_enterprise.core.lr_budget_forecast import budget_plan_scheme

    lot = require_lottery("joker", "RO")
    layout, = recommend_games(100, FOUR_PLUS, lot.game_id)
    scheme = budget_plan_scheme(layout)
    matrix = np.tile(np.arange(1, 6, dtype=np.int32), (82, 1))
    dates = pd.Series(pd.date_range("2026-01-01", periods=len(matrix)))
    frame = pd.DataFrame({"date": dates, "joker": [None] * 80 + [3, 3]})
    game = GameDef(lot.bench_key, lot.name, "", [], lot.max_n, lot.draw_n,
                   pool_extra=scheme.n - lot.pick_n, pick_n=lot.pick_n,
                   history_cutoffs=tuple(range(len(matrix))))
    urns = [{
        "decision": {"members": [{"method": "frequency", "weight": 1.0}]},
        "rows": [{"method": "frequency"}], "target": target, "protocol": "",
    } for target in (4, 1)]
    report = evaluate_budget_recipes(
        layout, scheme, lot, frame, matrix, dates, game, urns, restricted=False,
        inverse=False, dynamic=False, lookback=100, joker_size=2, check=lambda **kwargs: None,
    )
    candidate, = report["candidates"]
    assert report["draws"] == 2
    assert candidate["infeasible"] == candidate["n_eval"] == 1
    assert candidate["cost_bani"] == layout["price_bani"]
    assert candidate["paid_variants"] == layout["variants"]
    assert candidate["hit6"] is None


def test_budget_reports_why_inverse_pool_is_impossible():
    from loto_enterprise.benchmark.lr_budget_scoring import evaluate_budget_recipes

    urns = [{"name": "Urna principală", "error": "Rămân 15 numere eligibile. Sunt necesare 16."}]
    result = evaluate_budget_recipes({}, None, None, None, None, None, None, urns,
                                     restricted=True, inverse=True, dynamic=False,
                                     lookback=100, joker_size=3, check=lambda: None)
    assert result == {"error": "Urna principală: Rămân 15 numere eligibile. Sunt necesare 16.", "n_eval": 0}
