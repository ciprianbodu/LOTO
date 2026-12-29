"""Evaluate and play distinct simple zones on a strict daily prefix, all RO games."""
from dataclasses import dataclass
from typing import Callable
from itertools import combinations
from functools import lru_cache
from math import comb

import numpy as np

from covering.lr_budget import FOUR_PLUS, budget_in_bani
from covering.lr_portfolio import FEE_BANI, cost_bani
from covering.lr_five_pack import optimize_rows
from covering.lr_orthogonal import orthogonal_rows, supports_orthogonal
from covering.lr_repartition import repartition
from covering.lr_simple_rows import MAX_ROWS, simple_rows
from loto_enterprise.core.lr_chrono import ARMS, DYNAMIC_NAMES, chronological_selection, daily_orders
from loto_enterprise.core.lr_residual import RESIDUAL, compare_residual, residual_orders
from loto_enterprise.core.lr_integral_adaptive import compare_combined
from loto_enterprise.core.lr_integral_floor import compare_floor
from loto_enterprise.core.lr_extended_slips import compare_extended_slips
from loto_enterprise.core import lr_fusion
from loto_enterprise.core.lr_hybrid import HYBRID_NAMES, hybrid_rankings
from loto_enterprise.core.history import history_dates, training_cutoffs
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_budget_forecast import _forecast_engine
from loto_enterprise.core.lr_draw_prices import minimum_simple_budget_bani
from loto_enterprise.core.lr_pattern_auto import BASE_RANKINGS, ALL_NAMES as RANKING_NAMES, _daily_rankings, _joker_series
from loto_enterprise.core.lr_discovery import ADAPTIVE, DISCOVERY, LEARNED, adaptive_rankings, learned_rankings
from loto_enterprise.core.lr_dual_hits import day_split, dual_winner, hit_order as hit_order, promotion_check
from loto_enterprise.core.lr_joint_selection import JointSelection, coverage, covered, main_rows, validation_result
from loto_enterprise.core.lr_simple_mix import (SlipReplays, blocks, decode_block, decode_mix, encode_rows,
                                                mixed_rows, primary_for)
from loto_enterprise.core.lr_played_portfolio import evaluation_contract
from loto_enterprise.core.lr_slip_exchange import decode_exchange, dynamic_slips, exchange_rows, optimize_slips
from loto_enterprise.core.lr_walk_forward import _holdout


SIMPLE_MODE = "simple_lr"
EXPERIMENTAL = "orthogonal/online"
EXPERIMENT_NAME = "Învățare online și acoperire maximă la 5+"
STABLE_LAYOUTS = ("balanced", "focused", "transversal", "orthogonal")
LAYOUT_NAMES = {"balanced": "repartizare echilibrată", "focused": "grup restrâns",
                "transversal": "repartizare transversală", "orthogonal": "repartizare ortogonală",
                "legacy": "acoperirea tuturor numerelor", "columns": "pe coloane"}


def simple_quote(game, budget_lei, target_day=None):
    """Largest whole number of rows including a fee even for a partial slip."""
    lot = require_lottery(game, "RO")
    budget = budget_in_bani(budget_lei)
    unit = minimum_simple_budget_bani(game, target_day) - FEE_BANI
    full, rest = divmod(budget, unit * lot.per_ticket + FEE_BANI)
    n = full * lot.per_ticket + max(0, (rest - FEE_BANI) // unit)
    if n < 1 or n > MAX_ROWS:
        raise ValueError(f"Suma pentru {lot.name} trebuie să permită între 1 și {MAX_ROWS} variante simple.")
    return {"variants": n, "price_bani": cost_bani(n, n, unit, lot.per_ticket),
            "slips": (n + lot.per_ticket - 1) // lot.per_ticket}


def layouts(game, n):
    yield "balanced"
    yield "focused"
    yield "transversal"
    if game == "6/49" and n in (10, 12):
        yield "legacy"
        if n == 10:
            yield "columns"


def simple_label(key):
    if key.startswith(("spack3:", "spack4:")):
        return f"Compactare combinatorică {key[5]}+ · {simple_label(key[7:])}"
    if key.startswith("distinct:"):
        return "Extrageri distincte · " + simple_label(key.removeprefix("distinct:"))
    if key.startswith(lr_fusion.PREFIX + "distinct:"):
        return "Auto Joker · extrageri distincte · " + simple_label(key.removeprefix(lr_fusion.PREFIX + "distinct:"))
    if key.startswith(lr_fusion.PREFIX + "fs540:"):
        return "Auto cu Fixed Share · " + simple_label(key.removeprefix(lr_fusion.PREFIX + "fs540:"))
    if key.startswith(lr_fusion.PREFIX + "fs649:"):
        return "Auto cu Fixed Share · " + simple_label(key.removeprefix(lr_fusion.PREFIX + "fs649:"))
    if key.startswith(lr_fusion.PREFIX):
        return "Auto cu Standard și Fixed Share · " + simple_label(key[len(lr_fusion.PREFIX):])
    if key == EXPERIMENTAL:
        return EXPERIMENT_NAME
    if "|" in key:
        a, b, other, base, offset = decode_exchange(key)
        source = f"variantele {offset+1}–{offset+b-a} din " if offset is not None else ""
        return f"{simple_label(base)} · variantele {a+1}–{b} din {source}{simple_label(other)}"
    if key.startswith("pack:"):
        return "Optimizare combinatorică · " + simple_label(key[5:])
    if key.startswith(("swap:", "reverse:")):
        direction, base = key.split(":", 1)
        mode = "directă" if direction == "swap" else "inversă"
        return f"Redistribuire {mode} · {simple_label(base)}"
    if "+" in key:
        primary, secondary, cut = decode_mix(key)
        return f"{cut} variante · {simple_label(primary)} + restul · {simple_label(secondary)}"
    layout, method = key.split("/")
    return f"{LAYOUT_NAMES[layout]} · {RANKING_NAMES[method]}"


def _placed(game, ranking, n, layout):
    if layout == "orthogonal":
        return orthogonal_rows(game, ranking, n)
    return simple_rows(game, ranking, n, layout=layout)


def tickets_for(game, ranking, joker_order, n, layout):
    from loto_enterprise.core.lr_surgical_pack import pack_surgical_rows

    lot = require_lottery(game, "RO")
    surgical = None
    if isinstance(layout, dict) and "surgical_pack" in layout:
        surgical, layout = layout["surgical_pack"], layout["placement"]
        if surgical not in (3, 4):
            raise ValueError("Prag nevalid pentru compactarea combinatorică.")
    fusion = None
    if isinstance(layout, dict) and "fusion" in layout:
        fusion, layout = layout["fusion"], layout["placement"]
        if not fusion:
            raise ValueError("Lipsește selecția zilnică pentru combinare.")
    replacements = []
    while isinstance(layout, dict) and "block" in layout:
        block, layout = layout, layout["placement"]
        a, b = block["block"]
        single = (0 <= a < b <= n and a % lot.per_ticket == 0 and b - a == lot.per_ticket)
        # The long-history selector may add one outer slip to the two
        # earlier exchanges. The three original in-place blocks stay intact.
        outer = sum("source_offset" in item for item in replacements)
        if "source_offset" in block:
            src = block["source_offset"]
            limit = 3 if game in ("6/49", "5/40") else 2
            if (outer != len(replacements) or outer >= limit or not single or type(src) is not int or src < 0
                    or src % lot.per_ticket or src + lot.per_ticket > n):
                raise ValueError("Poziția biletului sursă nu este validă.")
            if outer == 2 and len({a, *(item["block"][0] for item in replacements)}) != 3:
                raise ValueError("Cele trei schimburi trebuie să privească bilete diferite.")
        if (len(replacements) - outer >= 3 or (not single and (a, b) not in blocks(n, lot.per_ticket))
                or block["alternate"] not in STABLE_LAYOUTS):
            raise ValueError("Grupul înlocuit trebuie să conțină bilete întregi.")
        replacements.append(block)
    refinement = None
    if isinstance(layout, dict) and "refine" in layout:
        refinement, layout = layout["refine"], layout["placement"]
        if refinement == "pack":
            if layout != "balanced" or replacements:
                raise ValueError("Optimizarea cere un pachet echilibrat complet.")
        elif refinement not in ("swap", "reverse") or layout in ("legacy", "columns"):
            raise ValueError("Redistribuire incompatibilă cu biletul.")
    if isinstance(layout, dict):
        primary, secondary, cut = decode_mix(layout["mix"])
        first, second = primary.split("/")[0], secondary.split("/")[0]
        if (cut not in range(lot.per_ticket, n, lot.per_ticket) or first not in STABLE_LAYOUTS
                or second not in STABLE_LAYOUTS):
            raise ValueError("Împărțirea variantelor simple nu respectă biletele întregi.")
        rows = mixed_rows(_placed(game, ranking, n, first),
                          _placed(game, layout["second_ranking"], n - cut, second), cut)
    else:
        if layout == "orthogonal" and refinement:
            raise ValueError("Șablonul ortogonal nu permite redistribuirea.")
        rows = _placed(game, ranking, n, layout)
    if refinement == "pack":
        rows = optimize_rows(game, rows, ranking)
    elif refinement:
        rows = repartition(rows, lot.per_ticket, reverse=refinement == "reverse")
    for block in reversed(replacements):
        a, b = block["block"]
        alternate = _placed(game, block["ranking"], n, block["alternate"])
        rows = exchange_rows(rows, alternate, a, b, block.get("source_offset", a))
    if fusion:
        rows = lr_fusion.combine(game, rows, fusion)
    if surgical is not None:
        rows = pack_surgical_rows(game, rows, ranking, surgical)
    zones = [{"code": None, "pool_size": len(row), "numbers": list(row),
              "joker": int(joker_order[i % 2]) if game == "joker" else None}
             for i, row in enumerate(rows)]
    if n == 10 and layout in ("legacy", "columns"):
        return [zones[:3], zones[3:5], zones[5:8], zones[8:]]
    return [zones[i:i + lot.per_ticket] for i in range(0, n, lot.per_ticket)]


def simple_scores(game, rankings, draws, bonus, n, layout, *, replays=None, key=None):
    """One column per paid zone. Prefixes are reusable only for balanced/focused."""
    hits = np.empty((len(draws), n), dtype=np.uint8)
    extra = np.zeros_like(hits, dtype=bool)
    codes = np.empty(hits.shape, dtype=np.int64) if replays is not None else None
    for i, row in enumerate(draws):
        actual = set(row)
        tickets = _placed(game, rankings[i], n, layout)
        if codes is not None:
            codes[i] = encode_rows(tickets)
        hits[i] = [len(actual.intersection(ticket)) for ticket in tickets]
        if game == "joker":
            order, ball = bonus[i]
            extra[i, ::2] = order[0] == ball
            extra[i, 1::2] = order[1] == ball
    if game == "5/40":
        prizes = hits >= 4
    else:
        prizes = (hits >= 3) | ((hits >= 1) & extra)
    if replays is not None:
        replays.add(key, codes, hits, prizes, extra)
    return hits, prizes, extra


def stats(hits, prizes, extra):
    best = hits.max(axis=1)
    return {**{f"ticket_{k}plus": int(np.count_nonzero(best >= k)) for k in range(3, 7)},
            "variants_4plus": int(np.count_nonzero(hits >= 4)),
            "paid_winning_variants": int(prizes.sum()),
            "any_prize_hits": int(prizes.any(axis=1).sum()),
            "joker_hits": int(extra.any(axis=1).sum()),
            "ticket_joker_hits": int((extra & (hits > 0)).any(axis=1).sum())}


def select_simple(scores, other_floor=0):
    original = [k for k in scores if "+" not in k and k.split("/")[0] in ("balanced", "focused", "legacy", "columns")
                and k.split("/")[1] in BASE_RANKINGS]
    return dual_winner(scores, original, other_floor=other_floor)


@lru_cache(maxsize=3)
def _four_plus_indices(maximum, pick, drawn):
    patterns = [a + b for h in range(4, min(pick, drawn) + 1)
                for a in combinations(range(pick), h)
                for b in combinations(range(pick, maximum), drawn - h)]
    table = np.array([[comb(i, k) for i in range(maximum)] for k in range(1, drawn + 1)])
    return np.array(patterns, dtype=np.int16), table


def four_plus_coverage(game, rows):
    """Count unions exactly via the combinatorial number system. No independence assumption."""
    lot = require_lottery(game, "RO")
    patterns, table = _four_plus_indices(lot.max_n, lot.pick_n, lot.draw_n)
    universe = set(range(1, lot.max_n + 1))
    seen = np.zeros(comb(lot.max_n, lot.draw_n), dtype=bool)
    for row in rows:
        labels = np.array([*row, *sorted(universe.difference(row))], dtype=np.int16) - 1
        ordered = np.sort(labels[patterns], axis=1)
        indices = sum(t[ordered[:, j]] for j, t in enumerate(table))
        seen[indices] = True
    return int(seen.sum()), len(seen)


def experimental_plan(game, budget_lei, source, *, target_day=None, lookback=100, depth=10):
    """Force the original online experiment independently of the Auto choice."""
    from loto_enterprise.benchmark.lr_prequential_models import predictive_rankings

    lot = require_lottery(game, "RO")
    quote = simple_quote(game, budget_lei, target_day)
    n = quote["variants"]
    engine = _forecast_engine(lot, source, 0)
    frame, matrix = engine.data, engine._draw_matrix
    bounds = training_cutoffs(frame)
    if history_dates(frame) is None or not 0 < float(depth) <= 100:
        raise ValueError("Perioadă de test nevalidă pentru metoda experimentală.")
    start = _holdout(bounds, depth)
    if not 0 < start < len(frame) or bounds[start] != start:
        raise ValueError("Lipsește istoricul anterior primei zile de test.")
    bonus = _joker_series(frame, lot, bounds, start)
    if bonus is None or (game == "joker" and any(v is None for _, v in bonus[:-1])):
        raise ValueError("Lipsește bila Joker pentru validarea variantelor simple.")
    orders = predictive_rankings(matrix, lot.max_n, bounds, start)["online"]
    draws = matrix[start:].tolist()
    arrays = simple_scores(game, orders, draws, bonus, n, "orthogonal")
    results = {EXPERIMENTAL: stats(*arrays)}
    plan = _assemble(game, EXPERIMENTAL, {"online": orders}, n, list(bonus[-1][0][:2]), engine,
                     quote, results, len(draws), start, source, target_day, lookback, budget_lei, None, None)
    five = covered(game, main_rows(plan), 5)
    upper = n * sum(comb(lot.pick_n, k) * comb(lot.max_n - lot.pick_n, lot.draw_n - k)
                    for k in range(5, lot.pick_n+1))
    if five != upper:
        raise ValueError("Pachetul nu atinge acoperirea matematică declarată la 5+.")
    top = [len(set(row[:10]).intersection(actual)) for row, actual in zip(orders[:-1], draws, strict=True)]
    plan["walk_forward"]["prediction_trial"] = dict(
        version=1, top_hits=sum(top), expected=len(draws) * 10 * lot.draw_n / lot.max_n,
        evaluated=len(draws), five=five, denominator=plan["denominator"], four=plan["attained"],
        top_four=sum(h >= 4 for h in top), top_five=sum(h >= 5 for h in top))
    plan["forecast"]["selection"].update(experimental=True, version="online-packed-1")
    return plan


def simple_plan(game, budget_lei, source, *, target_day=None, lookback=100, depth=10, start=None,
                other_floor=0, reduced_series=None, pending=None):
    lot = require_lottery(game, "RO")
    quote = simple_quote(game, budget_lei, target_day)
    n = quote["variants"]
    engine = _forecast_engine(lot, source, 0)
    frame, matrix = engine.data, engine._draw_matrix
    bounds = training_cutoffs(frame)
    dates = history_dates(frame)
    if dates is None or not 0 < float(depth) <= 100:
        raise ValueError("Validarea variantelor simple cere un istoric datat și o perioadă validă.")
    if start is None:
        start = _holdout(bounds, depth)
    if not 0 < start < len(frame) or bounds[start] != start:
        raise ValueError("Fereastra de validare trebuie să înceapă la o zi întreagă.")
    bonus = _joker_series(frame, lot, bounds, start)
    if bonus is None or (game == "joker" and any(ball is None for _, ball in bonus[:-1])):
        raise ValueError("Lipsește bila Joker pentru validarea variantelor simple.")
    rankings = _daily_rankings(matrix, lot.max_n, bounds, start)
    draws = matrix[start:].tolist()
    results = {}
    replays = SlipReplays(lot.per_ticket)
    legacy = {}
    for layout in layouts(game, n):
        for method, ranks in rankings.items():
            key = layout + "/" + method
            stable = layout not in ("legacy", "columns")
            hit_arrays = simple_scores(game, ranks, draws, bonus, n, layout, key=key,
                                       replays=replays if stable else None)
            results[key] = stats(*hit_arrays)
            if not stable:
                legacy[key] = hit_arrays[0].max(axis=1)
    results.update(replays.compare(n, primary_for(results, BASE_RANKINGS)))
    winner, reference = select_simple(results, other_floor)
    split = day_split(bounds[start:])
    _, series = replays.control_series(n, split, BASE_RANKINGS, extra=legacy)
    guard = promotion_check({**(reduced_series or {}), **series}, split)
    if not guard["accepted"]:
        winner = reference
    def assemble(key):
        if key not in results:
            results[key] = replays.replay(n, key, score=True)
        return _assemble(game, key, rankings, n, list(bonus[-1][0][:2]), engine, quote, results,
                         len(draws), start, source, target_day, lookback, budget_lei, reference, guard)

    original = assemble(winner)
    recent = split + day_split(bounds[start + split:])
    inner = split + day_split(bounds[start + split:start + recent])
    choices = SimpleChoices(replays, n, rankings, legacy, split, assemble, game, recent,
                            inner, {**(reduced_series or {}), **series}, draws, bonus, results,
                            learned_rankings(matrix, lot.max_n, bounds, start), bounds[start:],
                            hybrid_rankings(matrix, lot.max_n, bounds, start, rankings),
                            residual_orders(matrix, bounds, lot.max_n, start),
                            extended_input=(matrix, bounds))
    if pending is not None:
        # Auto must first reconstruct its old decision across both ticket types.
        pending.append(choices)
        return original
    race = JointSelection(game, winner, choices.hits(winner), coverage(original), split, recent)
    race.choose(choices.candidates(), choices.rows)
    best = race.activate(choices.validate_policy())
    upgraded = choices.optimize(best, choices.hits(best), tuple(reversed(race.score[2:])),
                                 race.validation)
    upgraded = choices.discover(upgraded)
    upgraded = choices.combine(upgraded)
    upgraded = optimize_slips(choices, upgraded)
    upgraded = choices.chronological(upgraded)
    from loto_enterprise.core.lr_surgical_pack import challenge_simple_surgical

    upgraded = challenge_simple_surgical(choices, upgraded)
    best = upgraded["selected"]
    result = original if best == winner else assemble(best)
    if result["attained"] != upgraded["selected_counts"][0]:
        raise ValueError("Acoperirea variantei simple diferă de calculul independent.")
    result["walk_forward"]["joint_selection"] = upgraded
    if game == "joker":
        from loto_enterprise.core.lr_joker_allocation import allocate_joker
        result = allocate_joker(result, source, choices=choices)
    history = draw_history(choices, best, draws, history_dates(frame).iloc[start:], result["walk_forward"]["summary"])
    if history is not None:
        result["walk_forward"]["draw_history"] = history
    return result


def draw_history(choices, key, draws, dates, summary):
    """Per-draw replay of the paid simple variants, rebuilt from the prior-day rankings.

    Returned only when it reproduces the stored 3+/4+ counts exactly, so the table
    can never disagree with the summary shown next to the tickets.
    """
    try:
        records = []
        for at, (actual, day) in enumerate(zip(draws, dates, strict=True)):
            drawn = set(map(int, actual))
            rows = [sorted(map(int, row)) for row in choices.rows(key, at)]
            hits = [len(drawn.intersection(row)) for row in rows]
            best = max(range(len(rows)), key=lambda i: (hits[i], -i))
            records.append({
                "date": day.date().isoformat(), "numbers": sorted(drawn), "best": hits[best],
                "variant": rows[best], "v3": sum(h >= 3 for h in hits), "v4": sum(h >= 4 for h in hits),
            })
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    for k in (3, 4):
        if sum(r["best"] >= k for r in records) != summary.get(f"ticket_{k}plus"):
            return None
    return records


@dataclass
class SimpleChoices:
    book: SlipReplays
    n: int
    rankings: dict
    legacy: dict
    split: int
    build: Callable
    game: str
    recent: int | None = None
    inner: int | None = None
    series: dict | None = None
    draws: list | None = None
    bonus: list | None = None
    results: dict | None = None
    learned: dict | None = None
    days: tuple | None = None
    hybrids: dict | None = None
    residual: list | None = None
    extended_input: tuple | None = None

    def _refined(self, key):
        """Rebuild the same exchange rule on every date, before scoring it."""
        if key in self.legacy:
            return self.legacy[key]
        hits = np.empty((len(self.draws), self.n), dtype=np.uint8)
        extra = np.zeros_like(hits, dtype=bool)
        for i, draw in enumerate(self.draws):
            rows = self.rows(key, i)
            actual = set(draw)
            hits[i] = [len(actual.intersection(row)) for row in rows]
            if self.game == "joker":
                order, ball = self.bonus[i]
                extra[i, ::2] = order[0] == ball
                extra[i, 1::2] = order[1] == ball
        prizes = hits >= 4 if self.game == "5/40" else (hits >= 3) | ((hits >= 1) & extra)
        self.results[key] = stats(hits, prizes, extra)
        self.legacy[key] = hits.max(axis=1)
        return self.legacy[key]

    def _race(self, previous, values, counts, reduced, stop=None):
        """Compare every complete slip boundary, then try the two exchange orders.

        A fixed ranking is replayed with that day's prefix, including for the
        second component of a mix. No winning number enters the exchanges.
        """
        race = JointSelection(self.game, previous, values[:stop], counts, self.split,
                              self.inner if stop else self.recent, reduced_keys=reduced)
        at = stop if stop else -1

        def rows(label):
            return reduced[label][1]() if label in reduced else self.rows(label, at)

        def candidates():
            for label, (daily, _) in reduced.items():
                yield label, daily[:stop]
            yield from self.candidates(stop, exhaustive=True)

        race.choose(candidates(), rows)
        anchor = race.selected
        if anchor in reduced:
            anchor = max(self.book._data, key=lambda k: (
                int((self.hits(k)[:stop] >= 5).sum()), int((self.hits(k)[:stop] >= 4).sum())))
        if self.n > self.book.zones and not anchor.startswith(("legacy/", "columns/")):
            for direction in ("swap:", "reverse:"):
                key = direction + anchor
                race.choose([(key, self._refined(key)[:stop])], rows)
            race.choose(self.book.blocks_for(self.n, anchor, stop), rows)
            if "|" in race.selected:
                actual = self._refined(race.selected)[:stop]
                if (int((actual >= 5).sum()), int((actual >= 4).sum())) != race.score[:2]:
                    raise ValueError("Înlocuirea blocului de bilete nu reproduce scorul calculat.")
        return race

    def optimize(self, previous, values, counts, validation, reduced=None, validation_trials=None):
        """Use the deployed result as the paired floor, including recent windows."""
        from loto_enterprise.core.lr_dual_hits import hit_counts
        reduced = reduced or {}
        validation_trials = validation_trials or {}
        race = self._race(previous, values, counts, reduced)

        def series(key, options):
            return options[key][0] if key in options else self.hits(key)

        selected = series(race.selected, reduced)
        proof = race.evidence()
        proof.update(reference_series=list(map(int, values)), selected_series=list(map(int, selected)),
                     previous_validation=validation)
        # Separate diagnostic. The challenger for the last quarter is chosen
        # on earlier days only. Never use its held-out scores to fit the ticket.
        cal = validation.get("calibration", {}) if validation else {}
        if cal:
            key = cal["selected"]
            trials = {k: (v, lambda f=f: main_rows(f())) for k, (v, f) in validation_trials.items()}
            base = series(key, trials)
            test = self._race(key, base, tuple(cal["selected_counts"]), trials, self.recent)
            after = series(test.selected, trials)
            proof["validation"] = validation_result(test.evidence(), base[self.recent:], after[self.recent:])
            proof["validation"].update(previous_series=list(map(int, base[self.recent:])),
                                       selected_series=list(map(int, after[self.recent:])))
        assert (hit_counts(selected)["ticket_4plus"], hit_counts(selected)["ticket_5plus"]) == tuple(proof["selected_hits"])
        return proof

    def _add_learned(self):
        def add(method, orders):
            self.rankings[method] = orders
            for layout in ("balanced", "focused", "transversal"):
                key = layout + "/" + method
                arrays = simple_scores(self.game, orders, self.draws, self.bonus, self.n, layout,
                                       key=key, replays=self.book)
                self.results[key] = stats(*arrays)
        for method in LEARNED:
            add(method, self.learned[method])
        experts = ("conditional_set_lr", "pairs_55", "frequency_100", "multiscale", *LEARNED)
        paid = {k: self.hits("balanced/" + k) for k in experts}
        add(ADAPTIVE, adaptive_rankings(self.rankings, paid, self.days))
        pack = "pack:balanced/" + ADAPTIVE
        self._refined(pack)
        return pack

    def combine(self, proof, reduced=None, validation_trials=None):
        """Add online rankings and the orthogonal design after freezing the deployed policy."""
        if not self.hybrids or not (proof.get("validation") or {}).get("calibration"):
            return proof
        self.rankings.update(self.hybrids)
        new = {}
        for method, orders in self.rankings.items():
            for layout in STABLE_LAYOUTS:
                if layout == "orthogonal":
                    if not supports_orthogonal(self.game, self.n):
                        continue
                elif method not in self.hybrids:
                    continue
                key = layout + "/" + method
                arrays = simple_scores(self.game, orders, self.draws, self.bonus, self.n, layout,
                                       key=key, replays=self.book)
                self.results[key] = stats(*arrays)
                new[key] = None
        return self._compare(proof, reduced or {}, validation_trials, new)

    def chronological(self, proof, reduced=None, reference_series=None, *, reduced_keys=None,
                      dynamic_reduced=(), residual_reduced=None, joker_reduced=None):
        """Preserve the deployed choice before comparing new chronological rules."""
        if not proof.get("hybrid") or not (proof.get("validation") or {}).get("calibration"):
            return proof
        reduced = reduced or {}
        paid = {method: self.hits("balanced/" + method) for method in ARMS}
        orders = daily_orders(self.rankings, paid, self.days)
        self.rankings.update(orders)
        candidates = {}
        dynamic_keys = set(dynamic_reduced)
        for method, values in orders.items():
            for layout in STABLE_LAYOUTS:
                if layout == "orthogonal" and not supports_orthogonal(self.game, self.n):
                    continue
                key = layout + "/" + method
                if method in DYNAMIC_NAMES:
                    dynamic_keys.add(key)
                arrays = simple_scores(self.game, values, self.draws, self.bonus, self.n, layout,
                                       key=key, replays=self.book)
                self.results[key] = stats(*arrays)
                self.legacy[key] = arrays[0].max(axis=1)
                candidates[key] = self.legacy[key]
        direct = {layout + "/" + m: self.hits(layout + "/" + m) for m in ARMS for layout in STABLE_LAYOUTS
                  if layout + "/" + m in self.book._data}
        direct.update(reference_series or {})
        candidates.update({k: v for k, (v, _) in reduced.items()})

        def rows_at(key, at):
            return main_rows(reduced[key][1](at)) if key in reduced else self.rows(key, at)

        result = chronological_selection(self.game, proof, candidates, direct, self.days, rows_at,
                                         reduced_keys=reduced_keys, dynamic_keys=dynamic_keys)
        result = dynamic_slips(self, result, candidates.keys() - reduced.keys())
        if self.residual is None or "prefix_test" not in result:
            return result
        layout = "orthogonal" if supports_orthogonal(self.game, self.n) else "balanced"
        name = layout + "/" + RESIDUAL
        self.rankings[RESIDUAL] = self.residual
        arrays = simple_scores(self.game, self.residual, self.draws, self.bonus, self.n, layout)
        self.results[name] = stats(*arrays)
        self.legacy[name] = arrays[0].max(axis=1)
        other = residual_reduced or {}
        options = {name: self.legacy[name], **{k: v[0] for k, v in other.items()}}

        def replay(key, at):
            return self.rows(key, at) if key == name else main_rows(other[key][1](at))

        result = compare_residual(self.game, result, options, replay)
        def replay_all(k, at):
            if joker_reduced and k in joker_reduced:
                return main_rows(joker_reduced[k][2](at))
            return replay(k, at) if k in options else rows_at(k, at)

        values = {**candidates, **options}
        result = compare_combined(self.game, result, self.days, values, replay_all)
        mapping = {}
        for k, (parent, series, _) in (joker_reduced or {}).items():
            mapping[parent] = k
            values[k] = series
        result = compare_floor(self.game, result, values, replay_all, mapping)
        return compare_extended_slips(self, result)

    def discover(self, proof, reduced=None, validation_trials=None):
        """Freeze the former selector before adding models or searching new splits."""
        if not self.learned:
            return proof
        pack = self._add_learned()
        plain = [k for k in self.book._data if k.split("/")[1] in DISCOVERY]
        return self._compare(proof, reduced or {}, validation_trials, plain, pack)

    def _compare(self, proof, reduced, validation_trials, plain, pack=None):
        hybrid = pack is None
        additions = plain if hybrid else None

        def series(k, trials):
            if k in trials:
                return np.asarray(trials[k][0])
            return self._refined(k) if "|" in k else self.hits(k)

        def compete(earlier, trials, stop=None):
            old = earlier["selected"]
            base = series(old, trials)
            race = JointSelection(self.game, old, base[:stop], tuple(earlier["selected_counts"]),
                                  self.split, self.inner if stop else self.recent, reduced_keys=trials)
            if list(race.floor) != earlier["selected_hits"]:
                raise ValueError("Seria de referință s-a schimbat după introducerea modelelor noi.")

            def rows(k):
                return trials[k][1]() if k in trials else self.rows(k, stop if stop else -1)

            def candidates():
                for label, (daily, _) in trials.items():
                    yield label, daily[:stop]
                if pack:
                    yield pack, self.legacy[pack][:stop]
                yield from self.book.paid_pairs(self.n, race.floor, stop, include=additions)
                for label, values in self.legacy.items():
                    if ":" not in label and "|" not in label:
                        yield label, values[:stop]

            race.choose(candidates(), rows)
            # Replace complete slips only. Pick anchors from the same prefix.
            def order(k):
                values = self.hits(k)[:stop]
                return int((values >= 5).sum()), int((values >= 4).sum())

            anchors = {}
            if blocks(self.n, self.book.zones):
                for key in (race.selected, old, max(plain, key=order), "balanced/" + ADAPTIVE):
                    if key in trials:
                        continue
                    while "|" in key:
                        key = decode_block(key)[3]
                    key = key.rpartition(":")[2]
                    if not key.startswith(("legacy/", "columns/")):
                        anchors[key] = None
            for key in anchors:
                race.choose(self.book.blocks_for(self.n, key, stop), rows)
            def replace_slip(anchor):
                if anchor in trials or anchor.startswith(("legacy/", "columns/", "pack:")):
                    return
                peaks = series(anchor, trials)[:stop]

                def replay():
                    codes = np.empty((len(peaks), self.n), dtype=np.int64)
                    scores = np.empty(codes.shape, dtype=np.uint8)
                    for i in range(len(peaks)):
                        actual = set(self.draws[i])
                        package = self.rows(anchor, i)
                        codes[i] = encode_rows(package)
                        scores[i] = [len(actual.intersection(row)) for row in package]
                    return codes, scores

                race.choose(self.book.single_slips(self.n, anchor, peaks, replay, include=additions), rows)

            anchor = race.selected
            replace_slip(anchor)
            if hybrid and old != anchor:
                replace_slip(old)
            selected = series(race.selected, trials)
            actual = tuple(int((selected[:stop] >= k).sum()) for k in (5, 4))
            if actual != race.score[:2]:
                raise ValueError("Biletul reconstruit nu reproduce scorurile la 5+ și 4+.")
            return race, base, selected

        race, before, after = compete(proof, reduced)
        validation = None
        calibration = (proof.get("validation") or {}).get("calibration")
        if calibration:
            trials = {k: (v, lambda f=f: main_rows(f())) for k, (v, f) in (validation_trials or {}).items()}
            test, base, chosen = compete(calibration, trials, self.recent)
            base, chosen = base[self.recent:], chosen[self.recent:]
            validation = validation_result(test.evidence(), base, chosen)
            validation.update(previous_series=base.tolist(), selected_series=chosen.tolist())
        proposal = race.selected
        if hybrid:
            if race.activate(validation) != proposal:
                after = before
        result = race.evidence()
        labels = HYBRID_NAMES if hybrid else DISCOVERY
        scores = {k: self.hits(k) for k in plain}
        if pack:
            scores[pack] = self.hits(pack)
        scores.update({k: np.asarray(v) for k, (v, _) in reduced.items()
                       if k.endswith(tuple(labels.values()))})
        result.update(reference_series=before.tolist(), selected_series=after.tolist(),
                      validation=validation, previous_validation=proof.get("validation"))
        if hybrid:
            result.update(discovery=proof["discovery"], proposed=proposal)
        result["hybrid" if hybrid else "discovery"] = {
            key: [int((v >= k).sum()) for k in (4, 5)] for key, v in scores.items()}
        return result

    def validate_policy(self, reduced=None):
        """Freeze both selectors before the last block and veto either threshold loss.

        Only prefix ranks for the first day of that block are used for coverage.
        All rankings, including the second part of a mixed ticket, are daily.
        This block controls promotion, so its filtered results are retrospective.
        """
        stop = self.recent
        if stop is None or not 0 < self.split < stop:
            return dict(accepted=False, reason="insufficient_history")
        reduced = reduced or {}
        pool = {k: (orig, tie, hits[:stop]) for k, (orig, tie, hits) in self.series.items()}
        guard = promotion_check(pool, self.split)
        if "previous" not in guard:
            return dict(accepted=False, reason="missing_baseline")
        old = guard["candidate"] if guard["accepted"] else guard["previous"]
        reference = self.series[old][2]
        if min(reference[:stop]) < 0:
            return dict(accepted=False, reason="missing_reference")

        def rows(label):
            if label in reduced:
                return main_rows(reduced[label][1]())
            return self.rows(label, stop)

        def candidates():
            for label, (values, _) in reduced.items():
                yield label, values[:stop]
            yield from self.candidates(stop)

        counts = tuple(covered(self.game, rows(old), k) for k in (4, 5))
        race = JointSelection(self.game, old, reference[:stop], counts, self.split, self.inner, reduced_keys=reduced)
        new = race.choose(candidates(), rows)
        values = reduced[new][0] if new in reduced else self.hits(new)
        return validation_result(race.evidence(), reference[stop:], values[stop:])

    def candidates(self, stop=None, *, exhaustive=False):
        yield from self.book.challenge(self.n, BASE_RANKINGS, stop=stop, exhaustive=exhaustive)
        for key, hits in self.legacy.items():
            if ":" not in key and "|" not in key:
                yield key, hits[:stop]

    def hits(self, key):
        return self.legacy[key] if key in self.legacy else self.book.replay(self.n, key)

    def rows(self, key, at=-1):
        if key.startswith(("spack3:", "spack4:")):
            from loto_enterprise.core.lr_surgical_pack import (
                pack_surgical_rows,
                primary_method_for_key,
            )

            th = int(key[5])
            inner = key[7:]
            method = primary_method_for_key(inner)
            return pack_surgical_rows(
                self.game, self.rows(inner, at), self.rankings[method][at], th
            )
        if key.startswith("pack:"):
            base = key[5:]
            return optimize_rows(self.game, self.rows(base, at), self.rankings[base.split("/")[1]][at])
        if "|" in key:
            start, end, other, base, offset = decode_exchange(key)
            return exchange_rows(self.rows(base, at), self.rows(other, at), start, end,
                                 start if offset is None else offset)
        if key.startswith(("swap:", "reverse:")):
            direction, base = key.split(":", 1)
            return repartition(self.rows(base, at), self.book.zones, reverse=direction == "reverse")
        def place(label, width):
            layout, method = label.split("/")
            return _placed(self.game, self.rankings[method][at], width, layout)
        if "+" not in key:
            return place(key, self.n)
        first, second, cut = decode_mix(key)
        return mixed_rows(place(first, self.n), place(second, self.n - cut), cut)


def _assemble(game, winner, rankings, n, order, engine, quote, results, evaluated, start, source,
              target_day, lookback, budget_lei, reference, guard):
    lot = require_lottery(game, "RO")
    frame = engine.data
    dates = history_dates(frame)
    bounds = training_cutoffs(frame)
    replacements = []
    surgical = None
    original = winner
    if original.startswith(("spack3:", "spack4:")):
        surgical = int(original[5])
        original = original[7:]
    while "|" in original:
        a, b, other, original, offset = decode_exchange(original)
        replacements.append((a, b, other, offset))
    refinement, _, base_key = original.rpartition(":")
    if "+" in base_key:
        primary, secondary, _ = decode_mix(base_key)
        method = primary.split("/")[1]
        layout = dict(mix=base_key, second_ranking=list(rankings[secondary.split("/")[1]][-1]))
    else:
        layout, method = base_key.split("/")
    if refinement:
        layout = dict(refine=refinement, placement=layout)
    for a, b, other, offset in reversed(replacements):
        kind, alt_method = other.split("/")
        layout = dict(block=[a,b], placement=layout, alternate=kind, ranking=list(rankings[alt_method][-1]))
        if offset is not None:
            layout["source_offset"] = offset
    if surgical is not None:
        layout = dict(surgical_pack=surgical, placement=layout)
    ranking = list(rankings[method][-1])
    tickets = tickets_for(game, ranking, order, n, layout)
    rows = [z["numbers"] for slip in tickets for z in slip]
    attained, denominator = four_plus_coverage(game, rows)
    score = results[winner]
    summary = dict(score, rows=evaluated, evaluated=evaluated, objective_hits=score["ticket_4plus"],
                   training_rows=start, objective_evaluated=evaluated, days=len(set(bounds[start:])),
                   first_date=dates.iloc[start].date().isoformat(), last_date=dates.iloc[-1].date().isoformat(),
                   paid_variants=n * evaluated, distinct_variants=n * evaluated, duplicate_variants=0,
                   total_cost_bani=quote["price_bani"] * evaluated, any_prize_evaluated=evaluated,
                   joker_evaluated=evaluated if game == "joker" else 0)
    digest = engine.audit["hash"]
    actual_window = 55 if method == "pairs_55" and "+" not in winner and not replacements else 100
    settings = dict(budget_mode=SIMPLE_MODE, budget_lei=budget_lei, objective=FOUR_PLUS, scheme=None,
                    selection_policy=method, lookback=actual_window, requested_lookback=lookback,
                    inverse=False, restricted=False, dynamic=False, replay_policy="daily", hit_target=4)
    selection = dict(method=simple_label(winner) if (winner == EXPERIMENTAL or surgical or replacements or refinement or "+" in winner)
                     else RANKING_NAMES[method],
                     source=method, placement=layout,
                     fallback=False, validation_draws=evaluated)
    forecast = dict(pool=sorted({x for row in rows for x in row}), ranking=ranking,
                    jokers=order[:n], joker_order=order, target_day=target_day, rows=len(frame),
                    code=None, inverse=False, dynamic=False, selection_policy=method, selection=selection,
                    history_hash=digest, history_sha256=engine.audit["history_sha256"], filename=source[0],
                    date=summary["last_date"], max_consecutive_run=2,
                    joker_selection=dict(method=RANKING_NAMES["conditional_set_lr"], source="conditional_set_lr")
                    if order else None)
    proof = dict(game=game, source=source[0], settings=settings, history_hash=digest, scheme_code=None,
                 price_bani=quote["price_bani"], variants=n, summary=summary, comparison=results,
                 selected=winner, reference=reference, promotion=guard)
    plan = dict(game=game, game_name=lot.name, budget_mode=SIMPLE_MODE, objective=FOUR_PLUS,
                budget_bani=budget_in_bani(budget_lei), price_bani=quote["price_bani"], variants=n, tickets=tickets,
                forecast=forecast, walk_forward=proof, attained=attained, denominator=denominator,
                optimal=False, upper=None)
    plan["evaluation"] = evaluation_contract(plan, history_hash=digest, inverse=False, number_range=None,
                                             dynamic=False, lookback=actual_window, hit_target=4, policy=method)
    return plan
