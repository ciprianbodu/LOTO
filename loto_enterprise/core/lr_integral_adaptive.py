"""One paid portfolio per day, chosen before observing any draw for that day."""
from itertools import groupby
from numbers import Integral

from loto_enterprise.core.lr_joint_selection import JointSelection
from loto_enterprise.core.lotteries import require_lottery


def combined_test(days, reference, whole, bayes):
    """Replay the two selectors in parallel, including their next unscored choice.

    The three input forecasts must already have been nominated before control.
    Scores are counts of draws, never counts of matching rows or Joker bonuses.
    """
    dates = list(days)
    streams = (reference, whole, bayes)
    if (not dates or any(len(s) != len(dates) for s in streams)
            or any(not isinstance(x, Integral) or isinstance(x, bool) or not 0 <= x <= 6
                   for s in streams for x in s)
            or any(a > b for a, b in zip(dates, dates[1:]))):
        raise ValueError("Serii incomplete sau zile în ordine greșită.")
    hits = [[0, 0] for _ in streams]
    adaptive, mixed = [0, 0], [0, 0]
    adaptive_series, selected_series, adaptive_choice, choice = [], [], [], []

    # A second rule discounts isolated 4+ disagreements. The final acceptance
    # floors remain exact, irrespective of how noisy the comparison is.
    paired = [0, 0]
    steady = dict(choice=[], selected_series=[], after=[0, 0])

    def decide():
        floor = hits[0][0]
        eligible = (i for i in range(3) if hits[i][0] >= floor)
        daily = max(eligible, key=lambda i: (hits[i][1], hits[i][0], -i))
        keep = hits[1][0] >= max(floor, adaptive[0]) and hits[1][1] >= adaptive[1]
        stable = hits[1][1] >= adaptive[1] and all(
            max(0, target - hits[1][0])**2 <= diff
            for target, diff in zip((floor, adaptive[0]), paired)
        )
        return daily, 1 if keep else daily, 1 if stable else daily

    def add(pair, value):
        pair[0] += int(value >= 4)
        pair[1] += int(value >= 5)

    for _, group in groupby(range(len(dates)), key=dates.__getitem__):
        daily, selected, stable = decide()
        for i in group:
            adaptive_choice.append(daily)
            choice.append(selected)
            adaptive_series.append(int(streams[daily][i]))
            selected_series.append(int(streams[selected][i]))
            add(adaptive, adaptive_series[-1])
            add(mixed, selected_series[-1])
            steady["choice"].append(stable)
            steady["selected_series"].append(int(streams[stable][i]))
            add(steady["after"], steady["selected_series"][-1])
            for j, other in enumerate((reference[i], adaptive_series[-1])):
                paired[j] += int((other >= 4) != (whole[i] >= 4))
            for pair, series in zip(hits, streams):
                add(pair, series[i])
    next_daily, next_choice, steady["next_choice"] = decide()
    return dict(version=1, before=hits[0], whole_hits=hits[1], bayes_hits=hits[2], steady=steady,
                adaptive_hits=adaptive, after=mixed, adaptive_series=adaptive_series,
                selected_series=selected_series, adaptive_choice=adaptive_choice,
                choice=choice, next_choice=next_choice, next_adaptive=next_daily)


def compare_combined(game, proof, days, candidates, rows_at):
    """Keep the live ticket replay separate from the two daily switching tests."""
    residual = proof.get("residual_test")
    if not residual:
        return proof
    reference = proof["previous_validation"]
    earlier = residual.get("earlier_validation", proof["validation"])
    whole = proof["chronological"].get("original_test", earlier)
    bayes = residual["validation"]
    stop = proof["recent_start"]
    if (len(days) != proof["evaluated"] or not 0 < stop < len(days)
            or days[stop-1] >= days[stop]):
        raise ValueError("Intervalul de control trebuie să înceapă la o zi nouă.")
    sources = [x["calibration"]["selected"] for x in (reference, whole, bayes)]
    base = reference["selected_series"]
    maximum = require_lottery(game, "RO").pick_n
    if max(base, default=0) > maximum:
        raise ValueError("Reperul depășește numărul de bile principale.")
    for key, check in zip(sources[1:], (whole, bayes)):
        series = candidates[key]
        if (len(series) != len(days) or min(series) < 0 or max(series) > maximum
                or check["calibration"]["evaluated"] != stop
                or list(series[stop:]) != list(check["selected_series"])
                or list(check["previous_series"]) != list(base)):
            raise ValueError("Biletul nominalizat nu reproduce comparația cronologică.")
    result = combined_test(days[stop:], base, whole["selected_series"], bayes["selected_series"])
    result.update(sources=sources, start=stop, promoted=False)
    # Compare completed tests for use on the *next* day only. Neither the
    # observed scores nor a veto can rewrite a single decision in either test.
    rules = {"strict": result, "steady": result["steady"]}
    four, five = result["before"]
    eligible = [name for name, run in rules.items()
                if run["after"][0] >= four and run["after"][1] > five]
    result["qualified"] = eligible
    out = dict(proof, integral_adaptive=result)
    if not eligible:
        result["status"] = "control"
        return out
    rule = max(eligible, key=lambda name: rules[name]["after"][::-1])
    branch = rules[rule]["next_choice"]
    key = sources[branch]
    result.update(rule=rule, next_key=key)
    # Branch 0 is the prefix-frozen recipe of the incumbent, not a fresh
    # challenger. Keep its actual production refit, including prior upgrades.
    if branch == 0 or key == proof["selected"]:
        result["status"] = "incumbent"
        return out
    values = list(map(int, candidates[key]))
    race = JointSelection(game, proof["selected"], proof["selected_series"],
                          tuple(proof["selected_counts"]), proof["control_start"], stop)
    race.choose([(key, values)], lambda k: rows_at(k, -1))
    result["ticket_hits"] = [sum(x >= k for x in values) for k in (4, 5)]
    if race.selected != key:
        result["status"] = "coverage" if race.checked else "history"
        return out
    result.update(promoted=True, status="activated")
    out.update(race.evidence(), selected_series=values, reference_series=proof["selected_series"],
               proposed=key, validation=proof["validation"])
    return out
