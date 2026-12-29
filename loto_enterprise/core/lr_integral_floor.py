"""Prefix-only choice of a full ticket and an independent deployment veto."""
from collections import deque
from fractions import Fraction
from itertools import groupby
from numbers import Integral

from loto_enterprise.core.lr_joint_selection import JointSelection, covered
from loto_enterprise.core.lotteries import require_lottery


JOKER_BASE = {"joker_share_26": "paid_share", "joker_bayes_26": "paid_bayes"}
JOKER_LABELS = {
    "joker_share_26": "Ponderi zilnice sau frecvență pe ultimele 26 de zile de extragere",
    "joker_bayes_26": "Estimare bayesiană sau frecvență pe ultimele 26 de zile de extragere",
}


def joker_routes(days, frequency, votes):
    """Reward 3/4/5 hits by 1/2/3, using one average per completed draw day."""
    dates = list(days)
    if (len(frequency) != len(dates) or len(votes) != len(dates)
            or any(a > b for a, b in zip(dates, dates[1:]))
            or any(not isinstance(x, Integral) or isinstance(x, bool) or not 0 <= x <= 5
                   for seq in (frequency, votes) for x in seq)):
        raise ValueError("Rezultate Joker incomplete sau zile în ordine greșită.")
    recent = deque(maxlen=26)
    decisions = []
    for _, group in groupby(range(len(dates)), key=dates.__getitem__):
        use_vote = sum(recent) > 0
        diff = 0
        count = 0
        for i in group:
            decisions.append(use_vote)
            diff += max(0, int(votes[i])-2) - max(0, int(frequency[i])-2)
            count += 1
        recent.append(Fraction(diff, count))
    return decisions + [sum(recent) > 0]


def joker_rankings(days, frequency, votes, primary, alternative):
    if len(primary) != len(days)+1 or len(alternative) != len(primary):
        raise ValueError("Clasamentele Joker nu includ ziua următoare.")
    routes = joker_routes(days, frequency, votes)
    return [alternative[i] if choose else primary[i] for i, choose in enumerate(routes)]


def nominate(geometry, integral, training, old_geometry, old_training):
    """No control series, final scores, budget IDs or calendar labels here."""
    if geometry == integral:
        if sum(old_training) > sum(training) and all(a >= b for a, b in zip(old_geometry, geometry)):
            return "votes"
        if not training[1]:
            return "adaptive"
    if training[1] and integral[1] >= geometry[1]:
        return "integral"
    return "reference"


def compare_floor(game, proof, candidates, rows_at, joker=None):
    """Run the same rule for all budgets. Record the test even on a veto.

    joker maps an existing paid voting recipe to a same-layout Joker challenger.
    Comparing the two selectors never changes the active ticket's own replay.
    """
    mix = proof.get("integral_adaptive")
    if not mix:
        return proof
    start, n = proof["recent_start"], proof["evaluated"]
    chrono = proof["chronological"]
    original = chrono.get("original_test", proof["residual_test"].get("earlier_validation", proof["validation"]))
    cal = original["calibration"]
    old_key = chrono["incumbent"]["candidate"]
    keys = [*mix["sources"], old_key]
    maximum = require_lottery(game, "RO").pick_n

    def series(key):
        raw = candidates[key]
        if len(raw) != n or any(not isinstance(x, Integral) or not 0 <= x <= maximum for x in raw):
            raise ValueError("Seria biletului integral este incompletă.")
        return list(map(int, raw))

    def hits(values):
        return [sum(x >= k for x in values) for k in (4, 5)]

    old = series(old_key)
    old_prefix = hits(old[:start])
    geometry, integral = cal["previous_counts"], cal["selected_counts"]
    training = cal["selected_hits"]
    if (not 0 < start < n or cal["evaluated"] != start or keys[1] != cal["selected"]
            or training != hits(series(keys[1])[:start])):
        raise ValueError("Calibrarea selectorului integral nu corespunde ferestrei.")
    old_geometry = None
    if geometry == integral and sum(old_prefix) > sum(training):
        first = rows_at(old_key, start)
        old_geometry = [covered(game, first, k) for k in (4, 5)]
    source = nominate(geometry, integral, training, old_geometry, old_prefix)
    before = proof["previous_validation"]["selected_series"]
    use = {"reference": 0, "integral": 1, "votes": 3}
    if source == "adaptive":
        route = mix["adaptive_choice"]
        branch = mix["next_adaptive"]
    else:
        branch = use[source]
        route = [branch]*(n-start)
    if source == "votes" and game == "joker" and old_key in (joker or {}):
        keys[3] = joker[old_key]
        source = "joker26"
    paths = [before] + [series(key)[start:] for key in keys[1:]]
    if any(len(s) != n-start for s in paths) or len(route) != n-start:
        raise ValueError("Lipsește o extragere de control.")
    after = [paths[j][i] for i, j in enumerate(route)]
    key = keys[branch]
    check = dict(version=1, source=source, sources=keys, next_key=key, next_choice=branch,
                 start=start, choice=route, selected_series=after, before=hits(before), after=hits(after),
                 old_key=old_key, old_prefix=old_prefix, old_geometry=old_geometry,
                 old_series=old[start:], promoted=False, status="control")
    out = dict(proof, integral_floor=check)
    if check["after"][1] <= check["before"][1] or check["after"][0] < check["before"][0]:
        return out
    if branch == 0 or key == proof["selected"]:
        check["status"] = "incumbent"
        return out
    values = series(key)
    race = JointSelection(game, proof["selected"], proof["selected_series"],
                          tuple(proof["selected_counts"]), proof["control_start"], start)
    check["windows"] = [[hits(proof["selected_series"][i:]), hits(values[i:])]
                        for i in (0, proof["control_start"], start)]
    race.choose([(key, values)], lambda k: rows_at(k, -1))
    if race.selected != key:
        check["status"] = "coverage" if race.checked else "history"
        return out
    check.update(promoted=True, status="activated")
    out.update(race.evidence(), selected_series=values, reference_series=proof["selected_series"],
               proposed=key, validation=proof["validation"])
    return out
