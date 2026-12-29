"""Move a complete slip across positions. Keep the original on a duplicate day."""
import numpy as np

from loto_enterprise.core.lr_joint_selection import JointSelection, validation_result
from loto_enterprise.core.lr_simple_mix import encode_rows


def decode_exchange(key):
    interval, other, base = key.split("|", 2)
    span, separator, source = interval.partition("@")
    left, right = map(int, span.split("-"))
    return left, right, other, base, int(source) if separator else None


def exchange_rows(original, alternate, left, right, source):
    size = right - left
    incoming = alternate[source:source + size]
    if len(incoming) != size:
        raise ValueError("Biletul sursă nu este complet.")
    if not set(original[:left] + original[right:]).isdisjoint(incoming):
        return original
    return original[:left] + incoming + original[right:]


def _placements(codes, scores, width, peak):
    """For each destination, compute the best remaining grade in each draw."""
    size, n = scores.shape
    if not np.array_equal(scores.max(axis=1), peak):
        raise ValueError("Seria biletului inițial diferă de variantele reconstruite.")
    order = np.argsort(codes, axis=1)
    lookup = np.take_along_axis(codes, order, axis=1)
    lookup += (np.arange(size, dtype=np.int64) << 36)[:, None]
    lookup = lookup.ravel()
    positions = order.ravel() // width
    stop = n // width * width
    starts = np.arange(0, stop, width)
    before = np.maximum.accumulate(scores, axis=1)
    after = np.maximum.accumulate(scores[:, ::-1], axis=1)[:, ::-1]
    kept = np.zeros((len(starts), size), dtype=np.uint8)
    kept[1:] = before[:, starts[1:]-1].T
    ends = starts + width
    valid = ends < n
    kept[valid] = np.maximum(kept[valid], after[:, ends[valid]].T)

    def evaluate(ids, grades):
        # If an incoming row already exists, only replacing its own slip
        # can remove the conflict. Check this separately for each date.
        slot = np.searchsorted(lookup, ids).clip(max=lookup.size - 1)
        day, col = np.nonzero(lookup[slot] == ids)
        result = np.maximum(kept, grades.max(axis=1))
        if day.size:
            conflicts = (starts[:, None] // width != positions[slot[day, col]])
            dest, index = np.nonzero(conflicts)
            result[dest, day[index]] = peak[day[index]]
        return result

    return evaluate


def _contest(choices, earlier, base, stop=None, *, donors=None):
    anchor = earlier["selected"]
    peak = np.asarray(base[:stop], dtype=np.uint8)
    race = JointSelection(choices.game, anchor, peak, tuple(earlier["selected_counts"]),
                          choices.split, choices.inner if stop else choices.recent)
    if list(race.floor) != earlier["selected_hits"]:
        raise ValueError("Rezultatul anterior nu corespunde ferestrei de comparație.")
    book, n = choices.book, choices.n
    width = book.zones
    if n < 2 * width or anchor.startswith(("LR ", "legacy/", "columns/", "pack:")):
        return race
    size = len(peak)
    limit = n // width * width
    evaluate = None
    finalists = []
    # Only a donor achieving 5+ on a missed draw can strictly improve 5+.
    # No subsequent draw is used to choose a source or a destination.
    for name, grades in book._row_hits.items():
        if donors is not None and name not in donors:
            continue
        cols = np.nonzero((grades[:size, :limit] >= 5) & (peak[:, None] < 5))[1]
        for offset in np.unique(cols // width * width):
            if evaluate is None:
                codes = np.empty((size, n), dtype=np.int64)
                scores = np.empty((size, n), dtype=np.uint8)
                for i in range(size):
                    rows = choices.rows(anchor, i)
                    actual = set(choices.draws[i])
                    codes[i] = encode_rows(rows)
                    scores[i] = [len(actual.intersection(row)) for row in rows]
                evaluate = _placements(codes, scores, width, peak)
            offset = int(offset)
            cols_slice = slice(offset, offset + width)
            values = evaluate(book._data[name][0][:size, cols_slice], grades[:size, cols_slice])
            five = np.count_nonzero(values >= 5, axis=1)
            four = np.count_nonzero(values >= 4, axis=1)
            keep = (five > race.floor[1]) & (four >= race.floor[0])
            for start, floor in ((race.split, race.control), (race.recent, race.tail)):
                for threshold, count in zip((4, 5), floor, strict=True):
                    keep &= np.count_nonzero(values[:, start:] >= threshold, axis=1) >= count
            # Keep up to four positions per donor. Use 3+ only to break ties
            # within that donor before the more expensive coverage comparison.
            ids = np.flatnonzero(keep)
            if len(ids) > 4:
                three = np.count_nonzero(values[ids] >= 3, axis=1)
                ids = ids[np.lexsort((-three, -four[ids], -five[ids]))[:4]]
            for index in ids:
                left = int(index) * width
                key = f"{left}-{left+width}@{offset}|{name}|{anchor}"
                finalists.append((key, values[index].copy()))

    race.choose(finalists,
                lambda key: choices.rows(key, stop if stop else -1))
    return race


def dynamic_slips(choices, proof, donors):
    """Test a fixed selector policy on the last quarter, then refit it.

    The prefix and refit may choose different positions. Only the former
    measures the chronological result. Never break a reduced scheme apart.
    """
    chrono = proof.get("chronological", {})
    if not donors or chrono.get("version") != 3 or chrono["promoted"]:
        return proof
    previous = proof["previous_validation"]
    prefix = previous["calibration"]
    key = prefix["selected"]
    before = previous["selected_series"]
    if key.startswith("LR "):
        # With a reduced ticket there are no simple slips to exchange.
        check = validation_result(prefix, before, before)
        after = list(before)
    else:
        def replay(name):
            return choices._refined(name) if "|" in name else choices.hits(name)

        base = replay(key)
        if list(base[choices.recent:]) != list(before):
            raise ValueError("Seria de control diferă de biletul calibrat.")
        test = _contest(choices, prefix, base, choices.recent, donors=donors)
        after = replay(test.selected)[choices.recent:].tolist()
        check = validation_result(test.evidence(), before, after)
    check.update(previous_series=list(before), selected_series=after)
    race = _contest(choices, proof, proof["selected_series"], donors=donors)
    proposed = race.selected
    selected = race.activate(check)
    promoted = selected != race.reference
    details = dict(proposed=proposed, promoted=promoted, validation=check,
                   donors=sorted(donors), candidates=race.attempted, eligible=race.eligible)
    result = dict(proof, dynamic_slips=details)
    if promoted:
        values = choices._refined(selected)
        if [int((values >= k).sum()) for k in (4, 5)] != race.evidence()["selected_hits"]:
            raise ValueError("Schimbul dinamic nu reproduce scorul pe variantele plătite.")
        result.update(race.evidence(), selected_series=values.tolist(), proposed=proposed,
                      reference_series=proof["selected_series"])
        result["chronological"] = dict(chrono, promoted=True, candidate=proposed,
                                       original_test=proof["validation"], original_candidate=chrono["candidate"],
                                       gained_five=check["after"][1] > check["before"][1])
    return result


def optimize_slips(choices, proof, validation_trials=None):
    """Search after the previous selector, with its own frozen prefix control."""
    check = proof.get("validation") or {}
    if not proof.get("hybrid") or not check.get("calibration"):
        return proof
    race = _contest(choices, proof, proof["selected_series"])
    earlier = check["calibration"]
    reference = earlier["selected"]

    def series(key):
        if key in (validation_trials or {}):
            return np.asarray(validation_trials[key][0])
        return choices._refined(key) if "|" in key else choices.hits(key)

    original = series(reference)
    test = _contest(choices, earlier, original, choices.recent)
    before = original[choices.recent:]
    after = series(test.selected)[choices.recent:]
    validation = validation_result(test.evidence(), before, after)
    validation.update(previous_series=before.tolist(), selected_series=after.tolist())
    proposed = race.selected
    selected = race.activate(validation)
    new = proof["selected_series"] if selected == race.reference else series(selected).tolist()
    result = race.evidence()
    if [sum(v >= k for v in new) for k in (4, 5)] != result["selected_hits"]:
        raise ValueError("Scorul estimat diferă de cel reconstruit pe bilete întregi.")
    result.update(reference_series=proof["selected_series"], selected_series=new, proposed=proposed,
                  previous_validation=check, discovery=proof["discovery"], hybrid=proof["hybrid"],
                  slip_exchange=True)
    return result
