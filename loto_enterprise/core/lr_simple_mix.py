"""Recombine complete slips. Reuse cumulative row grades, never future rankings."""
import numpy as np

from loto_enterprise.core.lr_dual_hits import hit_counts, hit_order


def decode_mix(key):
    pair, cut = key.rsplit("@", 1)
    primary, secondary = pair.split("+")
    return primary, secondary, int(cut)


def candidate_cuts(n, zones):
    """Keep 7/8, 3/4 or half of the primary plan, rounded down to complete slips."""
    return tuple(dict.fromkeys(k for d in (8, 4, 2) if (k := (n * (d - 1) // (d * zones)) * zones)))


def encode_rows(rows):
    # Sorted zones of a fixed width in one game. Six bits per ball, at most 36 bits.
    labels = np.asarray(rows, dtype=np.int64)
    return labels @ (1 << (6 * np.arange(labels.shape[1])))


def mixed_rows(first, second, cut):
    """Avoid paying twice for one row, preserving the original slip boundaries."""
    if not set(first[:cut]).isdisjoint(second):
        return first
    return first[:cut] + second


def splice_rows(original, alternate, start, end):
    """Replace a whole block. On a cross-block collision keep the original."""
    if not set(original[:start] + original[end:]).isdisjoint(alternate[start:end]):
        return original
    return original[:start] + alternate[start:end] + original[end:]


def decode_block(key):
    bounds, other, original = key.split("|", 2)
    start, end = map(int, bounds.split("-"))
    return start, end, other, original


def blocks(n, zones):
    """Fixed fractions of complete physical slips, irrespective of past draws."""
    total = n // zones
    if total < 8:
        return ()
    return tuple((zones * (total * i // d), zones * (total * (i+1) // d))
                 for d in (4, 8, 16) if d <= total for i in range(d))


class SlipReplays:
    """Row prefixes for the same dates. Entries are independent of the target budget."""

    def __init__(self, zones):
        self.zones = zones
        self._data = {}
        self._row_hits = {}
        self._collisions = {}
        self._shared = None

    def add(self, name, codes, hits, prizes, extra):
        # Track the draw as part of the row identity. The same row on two
        # different dates is never a reason to reject a combination.
        ids = codes + (np.arange(len(codes), dtype=np.int64) << 36)[:, None]
        self._row_hits[name] = hits
        # Adding a new method cannot alter overlaps between existing methods.
        if name in self._data:
            self._collisions = {k: v for k, v in self._collisions.items() if name not in k}
        self._shared = None
        self._data[name] = (
            ids, np.maximum.accumulate(hits, axis=1),
            prizes.cumsum(axis=1, dtype=np.uint16),
            (hits >= 4).cumsum(axis=1, dtype=np.uint16),
            np.logical_or.accumulate(extra, axis=1),
            np.logical_or.accumulate(extra & (hits > 0), axis=1),
        )

    def _index_shared(self):
        """Keep only rows that also occur in another method on the same day."""
        matrices = [v[0] for v in self._data.values()]
        positions = np.cumsum([0] + [a.shape[1] for a in matrices])
        # Limit the temporary sort to a batch of days, including long histories.
        batch = max(1, 500_000 // positions[-1])
        shared = {k: [] for k in self._data}
        for start in range(0, len(matrices[0]), batch):
            ids = np.concatenate([a[start:start + batch] for a in matrices], axis=1)
            order = np.argsort(ids, axis=1)
            sorted_ids = np.take_along_axis(ids, order, axis=1)
            day, col = np.nonzero(sorted_ids[:, 1:] == sorted_ids[:, :-1])
            repeated = np.zeros_like(ids, dtype=bool)
            repeated[day, order[day, col]] = True
            repeated[day, order[day, col + 1]] = True
            for key, a, b in zip(self._data, positions, positions[1:]):
                slots = np.flatnonzero(repeated[:, a:b]) + start * (b - a)
                shared[key].append(slots)
        indexed = {}
        for key, chunks in shared.items():
            slots = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.intp)
            ids = self._data[key][0].ravel()[slots]
            # Feed two sorted runs to intersect1d's stable merge per pair.
            order = np.argsort(ids)
            indexed[key] = ids[order], slots[order]
        self._shared = indexed

    def _overlap(self, a, b):
        if a == b:
            ids = self._data[a][0]
            day, col = np.divmod(np.arange(ids.size), ids.shape[1])
            return day, col, col
        if (a, b) not in self._collisions:
            if self._shared is None:
                self._index_shared()
            ids_a, slots_a = self._shared[a]
            ids_b, slots_b = self._shared[b]
            _, left, right = np.intersect1d(ids_a, ids_b, assume_unique=True, return_indices=True)
            day, col = np.divmod(slots_a[left], self._data[a][0].shape[1])
            other = slots_b[right] % self._data[b][0].shape[1]
            # Positions are small, even for long histories. Keep both
            # orientations backed by the same three compact arrays.
            if max(self._data[a][0].shape + self._data[b][0].shape) <= np.iinfo(np.int16).max:
                day, col, other = (x.astype(np.int16) for x in (day, col, other))
            self._collisions[a, b] = day, col, other
            self._collisions[b, a] = day, other, col
        return self._collisions[a, b]

    def control_series(self, n, cut, methods, *, samples=None, extra=None):
        """Calibrate the lead on the first block alone, then freeze it for the second."""
        plain = {k: v[1][:, n - 1] for k, v in self._data.items()}
        lead = primary_for({k: hit_counts(a[:cut]) for k, a in plain.items()}, methods)
        plain.update(extra or {})
        result = {k: (k.split("/")[0] != "transversal" and k.split("/")[1] in methods, False, a)
                  for k, a in plain.items()}
        self.compare(n, lead, samples=samples, series=result)
        return lead, result

    def _mix_values(self, n, first, second, cut, *, full):
        a, b = self._data[first], self._data[second]
        day, left, right = self._overlap(first, second)
        conflicts = day[(left < cut) & (right < n - cut)]
        values = []
        for i, combine in enumerate((np.maximum, np.add, np.add, np.logical_or, np.logical_or), 1):
            merged = combine(a[i][:, cut - 1], b[i][:, n - cut - 1])
            merged[conflicts] = a[i][conflicts, n - 1]
            values.append(merged)
            if not full:
                break
        return values

    def compare(self, n, anchor, *, samples=None, series=None):
        results = {}
        full = series is None or samples is not None
        for cut in candidate_cuts(n, self.zones):
            for other in self._data:
                if other == anchor:
                    continue
                merged = self._mix_values(n, anchor, other, cut, full=full)
                key = f"{anchor}+{other}@{cut}"
                if series is not None:
                    series[key] = (False, False, merged[0])
                    if not full:
                        continue
                best, wins, fours, joker, attached = merged
                results[key] = {**{f"ticket_{k}plus": int(np.count_nonzero(best >= k)) for k in (3, 4, 5, 6)},
                                "variants_4plus": int(fours.sum()), "paid_winning_variants": int(wins.sum()),
                                "any_prize_hits": int(np.count_nonzero(wins)), "joker_hits": int(joker.sum()),
                                "ticket_joker_hits": int(attached.sum())}
                if samples is not None:
                    samples[key] = dict(max_hits=best.tolist(), prizes=wins.tolist(), variants4=fours.tolist())
        return results

    def replay(self, n, key, *, score=False):
        """Reconstruct any prefix mix or single ranking under the same uniqueness rule."""
        if "+" not in key:
            a = self._data[key]
            values = [v[:, n - 1] for v in a[1:]]
        else:
            values = self._mix_values(n, *decode_mix(key), full=score)
        if not score:
            return values[0]
        best, wins, fours, joker, attached = values
        return dict(hit_counts(best), variants_4plus=int(fours.sum()), paid_winning_variants=int(wins.sum()),
                    any_prize_hits=int(np.count_nonzero(wins)), joker_hits=int(joker.sum()),
                    ticket_joker_hits=int(attached.sum()))

    def blocks_for(self, n, anchor, stop=None):
        """Grade entire replacement blocks using only rows from the same date."""
        bounds = blocks(n, self.zones)
        if not bounds:
            return

        first, second, cut = decode_mix(anchor) if "+" in anchor else (anchor, None, n)
        scores = self._row_hits[first][:stop, :n]
        # The primary contributes all n rows on dates where a mix would
        # duplicate a row. Else the secondary starts at offset cut.
        prefix = np.full(len(self._row_hits[first]), cut)
        if second is not None:
            day, left, right = self._overlap(first, second)
            prefix[day[(left < cut) & (right < n - cut)]] = n
            valid = prefix[:stop] == cut
            scores = scores.copy()
            scores[valid, cut:] = self._row_hits[second][:stop, :n-cut][valid]

        def matches(other):
            # A row at the same position can never collide outside a block.
            if first == other:
                days = left = right = np.empty(0, dtype=np.intp)
            else:
                d, a, b = self._overlap(first, other)
                use = (d < len(scores)) & (a < prefix[d]) & (b < n)
                days, left, right = d[use], a[use], b[use]
            if second is None:
                return days, left, right
            d, a, b = self._overlap(second, other)
            use = (d < len(scores)) & (a < n - prefix[d]) & (b < n)
            return (np.concatenate((days, d[use])), np.concatenate((left, a[use] + cut)),
                    np.concatenate((right, b[use])))

        peak = scores.max(axis=1)
        keep = {(a,b): np.maximum(scores[:, :a].max(axis=1, initial=0),
                                  scores[:, b:].max(axis=1, initial=0)) for a,b in bounds}
        for other in self._data:
            grades = self._row_hits[other][:stop]
            day, left, right = matches(other)
            for a,b in bounds:
                conflict = day[(right >= a) & (right < b) & ((left < a) | (left >= b))]
                values = np.maximum(keep[a,b], grades[:, a:b].max(axis=1))
                values[conflict] = peak[conflict]
                yield f"{a}-{b}|{other}|{anchor}", values

    def _mix_peaks(self, n, first, other, cuts, stop):
        """For each day a duplicate invalidates exactly cuts in (left, n - right)."""
        a, b = self._data[first][1][:stop], self._data[other][1][:stop]
        peaks = np.maximum(a[:, cuts - 1].T, b[:, n - cuts - 1].T)
        return self._resolve_conflicts(n, first, other, cuts, peaks, a[:, n - 1])

    def _resolve_conflicts(self, n, first, other, cuts, peaks, fallback):
        day, left, right = self._overlap(first, other)
        # Overlap rows are ordered by date, then by the encoded combination.
        if day.size and day[-1] >= len(fallback):
            end = np.searchsorted(day, len(fallback))
            day, left, right = day[:end], left[:end], right[:end]
        if not day.size:
            return peaks
        start = np.searchsorted(cuts, left, side="right")
        end = np.searchsorted(cuts, n - right)
        active = start < end
        if np.any(active):
            # Compress sparse collisions. Dense overlaps are cheaper to handle
            # in place without materializing every affected (day, cut) pair.
            index = day[active]
            if len(index) < len(fallback) // 2:
                dates, index = np.unique(index, return_inverse=True)
            else:
                dates = None
            size = len(fallback) if dates is None else len(dates)
            counts = np.zeros((size, len(cuts) + 1), dtype=np.int32)
            np.add.at(counts, (index, start[active]), 1)
            np.add.at(counts, (index, end[active]), -1)
            np.cumsum(counts, axis=1, dtype=counts.dtype, out=counts)
            if dates is None:
                np.copyto(peaks, fallback, where=counts[:, :-1].T > 0)
            else:
                d, j = np.nonzero(counts[:, :-1] > 0)
                peaks[j, dates[d]] = fallback[dates[d]]
        return peaks

    def single_slips(self, n, anchor, peak, replay, *, include=None):
        """Exchange one fixed whole slip on every date, including the next draw.

        A strictly better 5+ score requires a 5+ on a date the anchor missed.
        This necessary condition prunes placements before reconstructing rows.
        The identity check is per date and ignores the outgoing slip.
        """
        width = self.zones
        limit = n // width * width
        if n <= width:
            return
        size = len(peak)
        proposals = []
        for other, grades in self._row_hits.items():
            if include is not None and other not in include:
                continue
            cols = np.nonzero((grades[:size, :limit] >= 5) & (peak[:, None] < 5))[1]
            for a in np.unique(cols // width * width):
                proposals.append((other, int(a)))
        if not proposals:
            return
        codes, scores = replay()
        if not np.array_equal(scores.max(axis=1), peak):
            raise ValueError("Rezultatul pachetului de bază nu se reproduce pe fiecare extragere.")
        ids = codes + (np.arange(size, dtype=np.int64) << 36)[:, None]
        order = np.argsort(ids, axis=1)
        lookup = np.take_along_axis(ids, order, axis=1).ravel()
        positions = order.ravel()
        before = np.maximum.accumulate(scores, axis=1)
        after = np.maximum.accumulate(scores[:, ::-1], axis=1)[:, ::-1]
        previous = np.count_nonzero(peak >= 5)
        for other, a in proposals:
            b = a + width
            alt = self._data[other][0][:size, a:b]
            slot = np.searchsorted(lookup, alt).clip(max=lookup.size - 1)
            where = positions[slot]
            conflict = ((lookup[slot] == alt) & ((where < a) | (where >= b))).any(axis=1)
            hit = self._row_hits[other][:size, a:b].max(axis=1)
            if a:
                hit = np.maximum(hit, before[:, a - 1])
            if b < n:
                hit = np.maximum(hit, after[:, b])
            hit[conflict] = peak[conflict]
            if np.count_nonzero(hit >= 5) > previous:
                yield f"{a}-{b}|{other}|{anchor}", hit

    def paid_pairs(self, n, floor, stop=None, *, include=None):
        """All ordered stable pairs and complete cuts, filtered by both total floors."""
        cuts = np.arange(self.zones, n, self.zones, dtype=np.intp)
        # Even with fallback, no pair can hit on a date missed by both
        # complete plans. Check this upper bound before touching collisions.
        def masks(best):
            return tuple(int.from_bytes(np.packbits(best >= k)) for k in (4, 5))

        full = {k: v[1][:stop, n - 1] for k, v in self._data.items()}
        bounds = {k: masks(v) for k, v in full.items()}
        tails = {}
        for first in self._data:
            if include is None or first in include:
                yield first, full[first]
            if not cuts.size:
                continue
            head = self._data[first][1][:stop, cuts - 1].T
            four, five = bounds[first]
            for second in self._data:
                if first == second or (include is not None and first not in include and second not in include):
                    continue
                other4, other5 = bounds[second]
                if (five | other5).bit_count() < floor[1] or (four | other4).bit_count() < floor[0]:
                    continue
                if second not in tails:
                    tails[second] = self._data[second][1][:stop, n - cuts - 1].T
                peaks = np.maximum(head, tails[second])
                self._resolve_conflicts(n, first, second, cuts, peaks, full[first])
                keep = np.count_nonzero(peaks >= 5, axis=1) >= floor[1]
                keep &= np.count_nonzero(peaks >= 4, axis=1) >= floor[0]
                for j in np.flatnonzero(keep):
                    yield f"{first}+{second}@{cuts[j]}", peaks[j]

    def challenge(self, n, methods, stop=None, *, exhaustive=False):
        """Select leaders on the calibration prefix only and vary whole-slip boundaries."""
        plain = {k: v[1][:stop, n - 1] for k, v in self._data.items()}
        yield from plain.items()
        if n <= self.zones:
            return
        stats = {k: hit_counts(values) for k, values in plain.items()}
        scores = {k: hit_order(v) for k, v in stats.items()}
        leads = [primary_for(stats, methods)]
        for layout in ("balanced", "focused", "transversal"):
            group = [k for k in scores if k.startswith(layout + "/")]
            if group:
                leads.append(max(group, key=scores.get))
        leads.append(max(scores, key=lambda k: (scores[k][1], scores[k][0])))
        cuts = range(self.zones, n, self.zones) if exhaustive else whole_cuts(n, self.zones)
        cuts = np.asarray(cuts, dtype=np.intp)
        for first in dict.fromkeys(leads):
            for other in plain:
                if first == other:
                    continue
                peaks = self._mix_peaks(n, first, other, cuts, stop)
                for cut, values in zip(cuts, peaks):
                    yield f"{first}+{other}@{cut}", values


def whole_cuts(n, zones):
    """Cover both tails as well as the interior. Round to complete physical tickets."""
    slips = (n - 1) // zones
    if slips <= 16:
        return tuple(range(zones, n, zones))
    return tuple(sorted({zones, slips * zones, *candidate_cuts(n, zones),
                         *(zones * (n * i // (16 * zones)) for i in range(1, 16))}))


def primary_for(scores, methods):
    """Choose from the two original prefix-stable layouts on the calibration dates only."""
    candidates = (key for key in scores if "+" not in key and key.split("/")[0] in ("balanced", "focused")
                  and key.split("/")[1] in methods)
    return max(candidates, key=lambda k: hit_order(scores[k]))
