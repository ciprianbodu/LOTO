"""Official unit prizes for historical variants; UI callbacks never perform I/O."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
import logging
import math
import threading
import time
from urllib.parse import urlsplit


logger = logging.getLogger("app_nicegui")
_BUSY_WAIT_SECONDS = 25.0
_BUSY_RETRY_SECONDS = 2.0

_GAMES = {
    "6/49": "loto_6_49",
    "loto_6_49": "loto_6_49",
    "5/40": "loto_5_40",
    "loto_5_40": "loto_5_40",
    "joker": "joker",
}


def _date(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value or "").split("T")[0].split(" ")[0]
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            pass
    return None


def _request(row: dict):
    when = _date(row.get("label"))
    try:
        source_numbers = tuple(row.get("drawn") or ())
        if any(
            isinstance(n, bool) or not math.isfinite(float(n))
            or not float(n).is_integer()
            for n in source_numbers
        ):
            return None
        numbers = tuple(sorted(int(n) for n in source_numbers))
        raw_variant = tuple(int(n) for n in row.get("best_variant_raw") or ())
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        when is None or len(numbers) not in {5, 6}
        or len(set(numbers)) != len(numbers) or not row.get("best_variant")
    ):
        return None
    # A true hit identifies the actual Joker. A false flag does not tell us
    # which of the other nineteen balls was drawn, so matching must stay unique.
    joker = (
        raw_variant[-1]
        if len(raw_variant) == 6 and row.get("best_variant_joker_hit") is True
        else None
    )
    return when.isoformat(), numbers, joker


@dataclass(frozen=True)
class PrizeView:
    state: str = "pending"
    draw: object | None = None


@dataclass(frozen=True)
class HitPrizeText:
    text: str
    source_url: str = ""
    detail: str = ""
    # None means the amount cannot be added to a RON total.
    amount_bani: int | None = None


def _official_url(value) -> str:
    try:
        parsed = urlsplit(str(value or ""))
        port = parsed.port
    except ValueError:
        return ""
    if (
        parsed.scheme == "https"
        and parsed.hostname in {"loto.ro", "www.loto.ro"}
        and parsed.username is None
        and parsed.password is None
        and port in {None, 443}
    ):
        return str(value)
    return ""


def _money_number(bani: int) -> str:
    whole, cents = divmod(int(bani), 100)
    return f"{whole:,}".replace(",", ".") + f",{cents:02d}"


def hit_prize_text(game: str, row: dict, view: PrizeView) -> HitPrizeText:
    """Label for the displayed actual variant, never for the pool or an aggregate."""
    base = f"{int(row.get('best_ticket') or 0)} numere"
    canonical = _GAMES.get(str(game).strip().casefold())
    if canonical is None:
        return HitPrizeText(base)
    request = _request(row)
    if request is None:
        return HitPrizeText(base + " (premiu indisponibil: context incomplet)")
    if view.state in {"pending", "busy"}:
        return HitPrizeText(base + " (premiu oficial în curs de încărcare)")
    draw = view.draw
    if draw is None:
        return HitPrizeText(base + " (premiu oficial indisponibil)")
    # A stale result from another history or a same-day supplementary draw
    # must never acquire the current variant's cash label.
    try:
        identity_ok = (
            _GAMES.get(str(draw.game).strip().casefold()) == canonical
            and _date(draw.draw_date) == _date(row.get("label"))
            and set(int(n) for n in draw.numbers) == set(request[1])
            and (request[2] is None or draw.joker == request[2])
        )
    except (AttributeError, TypeError, ValueError):
        identity_ok = False
    if not identity_ok:
        return HitPrizeText(base + " (premiu oficial indisponibil)")

    from loto_enterprise.core.prize_categories import resolve_variant_category

    match = resolve_variant_category(
        game,
        row.get("best_variant_raw") or row.get("best_variant"),
        draw.numbers,
        official_joker=draw.joker,
        joker_hit=row.get("best_variant_joker_hit"),
        draw_date=draw.draw_date,
        available_categories=draw.categories,
        draw_order_known=getattr(draw, "order_known", True),
    )
    if match.category is None or match.main_hits != int(row.get("best_ticket") or 0):
        suffix = {
            "ambiguous_category": "categoria I/II neconfirmată",
            "missing_joker": "categoria Joker neconfirmată",
            "no_prize": "fără categorie de premiu",
        }.get(match.status, "categoria de premiu neconfirmată")
        return HitPrizeText(base + f" ({suffix})")
    category = next(
        (c for c in draw.categories if c.category == match.category), None
    )
    if category is None:
        return HitPrizeText(base + " (premiu oficial indisponibil)")
    source = _official_url(draw.source_url)
    category_text = f"cat. {match.category}"
    detail = (
        f"Loteria Română · {_date(draw.draw_date).strftime('%d-%m-%Y')} · "
        f"{category_text}. Valoarea publicată pentru o variantă câștigătoare."
        f" În pagina sursă, selectați luna {_date(draw.draw_date).strftime('%m/%Y')}."
    )
    if category.winners == 0:
        return HitPrizeText(
            base + f" ({category_text} — report)",
            source,
            detail + " Nu s-a plătit un câștig la această categorie.",
        )
    if category.amount_bani is None or category.amount_bani < 0:
        return HitPrizeText(base + f" ({category_text} — valoare indisponibilă)")
    amount = _money_number(category.amount_bani)
    currency = str(getattr(draw, "currency", "lei") or "lei").strip()
    if _date(draw.draw_date) < date(2005, 7, 1) and currency.casefold() == "lei":
        amount += ", valoare istorică publicată"
        detail += (
            " Unitatea monetară istorică nu este confirmată de sursă; "
            "suma nu este convertită în lei actuali."
        )
    else:
        amount += " " + currency
    return HitPrizeText(
        base + f" ({category_text} — {amount})", source, detail
    )


class PrizeHistoryLookup:
    """Bounded per-panel work queue; only its worker touches SQLite and HTTP.

    Call ``request`` only for currently displayed table pages. Each draw is
    attempted once per panel; the shared SQLite cache owns retry/refresh TTLs.
    ``view`` and ``version`` only read this object's in-memory snapshots.
    """

    def __init__(self, game: str, *, cache_factory=None):
        self.game = _GAMES.get(str(game).strip().casefold())
        self._cache_factory = cache_factory
        self._lock = threading.Lock()
        self._pending: dict = {}
        self._active: set = set()
        self._views: dict = {}
        self._retry_at: dict = {}
        self._running = False
        self._closed = False
        self._version = 0
        self._thread = None
        self._stop = threading.Event()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _key(self, row):
        return _request(row)

    def view(self, row: dict) -> PrizeView:
        key = self._key(row)
        if key is None:
            return PrizeView("missing_context")
        with self._lock:
            return self._views.get(key, PrizeView())

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._running and not self._closed

    @property
    def retry_due(self) -> bool:
        """Memory-only signal to schedule a bounded retry of a foreign lease."""
        with self._lock:
            return any(at <= time.monotonic() for at in self._retry_at.values())

    def request(self, rows, *, retry_missing=False) -> None:
        if self.game is None:
            return
        with self._lock:
            if self._closed:
                return
            for row in rows:
                key = self._key(row)
                busy_due = (
                    key in self._retry_at and self._retry_at[key] <= time.monotonic()
                )
                if (
                    (retry_missing or busy_due) and key in self._views
                    and self._views[key].draw is None
                ):
                    del self._views[key]
                    self._retry_at.pop(key, None)
                    self._version += 1
                if (
                    key is not None and key not in self._views
                    and key not in self._active
                ):
                    self._pending[key] = retry_missing or self._pending.get(key, False)
            if not self._pending or self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._loop, name="official-prize-history", daemon=True
            )
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._closed = True
            self._pending.clear()
            self._active.clear()

    def wait_idle(self, timeout=10) -> None:
        """Join only for offline tests; never called by UI callbacks."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _publish(self, keys, draws) -> None:
        with self._lock:
            for key, draw in zip(keys, draws):
                self._views[key] = PrizeView(
                    "ready" if draw is not None else "missing", draw
                )
                self._retry_at.pop(key, None)
                self._active.discard(key)
            self._version += 1

    def _month_draws(self, cache, year, month, keys, force):
        status = cache.ensure_month(
            self.game, year, month, **({"force": True} if force else {})
        )
        deadline = time.monotonic() + _BUSY_WAIT_SECONDS
        while getattr(status, "status", None) == "busy":
            found = cache.get_draws(self.game, keys)
            if all(draw is not None for draw in found):
                return found
            if self._stop.wait(0.25) or time.monotonic() >= deadline:
                return None
            # force is only for the initial explicit retry, never for polling
            # another process's live lease.
            status = cache.ensure_month(self.game, year, month)
        return cache.get_draws(self.game, keys)

    def _publish_busy(self, keys):
        with self._lock:
            for key in keys:
                self._views[key] = PrizeView("busy")
                self._retry_at[key] = time.monotonic() + _BUSY_RETRY_SECONDS
                self._active.discard(key)
            self._version += 1

    def _loop(self) -> None:
        try:
            if self._cache_factory is None:
                from loto_enterprise.core.official_prizes import PrizeCache

                cache = PrizeCache()
            else:
                cache = self._cache_factory()
            while True:
                with self._lock:
                    if self._closed or not self._pending:
                        self._running = False
                        return
                    force = dict(self._pending)
                    keys = list(force)
                    self._pending.clear()
                    self._active.update(keys)
                try:
                    cached = cache.get_draws(self.game, keys)
                    hits = [
                        (key, draw) for key, draw in zip(keys, cached)
                        if draw is not None
                    ]
                    if hits:
                        self._publish(
                            [key for key, _ in hits], [draw for _, draw in hits]
                        )
                    months: dict = {}
                    for key, draw in zip(keys, cached):
                        if draw is None:
                            when = _date(key[0])
                            months.setdefault((when.year, when.month), []).append(key)
                    for (year, month), missing in sorted(months.items(), reverse=True):
                        with self._lock:
                            if self._closed:
                                self._active.clear()
                                self._running = False
                                return
                        found = self._month_draws(
                            cache, year, month, missing,
                            any(force[key] for key in missing),
                        )
                        if found is None:
                            self._publish_busy(missing)
                        else:
                            self._publish(missing, found)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[PREMII] Arhiva oficială indisponibilă: %s", exc)
                    with self._lock:
                        outstanding = [key for key in keys if key in self._active]
                    self._publish(outstanding, [None] * len(outstanding))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[PREMII] Cache-ul oficial indisponibil: %s", exc)
            with self._lock:
                keys = list(self._pending) + list(self._active)
                self._pending.clear()
                self._active.clear()
                self._views.update((key, PrizeView("missing")) for key in keys)
                self._version += 1
                self._running = False



def _pool_request(row: dict):
    """Identifică extragerea, fără să ceară sau să inventeze o variantă."""
    when = _date(row.get("label"))
    try:
        values = tuple(row.get("drawn") or ())
        if any(isinstance(n, bool) or not math.isfinite(float(n)) or not float(n).is_integer() for n in values):
            return None
        numbers = tuple(sorted(int(n) for n in values))
    except (TypeError, ValueError, OverflowError):
        return None
    if when is None or len(numbers) not in {5, 6} or len(set(numbers)) != len(numbers):
        return None
    # Bila extrasă poate fi dedusă sigur numai când bila aleasă este cunoscută
    # și indicatorul confirmă că a coincis. În rest cerem potrivire unică.
    raw = row.get("best_variant_raw") or ()
    try:
        chosen = int(raw[-1]) if len(raw) == 6 and row.get("best_variant_joker_hit") is True else None
        if chosen is not None and not 1 <= chosen <= 20:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return when.isoformat(), numbers, chosen


class PoolPrizeHistoryLookup(PrizeHistoryLookup):
    """Premiile extragerii, independente de o variantă jucată."""
    def _key(self, row):
        return _pool_request(row)


def _walk_forward_request(game, row):
    """Keep the original sixth ball and the actual Joker in the cache query."""
    from loto_enterprise.core.pool_prize import _GEOMETRY, _number, _numbers

    canonical = _GAMES.get(str(game).strip().casefold())
    when = _date(row.get("date"))
    if not when or canonical not in _GEOMETRY:
        return None
    _, length, maximum = _GEOMETRY[canonical]
    try:
        numbers = _numbers(row.get("numbers"), length, maximum)
        joker = None
        if canonical == "joker":
            joker = _number(row.get("joker_drawn"))
            if not 1 <= joker <= 20:
                return None
    except (TypeError, ValueError, OverflowError):
        return None
    return when.isoformat(), numbers, joker


class WalkForwardPrizeHistoryLookup(PrizeHistoryLookup):
    """Fetch official values only when the simulated paid portfolio has winners."""

    def _key(self, row):
        if row.get("error") or not row.get("prize_counts"):
            return None
        return _walk_forward_request(self.game, row)


def walk_forward_prize_text(game: str, row: dict, view: PrizeView, *,
                            pending_text: str = "Se încarcă premiile oficiale") -> HitPrizeText:
    """Gross historical value of every winning paid entry across all LR zones."""
    from loto_enterprise.core.generated_prize import prize_for_category_counts

    if row.get("error"):
        return HitPrizeText("Neevaluabil")
    counts = row.get("prize_counts")
    if not isinstance(counts, dict) or any(type(n) is not int or n <= 0 for n in counts.values()):
        return HitPrizeText("Categorii de premiu neconfirmate")
    wins = sum(counts.values())
    paid = row.get("paid_variants", wins)
    if (row.get("winning_variants", wins) != wins or row.get("any_prize", bool(wins)) != bool(wins)
            or type(paid) is not int or wins > paid):
        return HitPrizeText("Categorii de premiu neconfirmate")
    if not wins:
        return HitPrizeText("0,00 lei", detail="Nicio variantă a portofoliului simulat nu a atins o categorie de premiu.",
                            amount_bani=0)
    canonical = _GAMES.get(str(game).strip().casefold())
    request = _walk_forward_request(canonical, row)
    if request is None:
        return HitPrizeText("Extragere neconfirmată")
    if view.state in {"pending", "busy"}:
        return HitPrizeText(pending_text)
    draw = view.draw
    when, numbers, joker = request
    if (draw is None or canonical != _GAMES.get(str(draw.game).casefold())
            or _date(when) != _date(draw.draw_date) or set(draw.numbers) != set(numbers)
            or draw.joker != joker):
        return HitPrizeText("Premiu oficial indisponibil")
    if any(row.get(field) is not None and row[field] != getattr(draw, field, None)
           for field in ("supplementary", "official_id", "draw_order")):
        return HitPrizeText("Identitatea extragerii nu este confirmată")
    if canonical == "loto_5_40" and ({"I", "II"} & counts.keys()) and (
        not draw.order_known or draw.numbers[-1] != numbers[-1]
    ):
        return HitPrizeText("Categoria I/II neconfirmată", _official_url(draw.source_url),
                            "Poziția bilei a șasea din validare nu este confirmată de arhiva oficială.")
    result = prize_for_category_counts(canonical, counts, draw)
    return _historical_amount_text(result, draw, _date(when), "Portofoliul simulat din ziua extragerii. ")


def history_played_system(game: str, row: dict) -> dict:
    """Keep the persisted official code; old rows reconstruct the cheapest code.

    Select the code by size/code only, before inspecting the draw. Only the
    displayed representative is chosen afterwards. Exact compact LR groups
    are built lazily when official prizes arrive, keeping the history compact.
    """
    from covering.lr_schemes import best_variant, lr_schemes

    result = dict(row)
    label = {"loto_6_49": "6/49", "loto_5_40": "5/40"}.get(game, game)
    result["system_label"] = "Sistem complet virtual" if row.get("virtual_full_system") else "Variante simulate"
    if row.get("lr_reference_only"):
        result.pop("lr_scheme_code", None)
        return result
    if str(row.get("country") or "RO").upper() != "RO":
        return result
    code = row.get("lr_scheme_code")
    if code is not None:
        result["system_label"] = f"Schemă redusă LR · Cod {code}"
    if result.get("history_system_issue"):
        return result
    from loto_enterprise.core.pool_prize import _GEOMETRY, _numbers

    geometry = _GEOMETRY.get(_GAMES.get(label))
    if geometry is None:
        if code is not None:
            result["history_system_issue"] = f"joc necunoscut pentru codul LR: {game}"
        return result
    _, draw_count, maximum = geometry
    try:
        pool = sorted(_numbers(row.get("pool_numbers"), None, maximum))
        drawn = _numbers(row.get("drawn"), draw_count, maximum)
    except (TypeError, ValueError) as exc:
        if code is not None:
            result["history_system_issue"] = f"pool sau extragere incompatibilă cu codul LR: {exc}"
        return result
    if code is not None:
        from covering.lr_selection import resolve_lr_scheme, lr_scheme_signature
        try:
            scheme = resolve_lr_scheme(label, code, len(pool))
            signature = row.get("lr_catalog_signature")
            if signature is not None and signature != lr_scheme_signature(label, code, len(pool)):
                raise ValueError("desfășurarea oficială LR s-a schimbat față de istoricul păstrat")
        except ValueError as exc:
            result["history_system_issue"] = str(exc)
            return result
    else:
        schemes = lr_schemes(label, len(pool))
        if not schemes:
            return result
        scheme = min(schemes, key=lambda s: (s.size, s.code))
    expected = row.get("expected_variant_count")
    if code is not None and expected is not None and expected != scheme.size:
        result["history_system_issue"] = "numărul variantelor păstrate nu corespunde codului LR"
        return result
    example, hits = best_variant(scheme, pool, drawn)
    if label == "joker":
        raw = row.get("best_variant_raw") or []
        chosen = row.get("chosen_joker")
        if chosen is None and len(raw) == 6:
            chosen = raw[-1]
        try:
            if isinstance(chosen, bool) or int(chosen) != float(chosen) or not 1 <= int(chosen) <= 20:
                raise ValueError("invalid Joker")
            example.append(int(chosen))
        except (TypeError, ValueError, OverflowError):
            result["history_system_issue"] = "bila Joker jucată nu este păstrată în istoric"
    inferred = code is None or row.get("lr_scheme_inferred") is True
    result.update(
        lr_scheme_code=scheme.code, lr_scheme_game=label,
        system_label=f"Schemă redusă LR · {scheme.label}" + (" (dedus din pool)" if inferred else ""),
        lr_scheme_inferred=inferred,
        expected_variant_count=scheme.size, generated_variants=[],
        variant_prize_groups=None, virtual_full_system=False,
        best_variant_raw=example, best_ticket=hits,
    )
    return result


def _history_lr_scheme(row):
    from covering.lr_schemes import lr_schemes
    pool = row.get("pool_numbers") or []
    scheme = next((s for s in lr_schemes(row["lr_scheme_game"], len(set(pool)))
                   if s.code == row["lr_scheme_code"]), None)
    if scheme is None or scheme.size != row.get("expected_variant_count"):
        raise ValueError("schema redusă nu mai corespunde istoricului afișat")
    return scheme, pool


def _history_lr_joker(row):
    if row["lr_scheme_game"] != "joker":
        return None
    raw = row.get("best_variant_raw") or []
    if len(raw) != 6:
        raise ValueError("bila Joker jucată nu este păstrată în istoric")
    # Keep the original value; the prize validator must reject an invalid ball.
    return raw[-1]


def _history_lr_variants(row):
    from covering.lr_schemes import scheme_tickets

    scheme, pool = _history_lr_scheme(row)
    variants = scheme_tickets(scheme, pool)
    if row["lr_scheme_game"] == "joker":
        chosen = _history_lr_joker(row)
        variants = [line + [chosen] for line in variants]
    return variants


def _history_lr_prize_groups(row):
    from covering.lr_schemes import scheme_prize_groups

    scheme, pool = _history_lr_scheme(row)
    return scheme_prize_groups(
        scheme, pool, row.get("drawn") or (), joker=_history_lr_joker(row)
    )


def _generated_variants_issue(row: dict) -> str | None:
    if row.get("history_system_issue"):
        return row["history_system_issue"]
    if row.get("lr_scheme_code") is not None:
        return None
    if row.get("virtual_full_system"):
        return "istoricul virtual nu conține variante generate"
    if row.get("variant_prize_groups") is None:
        variants = row.get("generated_variants") or []
        expected = row.get("expected_variant_count")
        if not variants or (expected is not None and expected != len(variants)):
            return "istoricul nu păstrează toate variantele; recalculează istoricul"
    return None


def pool_prize_text(game: str, row: dict, view: PrizeView) -> HitPrizeText:
    """Estimează premiile variantelor generate în simulare, la valorile publicate."""
    issue = _generated_variants_issue(row)
    if issue:
        return HitPrizeText("indisponibil: " + issue)
    request = _pool_request(row)
    if request is None or not row.get("pool_numbers"):
        return HitPrizeText("indisponibil: context incomplet")
    if view.state in {"pending", "busy"}:
        return HitPrizeText("se încarcă premiile oficiale")
    if view.draw is None:
        return HitPrizeText("premii oficiale indisponibile")
    from loto_enterprise.core.generated_prize import estimate_generated_prize
    try:
        if row.get("lr_scheme_code") is not None:
            # Group by the exact matched-number subset, not just hit count:
            # 5/40's first five drawn numbers and Joker categories stay distinct.
            if (_GAMES.get(str(game).strip().casefold()) == "loto_5_40"
                    and not getattr(view.draw, "order_known", False)):
                # Ambiguous first-five order stops at the first 5-hit ticket.
                # Preserve the old partial diagnostic counts and its row order.
                variants = _history_lr_variants(row)
                groups = None
            else:
                variants = []
                groups = _history_lr_prize_groups(row)
        else:
            variants = row.get("generated_variants") or []
            groups = row.get("variant_prize_groups")
    except (KeyError, TypeError, ValueError) as exc:
        return HitPrizeText("indisponibil: " + str(exc))
    result = estimate_generated_prize(game, variants, view.draw,
        target_numbers=row.get("drawn"), target_date=row.get("label"),
        expected_count=row.get("expected_variant_count"),
        variant_prize_groups=groups,
        virtual_full_system=bool(row.get("virtual_full_system")),
        joker_hit=row.get("best_variant_joker_hit"), pool_numbers=row.get("pool_numbers"))
    when = _date(row.get("label"))
    basis = (f"{row['system_label']}, reconstituită pe pool-ul de atunci. "
             if row.get("lr_scheme_code") is not None else "Variante generate în simulare, la premiile unitare publicate. ")
    return _historical_amount_text(result, view.draw, when, basis)


def _historical_amount_text(result, draw, when, basis):
    source = _official_url(getattr(draw, "source_url", ""))
    published = {str(c.category).strip().upper(): c for c in getattr(draw, "categories", ())}
    unit_currency = str(getattr(draw, "currency", "lei") or "lei").strip()
    breakdown = []
    for category, count in result.category_counts.items():
        entry = published.get(category)
        amount = getattr(entry, "amount_bani", None)
        value = (_money_number(amount) if isinstance(amount, int) and not isinstance(amount, bool)
                 and amount >= 0 and getattr(entry, "winners", 0) > 0 else "report/valoare nepublicată")
        historical_currency = (when < date(2005, 7, 1) and
                               unit_currency.casefold() == "lei")
        unit = (" (monedă istorică neconfirmată, fără conversie)" if historical_currency
                else f" {unit_currency}") if value != "report/valoare nepublicată" else ""
        count_text = f"{count:,}".replace(",", ".")
        breakdown.append(f"cat. {category}: {count_text} × {value}{unit}")
        if note := getattr(entry, "note", None):
            breakdown.append(str(note))
    detail = (basis + "; ".join(breakdown) + ". "
              "Valoarea reală s-ar putea modifica dacă ar exista și aceste variante câștigătoare. "
              f"Sursă: Loteria Română; selectați luna {when.strftime('%m/%Y')} în arhivă.")
    if result.status not in {"ready", "historical_currency"}:
        categories = ", ".join(result.missing_categories)
        suffix = f" (categorii {categories}: report sau valoare nepublicată)" if categories else ""
        return HitPrizeText("indisponibil: " + (result.reason or "premii incomplete") + suffix, source, detail)
    currency = f" {unit_currency}" if result.status == "ready" else " (monedă istorică neconfirmată, fără conversie)"
    amount = result.total_bani if result.status == "ready" and unit_currency.casefold() in {"lei", "ron"} else None
    return HitPrizeText(_money_number(result.total_bani) + currency, source, detail, amount)


class PoolPrizeBinding:
    """Actualizează în fundal numai pagina vizibilă a unui tabel de pool."""
    def __init__(self, game, table, rows, records, *, lookup=None):
        self.game, self.table, self.rows, self.records = game, table, rows, records
        self.active_rows = rows
        self.pagination = {"page": 1, "rowsPerPage": 15}
        self.lookup = lookup or PoolPrizeHistoryLookup(game)
        self.version = -1
        self._lr_prize_cache = {}

    def _prize(self, index, data, view):
        if data.get("lr_scheme_code") is None:
            self._lr_prize_cache.pop(index, None)
            return pool_prize_text(self.game, data, view)
        # LR histories have a compact, explicit context. Compare its values
        # before reusing a result: pool edits, Joker changes and replacement
        # official draws must never retain an earlier estimate. General wheels
        # keep their existing path instead of copying potentially huge lists.
        context = deepcopy({key: data.get(key) for key in (
            "label", "drawn", "pool_numbers", "best_variant_raw",
            "best_variant_joker_hit", "history_system_issue",
            "lr_scheme_code", "lr_scheme_game", "lr_catalog_signature", "system_label",
            "expected_variant_count", "virtual_full_system",
        )})
        cached = self._lr_prize_cache.get(index)
        if cached is not None and cached[0] == context and cached[1] == view:
            return cached[2]
        prize = pool_prize_text(self.game, data, view)
        self._lr_prize_cache[index] = (context, view, prize)
        return prize

    def _visible(self):
        try:
            page = max(1, int(self.pagination.get("page") or 1))
            size = max(0, int(self.pagination.get("rowsPerPage", 15)))
        except (ValueError, TypeError):
            page, size = 1, 15
        return self.active_rows[(page - 1) * size:page * size] if size else self.active_rows

    def request(self, *, retry_missing=False):
        visible = [self.records[r["_draw_index"]] for r in self._visible()]
        self.lookup.request([row for row in visible if not _generated_variants_issue(row)], retry_missing=retry_missing)

    def set_rows(self, rows):
        self.active_rows = rows
        self.pagination = {**self.pagination, "page": 1}
        self.request()

    def set_pagination(self, value):
        self.pagination = dict(value or {})
        self.request()

    def refresh(self):
        if getattr(self.table, "is_deleted", False) is True:
            self.lookup.close()
            return
        if self.lookup.retry_due:
            self.request()
        version = self.lookup.version
        if version == self.version:
            return
        self.version = version
        changed = False
        for row in self.rows:
            index = row["_draw_index"]
            data = self.records[index]
            prize = self._prize(index, data, self.lookup.view(data))
            fields = {"pool_prize": prize.text, "prize_source": prize.source_url, "prize_detail": prize.detail}
            if any(row.get(k) != v for k, v in fields.items()):
                row.update(fields)
                changed = True
        if changed:
            self.table.rows = self.active_rows
            self.table.update()
