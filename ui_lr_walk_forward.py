"""Validate the LR ticket selection and inspect its historical tickets by draw."""
import csv
import io
import json
import logging
from datetime import date, datetime

from nicegui import ui

from loto_enterprise.core.ro_text import lei_text
from covering.lr_budget import ANY_PRIZE, SINGLE_SCHEME_MODE
from covering.lr_refinement_status import refinement_complete
from covering.lr_pool_ranking import LR_MAX_CONSECUTIVE_RUN
from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.lr_ticket_experts import ONLINE_TICKET_EXPERTS
from lr_walk_forward_run import cancel_lr_walk_forward, lr_walk_forward_progress, lr_walk_forward_snapshot
from ui_lr_portfolio import lr_layout_label
from ui_lr_rebench import lr_selection_flags, lr_selection_note
from ui_shared import report_restricted_range
from ui_wfv_balance import balance_panel

logger = logging.getLogger(__name__)


def _date(raw):
    return date.fromisoformat(str(raw)[:10]).strftime("%d.%m.%Y") if raw else "—"


def _range_text(restricted, bounds):
    if bounds is None:
        return "Interval neconfirmat"
    if restricted is None:
        return "Bază aleasă automat"
    return f"Pool restrâns între {bounds[0]} și {bounds[1]}" if restricted else "Baza completă"


def _choices(settings, result=None):
    bounds = report_restricted_range(settings, result)
    mode = "Metoda inversă" if settings.get("inverse") else "Metoda normală"
    goal = "orice premiu" if settings.get("objective") == ANY_PRIZE else "4+ pe o variantă"
    policy = " · Fixed Share pe bilete" if settings.get("selection_policy") == ONLINE_TICKET_EXPERTS else ""
    amount = lei_text(settings["budget_lei"])
    if settings.get("budget_mode") == SINGLE_SCHEME_MODE:
        amount = f"sumă orientativă {amount}"
    return (f"{mode} · {_range_text(settings.get('restricted'), bounds)} · {amount} · "
            f"{goal} · fereastră de test {settings['depth']:g}%{policy}")


def _numbers(values):
    return ", ".join(map(str, values or ())) or "—"


def _yes_no(value):
    if value is None:
        return "—"
    return "Da" if value else "Nu"


def _balls(values, matches):
    return [{"n": number, "hit": number in matches} for number in values or ()]


def _best_witness(game, draw):
    """Recover one actual best line from the zones saved for this draw."""
    from covering.lr_schemes import best_variant
    from covering.lr_selection import resolve_lr_scheme

    if draw.get("error"):
        return {"witness": "Bilet neevaluabil"}
    if not draw.get("tickets") or draw.get("ticket_hits") is None:
        return {"witness": "Raportul nu conține un bilet LR verificabil."}
    try:
        lot = require_lottery(game, "RO")
        drawn = draw["numbers"]
        if len(set(drawn)) != lot.draw_n or len(drawn) != lot.draw_n:
            raise ValueError("Rezultat incomplet")
        matches = set(drawn)
        best = None
        best_rank = (-1, False)
        for ticket_no, ticket in enumerate(draw["tickets"], start=1):
            if not 1 <= len(ticket) <= lot.per_ticket:
                raise ValueError("Număr de zone nevalid")
            for zone_no, zone in enumerate(ticket, start=1):
                pool = zone["numbers"]
                if list(pool) != sorted(set(pool)) or not all(type(n) is int and 1 <= n <= lot.max_n for n in pool):
                    raise ValueError("Numere de zonă nevalide")
                scheme = resolve_lr_scheme(lot.geometry, zone["code"], len(pool))
                bonus = zone.get("joker")
                if lot.geo.second:
                    if type(bonus) is not int or not 1 <= bonus <= lot.geo.second.max_n:
                        raise ValueError("Bila Joker a zonei lipsește sau este nevalidă")
                elif bonus is not None:
                    raise ValueError("Joc cu o singură urnă")
                numbers, hits = best_variant(scheme, pool, drawn)
                joker_hit = bonus is not None and bonus == draw.get("joker_drawn")
                if (hits, joker_hit) > best_rank:
                    best_rank = (hits, joker_hit)
                    best = {
                        "witness": f"Cod {scheme.code} · bilet {ticket_no} · zona {zone_no}",
                        "witness_balls": _balls(sorted(numbers), matches),
                        "witness_joker": bonus,
                        "witness_joker_hit": joker_hit,
                    }
        if best is not None and best_rank[0] == draw["ticket_hits"]:
            return best
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError):
        logger.debug("Variantă LR indisponibilă pentru %s la %s", game, draw.get("date"), exc_info=True)
    return {"witness": "Varianta nu a putut fi confirmată din biletul salvat."}


# The same high-contrast ink and background work in the light and dark themes.
# The underline, weight and accessible label also distinguish hits without colour.
_HIT_STYLE = ("color:#14532d;background:#dcfce7;font-weight:700;"
              "text-decoration:underline;text-underline-offset:2px;border-radius:3px;padding:0 2px;")


def _ball_slot(field):
    meta = '<div class="text-caption">{{ props.row.witness }}</div>' if field == "witness" else ""
    bonus = """
        <span v-if="props.row.witness_joker != null">Joker
          <span :class="{'lr-hit-number': props.row.witness_joker_hit}"
                :style="props.row.witness_joker_hit ? 'HIT_STYLE' : ''"
                :aria-label="props.row.witness_joker_hit ? props.row.witness_joker + ' potrivit' : null"
          >{{ props.row.witness_joker }}</span>
        </span>""" if field == "witness" else ""
    empty = "" if field == "witness" else '<span v-if="!props.row.FIELD_balls.length">—</span>'
    return ("""<q-td :props="props" data-field="FIELD" style="white-space:normal;min-width:9rem">
      <span class="lt-sm lr-range-cell-label">{{ props.col.label }}</span>
      <div>META <div style="display:flex;flex-wrap:wrap;column-gap:.38rem;">
        <span v-for="ball in props.row.FIELD_balls" :key="ball.n"
              :class="{'lr-hit-number': ball.hit}" :style="ball.hit ? 'HIT_STYLE' : ''"
              :aria-label="ball.hit ? ball.n + ' potrivit' : null">{{ ball.n }}</span>
        EMPTY BONUS </div></div></q-td>"""
            .replace("META", meta).replace("EMPTY", empty).replace("BONUS", bonus)
            .replace("FIELD", field).replace("HIT_STYLE", _HIT_STYLE))


_SELECTION_ROLES = {
    "selected_method": "Urna principală",
    "joker_selection": "Urna 2 Joker",
    "direct_selection": "Pool direct exclus",
    "direct_joker_selection": "Urna 2 Joker, pool direct exclus",
}


def lr_validation_notes(summary, replay_policy):
    """Count draws once per flag, even if several urns used the same fallback."""
    total = summary["evaluated"]
    fallback, low = summary.get("fallback_draws"), summary.get("low_confidence_draws")
    notes = []
    if type(low) is not int:
        if type(fallback) is int:
            notes.append(f"Raport vechi · {fallback} din {total} extrageri cu marcaj comun. "
                         "Raportul nu separă rezerva de încrederea scăzută.")
    else:
        for field, title in (("fallback", "Metodă de rezervă"), ("low_confidence", "Încredere scăzută")):
            marked = summary.get(f"{field}_draws")
            if type(marked) is not int:
                continue
            counts = summary.get(f"{field}_by_role") or {}
            details = [f"{label} {counts[role]}" for role, label in _SELECTION_ROLES.items() if counts.get(role)]
            line = f"{title} · {marked} din {total} extrageri jucate."
            if details:
                line += " " + " · ".join(details) + "."
            notes.append(line)
    if notes and (fallback or low) and replay_policy == "fixed":
        notes.append("Metoda a fost aleasă o singură dată înaintea testului. "
                     "Același marcaj se poate repeta la toate extragerile.")
    return notes


def _draw_table(draws, inverse, joker, *, game=None, expansion=None, history_hash=None, objective=None):
    from weakref import finalize
    from nicegui import run
    from ui_prizes import PrizeView, WalkForwardPrizeHistoryLookup, walk_forward_prize_text

    fields = [("date", "Extragere"), ("numbers", "Numere extrase"), ("witness", "Exemplu de variantă LR cu maximul de potriviri"),
              ("prize", "Câștig potențial brut"), ("ticket_hits", "Maxim pe o variantă LR"),
              ("pool", "Pool testat"), ("pool_hits", "Potriviri în pool")]
    if inverse:
        fields.append(("excluded_pool", "Pool direct exclus"))
    if joker:
        fields.extend([("joker_drawn", "Bila Joker extrasă"), ("jokers", "Pool Urna 2")])
        if inverse:
            fields.append(("excluded_jokers", "Bile Joker excluse"))
        fields.extend([("joker_hit", "Bila în pool"), ("ticket_joker_hit", "Joker și cel puțin un număr pe aceeași variantă")])
    fields.extend([("objective_hit", "Obiectiv atins"), ("training_rows", "Extrageri anterioare")])
    roles = [role for role in _SELECTION_ROLES if any(draw.get(role) for draw in draws)]
    for role in roles:
        label = "Metodă folosită" if role == "selected_method" else f"Metodă · {_SELECTION_ROLES[role]}"
        fields.append((role, label))
    if any(draw.get("error") for draw in draws):
        fields.append(("error", "Motivul omiterii"))
    columns = [{"name": key, "field": key, "label": label, "align": "left"} for key, label in fields]
    page_size = 10
    lookup = WalkForwardPrizeHistoryLookup(game) if game else None
    witnesses = {}
    all_indices = range(len(draws))
    hits = [i for i, draw in enumerate(draws) if (draw.get("ticket_hits") or 0) >= 4]
    prizes_3plus = [
        i for i, draw in enumerate(draws)
        if draw.get("any_prize") is True or draw.get("objective_hit") is True or (draw.get("ticket_hits") or 0) >= 3
    ]
    indices = all_indices

    def export_csv():
        buf = io.StringIO()
        writer = csv.writer(buf)
        export_cols = [
            ("date", "Extragere"), ("numbers", "Numere extrase"), ("ticket_hits", "Maxim pe o varianta LR"),
            ("pool_hits", "Potriviri in pool"), ("pool", "Pool testat"),
            *([("excluded_pool", "Pool direct exclus")] if inverse else []),
            *([("joker_drawn", "Bila Joker extrasa"), ("jokers", "Pool Urna 2"),
               *([("excluded_jokers", "Bile Joker excluse")] if inverse else []),
               ("joker_hit", "Bila in pool"), ("ticket_joker_hit", "Joker + >=1 pe varianta")] if joker else []),
            ("objective_hit", "Obiectiv atins"), ("any_prize", "Orice premiu"), ("selected_method", "Metoda"),
        ]
        # Keep the original data columns first. Nested lists retain the physical
        # ticket and zone order, including the bonus attached to each Joker zone.
        export_cols.extend([
            ("game", "Joc"), ("history_hash", "Amprenta istoricului"), ("row_number", "Rând în validare"),
            ("official_id", "Identificator oficial"), ("draw_order", "Ordine oficială"),
            ("supplementary", "Suplimentară"), ("objective", "Obiectiv"),
            ("layout_id", "Identificator portofoliu"), ("tickets", "Bilete și zone LR (JSON)"),
            ("paid_variants", "Variante plătite"), ("distinct_variants", "Variante distincte"),
            ("price_bani", "Cost cu taxe (bani)"), ("winning_variants", "Variante premiate"),
            ("prize_counts", "Variante pe categorie (JSON)"),
            ("gross", "Câștig potențial brut sau stare"), ("prize_detail", "Detalii premiu"),
            ("prize_source", "Sursă premiu"), ("error", "Motivul omiterii"),
        ])
        for role in roles:
            label = _SELECTION_ROLES[role]
            if role != "selected_method":
                export_cols.append((role, f"Metodă · {label}"))
            export_cols.extend(((f"{role}_fallback", f"Metodă de rezervă · {label}"),
                                (f"{role}_low_confidence", f"Încredere scăzută · {label}")))
        writer.writerow([label for _, label in export_cols])
        for idx in reversed(indices):
            draw = draws[idx]
            # Read the same in-memory official observation as the table. An
            # export never starts network requests for off-screen draw dates.
            view = lookup.view(draw) if lookup is not None else PrizeView()
            prize = walk_forward_prize_text(game, draw, view, pending_text="Premiu oficial neîncărcat la export")
            d = {**draw, "game": game, "history_hash": history_hash, "objective": objective,
                 "row_number": idx + 1, "gross": prize.text, "prize_detail": prize.detail,
                 "prize_source": prize.source_url}
            for role in roles:
                selection = draw.get(role)
                if isinstance(selection, dict):
                    d[f"{role}_fallback"], d[f"{role}_low_confidence"] = lr_selection_flags(selection)
            csv_row = []
            for key, _ in export_cols:
                val = d.get(key)
                if key == "date":
                    csv_row.append(_date(val))
                elif key in ("numbers", "pool", "excluded_pool", "jokers", "excluded_jokers"):
                    csv_row.append(" ".join(map(str, val or ())))
                elif key in _SELECTION_ROLES:
                    csv_row.append((val or {}).get("method", "") if isinstance(val, dict) else (val or ""))
                elif key in ("tickets", "prize_counts"):
                    csv_row.append("" if val is None else json.dumps(val, ensure_ascii=False, separators=(",", ":")))
                elif isinstance(val, bool):
                    csv_row.append("Da" if val else "Nu")
                else:
                    csv_row.append("" if val is None else str(val))
            writer.writerow(csv_row)
        slug = (str(game or "lr").replace("/", "_")).lower()
        payload = ("\ufeff" + buf.getvalue()).encode("utf-8")
        ui.download(payload, f"istoric_walk_forward_{slug}.csv")

    with ui.row().classes("w-full flex-wrap items-center gap-x-4 gap-y-1"):
        only_hits = ui.checkbox(f"Arată doar extragerile cu 4+ pe aceeași variantă ({len(hits)})")
        only_prizes = ui.checkbox(f"Arată extragerile cu premiu sau 3+ ({len(prizes_3plus)})")
        day_filter = ui.input("Data extragerii").props("type=date stack-label clearable dense outlined")
        reset_btn = ui.button("Resetează filtrele", icon="filter_alt_off").props("flat dense no-caps size=sm")
        reset_btn.set_visibility(False)
        ui.button("Descarcă CSV", icon="download", on_click=export_csv).props("outline dense no-caps size=sm")
    ui.label("Verdele subliniază numerele extrase aflate în pool și potrivirile de pe varianta afișată. "
             "Câștigul brut include toate variantele premiate în simularea extragerii.").classes("text-caption")

    def page_indices(page):
        start = len(indices) - (page - 1) * page_size
        return tuple(reversed(indices[max(0, start - page_size):start]))

    def rows(page):
        output = []
        for index in page_indices(page):
            draw = draws[index]
            row = {key: draw.get(key) if draw.get(key) is not None else "—" for key, _ in fields}
            row.update(id=index, date=_date(draw.get("date")))
            for role in roles:
                selection = draw.get(role)
                if isinstance(selection, dict):
                    row[role] = (selection.get("method") or "—") + lr_selection_note(selection)
            for key in ("numbers", "pool", "excluded_pool", "jokers", "excluded_jokers"):
                if key in row:
                    row[key] = _numbers(draw.get(key))
            for key in ("objective_hit", "joker_hit", "ticket_joker_hit"):
                if key in row:
                    row[key] = _yes_no(draw.get(key))
            numbers = draw.get("numbers") or ()
            pool = draw.get("pool") or ()
            row.update(numbers_balls=_balls(numbers, pool), pool_balls=_balls(pool, numbers),
                       witness_balls=[], witness_joker=None, witness_joker_hit=False,
                       witness="Se verifică varianta…" if draw.get("tickets") and game else
                               "Raportul nu conține un bilet LR verificabil.")
            if draw.get("error"):
                row["witness"] = "Bilet neevaluabil"
            if joker:
                joker_drawn = draw.get("joker_drawn")
                joker_pool = draw.get("jokers") or ()
                row["joker_drawn_balls"] = _balls([joker_drawn] if joker_drawn is not None else [], joker_pool)
                row["jokers_balls"] = _balls(joker_pool, [joker_drawn])
            row.update(witnesses.get(index, {}))
            if lookup is not None:
                prize = walk_forward_prize_text(game, draw, lookup.view(draw))
                row.update(prize=prize.text, prize_detail=prize.detail, prize_source=prize.source_url)
            output.append(row)
        return output

    table = ui.table(columns=columns, rows=rows(1), row_key="id", pagination={"rowsPerPage": 0})
    table.props('dense flat hide-bottom aria-label="Istoricul biletelor LR validate"').classes(
        "w-full min-w-0 max-w-full lr-wf-history lr-range-table"
    )
    table.add_slot("body-cell", """
        <q-td :props="props" :data-field="props.col.name">
          <span class="lt-sm lr-range-cell-label">{{ props.col.label }}</span>
          <span>{{ props.value }}</span>
        </q-td>""")
    for field in ("numbers", "pool", "witness", *(("joker_drawn", "jokers") if joker else ())):
        table.add_slot(f"body-cell-{field}", _ball_slot(field))
    table.add_slot("body-cell-prize", """
        <q-td :props="props" data-field="prize" style="white-space:normal;min-width:10rem;max-width:23rem">
          <span class="lt-sm lr-range-cell-label">{{ props.col.label }}</span>
          <div><div :title="props.row.prize === '0,00 lei' ? props.row.prize_detail : null">{{ props.row.prize }}</div>
          <details v-if="props.row.prize_source || (props.row.prize_detail && props.row.prize !== '0,00 lei')">
            <summary class="cursor-pointer">Detalii</summary>
            <div class="text-caption">{{ props.row.prize_detail }}</div>
            <a v-if="props.row.prize_source" :href="props.row.prize_source"
               target="_blank" rel="noopener noreferrer">Sursa oficială</a>
          </details></div>
        </q-td>""")

    def change_page(event):
        table.rows = rows(int(event.value))

    pages = max(1, (len(draws) + page_size - 1) // page_size)
    pager = ui.pagination(1, pages, value=1, direction_links=True, on_change=change_page).props(
        'max-pages=6 aria-label="Pagina extragerilor validate"'
    )
    pager.set_visibility(pages > 1)
    table.props('no-data-label="Nicio extragere pentru filtrele alese."')

    def change_filter():
        nonlocal indices
        if only_hits.value:
            eligible = hits
        elif only_prizes.value:
            eligible = prizes_3plus
        else:
            eligible = all_indices
        day = day_filter.value
        indices = [i for i in eligible if str(draws[i].get("date"))[:10] == day] if day else eligible
        reset_btn.set_visibility(bool(only_hits.value or only_prizes.value or day))
        pager.max = max(1, (len(indices) + page_size - 1) // page_size)
        pager.set_value(1)
        pager.set_visibility(pager.max > 1)
        table.rows = rows(1)

    def reset_filters():
        only_hits.set_value(False)
        only_prizes.set_value(False)
        day_filter.set_value("")

    reset_btn.on_click(reset_filters)
    only_hits.on_value_change(change_filter)
    only_prizes.on_value_change(change_filter)
    day_filter.on_value_change(change_filter)
    if lookup is None:
        return
    finalize(table, lookup.close)
    last_indices = None
    last_version = -1

    def load_witnesses(missing):
        return {i: _best_witness(game, draws[i]) for i in missing}

    async def refresh_details():
        nonlocal last_indices, last_version
        if expansion is not None and not expansion.value:
            return
        visible = page_indices(int(pager.value))
        if last_indices != visible or lookup.retry_due:
            lookup.request([draws[i] for i in visible])
        missing = [i for i in visible if i not in witnesses]
        if missing:
            witnesses.update(await run.io_bound(load_witnesses, missing))
        if table.is_deleted or page_indices(int(pager.value)) != visible:
            return
        version = lookup.version
        if missing or last_indices != visible or last_version != version:
            table.rows = rows(int(pager.value))
        last_indices, last_version = visible, version

    ui.timer(.35, refresh_details)


def _is_simple(record):
    tickets = (record or {}).get("tickets") or []
    return bool(tickets and tickets[0] and tickets[0][0].get("code") is None)


def _pct(hits, total):
    return f"{100 * hits / total:.2f}%".replace(".", ",") if total else "—"


def simple_history_section(record, *, entry=None):
    """Plain-language walk-forward history of the recommended simple variants."""
    from loto_enterprise.core.lr_simple_auto import simple_label

    evidence = record.get("walk_forward") or {}
    summary = evidence.get("summary") or {}
    total = summary.get("evaluated")
    if not total:
        return
    lot = require_lottery(record["game"], "RO")
    variants = sum(map(len, record["tickets"]))
    balance_panel(record["game"], summary, record=record, entry=entry)
    with ui.expansion(f"Potriviri și metodă · {lot.name} · {variants} variante simple",
                      icon="insights").classes("w-full min-w-0"):
        if selected := evidence.get("selected"):
            try:
                ui.label(f"Metodă · {simple_label(selected)}").classes("text-caption")
            except (KeyError, ValueError, TypeError):
                pass
        ui.label(
            f"Pentru fiecare dintre cele {total} extrageri din perioada "
            f"{_date(summary.get('first_date'))} – {_date(summary.get('last_date'))}, aplicația a construit "
            f"cele {variants} variante cu aceeași regulă ca azi, folosind numai extragerile de dinainte. "
            "Apoi a numărat câte numere extrase au fost pe cea mai bună variantă."
        ).classes("text-body2")
        rows = [
            {"id": k, "threshold": f"{k}+ pe aceeași variantă", "draws": f"{summary[f'ticket_{k}plus']} din {total}",
             "rate": _pct(summary[f"ticket_{k}plus"], total)}
            for k in range(3, lot.pick_n + 1) if f"ticket_{k}plus" in summary
        ]
        ui.table(columns=[
            {"name": "threshold", "field": "threshold", "label": "Prag", "align": "left"},
            {"name": "draws", "field": "draws", "label": "Extrageri", "align": "left"},
            {"name": "rate", "field": "rate", "label": "Procent", "align": "left"},
        ], rows=rows, row_key="id").props('dense flat hide-bottom aria-label="Rezumat variante simple"').classes(
            "w-full max-w-xl")
        if (wins := summary.get("paid_winning_variants")) is not None:
            ui.label(f"Variante premiate în simulare · {wins}.").classes("text-body2")
        if lot.geo.second:
            ui.label("La Joker, tabelul numără doar numerele principale. Bila Joker se verifică separat.").classes(
                "text-caption")
        ui.label("Aceeași perioadă a servit și la alegerea metodei, deci rezultatele sunt retrospective "
                 "și nu garantează premii la extragerile viitoare.").classes("text-caption")
        history = evidence.get("draw_history")
        if not history:
            ui.label("Apasă „Calculează premiile” pentru a reconstitui biletele pe fiecare extragere.").classes(
                "text-caption")
            return
        with ui.expansion(f"Extrageri verificate · {len(history)}", icon="list").classes("w-full min-w-0"):
            counts = {k: sum(r["best"] >= k for r in history) for k in (3, 4)}
            choice = ui.toggle({0: f"Toate ({len(history)})", 3: f"3+ ({counts[3]})", 4: f"4+ ({counts[4]})"},
                               value=0).props("no-caps dense")
            ui.label("Verde = număr extras aflat pe cea mai bună variantă.").classes("text-caption")

            def table_rows():
                picked = [r for r in history if r["best"] >= choice.value]
                out = []
                for index, r in enumerate(reversed(picked)):
                    variant = set(r["variant"])
                    drawn = set(r["numbers"])
                    out.append({
                        "id": index, "date": _date(r["date"]), "best": r["best"], "v3": r["v3"], "v4": r["v4"],
                        "numbers_balls": _balls(r["numbers"], variant), "variant_balls": _balls(r["variant"], drawn),
                    })
                return out

            table = ui.table(columns=[
                {"name": "date", "field": "date", "label": "Extragere", "align": "left"},
                {"name": "numbers", "field": "numbers", "label": "Numere extrase", "align": "left"},
                {"name": "variant", "field": "variant", "label": "Cea mai bună variantă jucată atunci", "align": "left"},
                {"name": "best", "field": "best", "label": "Numere pe acea variantă", "align": "left"},
                {"name": "v3", "field": "v3", "label": "Variante cu 3+", "align": "left"},
                {"name": "v4", "field": "v4", "label": "Variante cu 4+", "align": "left"},
            ], rows=table_rows(), row_key="id", pagination={"rowsPerPage": 10}).props(
                'dense flat aria-label="Extrageri verificate pentru variantele simple"').classes(
                "w-full min-w-0 lr-range-table")
            table.add_slot("body-cell", """
                <q-td :props="props" :data-field="props.col.name">
                  <span class="lt-sm lr-range-cell-label">{{ props.col.label }}</span>
                  <span>{{ props.value }}</span>
                </q-td>""")
            for field in ("numbers", "variant"):
                table.add_slot(f"body-cell-{field}", _ball_slot(field))

            def refilter():
                table.rows = table_rows()

            choice.on_value_change(refilter)


def _game_result(entry, *, comparison=None):
    settings = entry["settings"]
    result = entry.get("result") or {}
    bounds = report_restricted_range(settings, result)
    if bounds is None:
        ui.label(f"{entry['name']} · Intervalul din validarea salvată este nevalid sau contradictoriu.").classes("text-warning")
        return
    with ui.column().classes("w-full min-w-0 gap-1"):
        ui.label(entry["name"]).classes("text-subtitle1 text-weight-bold")
        ui.label(f"{_choices(settings, result)} · {entry['source']}").classes("text-body2")
        selector = "dinamic" if settings["dynamic"] else "fix"
        lookback = settings["lookback"] or 100
        code = lr_layout_label(settings, result)
        if "variants" in result and "price_bani" in result:
            price = f"{result['price_bani'] / 100:.2f}".replace(".", ",")
            variants = "1 variantă" if result["variants"] == 1 else f"{result['variants']} variante"
            code += f" · {variants} · cost total {price} lei"
        if settings.get("selection_policy") == ONLINE_TICKET_EXPERTS:
            ui.label(f"{code} · Fixed Share · istoric pentru scoruri {lookback:g}%").classes("text-caption")
        else:
            ui.label(f"{code} · selector {selector} · istoric {lookback:g}% · "
                     f"ținta Re-Bench {settings['hit_target']}+ în pool").classes("text-caption")
        if error := entry.get("error") or result.get("error"):
            ui.label(error).classes("text-warning").props('role="status"')
            return
        if not refinement_complete(result):
            count = result.get("summary", {}).get("provisional_draws", 0)
            ui.label(f"Validare provizorie. Extrageri evaluate folosind o rafinare incompletă: {count}.").classes("text-warning")
        if result.get("max_consecutive_run") != LR_MAX_CONSECUTIVE_RUN:
            ui.label("Raport anterior regulii de maximum două numere consecutive. "
                     "Pornește o nouă validare pentru selecția actuală.").classes("text-warning")
        if (result.get("inverse") and result.get("replay_policy") != "daily"
                and not result.get("inverse_references_checked")):
            ui.label("Raport anterior verificării referinței directe. Reia validarea inversă pentru selecția actuală.").classes(
                "text-warning"
            )
        lot = require_lottery(entry["game"], "RO")
        summary = result["summary"]
        if result.get("draws") and refinement_complete(result):
            balance_panel(entry["game"], summary, draws=result["draws"])
        if result.get("requested_restricted") is None:
            base_label = "Baza inițială" if result.get("replay_policy") == "daily" else "Baza folosită în test"
            ui.label(f"{base_label} · {_range_text(result['restricted'], bounds)}").classes("text-body2")
        ui.label(
            f"Antrenare inițială până la {_date(result['training_end'])} · {summary['training_rows']} extrageri. "
            f"Test de la {_date(summary['first_date'])} până la {_date(summary['last_date'])} · "
            f"{summary['rows']} extrageri în {summary['days']} zile."
        ).classes("text-caption")
        low, high = bounds
        if (in_range := summary.get(f"all_main_in_{low}_{high}")) is not None:
            total = summary["rows"]
            share = f"{100 * in_range / total:.2f}%".replace(".", ",")
            ui.label(f"Toate cele {lot.draw_n} numere din urna principală au fost între {low} și {high} "
                     f"în {share} dintre extragerile testate ({in_range} din {total}).").classes("text-body2")
        evaluated = summary["objective_evaluated"]
        hits = summary["objective_hits"]
        if evaluated:
            rate = f"{100 * hits / evaluated:.2f}%".replace(".", ",")
            ui.label(f"Obiectiv atins la {hits} din {evaluated} extrageri evaluate ({rate}).").classes("text-weight-bold")
        else:
            ui.label("Obiectivul nu a putut fi evaluat la nicio extragere.").classes("text-warning")
        if summary["infeasible"]:
            ui.label(f"Extrageri fără bilet evaluabil · {summary['infeasible']}.").classes("text-warning")
        pool_counts = [f"{k}+ · {summary[f'pool_{k}plus']}" for k in range(3, lot.draw_n + 1)]
        n_played = summary["evaluated"]
        ticket_counts = []
        for threshold in range(3, lot.pick_n + 1):
            hits = summary[f"ticket_{threshold}plus"]
            ratio = f" ({100 * hits / n_played:.2f}%)".replace(".", ",") if n_played else ""
            ticket_counts.append(f"{threshold}+ · {hits}/{n_played}{ratio}")
        ui.label("Extrageri cu potriviri în pool · " + " / ".join(pool_counts)).classes("text-body2")
        ui.label("Extrageri cu potriviri pe aceeași variantă LR · " + " / ".join(ticket_counts)).classes("text-body2")
        if "any_prize_evaluated" in summary:
            unknown = n_played - summary["any_prize_evaluated"]
            status = f" · {unknown} rezultate nedeterminate" if unknown else ""
            ui.label(f"Orice premiu · {summary['any_prize_hits']} din {summary['any_prize_evaluated']} "
                     f"extrageri evaluabile{status}.").classes("text-body2")
            wins = summary["paid_winning_variants"]
            if wins is None:
                wins = f"{summary['paid_winning_variants_min']}–{summary['paid_winning_variants_max']}"
            cost = f"{summary['total_cost_bani'] / 100:.2f}".replace(".", ",")
            ui.label(f"Variante câștigătoare · {wins}. Cost în perioada testată · {cost} lei. "
                     f"Variante plătite · {summary['paid_variants']}, dintre care "
                     f"{summary['duplicate_variants']} repetări în aceeași extragere.").classes("text-body2")
        policy = result.get("replay_policy", settings.get("replay_policy"))
        for note in lr_validation_notes(summary, policy):
            ui.label(note).classes("text-body2")
        if lot.bench_key_urna2:
            if summary.get("ticket_joker_evaluated") is not None:
                ui.label(f"Urna 2 · bila extrasă în pool la {summary['joker_hits']} din {summary['joker_evaluated']} "
                         f"extrageri, pe aceeași variantă cu cel puțin un număr principal corect la {summary['ticket_joker_hits']} din "
                         f"{summary['ticket_joker_evaluated']}.").classes("text-body2")
            else:
                ui.label(f"Urna 2 · bila extrasă în pool la {summary['joker_hits']} din "
                         f"{summary['joker_evaluated']} extrageri evaluate.").classes("text-body2")
        if isinstance(result.get("protocol"), str) and result["protocol"]:
            ui.label(result["protocol"]).classes("text-caption")
        rules = result.get("methods") or {}
        for key, label in ((lot.bench_key, "Urna principală"), (lot.bench_key_urna2, "Urna 2")):
            for role, title in (("tested", label), ("direct", f"{label} · pool direct exclus")):
                if role == "direct" and not result["inverse"]:
                    continue
                decision = (rules.get(role) or {}).get(key) or {}
                members = decision.get("members", [])
                if members:
                    names = ", ".join(
                        f"{m['method']} ({m['weight'] * 100:.0f}%)" if len(members) > 1 else m["method"]
                        for m in members
                    )
                    ui.label(f"{title} · {names}{lr_selection_note(decision)}").classes("text-caption")
        if comparison:
            old, new = comparison["previous"], comparison["current"]

            def layout_text(layout):
                codes = " + ".join(str(code) for ticket in layout["codes"] for code in ticket)
                return f"cod {codes} ({lei_text(layout['price_bani'] / 100)})"

            metric_label = (
                "Orice premiu pe bilet"
                if result.get("objective") == ANY_PRIZE
                else "4+ pe aceeași variantă"
            )
            ui.label(f"Comparație cu validarea precedentă · {comparison['evaluated']} extrageri").classes(
                "text-subtitle2 text-weight-bold")
            ui.label(f"{metric_label} · {comparison['current_only']} doar cu {layout_text(new)} · "
                     f"{comparison['previous_only']} doar cu {layout_text(old)} · "
                     f"{comparison['both']} cu ambele configurații.").classes("text-body2")
        if draws := result.get("draws"):
            with ui.expansion(f"Extrageri și bilete verificate · {lr_layout_label(settings, result)}").classes("w-full min-w-0") as details:
                _draw_table(draws, result["inverse"], bool(lot.bench_key_urna2), game=entry["game"],
                            expansion=details, history_hash=result.get("history_hash"), objective=result.get("objective"))


def lr_walk_forward_panel(scope_text, start=None, *, depth_control=None, on_replay_change=None,
                          initial_replay_policy="fixed", fixed_share_active=None, latest_recommendations=None):
    """Display validation started by the LR recommendation workflow."""
    with ui.card().classes("w-full min-w-0 gap-2").props('id="lr-walk-forward" tabindex="-1"') as panel:
        ui.label("Validare walk-forward · rezultate și premii").classes("text-h6 text-weight-bold")
        scope = ui.label(scope_text()).classes("text-body2")
        with ui.row().classes("w-full items-center gap-2"):
            if depth_control is not None:
                depth_control()
            replay_selector = fixed_share_note = None
            if on_replay_change is not None:
                replay_selector = ui.select({"fixed": "Metoda fixată înainte de test", "daily": "Refă selecția la fiecare zi"},
                          value=initial_replay_policy, label="Protocol de validare",
                          on_change=lambda e: on_replay_change(e.value)).classes("min-w-60").tooltip(
                              "Cu Fixed Share, selecția se reface înaintea fiecărei zile.")
                if fixed_share_active is not None:
                    fixed_share_note = ui.label("Protocol de validare · selecție zilnică prin Fixed Share").classes("text-body2")
            cancel = ui.button("Anulează validarea", on_click=cancel_lr_walk_forward).props("outline no-caps")
        status = ui.label().classes("text-body2").props('role="status" aria-live="polite"')
        recommended_box = ui.column().classes("w-full min-w-0 gap-2")
        results = ui.column().classes("w-full min-w-0 gap-2")
    seen = None
    showed_latest = False
    shown_recommendations = object()

    def recommended():
        try:
            records = latest_recommendations() if latest_recommendations is not None else None
        except (KeyError, TypeError, ValueError):
            records = None
        return [r for r in records or () if isinstance(r, dict) and r.get("tickets")]

    def refresh():
        nonlocal seen, showed_latest, shown_recommendations
        if panel.is_deleted:
            return
        records = recommended()
        signature = tuple((r.get("game"), r.get("captured_at"), r.get("id")) for r in records)
        changed = signature != shown_recommendations
        if changed:
            shown_recommendations = signature
            # The LR results below depend on which ticket type was recommended.
            seen, showed_latest = None, False
        scope.set_text(scope_text())
        if fixed_share_note is not None:
            daily_required = bool(fixed_share_active())
            replay_selector.set_visibility(not daily_required)
            fixed_share_note.set_visibility(daily_required)
        snapshot = lr_walk_forward_snapshot(
            since=seen, include_active_entries=False, include_previous=not showed_latest,
        )
        if changed:
            recommended_box.clear()
            report = snapshot[2] if snapshot else None
            entries = {e["game"]: e for e in (report or {}).get("entries", [])}
            with recommended_box:
                for record in records:
                    try:
                        game = record["game"]
                        if _is_simple(record):
                            simple_history_section(record)
                        else:
                            balance_panel(game, record["walk_forward"]["summary"], record=record,
                                          entry=entries.get(game))
                    except (KeyError, TypeError, ValueError) as exc:
                        logger.warning("Istoric recomandare incomplet: %s", exc)
                        ui.label("Istoricul acestei recomandări nu poate fi afișat.").classes("text-warning")
        if snapshot is None:
            return
        seen, active, latest, notice = snapshot
        cancel.set_visibility(bool(active and not active["cancelled"]))
        text = "După Re-Bench, validarea pornește automat. Recomandarea folosește rezultatele validării încheiate."
        if active:
            text, _ = lr_walk_forward_progress(active)
            if not active["cancelled"] and (captured := active.get("current_settings")):
                text += " " + _choices(captured)
        elif notice:
            text = notice
        status.set_text(text)
        status.set_visibility(bool(text))
        if latest and (not active or not showed_latest):
            results.clear()
            with results:
                finished = datetime.fromisoformat(latest["finished_at"]).strftime("%d.%m.%Y, %H:%M")
                recommended_games = {r["game"] for r in records}
                title = ("Raport separat · validarea schemei reduse" if recommended_games
                         else "Ultima validare walk-forward")
                ui.label(f"{title} · {finished}").classes("text-subtitle1 text-weight-bold")
                for entry in latest["entries"]:
                    try:
                        comparison = latest.get("layout_comparisons", {}).get(entry["game"])
                        if entry["game"] in recommended_games:
                            label = lr_layout_label(entry["settings"], entry.get("result") or {})
                            with ui.expansion(f"{entry['name']} · {label} · detaliile validării LR",
                                              icon="compare_arrows").classes("w-full min-w-0"):
                                ui.label("Raportul de mai jos privește schema și perioada indicate aici. "
                                         "Pentru biletul recomandat, folosește bilanțul de deasupra.").classes("text-body2")
                                _game_result(entry, comparison=comparison)
                        else:
                            _game_result(entry, comparison=comparison)
                    except (KeyError, TypeError, ValueError) as exc:
                        logger.warning("Raport walk-forward LR incomplet: %s", exc)
                        ui.label("Rezultatul salvat pentru acest joc nu poate fi afișat.").classes("text-warning")
            showed_latest = True

    refresh()
    ui.timer(.75, refresh)
    return panel
