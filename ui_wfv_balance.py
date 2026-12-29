"""Financial view of the tickets played in a saved chronological validation."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import date
import logging

from nicegui import run, ui

from loto_enterprise.core.lotteries import require_lottery
from loto_enterprise.core.ro_text import count as count_text
from ui_prizes import WalkForwardPrizeHistoryLookup, _money_number, walk_forward_prize_text


logger = logging.getLogger(__name__)


def balance_anchor(game):
    return "wf-premii-" + game.replace("/", "")


def _money(amount, *, signed=False):
    if amount is None:
        return "—"
    sign = "−" if amount < 0 else "+" if signed and amount > 0 else ""
    return sign + _money_number(abs(amount)) + " lei"


def _date(value):
    return date.fromisoformat(str(value)[:10]).strftime("%d.%m.%Y")


def _amount(value):
    return type(value) is int and value >= 0


def _check_period(draws, summary):
    played = [d for d in draws if not d.get("error")]
    if not played or len(played) != summary["evaluated"] or len(draws) != summary.get("rows", len(draws)):
        raise ValueError("Numărul de extrageri nu corespunde raportului.")
    if any(not _amount(row.get("price_bani")) for row in played):
        raise ValueError("Lipsește costul unor bilete din raport.")
    cost = sum(d["price_bani"] for d in played)
    if summary.get("total_cost_bani", cost) != cost:
        raise ValueError("Costurile pe extragere diferă de totalul salvat.")
    for key, actual in (("paid_winning_variants", sum(d.get("winning_variants") or 0 for d in played)),
                        ("any_prize_hits", sum(d.get("any_prize") is True for d in played))):
        if summary.get(key) is not None and actual != summary[key]:
            raise ValueError("Premiile pe extrageri diferă de validarea salvată.")
    return played


def _same_run(record, entry):
    """Reuse the detailed LR report only for the same method and paid layout."""
    if not entry or entry.get("game") != record["game"] or entry.get("error"):
        return False
    report = entry.get("result") or {}
    wf = record["walk_forward"]
    if not report.get("draws") or report.get("error") or not wf.get("history_hash"):
        return False
    if wf.get("joker_allocation") or wf.get("omitted_indices"):
        return False
    fields = ("budget_mode", "scheme", "inverse", "restricted", "dynamic", "lookback",
              "joker_size", "objective", "hit_target", "selection_policy", "replay_policy")
    return (all(wf.get(k) == report.get(k) for k in ("history_hash", "price_bani", "variants", "scheme_code", "summary"))
            and all(wf["settings"].get(k) == entry["settings"].get(k) for k in fields))


def _replay(record, entry):
    if record["tickets"][0][0]["code"] is None:
        from ui_wfv_replay import simple_draws
        return simple_draws(record)
    if _same_run(record, entry):
        return entry["result"]["draws"]
    from ui_wfv_reduced import reduced_draws
    return reduced_draws(record)


def _report(game, played, lookup):
    """One row per draw, including supplementary draws. All amounts stay in bani."""
    days = Counter(row["date"] for row in played)
    seen = Counter()
    rows = []
    cost = gross = unknown = 0
    best = None
    for i, draw in enumerate(played):
        prize = walk_forward_prize_text(game, draw, lookup.view(draw))
        stake = draw["price_bani"]
        value = prize.amount_bani
        cost += stake
        when = draw["date"]
        seen[when] += 1
        label = _date(when)
        if days[when] > 1:
            label += f" · {seen[when]}/{days[when]}"
        if value is None:
            unknown += 1
        else:
            gross += value
            if value and (best is None or value > best[0]):
                best = value, label
        counts = draw.get("prize_counts") or {}
        cats = " · ".join(f"{n} × {cat}" for cat, n in counts.items()) or ("—" if value == 0 else "Necunoscută")
        balance = None if value is None else value - stake
        numbers = " ".join(f"{int(n):02d}" for n in draw.get("numbers") or ())
        if draw.get("joker_drawn") is not None:
            numbers += f" + Joker {draw['joker_drawn']}"
        variant = " ".join(f"{int(n):02d}" for n in draw.get("variant") or ())
        if variant and draw.get("variant_joker") is not None:
            variant += f" + Joker {draw['variant_joker']}"
        rows.append(dict(id=i, day=label, cost=_money(stake), gross=_money(value),
                         net=_money(balance, signed=True), value=value, win=bool(counts), categories=cats,
                         positive=balance is not None and balance > 0, negative=balance is not None and balance < 0,
                         hits=draw.get("ticket_hits", draw.get("best")), numbers=numbers, variant=variant,
                         reason=prize.text if value is None else "", detail=prize.detail, url=prize.source_url))
    return dict(cost=cost, gross=gross, unknown=unknown, net=None if unknown else gross-cost, best=best, rows=rows)


def _breakdown(report):
    rows = report["rows"]
    wins = [r for r in rows if r["win"]]
    pending = [r for r in rows if r["value"] is None]
    choices = {"wins": f"Cu premii ({len(wins)})", "all": f"Toate ({len(rows)})"}
    if pending:
        choices["unknown"] = f"Neconfirmate ({len(pending)})"
    with ui.row().classes("items-center w-full justify-between gap-2"):
        pick = ui.toggle(choices, value="wins" if wins else "all").props(
            "no-caps dense toggle-text-color=dark"
        ).classes("wf-toggle")
        order = ui.select({"largest": "Premiul cel mai mare", "recent": "Cele mai recente"},
                          value="largest", label="Ordonare").props("dense outlined").classes("wf-sort")

    fields = [("day", "Extragere"), ("gross", "Premii brute"), ("cost", "Cost"),
              ("net", "Diferență"), ("categories", "Variante × categorie"), ("hits", "Potriviri maxime")]
    table = ui.table(columns=[dict(name=k, field=k, label=title, align="left") for k, title in fields],
                     rows=[], row_key="id", pagination={"rowsPerPage": 8})
    table.props('dense flat aria-label="Bilanț pe extragere"').classes("w-full min-w-0 lr-range-table wf-breakdown")
    table.add_slot("body-cell", """
      <q-td :props="props" :data-field="props.col.name">
        <span class="lt-sm lr-range-cell-label">{{ props.col.label }}</span>
        <span :class="props.col.name==='net' ? (props.row.positive?'wf-positive':props.row.negative?'wf-negative':'') : ''">
          {{ props.value ?? '—' }}
        </span>
      </q-td>""")
    table.add_slot("body-cell-gross", """
      <q-td :props="props" data-field="gross">
        <span class="lt-sm lr-range-cell-label">Premii brute</span>
        <details class="wf-more">
          <summary>{{ props.row.reason ? 'Neconfirmat' : props.row.gross }}</summary>
          <div class="wf-note" v-if="props.row.reason">{{ props.row.reason }}</div>
          <div>Extrase · {{ props.row.numbers }}</div>
          <div v-if="props.row.variant">Varianta cu cele mai multe potriviri · {{ props.row.variant }}</div>
          <div>{{ props.row.detail }}</div>
          <a v-if="props.row.url" :href="props.row.url" rel="noopener noreferrer" target="_blank">Arhiva oficială</a>
        </details>
      </q-td>""")

    def refresh():
        selected = {"wins": wins, "unknown": pending, "all": rows}[pick.value]
        table.rows = sorted(selected, key=lambda r: ((r["value"] if r["value"] is not None else -1)
                                                    if order.value == "largest" else 0, r["id"]), reverse=True)
        table.pagination = {"page": 1, "rowsPerPage": 8}

    pick.on_value_change(refresh)
    order.on_value_change(refresh)
    refresh()
    ui.label("Apasă pe o sumă pentru numerele extrase, calculul pe categorii și sursa premiului.").classes("wf-muted")


def _metric(title, value):
    with ui.element("div").classes("wf-metric"):
        label = ui.label(title).classes("wf-muted")
        return label, ui.label(value).classes("wf-value")


def balance_panel(game, summary, *, draws=None, record=None, entry=None):
    """Defer replay and monthly lookups until the user explicitly asks for all prizes."""
    total = summary.get("evaluated")
    if not total:
        return
    cost = summary.get("total_cost_bani")
    wins, count = summary.get("any_prize_hits"), summary.get("paid_winning_variants")
    running = False
    played = None
    with ui.column().classes("wf-balance w-full min-w-0 gap-3") as panel:
        title = require_lottery(game, "RO").name
        if record:
            panel.props(f'id="{balance_anchor(game)}" tabindex="-1"')
            kind = "variante simple" if record["tickets"][0][0]["code"] is None else "schemă redusă"
            title += f" · Recomandarea ta · {kind}"
        else:
            title += " · Raportul schemei reduse"
        with ui.row().classes("items-center w-full gap-2 justify-between"):
            with ui.column().classes("gap-0"):
                ui.label(title).classes("wf-kicker")
                ui.label("Cât ai fi câștigat?").classes("wf-title")
                period = f"{_date(summary['first_date'])} – {_date(summary['last_date'])}"
                evaluated = count_text(total, "extrageri evaluate", "extragere evaluată")
                ui.label(f"{period} · {evaluated}").classes("wf-muted")
            action = ui.button("Calculează premiile", icon="calculate").props("unelevated no-caps text-color=dark")
        with ui.element("div").classes("wf-metrics"):
            _, spent = _metric("Costul biletelor", _money(cost if _amount(cost) else None))
            prize_label, prizes = _metric("Premii brute", "—")
            net_label, net = _metric("Câștig sau pierdere", "—")
        with ui.row().classes("w-full items-center gap-2"):
            if wins is not None and summary.get("any_prize_evaluated", total) == total:
                ui.label(count_text(wins, "extrageri cu premii", "extragere cu premii")).classes("lr-metric")
            if count is not None:
                ui.label(count_text(count, "variante premiate", "variantă premiată")).classes("lr-metric")
            if skipped := summary.get("infeasible"):
                ui.label(count_text(skipped, "extrageri omise", "extragere omisă")).classes("wf-note")
            highlight = ui.label("").classes("wf-highlight")
        status = ui.label("Verifică premiile oficiale pentru toate extragerile din test.").classes("wf-status")
        status.props('role="status" aria-live="polite"')
        detail_box = ui.column().classes("w-full gap-2 min-w-0")
        ui.label("Simulare la tariful din validare. Diferența reprezintă premiile brute minus costul biletelor, "
                 "înainte de impozit. Premiile reale pot varia în funcție de numărul câștigătorilor.").classes("wf-muted")

    async def calculate():
        nonlocal played, running
        if running:
            return
        running = True
        action.disable()
        action.props("loading")
        status.set_text("Reconstitui biletele din validare…")
        detail_box.clear()
        highlight.set_text("")
        prize_label.set_text("Premii brute")
        net_label.set_text("Câștig sau pierdere")
        status.classes(remove="wf-note")
        prizes.set_text("—")
        net.set_text("—")
        net.classes(remove="wf-positive wf-negative")
        lookup = WalkForwardPrizeHistoryLookup(game)
        try:
            retry = played is not None
            if played is None:
                raw = draws if draws is not None else await run.io_bound(_replay, record, entry)
                played = _check_period(raw, summary)
            if panel.is_deleted:
                return
            status.set_text("Verific premiile în arhiva Loteriei Române…")
            lookup.request(played, retry_missing=retry)
            version = None
            while lookup.loading:
                await asyncio.sleep(.35)
                if panel.is_deleted:
                    return
                if lookup.version != version:
                    version = lookup.version
                    wanted = [d for d in played if d.get("prize_counts")]
                    checked = sum(lookup.view(d).state not in ("pending", "busy") for d in wanted)
                    status.set_text(f"Am verificat {checked} din {len(wanted)} extrageri cu premii…")
            report = await run.io_bound(_report, game, played, lookup)
            if panel.is_deleted:
                return
            spent.set_text(_money(report["cost"]))
            gross, missing, balance = report["gross"], report["unknown"], report["net"]
            if missing:
                status.classes(add="wf-note")
                prize_label.set_text("Premii confirmate")
                confirmed = any(r["value"] is not None and r["win"] for r in report["rows"])
                prizes.set_text(_money(gross) if confirmed else "—")
                noun = "o extragere" if missing == 1 else count_text(missing, "extrageri")
                status.set_text(f"Valori neconfirmate la {noun}. Sunt afișate numai sumele confirmate. "
                                "Diferența se calculează când toate valorile sunt disponibile.")
                action.set_text("Reîncearcă verificarea")
            else:
                prizes.set_text(_money(gross))
                net_label.set_text("Pierdere simulată" if balance < 0 else
                                   "Câștig simulat" if balance > 0 else "La egalitate")
                net.set_text(_money(balance, signed=True))
                if balance:
                    net.classes(add="wf-positive" if balance > 0 else "wf-negative")
                if report["cost"]:
                    pct = f"{100*gross/report['cost']:.1f}".replace(".", ",")
                    status.set_text(f"Ai fi recuperat {pct}% din costul biletelor.")
                else:
                    status.set_text("Toate extragerile au fost verificate.")
                action.set_text("Reverifică premiile")
            if best := report["best"]:
                share = f"{100 * best[0] / gross:.1f}".replace(".", ",")
                suffix = "" if missing else f" ({share}% din premii)"
                highlight.set_text(f"Maxim pe extragere · {_money(best[0])} în {best[1]}{suffix}")
            with detail_box:
                _breakdown(report)
        except Exception as exc:
            logger.warning("Bilanț WFV indisponibil pentru %s: %s", game, exc, exc_info=True)
            if not panel.is_deleted:
                status.set_text("Nu am putut verifica toate biletele cu datele salvate. "
                                "Reia validarea cu istoricul folosit la generare.")
                action.set_text("Reîncearcă")
        finally:
            lookup.close()
            running = False
            if not panel.is_deleted:
                action.props(remove="loading")
                action.enable()

    action.on_click(calculate)
    return panel
