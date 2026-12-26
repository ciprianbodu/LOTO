"""Rezultatele arhivate ale testului cronologic de tipare dintre extrageri."""

import json
import math
from datetime import date
from pathlib import Path

from nicegui import ui


_STUDY = Path(__file__).parent / "scripts/analysis/overlap_patterns_2026_11_19_results.json"
_PORTFOLIO = _STUDY.with_name("joker_overlap_portfolio_2026_11_19_results.json")
_JOINT = _STUDY.with_name("joker_joint_replay_2026_11_19_results.json")
_ADAPTIVE = _STUDY.with_name("joker_adaptive_window_2026_11_19_results.json")
_HISTORY_WINDOWS = (10, 30, 70, 100)
_PATTERNS = {
    "previous_day": "numerele din ultima zi de extragere",
    "two_days_back": "numerele din a doua zi de extragere anterioară",
    "four_days_back": "numerele din a patra zi de extragere anterioară",
    "neighbors": "vecinii numerici ai numerelor din ultima zi de extragere",
    "hot_16": "numerele cu cele mai multe apariții în ultimele 16 zile de extragere (prima treime)",
}


def _e_score(log_value):
    if not math.isfinite(log_value):
        raise ValueError("invalid evidence")
    if log_value < math.log(0.01):
        return "sub 0,01"
    if log_value > math.log(1e6):
        return f"10^{log_value / math.log(10):.1f}".replace(".", ",")
    return f"{math.exp(log_value):.2f}".replace(".", ",")


def _result(series, threshold):
    real = series["real"]
    start = date.fromisoformat(real["start"]).strftime("%d.%m.%Y")
    end = date.fromisoformat(real["end"]).strftime("%d.%m.%Y")
    span = f"{real['draws']} de extrageri verificate între {start} și {end}."
    peak = _e_score(real["peak_log_e"])
    end_score = _e_score(real["log_e"])
    if real["first_crossing"] is None:
        verdict = "Pragul de semnal nu a fost atins."
    else:
        crossing = date.fromisoformat(real["first_crossing"]).strftime("%d.%m.%Y")
        verdict = f"Pragul de semnal a fost atins la {crossing}. Confirmarea cere extrageri viitoare."
    evidence = f"Scor maxim {peak} · scor final {end_score} · prag {threshold:g}."
    expert_scores = real["expert_log_e"]
    best = max(expert_scores, key=expert_scores.get)
    pattern = f"Cel mai mare scor final pe un singur grup a fost {_e_score(expert_scores[best])}, pentru {_PATTERNS[best]}."
    scheme = series["scheme"]
    if scheme:
        metric = "ticket"
        context = (f"Cod {scheme['code']} · {scheme['variants']} variante · pool de {series['pool_size']} numere. "
                   "Tabelul numără extragerile în care cel puțin o variantă din schemă "
                   "a prins 3, 4 sau 5 numere principale ori mai multe.")
        if series["key"] == "loto_5_40":
            context += " La 5/40 se iau în calcul toate cele șase numere extrase."
    else:
        metric = "pool"
        context = (f"Pool de {series['pool_size']} numere. Tabelul numără extragerile cu cel puțin "
                   "3, 4 sau 5 numere principale în pool.")
    fields = [(f"{metric}_{n}plus", f"{n}+") for n in (3, 4, 5)]
    if series["key"] == "joker_urna2":
        context = "Urna 2 · fiecare metodă a ales o singură bilă înaintea extragerii."
        fields = [("top1", "Bile ghicite")]
    columns = [{"name": "method", "field": "method", "label": "Metodă", "align": "left"}]
    columns += [{"name": key, "field": key, "label": label, "align": "right"} for key, label in fields]
    rows = [{"method": label, **{key: real[arm][key] for key, _ in fields}}
            for arm, label in (("model", "Detector de tipare"), ("frequency", "Frecvență cumulată"))]
    if any(type(row[key]) is not int or not 0 <= row[key] <= real["draws"]
           for row in rows for key, _ in fields):
        raise ValueError("invalid hit count")
    return span, verdict, evidence, pattern, context, columns, rows


def _joker_portfolio_note(series, path):
    if series["key"] != "joker_urna1":
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        real = series["real"]
        if report["csv_sha256"] != series["csv_sha256"] or not series["csv_sha256"]:
            return None
        if any(report["test_" + field] != real[field] for field in ("start", "end", "dates", "draws")):
            return None
        codes = [zone["code"] for zone in report["zones"]]
        if codes != [34, 45]:
            return None
        draws = report["test_draws"]
        model = report["counts"]["model"]["any_prize"]
        frequency = report["counts"]["frequency"]["any_prize"]
        if any(type(count) is not int or not 0 <= count <= draws for count in (model, frequency)):
            return None
        favorable = report["uniform"]["favorable"]["any_prize"]
        total = report["uniform"]["denominator"]
        if type(total) is not int or type(favorable) is not int or total <= 0 or not 0 <= favorable <= total:
            return None
        chance = f"{favorable / total:.2%}".replace(".", ",")
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return None
    return (f"Cod {codes[0]} + Cod {codes[1]}, pe același bilet. Într-o verificare retrospectivă separată, "
            f"detectorul a prins cel puțin un premiu la {model} din {draws} de extrageri, iar frecvența "
            f"cumulată la {frequency} din {draws}. Șansa exactă la cel puțin un premiu pentru această "
            f"combinație de scheme este de {chance} pe extragere uniformă.")


def _joint_windows(series, path):
    """Read the sixteen Joker comparisons only when all use the displayed archive."""
    if series["key"] != "joker_urna1":
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        archive = report["archive"]
        if not series["csv_sha256"] or archive["csv_sha256"] != series["csv_sha256"]:
            return None
        if archive["end"] != series["real"]["end"]:
            return None
        geometry = report["geometry"]
        if [zone["code"] for zone in geometry["zones"]] != [34, 45]:
            return None
        favorable, total = geometry["favorable"], geometry["denominator"]
        if type(total) is not int or type(favorable) is not int or not 0 < favorable < total:
            return None
        chance = favorable / total
        cells = {(c["test_pct"], c["train_pct"]): c for c in report["cells"]}
        if len(report["cells"]) != len(_HISTORY_WINDOWS) ** 2:
            return None
        views = {}
        for test_pct in _HISTORY_WINDOWS:
            rows = []
            cells_for_period = [cells[test_pct, train_pct] for train_pct in _HISTORY_WINDOWS]
            first = cells_for_period[0]
            start = date.fromisoformat(first["start"])
            end = date.fromisoformat(first["end"])
            draws = first["draws"]
            if type(draws) is not int or draws < 1 or start > end or first["end"] != archive["end"]:
                return None
            for cell in cells_for_period:
                if any(cell[k] != first[k] for k in ("start", "end", "dates", "draws")):
                    return None
                wins, frequency = cell["wins"], cell["frequency_wins"]
                if any(type(n) is not int or not 0 <= n <= draws for n in (wins, frequency)):
                    return None
                rows.append({"training": f"{cell['train_pct']}%", "wins": wins, "frequency": frequency,
                             "rate": f"{wins / draws:.2%}".replace(".", ",")})
            expected = f"{draws * chance:.2f}".replace(".", ",")
            span = f"{draws} extrageri între {start:%d.%m.%Y} și {end:%d.%m.%Y}. La întâmplare se așteaptă {expected} extrageri cu premiu."
            crossings = [str(cell["train_pct"]) + "%" for cell in cells_for_period if cell["first_crossing"] is not None]
            if crossings:
                verdict = "Pragul statistic a fost atins pentru istoricul de " + ", ".join(crossings) + "."
            else:
                verdict = "Niciuna dintre cele patru alegeri de istoric nu a atins pragul statistic ajustat pentru cele 16 comparații."
            views[test_pct] = span + " " + verdict, rows
        return chance, views
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return None


def _show_joint_windows(chance, views):
    ui.separator()
    ui.label("Joker Cod 34 + Cod 45 · selecția după cele două urne").classes("text-subtitle1")
    chance_text = f"{chance:.2%}".replace(".", ",")
    ui.label("Metoda ține cont de numerele principale care au apărut împreună cu fiecare bilă Joker și compară "
             "biletele candidate după șansa estimată de premiu în cele două zone. Fiecare rând folosește "
             "doar procentul indicat din cele mai recente zile de extragere disponibile la momentul alegerii. "
             "Se numără fiecare extragere la care oricare dintre cele 14 variante obține cel puțin un premiu. "
             f"Șansa exactă a biletului la o extragere uniformă este de {chance_text}.").classes("text-body2")
    periods = {pct: f"Ultimele {pct}% din zilele eligibile" for pct in _HISTORY_WINDOWS}
    periods[100] = "Toate zilele eligibile"
    period = ui.select(periods, value=30, label="Perioada de evaluare").classes("w-full sm:w-96")
    columns = [{"name": key, "field": key, "label": label, "align": "left" if key == "training" else "right"}
               for key, label in (("training", "Istoric folosit"), ("wins", "Extrageri cu premiu"),
                                  ("rate", "Rată"), ("frequency", "Prin frecvență"))]
    span, rows = views[30]
    summary = ui.label(span).classes("text-caption")
    table = ui.table(columns=columns, rows=rows, row_key="training",
                     pagination={"rowsPerPage": 0}).props("dense flat hide-bottom").classes("w-full")

    def on_period(event):
        span, rows = views[event.value]
        summary.set_text(span)
        table.rows = rows

    period.on_value_change(on_period)


def _adaptive_windows(series, path):
    if series["key"] != "joker_urna1":
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        archive, geometry = report["archive"], report["geometry"]
        if (not series["csv_sha256"] or archive["csv_sha256"] != series["csv_sha256"]
                or archive["end"] != series["real"]["end"]
                or [z["code"] for z in geometry["zones"]] != [34, 45]):
            return None
        probability = geometry["favorable"] / geometry["denominator"]
        if not 0 < probability < 1:
            return None
        protocol = report["protocol"]
        warmup, shadow, half_life = (protocol[k] for k in ("number_warmup_dates", "shadow_dates", "half_life_draw_dates"))
        threshold = protocol["primary_e_threshold"]
        if (protocol["primary_test_pct"] != 100 or not math.isfinite(threshold) or threshold <= 1
                or any(type(n) is not int or n < 1 for n in (warmup, shadow, half_life))):
            return None
        method = (f"Primele {warmup} de zile formează istoricul inițial. În următoarele {shadow} de zile, "
                  "se compară biletele pe care le-ar fi ales fiecare fereastră. Apoi, înaintea fiecărei zile, "
                  "metoda alege fereastra cu cele mai bune rezultate anterioare. Ponderea unei zile se "
                  f"înjumătățește după {half_life} de zile de extragere. Toate extragerile din aceeași zi primesc același bilet.")
        periods = sorted(report["periods"], key=lambda item: item["test_pct"])
        if [p["test_pct"] for p in periods] != list(_HISTORY_WINDOWS):
            return None
        rows = []
        for period in periods:
            pct, draws, wins = period["test_pct"], period["draws"], period["wins"]
            if (period["end"] != archive["end"] or not 0 < period["dates"] <= draws
                    or type(wins) is not int or not 0 <= wins <= draws):
                return None
            rows.append({
                "period": "Toată perioada" if pct == 100 else f"Ultimele {pct}%",
                "draws": draws, "wins": wins, "rate": f"{wins / draws:.2%}".replace(".", ","),
                "expected": f"{draws * probability:.2f}".replace(".", ","),
            })
        full = periods[-1]
        choices = [{"training": f"{pct}%", "days": full["selection_dates"][str(pct)],
                    "fixed": full["fixed_wins"][str(pct)]} for pct in _HISTORY_WINDOWS]
        if (any(type(r["days"]) is not int or not 0 <= r["days"] <= full["dates"]
                or type(r["fixed"]) is not int or not 0 <= r["fixed"] <= full["draws"] for r in choices)
                or sum(r["days"] for r in choices) != full["dates"]):
            return None
        if full["dates"] != archive["eligible_dates"] or full["draws"] != archive["eligible_draws"]:
            return None
        start, end = (date.fromisoformat(full[k]) for k in ("start", "end"))
        if start > end:
            return None
        span = f"Perioada integrală cuprinde {full['dates']} zile de extragere, între {start:%d.%m.%Y} și {end:%d.%m.%Y}."
        if full["first_crossing_primary"] is None:
            verdict = "Testul pe întreaga perioadă nu a demonstrat o frecvență a premiilor peste întâmplare."
        else:
            crossing = date.fromisoformat(full["first_crossing_primary"])
            if not start <= crossing <= end:
                return None
            verdict = f"Testul pe întreaga perioadă a trecut pragul la {crossing:%d.%m.%Y}. Confirmarea cere extrageri noi."
        peak = _e_score(full["peak_log_e"])
        return rows, choices, f"{span} {verdict} Scor maxim {peak} la un prag de {threshold:g}.", method
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _show_adaptive_windows(rows, choices, summary, method):
    ui.separator()
    ui.label("Joker Cod 34 + Cod 45 · alegerea istoricului înainte de extragere").classes("text-subtitle1")
    ui.label(method).classes("text-body2")
    titles = (("period", "Perioadă evaluată"), ("draws", "Extrageri"), ("wins", "Cu premiu"),
              ("rate", "Rată"), ("expected", "Așteptate la întâmplare"))
    columns = [{"name": k, "field": k, "label": v, "align": "left" if k == "period" else "right"} for k, v in titles]
    ui.table(columns=columns, rows=rows, row_key="period", pagination={"rowsPerPage": 0}).props(
        "dense flat hide-bottom").classes("w-full")
    ui.label(summary).classes("text-body2")
    titles = (("training", "Istoric"), ("days", "Zile în care a fost ales"),
              ("fixed", "Extrageri cu premiu dacă se folosea mereu"))
    columns = [{"name": k, "field": k, "label": v, "align": "left" if k == "training" else "right"} for k, v in titles]
    ui.table(columns=columns, rows=choices, row_key="training", pagination={"rowsPerPage": 0}).props(
        "dense flat hide-bottom").classes("w-full")


def overlap_patterns_panel(initial_key):
    def populate():
        try:
            study = json.loads(_STUDY.read_text(encoding="utf-8"))
            threshold = study["protocol"]["e_threshold"]
            if not math.isfinite(threshold) or threshold <= 1:
                raise ValueError("invalid threshold")
            series = {item["key"]: item for item in study["series"]}
            options = {key: item["name"] for key, item in series.items()}
            if not options:
                raise ValueError("empty report")
        except (OSError, KeyError, TypeError, ValueError):
            ui.label("Raportul cu rezultate arhivate este indisponibil.").classes("text-warning")
            return
        ui.label("Detectorul verifică dacă numerele unor grupuri stabilite din trecut reapar mai des, "
                 "mai rar sau în grupuri mai mari decât ar explica întâmplarea. "
                 "Testul folosește ultimele 30% din zilele eligibile ale fiecărui joc.").classes("text-body2")
        choice = ui.select(options, value=initial_key if initial_key in options else next(iter(options)),
                           label="Joc sau urnă analizată").classes("w-full sm:w-96")
        body = ui.column().classes("w-full gap-1")

        def show_result():
            body.clear()
            with body:
                try:
                    span, verdict, evidence, pattern, context, columns, rows = _result(series[choice.value], threshold)
                except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
                    ui.label("Rezultatul pentru această serie este incomplet.").classes("text-warning")
                    return
                ui.label(span).classes("text-caption")
                ui.label(verdict).classes("text-subtitle1")
                ui.label(evidence).classes("text-body2")
                ui.label(pattern + " Pragul ține cont de cele 14 serii testate și se aplică scorului combinat.").classes("text-caption")
                ui.label(context).classes("text-body2")
                ui.table(columns=columns, rows=rows, row_key="method", pagination={"rowsPerPage": 0}).props(
                    "dense flat hide-bottom").classes("w-full")
                ui.label("Frecvența cumulată folosește aparițiile fiecărui număr până la ziua anterioară. "
                         "Comparația descrie rezultatele din arhivă.").classes("text-caption")
                if note := _joker_portfolio_note(series[choice.value], _PORTFOLIO):
                    ui.label(note).classes("text-body2")
                if joint := _joint_windows(series[choice.value], _JOINT):
                    _show_joint_windows(*joint)
                if adaptive := _adaptive_windows(series[choice.value], _ADAPTIVE):
                    _show_adaptive_windows(*adaptive)

        choice.on_value_change(lambda _: show_result())
        show_result()

    with ui.expansion("Tipare între extrageri · rezultate pe joc", value=False).classes("w-full") as panel:
        container = ui.column().classes("w-full gap-2")

    def on_open(event):
        if event.value and not container.default_slot.children:
            with container:
                populate()

    panel.on_value_change(on_open)
