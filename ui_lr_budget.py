"""Generate the nearest official LR zone, or a certified portfolio when it dominates inside the typed amount."""

import asyncio
import logging
import hashlib
import json
from collections import Counter
from datetime import date, datetime
from zoneinfo import ZoneInfo
from math import comb, isfinite
import sqlite3

from nicegui import run, ui

from covering.diverse_649 import DIVERSE_MODE, coverage_counts
from covering.lr_budget import (
    ANY_PRIZE, CERTIFIED_PORTFOLIO_MODE, DEFAULT_BUDGET_LEI, FOUR_PLUS, SINGLE_SCHEME_MODE, budget_in_bani,
    budget_in_lei, played_joker_slots, recommend_games, scheme_budget_bounds_bani, scoring_width,
    official_layout_options, selects_official_layout,
)
from covering.lr_pool_budget import positional_recipe
from covering.lr_pool_ranking import LR_RESTRICTED_RANGE
from covering.lr_refinement_status import merge_refinements, refinement_complete
from loto_enterprise.core.diverse_forecast_649 import live_simple_day
from loto_enterprise.core.lr_budget_forecast import playable_plan_order, recommend_playable_games
from loto_enterprise.core.lr_draw_prices import (
    NEW_YEAR_DAY, SPECIAL_DAY, auto_reference_lei, effective_price_bani, is_special_day,
    maximum_draw_budget_bani, minimum_simple_budget_bani, unit_price_bani,
)
from loto_enterprise.core.lr_pattern_auto import PATTERN_POLICY, ALL_NAMES as RANKING_NAMES
from loto_enterprise.core.lr_auto_catalog import _final_price, choose_auto_ticket
from loto_enterprise.core.lr_simple_auto import SIMPLE_MODE, simple_label, simple_quote
from loto_enterprise.core.lr_played_portfolio import ticket_codes
from loto_enterprise.core.lr_prospective import latest_validated_recommendations
from loto_enterprise.core.lr_range_analysis import RANGES, compare_budget_ranges
from loto_enterprise.core.lotteries import games_for_country, require_lottery
from loto_enterprise.core.lr_ticket_experts import ONLINE_TICKET_EXPERTS
from loto_enterprise.core.ro_text import count, lei_text
from ui_lr_portfolio import _percent, _price, bind_copy_button, lr_layout_label
from ui_lr_rebench import lr_rebench_decisions, lr_selection_note
from ui_lr_walk_forward import lr_validation_notes
from ui_shared import report_restricted_range


_LATEST_POOLS = "_lr_latest_recommendation_pools"
_OBJECTIVES = {FOUR_PLUS: "4+ pe o variantă", ANY_PRIZE: "Orice premiu"}
LR_RESTRICTED_BASE = f"{LR_RESTRICTED_RANGE[0]}–{LR_RESTRICTED_RANGE[1]}"
LR_RESTRICTED_LABEL = f"Pool restrâns între {LR_RESTRICTED_RANGE[0]} și {LR_RESTRICTED_RANGE[1]}"


def _columns(fields):
    return [
        {"name": key, "field": key, "label": label, "align": "left"}
        for key, label in fields
    ]


def _bench_method(selection):
    return _bench_origin(selection) + lr_selection_note(selection)


def _bench_origin(selection):
    method = selection["method"]
    if selection.get("source") in RANKING_NAMES:
        return f"{method} · ales de Auto pe variante jucate"
    if selection.get("source") == ONLINE_TICKET_EXPERTS:
        return f"{method} · Urna 2 evaluată separat"
    if selection.get("source") == "lr_rebench":
        return f"{method} · din Re-Bench pentru această selecție"
    if selection.get("source") == "lr_rebench_reference":
        return f"{method} · metoda de referință a pool-ului direct din Re-Bench"
    if selection.get("no_decision"):
        return f"{method} (lipsește decizia Re-Bench)"
    return f"{method} (Re-Bench)"


def _ticket_validation(plan, result, *, auto_job=None):
    game = plan["game"]
    if (not result or result.get("game") != game or not result.get("history_hash")
            or result["history_hash"] != plan["forecast"].get("history_hash")):
        raise ValueError(f"Biletul pentru {game} și validarea nu au același istoric.")
    summary = result["summary"]
    if not summary.get("objective_evaluated") or not summary.get("evaluated"):
        raise ValueError(f"Validarea pentru {game} nu conține extrageri evaluabile.")
    settings = result["settings"]
    if settings.get("budget_mode") != plan.get("budget_mode"):
        raise ValueError(f"Regula de alegere a codului pentru {game} diferă între validare și bilet.")
    if plan.get("budget_mode") == SINGLE_SCHEME_MODE:
        codes = ticket_codes(plan["tickets"])
        if (codes != [[result.get("scheme_code")]] or result["scheme_code"] != settings.get("scheme")
                or plan["budget_bani"] != budget_in_bani(settings["budget_lei"])
                or plan["price_bani"] != result.get("price_bani") or plan["variants"] != result.get("variants")):
            raise ValueError(f"Codul, costul sau numărul de variante pentru {game} diferă între validare și bilet.")
    elif plan.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
        if (result.get("scheme_code") != settings.get("scheme")
                or result.get("ticket_codes") != ticket_codes(plan["tickets"])
                or plan["budget_bani"] != budget_in_bani(settings["budget_lei"])
                or plan["price_bani"] != result.get("price_bani") or plan["variants"] != result.get("variants")):
            raise ValueError(f"Portofoliul, costul sau numărul de variante pentru {game} diferă între validare și bilet.")
    uses_range = auto_job is not None or ("restricted" in settings and settings["restricted"] is not False)
    bounds = report_restricted_range(settings, result)
    actual_bounds = plan["forecast"].get("number_range")
    if (bounds is None or (uses_range and bounds != LR_RESTRICTED_RANGE)
            or (settings.get("restricted") and actual_bounds not in (LR_RESTRICTED_RANGE, list(LR_RESTRICTED_RANGE)))):
        raise ValueError(f"Intervalul validării pentru {game} diferă de intervalul biletului solicitat.")
    evidence = {key: result[key] for key in ("game", "source", "settings", "scheme_code", "history_hash", "summary")}
    if selects_official_layout(plan.get("budget_mode")):
        evidence.update(price_bani=result["price_bani"], variants=result["variants"])
    if plan.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
        evidence["ticket_codes"] = result["ticket_codes"]
    if auto_job is not None:
        compared = auto_job["auto_options_result"]
        matched = ("scheme", "budget_lei", "budget_mode", "objective", "lookback", "dynamic", "hit_target", "joker_size",
                   "inverse", "restricted", "selection_policy")
        if (report_restricted_range(settings, compared) != LR_RESTRICTED_RANGE
                or any(settings.get(key) != auto_job.get(key) for key in matched)
                or result.get("scheme_code") != auto_job["scheme"]
                or compared["inverse"] != auto_job["inverse"] or compared["restricted"] != auto_job["restricted"]
                or compared["fixed_share"] != (auto_job.get("selection_policy") == ONLINE_TICKET_EXPERTS)):
            raise ValueError(f"Validarea pentru {game} nu corespunde opțiunilor Auto ale biletului.")
        receipt = {key: compared[key] for key in ("inverse", "restricted", "fixed_share", "hits", "evaluated",
                                                  "days", "first_date", "last_date", "validation_start")}
        if "restricted_range" in compared:
            receipt["restricted_range"] = compared["restricted_range"]
        evidence["settings"] = {**settings, "auto_options_result": receipt}
        if "omitted_indices" in result:
            evidence["omitted_indices"] = result["omitted_indices"]
    return evidence


def _ticket_hit_counts(summary, game, first_threshold):
    maximum = require_lottery(game, "RO").pick_n
    return " · ".join(
        f"{k}+ · {summary[f'ticket_{k}plus']}/{summary['evaluated']}"
        for k in range(first_threshold, maximum + 1) if f"ticket_{k}plus" in summary
    )


def _show_chronological_checks(choice):
    """Always show the same probes, including the ones that lost."""
    chrono = choice["chronological"]
    residual = choice.get("residual_test") or {}
    earlier = residual.get("earlier_validation", choice["validation"])
    portfolio = chrono.get("original_test", earlier)
    slip = (choice.get("dynamic_slips") or {}).get("validation")
    mix = choice.get("integral_adaptive")
    floor = choice.get("integral_floor")
    ui.label(f"Test cronologic · ultimele {portfolio['rows']} extrageri").classes("text-body2 text-weight-bold")
    ui.label("Stânga arată reperul ales înainte de test. Dreapta arată rezultatul fiecărei reguli, "
             "inclusiv al celor respinse.").classes("text-caption")
    for label, probe in (("Selector integral optimizat", floor),
                         ("Portofoliu integral", portfolio), ("Schimb de bilet", slip),
                         ("Filtru de acoperire", choice.get("prefix_test")),
                         ("Model bayesian zilnic", residual.get("validation")),
                         ("Selecție zilnică adaptivă", mix and {"after": mix["adaptive_hits"]}),
                         ("Integral + adaptiv", mix),
                         ("Integral + adaptiv cu toleranță", mix and mix["steady"])):
        if not probe:
            continue
        old4, old5 = probe["before"] if "before" in probe else mix["before"]
        new4, new5 = probe["after"]
        ui.label(f"{label} · 4+ {old4} → {new4} · 5+ {old5} → {new5}").classes("text-body2")
    if (choice.get("distinct_control") or choice.get("fusion") or {}).get("promoted"):
        return
    if floor:
        reasons = {
            "control": "Selectorul optimizat nu a crescut 5+ cu păstrarea pragului de 4+.",
            "incumbent": "Selectorul optimizat păstrează biletul activ.",
            "history": "Selectorul optimizat a crescut 5+ în test, dar biletul pierde pe cel puțin o perioadă verificată.",
            "coverage": "Selectorul optimizat a crescut 5+ în test, dar nu a trecut verificarea finală a biletului.",
            "activated": "Selectorul optimizat a crescut 5+ și a păstrat pragurile pe istoric și pe bilet.",
        }
        ui.label(reasons[floor["status"]]).classes("text-body2 text-weight-bold")
        if floor["source"] == "joker26":
            ui.label("La Joker, ultimele 26 de zile de extragere încheiate decid între votul zilnic "
                     "și frecvența pe tot istoricul.").classes("text-caption")
    if mix and not (floor and floor["promoted"]):
        ui.label("Combinațiile aleg un singur pachet înaintea fiecărei zile. A doua reacționează "
                 "mai lent la diferențe izolate la 4+.").classes("text-caption")
        status = {
            "control": "Nicio combinație nu a crescut 5+ cu cel puțin același număr de rezultate la 4+.",
            "incumbent": "Combinația păstrează selecția existentă pentru ziua următoare.",
            "history": "Combinația a crescut 5+ în test, dar biletul propus pierde pe istoric.",
            "coverage": "Combinația a crescut 5+ în test, dar biletul nu a trecut verificarea finală a acoperirii și a scorului.",
            "activated": "Combinația a crescut 5+ în test și a trecut toate verificările biletului.",
        }
        ui.label(status[mix["status"]]).classes("text-caption")
    if residual.get("promoted"):
        ui.label("Modelul bayesian a crescut 5+ în test și a trecut verificarea pe istoricul complet.").classes("text-body2")
    elif residual.get("qualified"):
        ui.label("Modelul bayesian a crescut 5+ în test, dar a fost respins la verificarea "
                 "istoricului și a acoperirii biletului.").classes("text-caption")


def _show_extended_check(result):
    ui.label(f"Joker · istoric extins · {result['evaluated']:,} extrageri".replace(",", ".")).classes(
        "text-body2 text-weight-bold")
    if result["before"] is None:
        ui.label("Am păstrat selecția curentă. Pentru acest bilet lipsește o comparație "
                 "directă pe întreaga perioadă.").classes("text-caption")
        return
    old4, old5 = result["before"]
    new4, new5 = result["after"]
    ui.label(f"Ambele metode recalculate de la început · 4+ {old4} → {new4} · "
             f"5+ {old5} → {new5}").classes("text-body2")
    reason = {
        "activated": "Au crescut rezultatele la 5+ fără pierderi la 4+. Prețul rămâne același.",
        "extended": "Propunerea nu a crescut 5+ cu cel puțin același scor la 4+.",
        "history": "Pe unul dintre intervalele recente, scorul propunerii a scăzut.",
        "coverage": "Propunerea ar fi redus acoperirea matematică a biletului.",
    }
    ui.label(reason[result["status"]]).classes("text-caption")


def _show_extended_slip(result):
    check = result.get("control")
    if check:
        old4, old5 = check["before"]
        new4, new5 = check["after"]
        ui.label(f"Schimb ales înaintea ultimelor {check['rows']} extrageri · "
                 f"4+ {old4} → {new4} · 5+ {old5} → {new5}").classes("text-caption")
    if result["status"] == "control":
        ui.label("Am păstrat biletul. Schimbul ales înaintea testului a pierdut "
                 "rezultate pe intervalul de control.").classes("text-body2")
        return
    n = result["training"] + result["wfv"]
    ui.label(f"Istoric extins · {n:,} extrageri".replace(",", ".")).classes("text-body2 text-weight-bold")
    if result["promoted"]:
        old4, old5 = result["before"]
        new4, new5 = result["after"]
        ui.label(f"Comparație retrospectivă · 4+ {old4} → {new4} · "
                 f"5+ {old5} → {new5}").classes("text-body2")
        ui.label(f"Scorul însumează {result['training']} extrageri istorice și "
                 f"{result['wfv']} extrageri cu WFV reinițializat. La ambele praguri, acoperirea "
                 "biletului următor a rămas cel puțin la fel de mare.").classes("text-caption")
    elif result["status"] == "history":
        ui.label("Am păstrat biletul. Fiecare schimb propus a pierdut la 4+ sau 5+ "
                 "pe cel puțin un interval recent.").classes("text-caption")
    else:
        ui.label("Am păstrat biletul. Schimburile care au trecut testul pe istoric "
                 "ar fi redus acoperirea matematică.").classes("text-caption")
    if result["gap"]:
        ui.label(f"Între cele două perioade au rămas {result['gap']} extrageri "
                 "în afara comparației.").classes("text-caption")


def _show_joint_choice(choice):
    def percent(count):
        return f"{100 * count / choice['denominator']:.5f}%".replace(".", ",")

    four, five = choice["previous_hits"]
    new_four, new_five = choice["selected_hits"]
    old_p4, old_p5 = map(percent, choice["previous_counts"])
    p4, p5 = map(percent, choice["selected_counts"])
    ui.label(f"Scor istoric pe {choice['evaluated']} extrageri · 4+ {four} → {new_four} · "
             f"5+ {five} → {new_five}").classes("text-body2")
    ui.label(f"Probabilitate pe extragere · 4+ {old_p4} → {p4} · 5+ {old_p5} → {p5}").classes("text-body2")
    if choice.get("discovery"):
        chrono = choice.get("chronological")
        if chrono:
            extended = choice.get("joker_extended") or {}
            exchange = choice.get("extended_slip") or {}
            fusion = choice.get("distinct_control") or choice.get("fusion") or {}
            active_extended = extended.get("promoted") or exchange.get("promoted") or fusion.get("promoted")
            optimized = (choice.get("integral_floor") or {}).get("promoted")
            bayes = (choice.get("residual_test") or {}).get("promoted")
            refit = (choice.get("dynamic_slips") or {}).get("promoted") and not bayes
            key = choice["validation"]["calibration"]["selected"] if refit or bayes else chrono["candidate"]
            label = key if key.startswith("LR ") else "Simple · " + simple_label(key)
            kind = "Schimb de bilet" if refit else "Model bayesian zilnic" if bayes else "Portofoliu integral"
            if not optimized and not active_extended:
                ui.label(f"{kind} · metodă aleasă înaintea testului · {label}").classes("text-body2 text-weight-bold")
            combined = (choice.get("integral_adaptive") or {}).get("promoted")
            if refit and not combined and not optimized and not active_extended:
                active = simple_label(choice.get("selected_key", choice["selected"]))
                ui.label(f"Bilet activ după recalcularea pe tot istoricul · {active}").classes("text-body2")
            policy = {} if refit or bayes or optimized or active_extended else (chrono.get("auto_policy") or {})
            tie = policy.get("ties", {}).get(str(choice.get("recent_start")))
            if tie:
                counts = tie["covered_5"]
                low, high = min(counts.values()), max(counts.values())
                if high != low:
                    ui.label(f"La egalitate pe istoric la 5+ și 4+, cea mai mare acoperire la 5+ a fost "
                             f"{high} din {choice['denominator']} rezultate posibile, față de {low} "
                             "pentru cea mai mică.").classes("text-caption")
                else:
                    ui.label(f"Fiecare candidat la egalitate acoperă {high} rezultate la 5+.").classes("text-caption")
        elif choice.get("hybrid"):
            changed = choice["selected"] != choice["reference"]
            status = "Selecția s-a schimbat." if changed else "S-a păstrat selecția anterioară."
            ui.label(f"Comparația include învățarea online și combinațiile cu metodele existente. {status}").classes("text-caption")
        if (choice.get("slip_exchange") and not choice.get("fusion")
                and not choice.get("distinct_control") and choice["selected"] != choice["reference"]):
            ui.label("Pachetul folosește un bilet întreg din altă repartizare. "
                     "Suma și numărul de variante se păstrează.").classes("text-caption")
        ui.label("Scorul numără extragerile în care cel puțin o variantă plătită a atins pragul.").classes("text-caption")
        if (check := choice.get("validation")) and "before" in check:
            if chrono:
                _show_chronological_checks(choice)
                if extended and not choice.get("distinct_control"):
                    _show_extended_check(extended)
                if exchange and not fusion.get("promoted"):
                    _show_extended_slip(exchange)
                if fusion.get("promoted"):
                    old, new = fusion["before"], fusion["after"]
                    games = {"fixed_share_649": "6/49", "fixed_share_540": "5/40", "fixed_share_joker": "Joker"}
                    game = games.get(fusion.get("method"))
                    title = f"{game} · Auto cu Fixed Share" if game else "Auto cu Standard și Fixed Share"
                    if fusion.get("method") == "joker_distinct":
                        title = "Joker · la acest buget"
                    elif fusion.get("method") == "cross_budget":
                        title = f"{fusion['game']} · la acest buget"
                    ui.label(f"{title} · {fusion['rows']} de extrageri de control · "
                             f"4+ {old[0]} → {new[0]} · 5+ {old[1]} → {new[1]}").classes("text-body2 text-weight-bold")
                    if fusion.get("method") == "cross_budget":
                        ui.label(f"Extrageri distincte cu 5+ în plus față de toate bugetele de referință "
                                 f"· {fusion['new_draws']}").classes("text-body2")
                        ui.label("Am eliminat repetările între bugete și tarife. Rezultatul este retrospectiv.").classes("text-caption")
                        count = fusion["changed"]
                        changed = "o variantă" if count == 1 else f"{count} variante"
                        decision = (f"Auto a modificat {changed} folosind schema {fusion['code']}. "
                                    "Costul rămâne același. Acoperirea la 4+ și 5+ se păstrează sau crește.")
                    elif fusion.get("method") == "joker_distinct":
                        ui.label(f"Joker · extrageri distincte cu 5+ adăugate la totalul celor zece bugete "
                                 f"· {fusion['new_draws']}").classes("text-body2")
                        ui.label("Am comparat retrospectiv bugetele. Fiecare extragere contează o singură "
                                 "dată, indiferent de tarif.").classes("text-caption")
                        decision = (f"Auto a preluat o variantă din schema {fusion['code']}. "
                                    "Costul și bilele Joker rămân aceleași. Acoperirea la 4+ și 5+ se păstrează sau crește.")
                    elif game == "Joker":
                        ui.label("Controlul păstrează selecția Integral. Auto a ales schimbul pe tot istoricul WFV. "
                                 "Rezultatul este exploratoriu.").classes("text-caption")
                        decision = (f"Auto a înlocuit un număr în schema {fusion['code']}. "
                                    "Bila Joker, costul și acoperirea la 4+ și 5+ rămân aceleași.")
                    elif game:
                        ui.label("În control, Fixed Share redistribuie numerele pe întregul pachet. "
                                 "Pentru biletul actual, Auto a selectat variante din acest pachet după "
                                 "recalcularea pe tot istoricul WFV. Rezultatul este exploratoriu.").classes("text-caption")
                        count = fusion["changed"]
                        changed = "o variantă simplă" if count == 1 else f"{count} variante simple"
                        decision = (f"Auto a modificat {changed}. Costul rămâne același. "
                                    "Acoperirea la 4+ și 5+ se păstrează sau crește.")
                    else:
                        ui.label("Am comparat regulile pe acest istoric. Rezultatul este exploratoriu.").classes("text-caption")
                        decision = (f"Auto a înlocuit {fusion['changed']} variante simple cu variante din schema "
                                    f"{fusion['code']}. Costul rămâne același.")
                elif exchange.get("promoted"):
                    decision = "Schimb activ pe un bilet întreg. Prețul și numărul variantelor rămân aceleași."
                elif active_extended:
                    route = "consens" if extended["next_source"] == "paid_consensus" else "vot zilnic sau frecvență"
                    decision = f"Selecție activă pentru următoarea zi · {route} pe ultimele 26 de zile de extragere."
                elif optimized:
                    name = choice.get("selected_key", choice["selected"])
                    label = name if name.startswith("LR ") else simple_label(name)
                    decision = f"Selecție activă pentru următoarea zi · {label}"
                elif combined:
                    name = choice.get("selected_key", choice["selected"])
                    label = name if name.startswith("LR ") else simple_label(name)
                    rule = "cu toleranță" if choice["integral_adaptive"]["rule"] == "steady" else "strictă"
                    decision = f"Combinația {rule} a ales pentru următoarea zi · {label}"
                elif refit:
                    frozen = check["calibration"]
                    if frozen.get("reference") == frozen["selected"]:
                        decision = ("În test, regula a păstrat biletul inițial. Schimbul care a crescut "
                                    "scorul la 5+ a apărut abia la recalcularea pe tot istoricul.")
                    else:
                        decision = ("Schimbul unui bilet întreg a crescut scorul istoric la 5+. "
                                    "Testul separat măsoară regula de selecție înainte de recalculare.")
                elif bayes:
                    decision = "Selecția activă folosește modelul bayesian zilnic."
                elif chrono["promoted"]:
                    decision = "Metoda testată a fost activată."
                elif not check["accepted"]:
                    decision = "Am păstrat selecția anterioară deoarece cel puțin un scor a scăzut în test."
                elif not chrono["gained_five"]:
                    decision = "Am păstrat selecția anterioară deoarece 5+ nu a crescut în test."
                else:
                    scores = chrono["scores"][key]
                    if any(new < old for old, new in zip(choice["previous_hits"], scores)):
                        reason = "un scor a scăzut pe întregul istoric"
                    elif not choice["eligible"]:
                        reason = "un scor a scăzut în a doua jumătate sau în ultimul sfert"
                    else:
                        reason = "acoperirea sau scorul final nu a permis schimbarea"
                    decision = f"Am păstrat selecția anterioară deoarece {reason}."
                ui.label(decision).classes("text-body2")
                if choice.get("distinct_control"):
                    ui.label("Clasamentele zilnice folosesc numai extrageri anterioare. Am ales regula după "
                             "compararea rezultatelor de control. Avantajul predictiv rămâne neconfirmat.").classes("text-caption")
                else:
                    ui.label("Testul folosește numai date anterioare zilei evaluate. "
                             "Scorul istoric de mai sus privește biletul activ.").classes("text-caption")
            else:
                old4, old5 = check["before"]
                new4, new5 = check["after"]
                ui.label(f"Test separat pe ultimele {check['rows']} extrageri · 4+ {old4} → {new4} · "
                         f"5+ {old5} → {new5}").classes("text-body2")
                ui.label("În acest test, metoda a fost aleasă înaintea perioadei verificate. "
                         "Selecția curentă folosește tot istoricul.").classes("text-caption")
                if choice.get("hybrid") and not check["accepted"]:
                    ui.label("Unul dintre scoruri a scăzut în test. Metoda anterioară rămâne activă.").classes("text-caption")
    ui.label("Comparația privește numerele principale din variantele plătite. "
             "La Joker, bila suplimentară se evaluează separat.").classes("text-caption")


def _show_auto_choice(evidence):
    if trial := evidence.get("prediction_trial"):
        expected = f"{trial['expected']:.2f}".replace(".", ",")
        chance = f"{100 * trial['five'] / trial['denominator']:.6f}%".replace(".", ",")
        ui.label("Test manual · învățare online").classes("text-body2 text-weight-bold")
        ui.label(f"În primele 10 numere din clasament au fost {trial['top_hits']} potriviri cumulate "
                 f"în {trial['evaluated']} extrageri. Media teoretică pentru același interval este {expected}.").classes("text-body2")
        ui.label(f"Șansa matematică de 5+ la o extragere este {chance}. "
                 "Pachetul evită suprapunerile la 5+ între variante.").classes("text-body2")
        ui.label("Scorul clasamentului și rezultatul pe o singură variantă se măsoară separat. "
                 "Un avantaj de predicție la 5+ nu a fost confirmat.").classes("text-caption")
        return
    if allocation := evidence.get("joker_allocation"):
        summary = evidence["summary"]
        order = "ordine inversată" if allocation["reversed"] else "ordine inițială"
        if ranks := allocation.get("policy"):
            order = f"pozițiile {ranks[0]} și {ranks[1]} în clasamentul zilnic"
        detail = " · ".join(f"{k}+J exact {summary[f'exact_{k}J']}" for k in range(2, 6))
        ui.label("La Joker, 5+ înseamnă toate cele cinci numere principale pe aceeași variantă. "
                 "Bila suplimentară se verifică separat.").classes("text-caption")
        ui.label(f"Bila Joker pe bilet {summary['played_joker_hits']}/{summary['evaluated']} · "
                 f"{order} · {detail}").classes("text-body2")
        if selection := allocation.get("rank_selection"):
            old, new = selection["reference"], selection["selected"]
            audit = selection["validation"]
            ui.label(f"Joker · extrageri cu premiu {old['any_prize_hits']} → {new['any_prize_hits']} · "
                     f"variante premiate {old['paid_winning_variants']} → {new['paid_winning_variants']}").classes("text-body2")
            ui.label(f"Am comparat {selection['compared']} perechi de poziții pe istoric. "
                     f"Extrageri cu premiu în testul separat al bilei Joker, cu aceleași numere principale · "
                     f"{audit['before']['any_prize_hits']} → {audit['after']['any_prize_hits']}.").classes("text-caption")
    if contest := evidence.get("auto_comparison"):
        simple = contest.get("simple_hits")
        n = contest["evaluated"]
        details = (f"Scheme reduse {contest['reduced_hits']}/{n}" if contest.get("reduced_hits") is not None
                   else "Schema redusă depășește bugetul")
        if simple is not None:
            details += f" · Variante simple {simple}/{n}"
        ui.label(f"Auto · {contest['selected']}").classes("text-body2 text-weight-bold")
        if (contest.get("joint_selection") or {}).get("discovery"):
            # Only the winner was optimized under the joint Auto thresholds.
            # The other initial score is not a replay of the independent manual selector.
            if contest["selected"].startswith("Simple · "):
                other = "scheme reduse", contest.get("reduced_hits"), contest.get("reduced_five")
            else:
                other = "variante simple", simple, contest.get("simple_five")
            kind, four, five = other
            if four is not None and five is not None:
                ui.label(f"Reper inițial în Auto pentru {kind} · 4+ {four}/{n} · 5+ {five}/{n}").classes("text-body2")
            elif contest.get("reduced_hits") is None:
                ui.label("Schema redusă depășește bugetul").classes("text-body2")
        else:
            ui.label(f"Extrageri cu 4+ pe aceeași variantă · {details}").classes("text-body2")
        if joint := contest.get("joint_selection"):
            _show_joint_choice(joint)
        elif baseline := contest.get("baseline"):
            result = evidence["summary"]
            ui.label(f"Scorul anterior și cel ales pe aceleași {n} extrageri · "
                     f"4+ {baseline['ticket_4plus']} → {result['ticket_4plus']} · "
                     f"5+ {baseline['ticket_5plus']} → {result['ticket_5plus']}").classes("text-body2")
        if not joint and (guard := contest.get("promotion")) and not guard["accepted"]:
            ui.label("Auto a păstrat metoda anterioară după verificarea pe a doua jumătate a perioadei.").classes("text-caption")
        ui.label("Rezultatele sunt retrospective. Perioada a fost folosită pentru alegerea metodei.").classes("text-caption")
        return
    if joint := evidence.get("joint_selection"):
        _show_joint_choice(joint)
        return
    if reason := evidence.get("pattern_unavailable"):
        ui.label(reason).classes("text-caption text-warning")
    match = evidence.get("pattern_comparison")
    if not match:
        return
    metric = _OBJECTIVES[evidence["settings"]["objective"]]
    outcome = (RANKING_NAMES[match["selected"]] if match["selected"] in RANKING_NAMES
               else "selecția inițială" if match["pattern_hits"] != match["incumbent_hits"]
               else "selecția inițială, la egalitate")
    ui.label(
        f"Auto · {metric} · {match['evaluated']} extrageri comune. Model probabilistic "
        f"{match['pattern_hits']} · selecție inițială {match['incumbent_hits']}. "
        f"Pentru următoarea extragere se aplică {outcome}."
    ).classes("text-body2 text-weight-bold")
    if match["omitted"]:
        ui.label(f"Extrageri fără rezultat comparabil, omise din ambele scoruri · {match['omitted']}.").classes("text-caption")
    ui.label("Această perioadă a servit la alegerea metodei. Scorul câștigătorului este retrospectiv.").classes("text-caption")


def _show_ticket_validation(evidence):
    summary, settings = evidence["summary"], evidence["settings"]
    daily = settings.get("replay_policy") == "daily" or settings.get("selection_policy") == ONLINE_TICKET_EXPERTS
    policy = "selecția refăcută zilnic" if daily else "metoda fixată înaintea testului"
    if settings.get("selection_policy") in RANKING_NAMES:
        policy = RANKING_NAMES[settings["selection_policy"]] + " · recalculare zilnică"
    layout = lr_layout_label({"scheme": evidence["scheme_code"], **settings}, evidence)
    _show_auto_choice(evidence)
    ui.label(
        f"Validare istorică · {layout} · {policy} · {_date_label(summary['first_date'])} – {_date_label(summary['last_date'])}"
    ).classes("text-subtitle2 text-weight-bold")
    ui.label(
        f"4+ pe aceeași variantă LR jucată atunci · {_rate_label(summary['ticket_4plus'], summary['evaluated'])} "
        "extrageri. "
        f"4+ în pool · {_rate_label(summary['pool_4plus'], summary['evaluated'])}."
    ).classes("text-body2")
    if settings.get("selection_policy") not in RANKING_NAMES:
        for note in lr_validation_notes(summary, "daily" if daily else "fixed"):
            ui.label(note).classes("text-caption")
    if higher := _ticket_hit_counts(summary, evidence["game"], 5):
        ui.label(f"Extrageri cu mai multe potriviri pe aceeași variantă · {higher}").classes("text-body2")
    if settings["objective"] != FOUR_PLUS:
        ui.label(
            f"Obiectiv · {_OBJECTIVES[settings['objective']]} · "
            f"{_rate_label(summary['objective_hits'], summary['objective_evaluated'])} extrageri."
        ).classes("text-body2")
    if missing := summary["rows"] - summary["objective_evaluated"]:
        ui.label(f"Extrageri fără rezultat evaluabil pentru obiectiv · {missing}.").classes("text-caption")


def _ticket_rows(plan):
    return [
        {
            "id": f"{ticket_number}-{zone}",
            "ticket": ticket_number,
            "zone": chr(ord("A") + zone),
            "code": area["code"] if area["code"] is not None else "Simplă",
            "pool": area["pool_size"],
            "numbers": ", ".join(map(str, area["numbers"])) or "—",
            "joker": area.get("joker") or "—",
        }
        for ticket_number, ticket in enumerate(plan["tickets"], start=1)
        for zone, area in enumerate(ticket)
    ]


def _zone_label(area):
    return "Variantă simplă" if area["code"] is None else f"Cod LR {area['code']}"


def _format_ticket_slip_text(records, game_names) -> str:
    """Format recommended LR tickets into a clean text slip for clipboard or .txt download."""
    lines = []
    for record in records:
        if not record.get("tickets"):
            continue
        game_title = game_names.get(record["game"], record.get("game_name", record["game"]))
        header = f"=== {game_title} · {_recommended_codes(record['tickets'])} ==="
        paid = record.get("paid_variants", record.get("variants", (record.get("walk_forward") or {}).get("variants")))
        if type(paid) is int and record["tickets"][0][0]["code"] is not None:
            header += f" · {count(paid, 'variante', 'variantă')}"
        if record.get("price_bani") is not None:
            header += f" · {_price(record['price_bani'])} cu taxă"
        lines.append(header)
        target_day = record.get("target_day") or (record.get("forecast") or {}).get("target_day")
        if target_day:
            target = date.fromisoformat(str(target_day)[:10])
            lines.append(f"Tragerea din {target:%d.%m.%Y}")
        else:
            lines.append("Data tragerii nu este confirmată.")
        for ticket_no, ticket in enumerate(record["tickets"], start=1):
            for zone_idx, area in enumerate(ticket):
                zone_letter = chr(ord("A") + zone_idx)
                nums = ", ".join(map(str, area["numbers"]))
                line = f"  Bilet {ticket_no} · Zona {zone_letter} · {_zone_label(area)} ({area['pool_size']} numere): {nums}"
                if area.get("joker") is not None:
                    line += f" | Joker (Urna 2): {area['joker']}"
                lines.append(line)
        lines.append("")
    return "\n".join(lines).strip()


def _simple_slips_html(tickets):
    """Render a complete, read-only grid without a Vue component per ball."""
    cards = []
    for number, ticket in enumerate(tickets, start=1):
        cards.append(
            f'<article class="lr-simple-slip" aria-label="Bilet {number}">'
            f'<div class="text-subtitle2 text-weight-bold">Bilet {number}</div>'
        )
        for zone, area in zip("ABCD"[:len(ticket)], ticket, strict=True):
            cards.append(
                f'<div class="lr-simple-row" role="group" aria-label="Bilet {number} · Zona {zone}">'
                f'<span class="text-caption text-weight-bold">{zone}</span>'
            )
            for ball in area["numbers"]:
                cards.append(f'<span class="lr-pool-ball">{int(ball)}</span>')
            if area.get("joker") is not None:
                joker = int(area["joker"])
                cards.append(
                    f'<span class="lr-pool-ball lr-joker" title="Joker {joker}" '
                    f'aria-label="Joker {joker}">{joker}</span>'
                )
            cards.append('</div>')
        cards.append('</article>')
    return "".join(cards)


def _show_simple_slips(tickets):
    ui.html(_simple_slips_html(tickets)).classes("lr-simple-slips w-full min-w-0")


def _scroll_to_recommendation(container):
    """Wait for the new grid and its layout, only in the requesting client."""
    container.client.run_javascript("""
        requestAnimationFrame(() => requestAnimationFrame(() => {
            const target = document.getElementById('lr-recommended-pools');
            if (!target?.querySelector('.lr-result')) return;
            const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            target.scrollIntoView({block: 'start', behavior: reduced ? 'instant' : 'smooth'});
        }));
    """)


def _saved_tickets(records, game_names, preferred):
    """Filter the last saved batch separately from the next draw's options."""
    stamp = records[0].get("captured_at")
    label = "Bilete salvate"
    if stamp:
        label += datetime.fromisoformat(stamp).astimezone(ZoneInfo("Europe/Bucharest")).strftime(" · %d.%m.%Y, %H:%M")
    budgets = {(row.get("settings") or {}).get("budget_bani") for row in records}
    if len(budgets) == 1 and None not in budgets:
        label += f" · {lei_text(budget_in_lei(budgets.pop()))}/joc"
    ui.label(label).props('role="status"').classes("text-caption")
    choices = {row["game"] for row in records}
    if len(choices) == 1:
        _show_recommended_pools(records, game_names)
        return
    tabs = {"all": "Toate"}
    tabs.update({key: value.removeprefix("Loto ") for key, value in game_names.items() if key in choices})
    selected = ui.toggle(tabs, value=preferred if preferred in choices else "all").props(
        'spread no-caps toggle-text-color=dark aria-label="Bilete salvate după joc"'
    ).classes("lr-saved-filter w-full")
    tickets = ui.column().classes("w-full min-w-0 gap-2")

    def render():
        tickets.clear()
        with tickets:
            visible = [r for r in records if selected.value in ("all", r["game"])]
            _show_recommended_pools(visible, game_names)

    selected.on_value_change(render)
    render()
    return selected


def _show_recommended_pools(records, game_names):
    heading = "Bilete recomandate" if any(r["tickets"][0][0]["code"] is None for r in records) else "Pool recomandat"
    with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
        ui.label(heading).props('role="heading" aria-level="3"').classes(
            "lr-pool-heading text-h6 text-weight-bold"
        )
        slip_text = _format_ticket_slip_text(records, game_names)
        if slip_text:
            with ui.row().classes("items-center gap-1"):
                bind_copy_button(
                    ui.button("Copiază biletele", icon="content_copy"), slip_text,
                    "Biletele au fost copiate în clipboard.",
                ).props("outline no-caps").classes("lr-copy")
                ui.button(
                    "Descarcă .txt", icon="download",
                    on_click=lambda t=slip_text: ui.download(t.encode("utf-8"), "bilete_lr_recomandate.txt"),
                ).props("outline no-caps").classes("lr-copy")
    for record in records:
        target = date.fromisoformat(record["target_day"])
        draw = f"Tragerea din {target:%d.%m.%Y}"
        if target < datetime.now(ZoneInfo("Europe/Bucharest")).date():
            draw += " · tragere trecută"
        tickets = record["tickets"]
        price = record.get("price_bani")
        title = f"{game_names[record['game']]} · {_recommended_codes(tickets)}"
        evidence = record.get("walk_forward") or {}
        paid = record.get("paid_variants", evidence.get("variants"))
        simple = tickets[0][0]["code"] is None
        if type(paid) is int and not simple:
            title += f" · {count(paid, 'variante', 'variantă')}"
        if price is not None:
            title += f" · {_price(price)} cu taxă"
        with ui.column().classes("lr-result w-full gap-1"):
            ui.label(title).classes("text-subtitle2 text-weight-bold")
            ui.label(draw).classes("text-caption")
            if evidence.get("prediction_trial"):
                ui.label("Învățare online · selecție manuală").classes("text-caption")
            summary = evidence.get("summary") or {}
            has_results = summary.get("evaluated") and "ticket_4plus" in summary
            if has_results:
                from ui_wfv_balance import balance_anchor
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"Istoric · {summary['evaluated']} extrageri").classes("text-caption")
                    for threshold in (4, 5):
                        if (hits := summary.get(f"ticket_{threshold}plus")) is not None:
                            ui.label(f"{threshold}+ · {hits}").classes("lr-metric")
                    ui.link("Vezi câștigurile simulate", "#" + balance_anchor(record["game"])).classes("wf-jump")
            if simple:
                _show_simple_slips(tickets)
            else:
                multiple_zones = sum(map(len, tickets)) > 1
                for number, ticket in enumerate(tickets, start=1):
                    for zone, area in enumerate(ticket):
                        if multiple_zones:
                            ui.label(f"Bilet {number} · Zona {chr(ord('A') + zone)} · {_zone_label(area)}").classes(
                                "text-caption"
                            )
                        with ui.row().classes("w-full flex-wrap items-center gap-2").props('role="group" aria-label="Numere principale"'):
                            if record["game"] == "joker":
                                ui.label("Urna 1").classes("text-caption")
                            for ball in area["numbers"]:
                                ui.label(str(ball)).classes("lr-pool-ball")
                        if joker := area.get("joker"):
                            with ui.row().classes("items-center gap-2").props('role="group" aria-label="Urna 2 pe bilet"'):
                                ui.label("Urna 2 · pe bilet").classes("text-caption")
                                ui.label(str(joker)).classes("lr-pool-ball lr-joker")
            if has_results:
                with ui.expansion("Selecție și rezultate pe istoric", icon="insights").classes("lr-more w-full"):
                    _show_auto_choice(evidence)
                    period = f"{_date_label(summary['first_date'])} – {_date_label(summary['last_date'])}"
                    ui.label(f"Istoricul acestei recomandări · {period}").classes("text-caption")
                    label = "pe aceeași variantă simplă" if simple else "pe aceeași variantă LR"
                    ui.label(f"Extrageri cu potriviri {label} · "
                             + _ticket_hit_counts(summary, record["game"], 3 if simple else 4)).classes("text-body2 text-weight-bold")
                    settings = evidence.get("settings") or {}
                    policy = ("daily" if settings.get("selection_policy") == ONLINE_TICKET_EXPERTS
                              else settings.get("replay_policy", "fixed"))
                    if settings.get("selection_policy") not in RANKING_NAMES:
                        for note in lr_validation_notes(summary, policy):
                            ui.label(note).classes("text-caption")
                    wins = summary.get("paid_winning_variants")
                    lower, upper = summary.get("paid_winning_variants_min"), summary.get("paid_winning_variants_max")
                    if wins is None and lower is not None and upper is not None:
                        wins = f"{lower}–{upper}"
                    if wins is not None:
                        ui.label(f"Variante premiate în simulare · {wins}").classes("text-body2")


def _show_ticket_numbers(plan, rows):
    simple = plan.get("budget_mode") in (DIVERSE_MODE, SIMPLE_MODE)
    title = "Variante simple · zonele de completat" if simple else "Pool recomandat"
    ui.label(title).props('role="heading" aria-level="3"').classes("lr-pool-heading text-subtitle2 text-weight-bold")
    fields = [
        ("ticket", "Bilet"), ("zone", "Zonă"), ("code", "Cod LR"),
        ("pool", "Pool"), ("numbers", "Numere de jucat"),
    ]
    if simple:
        fields = [field for field in fields if field[0] not in ("code", "pool")]
    if plan["game"] == "joker":
        fields.append(("joker", "Bila Joker"))
    _responsive_table(
        fields, rows, row_key="id", page_size=min(len(rows), 12) if simple else 12,
        label=f"Numere de jucat · {plan['game_name']}",
    ).classes("lr-ticket-table")


def _simple_method(evidence, key):
    if key == "patterns_simple":
        return "Model probabilistic"
    if key == "pairs_columns_simple":
        return "Perechi · pe coloane"
    settings = evidence.get("settings") or {}
    window = 55 if key == "pairs_55_simple" else settings.get("pair_lookback", settings.get("lookback", 100))
    return f"Perechi · {_number_label(window)}% din istoric"


def _scheme_prices(game, day):
    """Offer the exact price of each scheme as a budget in any ticket mode."""
    from covering.lr_portfolio import FEE_BANI
    from covering.lr_schemes import complete_lr_schemes

    result = {}
    for lot in games_for_country("RO"):
        if game not in ("all", lot.game_id):
            continue
        unit = unit_price_bani(lot.game_id, day)
        schemes = sorted(complete_lr_schemes(lot.game_id), key=lambda s: (s.size, s.code))
        result[lot.name] = [(s.code, s.size, s.size * unit + FEE_BANI) for s in schemes]
    return result


def _scheme_price_picker(game, slider, entry):
    with ui.dialog() as dialog, ui.card().classes("lr-price-list w-full"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Buget după prețul schemei").classes("text-subtitle1 text-weight-bold")
            ui.button(icon="close", on_click=dialog.close).props('flat round dense aria-label="Închide prețurile"')
        note = ui.label().classes("text-caption")
        body = ui.column().classes("w-full gap-1 flex-nowrap overflow-auto").style("max-height: 55vh")

    def apply_price(bani):
        amount = budget_in_lei(bani)
        entry.set_value(amount)
        slider.set_value(amount)
        dialog.close()

    async def open_prices():
        selected, day = game.value, live_simple_day()
        try:
            groups = await run.io_bound(_scheme_prices, selected, day)
        except (ValueError, OSError) as exc:
            ui.notify(f"Prețuri indisponibile. {exc}", type="warning")
            return
        if not groups or dialog.is_deleted or game.value != selected:
            return
        note.set_text(f"Tragerea din {_date_label(day)} · cu taxe incluse. "
                      "Alegi suma pe joc. Modul de generare rămâne același.")
        body.clear()
        with body:
            for name, rows in groups.items():
                ui.label(name).classes("text-subtitle2 text-weight-bold mt-2")
                for code, size, price in rows:
                    with ui.button(on_click=lambda p=price: apply_price(p)).props(
                        "flat no-caps align=between"
                    ).classes("lr-price-item w-full"):
                        ui.label(f"Cod {code} · {count(size, 'variante')}")
                        ui.label(_price(price)).classes("text-weight-bold")
        dialog.open()

    ui.button("Prețuri pe cod", icon="list_alt", on_click=open_prices).props(
        'flat dense no-caps aria-haspopup="dialog"'
    ).classes("lr-open-prices")


def _tariff_note(day):
    if day == NEW_YEAR_DAY:
        return ("Aceleași variante participă la ambele trageri. O variantă costă 16 lei la 6/49, "
                "14 lei la Joker și 10 lei la 5/40. Taxa de 0,50 lei se adaugă o dată pe bilet. "
                "Șansele afișate sunt pentru o singură tragere.")
    if day == SPECIAL_DAY:
        return ("O variantă costă 9 lei la 6/49, 8 lei la Joker și 6 lei la 5/40, plus 0,50 lei pe bilet. "
                "Simulările pentru schemele reduse folosesc tariful obișnuit.")
    return "Prețul include taxa de 0,50 lei pentru fiecare bilet."


def _budget_options(lotteries, settings, plans, target_day, *, auto, simple):
    """Quote each game against the typed amount, before catalogue price conversion."""
    amount, _, game_id = settings
    budget = budget_in_bani(amount)
    by_game = {plan["game"]: plan for plan in plans}
    for lot in lotteries:
        if game_id not in (None, lot.game_id):
            continue
        if auto or simple:
            try:
                quote = simple_quote(lot.game_id, amount, target_day)
            except ValueError as exc:
                if not auto:
                    raise
                yield lot.name, "Variante simple", str(exc), None, "Indisponibile"
            else:
                variants = count(quote["variants"], "variante", "variantă")
                slips = count(quote["slips"], "bilete", "bilet")
                cost = quote["price_bani"]
                yield lot.name, "Variante simple", f"{variants} pe {slips}", cost, _price_gap(cost - budget, auto)
        if not simple:
            plan = by_game[lot.game_id]
            cost = effective_price_bani(plan, target_day)
            yield lot.name, "Scheme reduse", _recommended_codes(plan["tickets"]), cost, _price_gap(cost - budget, auto)


def _price_gap(delta, auto):
    if delta == 0:
        return "Exact în buget"
    if delta < 0:
        return f"Sub buget cu {_price(-delta)}"
    label = "Exclusă în Auto" if auto else "Peste buget"
    return f"{label} · +{_price(delta)}"


def _show_budget_options(rows, *, multiple, budget):
    previous = None
    for name, kind, description, cost, gap in rows:
        if multiple and previous != name:
            ui.label(name).classes("lr-game-name")
        previous = name
        over = cost is None or cost > budget
        with ui.element("div").classes("lr-option lr-over" if over else "lr-option"):
            ui.icon("confirmation_number" if kind == "Variante simple" else "grid_view")
            with ui.column().classes("min-w-0 gap-0"):
                ui.label(kind).classes("lr-option-title")
                ui.label(description).classes("text-caption")
            with ui.column().classes("items-end text-right gap-0"):
                if cost is not None:
                    ui.label(_price(cost)).classes("lr-amount")
                ui.label(gap).classes("lr-balance")


def _diverse_details(plan):
    evidence = plan["walk_forward"]
    summary = evidence["summary"]
    variants = plan["variants"]
    repeated = 6 * variants - 49
    zones = ("Pe biletele 1 și 3 completează zonele A, B și C, iar pe biletele 2 și 4 doar A și B."
             if variants == 10 else "Completează zonele A, B și C pe fiecare bilet.")
    period = f"{_date_label(summary['first_date'])} – {_date_label(summary['last_date'])}"
    ui.label(
        f"Cele 49 de numere apar pe patru bilete. Primele {repeated} din clasamentul ales apar de două ori. "
        f"Două variante au cel mult un număr comun. {zones} Lasă liber câmpul pentru codul redus."
    ).classes("text-body2")
    counts = coverage_counts(variants)
    ui.label("Șanse teoretice pe cel puțin o variantă · " + " · ".join(
        f"{k}+ {_percent(sum(counts[k:]), plan['denominator'])}" for k in range(3, 7)
    )).classes("text-caption")
    selection = plan["forecast"]["selection"]
    if leaders := selection.get("leaders"):
        ui.label("Perechi frecvente · " + " · ".join(f"{a}–{b} ({n})" for a, b, n in leaders)).classes("text-body2")
    if reason := selection.get("patterns_error"):
        ui.label(f"Clasament probabilistic indisponibil. {reason}").classes("text-caption text-warning")
    if reason := selection.get("short_window_error"):
        ui.label(f"Perechi pe 55% din istoric indisponibile. {reason}").classes("text-caption text-warning")
    ui.label(
        f"Simulare pe {summary['evaluated']} extrageri · {period}. "
        "Pentru fiecare zi am folosit doar extragerile din zilele anterioare."
    ).classes("text-subtitle2")
    comparison = evidence["comparison"]
    methods = [("multiscale_48", "Frecvențe · cod 48"), ("pairs_48", "Perechi · cod 48")]
    for key in ("pairs_simple", "pairs_55_simple", "pairs_columns_simple", "patterns_simple"):
        if key in comparison:
            methods.append((key, f"{_simple_method(evidence, key)} · {variants} variante simple"))
    if variants == 10:
        reference = evidence["settings"].get("reference_price_bani")
        reference_cost = f"costă {_price(reference)}" if reference is not None else "are un preț diferit"
        ui.label(f"Codul 48 are 12 variante și {reference_cost}. Este inclus doar ca referință. "
                 f"Auto compară metodele pe câte 10 variante simple la {_price(plan['price_bani'])}.").classes("text-caption")
    if len(methods) > 3:
        name = dict(methods)[evidence["selected"]]
        ui.label(f"Auto a ales după numărul de extrageri cu 4+ pe variantele simple · {name}.").classes("text-body2")
    fields = [("method", "Selecție"), ("exactly_one", "Exact 1")] + [
        (f"ticket_{k}plus", f"{k}+") for k in range(3, 7)
    ]
    _responsive_table(fields, [{"id": key, "method": title, **comparison[key]} for key, title in methods],
                      row_key="id", label="Potriviri pe cea mai bună variantă la 6/49")
    ui.label("Valorile reprezintă extrageri după cel mai bun rezultat pe o singură variantă. "
             "Scorul folosit la alegere este retrospectiv.").classes("text-caption")


def _ticket_details(plan, *, expanded=False, displayed_rows=None):
    rows = _ticket_rows(plan) if displayed_rows is None else displayed_rows
    with ui.expansion(f"Bilete · {plan['game_name']}", value=expanded).classes("w-full min-w-0"):
        if plan.get("budget_mode") == SIMPLE_MODE:
            if displayed_rows is None:
                _show_ticket_numbers(plan, rows)
            proof = plan["walk_forward"]
            _show_auto_choice(proof)
            ui.label("Variante simple · " + simple_label(proof["selected"])).classes("text-body2")
            summary = proof["summary"]
            ui.label(f"{summary['evaluated']} extrageri · {_date_label(summary['first_date'])} – "
                     f"{_date_label(summary['last_date'])} · {_ticket_hit_counts(summary, plan['game'], 3)}").classes("text-body2")
            ui.label("Potrivirile sunt numărate pe o singură variantă. Simularea a folosit doar extrageri "
                     "anterioare zilei evaluate.").classes("text-caption")
            return
        if plan.get("budget_mode") == DIVERSE_MODE:
            if displayed_rows is None:
                _show_ticket_numbers(plan, rows)
            _diverse_details(plan)
            return
        if plan.get("budget_mode") == CERTIFIED_PORTFOLIO_MODE:
            target_note = (
                "iar șansa de premiu este mai mare"
                if plan.get("objective") == ANY_PRIZE
                else "iar 4+ este mai mare"
            )
            ui.label(
                "Mai multe zone oficiale, cu prețul în suma introdusă. Fiecare prag de la 3 până la bilet "
                f"este cel puțin egal cu zona unică, {target_note}. Câștigul este combinatoric, la extrageri uniforme."
            ).classes("text-caption")
        if not refinement_complete(plan):
            ui.label("Selecție provizorie. Calculul a folosit bilete de rezervă. La următoarea generare se reia rafinarea.").classes("text-warning")
        if error := plan.get("forecast_error"):
            ui.label(error).props('role="alert"').classes("text-warning")
        if rows:
            if displayed_rows is None:
                _show_ticket_numbers(plan, rows)
            if plan.get("template_adjusted"):
                ui.label("Scheme adaptate la pool-urile disponibile.").classes("text-caption")
        if evidence := plan.get("walk_forward"):
            _show_ticket_validation(evidence)
        if forecast := plan.get("forecast"):
            pool = forecast["pool"]
            excluded = forecast.get("excluded_pool") or []
            inverse = forecast.get("inverse", bool(excluded))
            origin = "Pool din generare" if forecast["generated"] else "Pool calculat cu setările generatorului"
            if "expanded_from" in forecast:
                origin = "Pool LR maxim pentru buget" if forecast["expanded_to_max"] else "Pool pentru codul recomandat"
                origin += f" · de la {forecast['expanded_from']} la {len(pool)} numere"
            else:
                origin += f" · {len(pool)} numere"
            code = ""
            if forecast["code"] is not None:
                same_code = all(row["code"] == forecast["code"] for row in rows)
                prefix = "Cod" if same_code else "Cod de evaluare"
                code = f" · {prefix} {forecast['code']}"
            limits = forecast.get("number_range") or forecast.get("inverse_range")
            if inverse:
                ui.label("Pool normal exclus").classes("text-weight-bold")
                ui.label(", ".join(map(str, excluded))).classes("text-body2")
                eligible = count(forecast["eligible_count"], "numere eligibile", "număr eligibil")
                if limits:
                    eligible += f" între {limits[0]} și {limits[1]} inclusiv"
                origin = f"Pool invers · {count(len(pool), 'numere selectate', 'număr selectat')} din {eligible}"
            elif limits:
                eligible = count(forecast["eligible_count"], "numere eligibile", "număr eligibil")
                origin = f"Pool direct · {count(len(pool), 'numere selectate', 'număr selectat')} din {eligible} între {limits[0]} și {limits[1]} inclusiv"
            ui.label(f"{origin}{code}").classes("text-weight-bold")
            pool_text = ", ".join(map(str, pool))
            if len(rows) != 1 or rows[0]["numbers"] != pool_text:
                ui.label(pool_text).classes("text-body2")
            if excluded_jokers := forecast.get("excluded_jokers"):
                eligible = count(forecast["eligible_joker_count"], "numere eligibile", "număr eligibil")
                ui.label(f"Urna 2 Joker · pool normal exclus · {eligible} după excludere").classes("text-caption")
                ui.label(", ".join(map(str, excluded_jokers))).classes("text-body2")
            if forecast["jokers"]:
                ui.label("Pool Urna 2 · " + ", ".join(map(str, forecast["jokers"]))).classes("text-caption")
            date = f" · ultima extragere {forecast['date']}" if forecast["date"] else ""
            history = count(forecast["rows"], "extrageri folosite", "extragere folosită")
            ui.label(f"{forecast['filename']}{date}" + (f" · {history}" if forecast["rows"] else "")).classes("text-caption")
            if reason := forecast.get("portfolio_unmeasured"):
                ui.label(f"Comparația pe bilete este indisponibilă. {reason}").classes("text-caption text-warning")
            if mismatch := forecast.get("profile_reference_mismatch"):
                urns = ", ".join("urna a doua Joker" if key == "joker_urna2" else "urna principală" for key in mismatch)
                ui.label(
                    f"Re-Bench invers folosea altă referință directă pentru {urns}. "
                    "Metodele au fost recalculate pe complementul pool-urilor directe actuale."
                ).classes("text-caption text-warning")
            selection = forecast["selection"]
            if selection.get("method"):
                if selection.get("source") == ONLINE_TICKET_EXPERTS:
                    days = count(selection["training_days"], "zile evaluate", "zi evaluată")
                    evidence = f"Fixed Share pe bilete · {selection['method']} · {days}"
                elif selection.get("source") == "paid_budget":
                    days = count(selection["validation_days"], "zile evaluate", "zi evaluată")
                    objective = "orice premiu" if selection["portfolio_objective"] == "any_prize" else "4+ pe o variantă"
                    evidence = (
                        f"{selection['method']} · {objective} · {selection['portfolio_hits']} față de "
                        f"{selection['random_portfolio_hits']} pentru martor · {days}"
                    )
                elif selection.get("source") in RANKING_NAMES:
                    evidence = _bench_origin(selection)
                elif mismatch:
                    evidence = f"{selection['method']} · recalculată pe complementul actual"
                elif selection.get("source") in ("lr_rebench", "lr_rebench_reference") or not forecast["dynamic"]:
                    evidence = _bench_origin(selection)
                elif selection.get("reason") == "insufficient_history":
                    evidence = f"{selection['method']} · istoric prea scurt pentru selecția walk-forward"
                else:
                    evidence = selection["method"]
                    hits = selection.get("hits", {}).get("4")
                    random = selection.get("random_hits", {}).get("4")
                    draws = selection.get("validation_draws")
                    if hits is not None and random is not None and draws:
                        scope = "în pool" if selection.get("hit_scope") == "pool" else "pe o variantă LR"
                        evidence += (
                            f" · walk-forward 4+ {scope} · {hits} față de {random} pentru martorul aleator,"
                            f" din {draws} extrageri"
                        )
                evidence += lr_selection_note(selection)
                method_label = "Metoda pool-ului invers" if inverse else "Metoda pool-ului"
                ui.label(f"{method_label} · {evidence}").classes("text-caption")
                if selection.get("source") not in ("lr_rebench", "lr_rebench_reference", ONLINE_TICKET_EXPERTS, "paid_budget", *RANKING_NAMES):
                    ui.label("Bilet calculat fără un rezultat Re-Bench LR pentru această selecție și acest istoric.").classes("text-caption")
            bonus = forecast["joker_selection"] or {}
            if bonus.get("method"):
                if bonus.get("source") == "paid_budget":
                    bonus_method = f"{bonus['method']} · evaluată împreună cu urna principală{lr_selection_note(bonus)}"
                else:
                    bonus_method = f"{bonus['method']} · recalculată{lr_selection_note(bonus)}" if mismatch else _bench_method(bonus)
                ui.label(f"Urna 2 Joker · {bonus_method}").classes("text-caption")
            if inverse:
                for role, title in (("direct_selection", "Pool direct exclus"),
                                    ("direct_joker_selection", "Urna 2 Joker · pool direct exclus")):
                    direct = forecast.get(role) or {}
                    if direct.get("method"):
                        ui.label(f"{title} · {direct['method']}{lr_selection_note(direct)}").classes("text-caption")


def _recommended_codes(tickets):
    codes = Counter(
        (area["code"], area["pool_size"])
        for ticket in tickets
        for area in ticket
    )
    labels = []
    for (code, pool_size), zones in codes.items():
        if code is None:
            split = " + ".join(str(len(ticket)) for ticket in tickets) if len(tickets) <= 6 else ""
            labels.append(count(len(tickets), "bilete", "bilet") + " · "
                          + count(zones, "variante simple", "variantă simplă") + (f" ({split})" if split else ""))
            continue
        label = f"Cod {code} · {count(pool_size, 'numere')} în pool"
        labels.append(f"{zones} × {label}" if zones > 1 else label)
    return " + ".join(labels)


def _budget_difference(plan):
    difference = plan["price_bani"] - plan["budget_bani"]
    if not difference:
        return "exact la suma aleasă"
    side = "peste" if difference > 0 else "sub"
    return f"{_price(abs(difference))} {side} suma aleasă"


def _render_recommendations(records, budget_lei, objective):
    if not records or not records[0]["tickets"]:
        ui.label("Scheme LR indisponibile pentru pool-urile și bugetul ales.").classes("text-warning")
        for plan in records:
            _ticket_details(plan, expanded=True)
        return
    first = records[0]
    rows = _ticket_rows(first)
    official = first.get("budget_mode") in (DIVERSE_MODE, SIMPLE_MODE) or selects_official_layout(first.get("budget_mode"))
    with ui.card().props("flat bordered").classes("w-full border-l-4 border-positive gap-1"):
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
            ui.label(f"Sugestie pentru {lei_text(budget_lei)} · {first['game_name']}").classes("text-h6 text-weight-bold")
            slip_first = _format_ticket_slip_text([first], {first["game"]: first["game_name"]})
            if slip_first and hasattr(ui, "clipboard"):
                with ui.row().classes("items-center gap-1"):
                    bind_copy_button(
                        ui.button("Copiază", icon="content_copy"), slip_first,
                        "Sugestia a fost copiată în clipboard.",
                    ).props("outline dense no-caps size=sm")
                    ui.button(
                        "Descarcă .txt", icon="download",
                        on_click=lambda t=slip_first, g=first["game"].replace("/", "_"): ui.download(
                            t.encode("utf-8"), f"sugestie_lr_{g}.txt"
                        ),
                    ).props("outline dense no-caps size=sm")
        ui.label(_recommended_codes(first["tickets"])).classes("text-subtitle2 text-weight-bold")
        _show_ticket_numbers(first, rows)
        ui.label(
            f"{_price(first['price_bani'])} cu taxă · "
            f"{count(len(first['tickets']), 'bilete', 'bilet')} · "
            f"{count(first['variants'], 'variante', 'variantă')}"
        ).classes("text-body2")
        if official:
            ui.label(_budget_difference(first)).classes("text-body2 text-weight-bold")
        ui.label(
            f"Șansă teoretică la o extragere uniformă · {_OBJECTIVES[objective]} · "
            f"{_percent(first['attained'], first['denominator'])}"
        ).classes("text-caption")
    _ticket_details(first, expanded=True, displayed_rows=rows)
    for plan in records[1:]:
        _ticket_details(plan, expanded=bool(plan.get("forecast_error")))

    games = {plan["game"] for plan in records}
    if objective == FOUR_PLUS:
        rule = "Se numără cel puțin patru numere principale pe aceeași variantă."
        if "5/40" in games:
            rule += " La 5/40 se iau în calcul toate cele șase bile extrase."
    else:
        rules = {
            "6/49": "La 6/49 premiile încep la trei numere pe o variantă.",
            "5/40": "La 5/40 premiile încep la patru numere pe o variantă.",
            "joker": "La Joker ajung trei numere principale sau un număr principal împreună cu bila Joker.",
        }
        rule = " ".join(text for game, text in rules.items() if game in games)
    ui.label(rule).classes("text-caption")

    fields = [
        ("game", "Joc"), ("codes", "Cod LR și pool"), ("tickets", "Bilete"),
        ("variants", "Variante"),
        ("price", "Total cu taxă"), ("chance", "Șansă teoretică"),
    ]
    if official:
        fields.append(("difference", "Diferență față de suma aleasă"))
    else:
        fields.append(("bound", "Limită superioară"))
    rows = []
    for plan in records:
        upper = plan["upper"]
        playable = bool(plan["tickets"])
        plan_official = plan.get("budget_mode") in (DIVERSE_MODE, SIMPLE_MODE) or selects_official_layout(plan.get("budget_mode"))
        rows.append({
            "difference": _budget_difference(plan) if plan_official and playable else "—",
            "game": plan["game_name"],
            "codes": _recommended_codes(plan["tickets"]) if playable else "—",
            "tickets": len(plan["tickets"]),
            "variants": plan["variants"], "price": _price(plan["price_bani"]) if playable else "—",
            "chance": _percent(plan["attained"], plan["denominator"]) if playable else "—",
            "bound": "Maxim demonstrat" if playable and plan["optimal"] else (
                ("Cea mai bună soluție găsită" + (f" · limită {_percent(upper, plan['denominator'])}"
                                                if upper is not None else "")) if playable else "—"
            ),
        })
    if len(records) > 1:
        if any(plan.get("budget_mode") in (DIVERSE_MODE, SIMPLE_MODE) for plan in records):
            fields[1] = ("codes", "Tipul variantelor")
        _responsive_table(fields, rows, row_key="game", label="Compararea jocurilor pentru suma aleasă")
    elif not official and rows[0]["bound"] != "—":
        ui.label(f"Demonstrația pentru acest buget · {rows[0]['bound']}").classes("text-caption")


def _range_label(limits):
    return f"{limits[0]}–{limits[1]}" if limits else "Baza completă"


def _date_label(value):
    if not value:
        return "N/D"
    return date.fromisoformat(str(value)[:10]).strftime("%d.%m.%Y")


def _number_label(value):
    return "N/D" if value is None else f"{value:g}".replace(".", ",")


def _rate_label(successes, evaluated):
    if successes is None or not evaluated:
        return "N/D"
    rate = f"{100 * successes / evaluated:.1f}".replace(".", ",")
    return f"{successes} / {evaluated} ({rate}%)"


def _pair_label(draws, days):
    return f"{_number_label(draws)} / {_number_label(days)}"


def _responsive_table(fields, rows, *, row_key="base", page_size=0, label=None):
    table = ui.table(
        columns=_columns(fields), rows=rows, row_key=row_key, pagination={"rowsPerPage": page_size},
    ).props("dense flat wrap-cells").classes("w-full min-w-0 lr-range-table")
    if not page_size or len(rows) <= page_size:
        table.props("hide-bottom")
    if label:
        table.props(f'aria-label="{label}"')
    table.add_slot("body-cell", """
        <q-td :props="props" :class="{'lr-ticket-numbers': ['numbers', 'joker'].includes(props.col.name)}">
            <span class="lt-sm lr-range-cell-label">{{ props.col.label }}</span>
            <span>{{ props.value }}</span>
        </q-td>
    """)
    return table


def _range_comparison(report, game_name, selected, select_base, forced, *, expanded):
    best = _range_label(report.get("recommended_range"))
    choices = {"auto": f"Automată · {best}"}
    choices.update({_range_label(limits): _range_label(limits) for limits in RANGES})
    game = report["game"]
    with ui.expansion(f"{game_name} · recomandare {best}", value=expanded).classes("w-full") as game_panel:
        release_confirmation = None

        def select(event):
            nonlocal release_confirmation
            release_confirmation = select_base(game, event.value, actions)

        def expanded_changed(event):
            if not event.value and release_confirmation is not None:
                release_confirmation()

        game_panel.on_value_change(expanded_changed)
        if report.get("code") is not None:
            ui.label(f"Cod de evaluare {report['code']} · {count(report['pool_size'], 'numere în pool')}").classes("text-weight-bold")
        ui.label(report["reason"]).classes("text-body2")
        if not refinement_complete(report):
            ui.label("Comparație provizorie. Rafinarea biletelor a fost incompletă.").classes("text-warning")
        historical, timing = [], []
        for row in report["ranges"]:
            base = _range_label(row["range"])
            eligible = row.get("eligible_now")
            feasible = row.get("feasible_now")
            choices[base] = base if feasible is not False else f"{base} · fără bilete în condițiile alese"
            evaluated = row.get("evaluated", 0)
            recent = row.get("recent_evaluated", 0)
            objective_evaluated = row.get("objective_evaluated", evaluated)
            objective_score = _rate_label(row.get("successes"), objective_evaluated)
            if missing := row.get("objective_missing"):
                objective_score += f" · {count(missing, 'extrageri fără date complete', 'extragere fără date complete')}"
            phase = row.get("phase") or {}
            phase_label = "N/D"
            if row["range"] and phase:
                band = phase.get("phase") or "Pauză necunoscută"
                cases = int(phase.get("compared", 0))
                if phase.get("sufficient"):
                    phase_label = f"{band} · {phase['wins']} / {phase['losses']} din {cases}"
                else:
                    phase_label = f"{band} · {count(cases, 'comparații', 'comparație')}, date insuficiente"
            historical.append({
                "base": base, "eligible": _number_label(eligible),
                "evaluated": evaluated, "infeasible": row.get("infeasible", 0),
                "ticket": _pair_label(row.get("ticket_3plus"), row.get("ticket_4plus")) if evaluated else "N/D",
                "pool": _pair_label(row.get("pool_3plus"), row.get("pool_4plus")) if evaluated else "N/D",
                "objective": objective_score, "recent": _rate_label(row.get("recent_successes"), recent),
                "phase": phase_label,
            })
            chron = row.get("chronology") or {}
            timing.append({
                "base": base, "events": f"{chron['occurrences']} / {chron['window_draws']}" if chron.get("window_draws") else "N/D",
                "last": _date_label(chron.get("last_date")),
                "wait": _pair_label(chron.get("draws_since"), chron.get("days_since")),
                "median": _pair_label(chron.get("median_gap_draws"), chron.get("median_gap_days")),
            })
        value = LR_RESTRICTED_BASE if forced else selected
        if select_base is not None:
            with ui.row().classes("lr-choice-actions w-full items-center gap-2") as actions:
                picker = ui.select(
                    choices, value=value if value in choices else "auto", label=f"Baza de selecție · {game_name}",
                    on_change=select,
                ).props(f'aria-label="Baza de selecție · {game_name}"').classes("w-full sm:max-w-md")
                if forced:
                    picker.disable()
        if historical:
            period = f"{_date_label(report.get('first_date'))} – {_date_label(report.get('as_of'))}"
            ui.label(f"Comparație pe {count(report['rows'], 'extrageri', 'extragere')} · {period}").classes("text-subtitle2")
            if metric := report.get("metric"):
                ui.label(f"Ultimele 25 de extrageri · {metric}").classes("text-caption")
            _responsive_table([
                ("base", "Bază"), ("eligible", "Eligibile acum"), ("evaluated", "Evaluate"),
                ("infeasible", "Pool imposibil"), ("ticket", "Pe bilet 3+ / 4+"), ("pool", "În pool 3+ / 4+"),
                ("objective", "Obiectiv · reușite / evaluate"), ("recent", "Ultimele 25 · reușite / evaluate"), ("phase", "La pauze similare · victorii / înfrângeri"),
            ], historical)
            ui.label("Victoriile și înfrângerile compară intervalul cu baza completă în extrageri cu pauze similare.").classes("text-caption")
            with ui.expansion("Aparițiile intervalelor și pauzele dintre ele").classes("w-full"):
                chronology = report["ranges"][0].get("chronology") or {}
                window = chronology.get("window_draws", 0)
                as_of = chronology.get("since_as_of") or report.get("as_of")
                ui.label(
                    f"Aparițiile și pauza mediană folosesc ultimele {count(window, 'extrageri', 'extragere')}. "
                    "O apariție înseamnă că toate numerele principale extrase au fost în interval. "
                    f"Pauza actuală se măsoară de la ultima apariție cunoscută până la {_date_label(as_of)}."
                ).classes("text-caption")
                _responsive_table([
                    ("base", "Bază"), ("events", "Apariții / extrageri"), ("last", "Ultima apariție"),
                    ("wait", "Pauza actuală · extrageri / zile"), ("median", "Pauza mediană · extrageri / zile"),
                ], timing)
            if protocol := report.get("protocol"):
                ui.label(protocol).classes("text-caption")


def _compare_games(amount, goal, games, inputs, inverse):
    reports = []
    inputs = dict(inputs)
    recipes = inputs.pop("paid_recipes", {})
    references = inputs.pop("reference_budgets", {})
    for game in games:
        try:
            reports.append(compare_budget_ranges(
                references.get(game, amount), goal, game, inverse=inverse, recipe=recipes.get(game),
                budget_mode=SINGLE_SCHEME_MODE, **inputs,
            ))
        except (OSError, ValueError) as exc:
            report = {"game": game, "ranges": [], "reason": f"Comparație indisponibilă. {exc}"}
            if isinstance(exc, OSError):
                report["retryable"] = True
            reports.append(report)
    return reports


def _budget_input_snapshot(forecast_inputs, game, budget_settings=None, target_day=None):
    import pandas as pd
    from covering import lr_schemes
    from covering.lr_catalog_cache import refresh_catalog
    from loto_enterprise.benchmark.lr_hypotheses import _methods
    from loto_enterprise.benchmark.lr_provenance import layout_formulas, method_formulas

    inputs = forecast_inputs(game)
    digest = hashlib.sha256(refresh_catalog(lr_schemes.LR_DIR).encode())
    digest.update(json.dumps(LR_RESTRICTED_RANGE).encode())
    methods = {name for lot in games_for_country("RO") if not game or game == lot.game_id
               for urn in lot.bench_keys for name in _methods(urn)}
    digest.update(method_formulas(methods).encode())
    digest.update(layout_formulas().encode())
    for key, (name, frame) in sorted((inputs.get("histories") or {}).items()):
        digest.update(json.dumps([key, name, list(frame.columns)], default=str).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    settings = {key: value for key, value in inputs.items() if key != "histories"}
    digest.update(json.dumps(settings, sort_keys=True, default=str).encode())
    if budget_settings is not None:
        recipes = {}
        # A draw price can match a different nominal budget in each game.
        plans = (reduced_layouts(*budget_settings, auto=False, target_day=target_day) if is_special_day(target_day)
                 else recommend_games(*budget_settings, single_scheme=True, allow_portfolio=False))
        references = {}
        for plan in plans:
            gid = plan["game"]
            references[gid] = budget_in_lei(plan["budget_bani"])
            requested = inputs.get("joker_size", 5) if gid == "joker" else 0
            slots = played_joker_slots(plan, requested) if gid == "joker" else 0
            if not plan["tickets"] or (gid == "joker" and (type(requested) is not int or not 1 <= requested <= 20)):
                continue
            recipe = positional_recipe(plan, scoring_width(plan), slots)
            recipes[gid] = recipe
            digest.update(json.dumps([gid, recipe.portfolio_refinement], sort_keys=True).encode())
        inputs = {**inputs, "paid_recipes": recipes, "reference_budgets": references}
    return digest.hexdigest(), inputs


def _generate_selection(amount, goal, selections, inputs, inverse, *, selection_policy=None, decisions=None,
                        single_scheme=True, allow_portfolio=False):
    if decisions is None:
        decisions = lr_rebench_decisions()
    inputs = dict(inputs)
    references = inputs.pop("reference_budgets", {})
    plans = []
    for game, limits in selections.items():
        plans.extend(recommend_playable_games(
            references.get(game, amount), goal, game, inverse=inverse, number_range=limits,
            single_scheme=single_scheme, allow_portfolio=allow_portfolio,
            lr_rebench_entries=decisions.get(game, ()), **inputs,
            **({"selection_policy": selection_policy} if selection_policy else {}),
        ))
    return sorted(plans, key=playable_plan_order)


def reduced_layouts(amount, goal, game_id, *, auto, target_day=None):
    """Resolve the same per-game reference in the budget preview and in Re-Bench."""
    if target_day is None:
        target_day = live_simple_day()
    if not is_special_day(target_day):
        return recommend_games(amount, goal, game_id, single_scheme=True, allow_portfolio=auto)
    games = [game_id] if game_id else [lot.game_id for lot in games_for_country("RO")]
    plans = []
    for game in games:
        reference = auto_reference_lei(game, amount, target_day)
        plan, = recommend_games(reference, goal, game, single_scheme=True, allow_portfolio=auto)
        plans.append({**plan, "requested_budget_lei": amount})
    return sorted(plans, key=playable_plan_order)


def _manual_prices(plans, amount, day):
    """Keep replay evidence at the nominal tariff and charge the selected draw once."""
    if not is_special_day(day):
        return plans
    return [
        _final_price(plan, amount, day)
        if plan.get("budget_mode") == SINGLE_SCHEME_MODE and plan.get("tickets") and plan.get("forecast")
        else plan
        for plan in plans
    ]


def _generate_simple_tickets(jobs, day):
    from loto_enterprise.core.lr_simple_auto import experimental_plan, simple_plan

    config = jobs[0][2]
    build = experimental_plan if config.get("experimental_online") is True else simple_plan
    sources = {}
    plans = []
    for game, source, options in jobs:
        if source is None or options != config or game in sources:
            raise ValueError("Istoricul sau setările diferă de selecția pentru variante simple.")
        sources[game] = source
        plan = build(game, options["budget_lei"], source, target_day=day,
                     lookback=options["lookback"], depth=options["depth"])
        if plan.get("game") != game or not plan.get("walk_forward"):
            raise ValueError(f"Lipsește validarea variantelor simple pentru {game}.")
        plans.append(plan)
    inputs = {"histories": sources, "lookback": config["lookback"], "hit_target": 4,
              "requested_budget_lei": config["budget_lei"], "target_day": day}
    return sorted(plans, key=playable_plan_order), inputs


def _generate_rebench_tickets(jobs, profiles):
    """Play the completed run's exact decision, including the base chosen by Auto."""
    sources, codes = {}, {}
    options = jobs[0][2]
    shared = ("budget_lei", "objective", "lookback", "dynamic", "hit_target", "joker_size")
    auto = options.get("auto_options_result") is not None
    requested = options.get("requested_budget_lei", options["budget_lei"])
    special = "requested_budget_lei" in options
    day = live_simple_day() if special else None
    if set(profiles) != {game for game, _, _ in jobs}:
        raise ValueError("Re-Bench nu a produs decizii pentru toate jocurile selectate.")
    for game, source, config in jobs:
        profile, = profiles[game]
        if (source is None or any(config[key] != options[key] for key in shared if key != "budget_lei")
                or config.get("requested_budget_lei", config["budget_lei"]) != requested
                or config["budget_lei"] != auto_reference_lei(game, requested, day, auto=special)
                or (config.get("auto_options_result") is not None) != auto
                or (not auto and (config["inverse"] != options["inverse"]
                                  or config.get("selection_policy") != options.get("selection_policy")))):
            raise ValueError("Istoricul sau setările jocurilor diferă de cererea de recomandare.")
        settings = profile["settings"]
        bounds = report_restricted_range(settings, profile["result"])
        uses_range = settings["restricted"] is not False or auto or config.get("auto_budget")
        if (profile["source"] != source[0] or settings["scheme"] != config["scheme"]
                or settings.get("budget_mode") != config.get("budget_mode")
                or any(settings[key] != config[key] for key in (*shared, "inverse")
                       if key != "joker_size" or game == "joker")
                or bounds is None or (uses_range and bounds != LR_RESTRICTED_RANGE)
                or (not config.get("auto_budget") and settings["restricted"] != config["restricted"])
                or (auto and (settings.get("selection_policy") != config.get("selection_policy")
                              or settings.get("auto_options_result") != config["auto_options_result"]))):
            raise ValueError(f"Decizia pentru {game} nu corespunde setărilor de la Re-Bench.")
        sources[game] = source
        codes[game] = settings["scheme"]
    inputs = {key: options[key] for key in ("lookback", "dynamic", "hit_target", "joker_size")}
    inputs.update(histories=sources, pool_codes=codes)
    plans = []
    for game, _, config in jobs:
        profile, = profiles[game]
        limits = LR_RESTRICTED_RANGE if profile["settings"]["restricted"] else None
        policy = config.get("selection_policy")
        plan, = _generate_selection(config["budget_lei"], config["objective"], {game: limits}, inputs,
                                    config["inverse"], selection_policy=policy, decisions=profiles,
                                    **official_layout_options(config.get("budget_mode")))
        if plan.get("tickets") and not plan.get("forecast_error"):
            forecast = plan["forecast"]
            urns = ("selection", "joker_selection") if game == "joker" else ("selection",)
            if (plan["game"] != game or forecast.get("history_hash") != profile["result"]["history_hash"]
                    or not all((forecast.get(urn) or {}).get("source") == (policy or "lr_rebench") for urn in urns)):
                raise ValueError(f"Biletul pentru {game} nu folosește istoricul și selecția confirmate la Re-Bench.")
        plans.append(plan)
    return sorted(plans, key=playable_plan_order), inputs


def _auto_finalists(plans, inputs):
    """Keep the live ticket, evidence and registration on the same winning policy."""
    finalists = []
    for plan in plans:
        if selects_official_layout(plan.get("budget_mode")):
            plan = choose_auto_ticket(plan, inputs["histories"][plan["game"]],
                                      requested_budget_lei=inputs.get("requested_budget_lei"),
                                      target_day=inputs.get("target_day"))
        finalists.append(plan)
    return sorted(finalists, key=playable_plan_order)


def _same_rebench_histories(forecast_inputs, sources):
    game = next(iter(sources)) if len(sources) == 1 else None
    current = forecast_inputs(game).get("histories", {})
    return all(gid in current and current[gid][0] == name and frame.equals(current[gid][1])
               for gid, (name, frame) in sources.items())


def _register_live_plans(plans, inputs):
    from loto_enterprise.core.lr_prospective import register_lr_recommendations
    from loto_enterprise.core.history import history_dates

    settings = {key: inputs[key] for key in ("lookback", "hit_target", "joker_size") if key in inputs}
    known = {}
    sources = inputs.get("histories") or {}
    for plan in plans:
        game = plan["game"]
        if not plan.get("forecast") or game not in sources:
            continue
        _, frame = sources[game]
        dates = history_dates(frame)
        if dates is not None and len(dates) and dates.notna().any():
            known[game] = dates.max().date()
    return register_lr_recommendations(plans, settings=settings, known_days=known)


def lr_base_choice(manual_choices, game, inverse, restricted):
    if restricted:
        return LR_RESTRICTED_BASE
    choice = manual_choices.get((game, inverse), _range_label(None))
    return LR_RESTRICTED_BASE if choice == "10–40" else choice


def initial_budget_amount(value, *, minimum_bani=None, maximum_bani=None):
    try:
        amount = budget_in_bani(value)
    except ValueError:
        amount = DEFAULT_BUDGET_LEI * 100
    if minimum_bani is None or maximum_bani is None:
        catalog_minimum, catalog_maximum = scheme_budget_bounds_bani()
        if minimum_bani is None:
            minimum_bani = catalog_minimum
        if maximum_bani is None:
            maximum_bani = catalog_maximum
    return budget_in_lei(max(minimum_bani, min(maximum_bani, amount)))


def lr_budget_slider(value=DEFAULT_BUDGET_LEI, *, with_entry=False, simple_game=None):
    minimum_bani, maximum_bani = scheme_budget_bounds_bani()
    day = live_simple_day()
    if simple_game is not None:
        minimum_bani = minimum_simple_budget_bani(simple_game, day)
    maximum_bani = maximum_draw_budget_bani(day, maximum_bani)
    minimum, maximum = budget_in_lei(minimum_bani), budget_in_lei(maximum_bani)
    value = initial_budget_amount(value, minimum_bani=minimum_bani, maximum_bani=maximum_bani)
    entry = ui.number("Buget pe joc", min=minimum, max=maximum, step=0.01,
                      precision=2, value=value, suffix="lei").props("outlined dense").classes("w-full mt-2")
    slider = ui.slider(
        min=minimum, max=maximum, step=0.01, value=value,
    ).props('aria-label="Buget pentru bilete LR" label color=positive').classes("w-full")

    def apply_entry():
        entry.sanitize()
        if entry.value is None:
            entry.set_value(slider.value)
        else:
            slider.set_value(entry.value)

    entry.on("blur", apply_entry)
    entry.on("keydown.enter", apply_entry)
    slider.on_value_change(lambda event: entry.set_value(event.value))

    with ui.row().classes("lr-limits w-full justify-between text-caption"):
        ui.label(lei_text(minimum)).bind_text_from(slider, "min", lei_text)
        ui.label(lei_text(maximum))
    if with_entry:
        presets = [p for p in (100, 171, 250, 300, 500, 1000) if minimum <= p <= maximum]
        if presets:
            def set_preset(amount):
                entry.set_value(amount)
                slider.set_value(amount)

            with ui.row().classes("lr-presets w-full flex-wrap items-center gap-1"):
                buttons = {
                    p: ui.button(f"{p} lei", on_click=lambda a=p: set_preset(a)).props("flat dense no-caps")
                    for p in presets
                }

            def mark_preset():
                for amount, button in buttons.items():
                    button.props(f"aria-pressed={str(slider.value == amount).lower()}")

            mark_preset()
            slider.on_value_change(mark_preset)
    return (slider, entry) if with_entry else slider


def on_budget_click(button, handler, slider, entry):
    """Carry the typed amount with the click, even before Quasar emits its blur update."""
    if entry is None:
        return button.on_click(handler)

    def clicked(event):
        # NiceGUI's browserless test client supplies no DOM payload.
        amount = event.args.get("budget") if isinstance(event.args, dict) and "budget" in event.args else entry.value
        if type(amount) not in (int, float) or not isfinite(amount):
            ui.notify("Introdu un buget pentru bilete.", type="warning")
            return
        entry.set_value(amount)
        entry.sanitize()
        slider.set_value(entry.value)
        return handler()

    return button.on("click", clicked, js_handler=(
        f"""() => emit({{budget: document.querySelector('input[id="{entry.html_id}"]')?.valueAsNumber ?? null}})"""
    ))


def lr_recommendation_progress(state, rebench_progress, walk_forward_progress):
    """Display only the current stage and counters reported by this run."""
    stages = {
        "general": "Pregătire · Re-Bench general",
        "rebench": "Etapa 1 din 3 · Re-Bench",
        "validation": "Etapa 2 din 3 · Validare walk-forward",
        "ticket": "Etapa 3 din 3 · Generare bilet",
        "simple": "Variante simple · Compararea clasamentelor",
    }
    with ui.column().classes("w-full gap-1").props('id="lr-recommendation-progress"') as panel:
        with ui.row().classes("w-full items-baseline justify-between"):
            title = ui.label().classes("text-subtitle2").props('role="status" aria-live="polite"')
            percent = ui.label().classes("text-body2 tabular-nums")
        bar = ui.linear_progress(size="10px", show_value=False).classes("w-full").props(
            'rounded aria-label="Progresul recomandării" aria-describedby="lr-progress-detail"'
        )
        detail = ui.label().classes("text-body2").props('id="lr-progress-detail"')
    previous = None

    def refresh():
        nonlocal previous
        if panel.is_deleted:
            return
        active = bool(state.get("_lr_ticket_flow_active"))
        stage = state.get("_lr_ticket_flow_stage")
        message = state.get("_lr_ticket_flow_status", "")
        fraction = None
        if active and stage in ("rebench", "validation"):
            snapshot = rebench_progress() if stage == "rebench" else walk_forward_progress()
            if snapshot is not None:
                message, fraction = snapshot
        complete = not active and stage == "done"
        if complete:
            fraction = 1.0
        updated = active, stage, message, fraction
        if previous == updated:
            return
        previous = updated
        panel.set_visibility(active or bool(message))
        heading = stages.get(stage, "Pregătire") if active else ("Ultima recomandare" if complete else "")
        title.set_text(heading)
        title.set_visibility(bool(heading))
        detail.set_text(message)
        bar.set_visibility(active or complete)
        percent.set_visibility(fraction is not None)
        # A moving indicator also makes the very first evaluation visible at 0/N.
        if active and (fraction is None or fraction == 0):
            bar.props("indeterminate")
        else:
            bar.props(remove="indeterminate")
        if fraction is not None:
            bar.set_value(fraction)
            unit = {"rebench": " din comparația Auto", "validation": " din extragerile jocului"}.get(stage, "")
            percent.set_text(f"{int(fraction * 100)}%{unit}")

    refresh()
    ui.timer(0.4, refresh)


def lr_budget_panel(
    slider, forecast_inputs, *scoring_controls,
    on_budget_plan=None, initial_objective=FOUR_PLUS, on_objective_change=None,
    initial_game="all", on_game_change=None,
    initial_inverse=False, initial_restricted=False, on_method_change=None,
    base_choices=None, on_base_change=None, initial_fixed_share=False, on_fixed_share_change=None,
    on_generation_ready=None, budget_entry=None, on_request_recommendation=None,
    initial_auto_options=False, on_auto_options_change=None, recommendation_state=None,
    initial_simple=False, on_simple_change=None, budget_controls=None,
):
    ui.add_css("""
        .lr-range-table .q-table th { white-space: normal; }
        .lr-pool-heading { color: #166534; }
        body.body--dark .lr-pool-heading { color: #86efac; }
        .lr-pool-ball {
            border-radius: 9999px; min-width: 2.25rem; padding: .25rem .5rem;
            text-align: center; font-size: 1.15rem; font-weight: 700; font-variant-numeric: tabular-nums;
            color: #14532d; background-color: #dcfce7;
            border: 1px solid rgba(20, 83, 45, 0.25); box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
        }
        body.body--dark .lr-pool-ball {
            color: #bbf7d0; background-color: #14532d;
            border-color: rgba(134, 239, 172, 0.32);
        }
        .lr-simple-slips {
            display: grid; gap: .75rem;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 17.5rem), 1fr));
        }
        .lr-simple-slip {
            display: flex; flex-direction: column; min-width: 0; gap: .45rem;
            border: 1px solid var(--loto-line, #cedbd3); border-radius: 10px;
            padding: .8rem; break-inside: avoid;
        }
        .lr-simple-row {
            display: grid; grid-template-columns: 1.1rem; grid-auto-flow: column;
            grid-auto-columns: minmax(0, 2.15rem); align-items: center; gap: .3rem; width: 100%;
        }
        .lr-simple-row .lr-pool-ball {
            display: grid; place-items: center; padding: 0; min-width: 0;
            width: 100%; aspect-ratio: 1; font-size: 1rem; line-height: 1;
        }
        .lr-simple-row .lr-joker {
            position: relative; background: #fff2ce; color: #854d0e; border-color: #eab558;
        }
        .lr-simple-row .lr-joker::before {
            content: 'J'; position: absolute; top: -.25rem; left: -.2rem;
            font-size: .65rem; line-height: 1.1; color: inherit; background: inherit;
            padding: 0 2px; border-radius: 50%;
        }
        .lr-ticket-table .lr-ticket-numbers span:last-child {
            color: #166534; font-weight: 700; font-variant-numeric: tabular-nums;
        }
        body.body--dark .lr-ticket-table .lr-ticket-numbers span:last-child { color: #86efac; }
        .lr-recommendation-form .q-toggle.disabled { filter: grayscale(1); }
        @media (max-width: 599.98px) {
            .lr-range-table .q-table, .lr-range-table .q-table tbody,
            .lr-range-table .q-table tbody tr { display: block; width: 100%; height: auto; }
            .lr-range-table .q-table thead { display: none; }
            .lr-range-table .q-table tbody tr { padding: .4rem 0; border-bottom: 1px solid #8886; }
            .lr-range-table .q-table tbody td {
                display: flex; align-items: baseline; justify-content: space-between; gap: .6rem;
                width: 100%; height: auto; padding: .2rem .25rem; border: 0; white-space: normal;
            }
            .lr-range-table .lr-range-cell-label { opacity: .78; }
            .lr-wf-history .q-table tbody td {
                display: grid; grid-template-columns: minmax(0, 40%) minmax(0, 1fr);
                min-width: 0 !important; max-width: none !important;
                overflow-wrap: anywhere;
            }
            .lr-wf-history .q-table td[data-field="date"] { font-weight: 700; }
            .lr-wf-history .q-table td span:last-child { text-align: left; }
            .lr-range-table td span:last-child { text-align: right; }
            .lr-ticket-table .q-table td.lr-ticket-numbers { display: block; }
            .lr-ticket-table td.lr-ticket-numbers span { display: block; text-align: left; }
            .loto-main .lr-recommendation-form { padding: 12px !important; }
            .lr-recommendation-form .q-btn, .lr-choice-actions .q-btn { min-height: 44px; }
            .lr-ticket-table td.lr-ticket-numbers span:last-child {
                font-size: 1.05rem; line-height: 1.55; overflow-wrap: anywhere;
            }
        }
    """)
    lotteries = games_for_country("RO")
    game_options = {"all": "Toate jocurile"}
    game_options.update({lot.game_id: lot.name for lot in lotteries})
    if not isinstance(initial_game, str) or initial_game not in game_options:
        initial_game = "all"
    with ui.card().props("flat bordered").classes("lr-recommendation-form w-full min-w-0 gap-3") as form:
        draw_day = live_simple_day()
        with ui.row().classes("w-full justify-between items-center gap-2"):
            ui.label("Recomandare de bilete LR").classes("lr-form-title").props('role="heading" aria-level="2"')
            with ui.row().classes("lr-date items-center gap-1"):
                ui.icon("event")
                draw_label = ui.label(_date_label(draw_day))
        auto_options = layout_preview = simple_choice = None
        with ui.element("div").classes("lr-select-row"):
            game = ui.select(game_options, value=initial_game, label="Joc").props(
                'outlined dense aria-label="Joc pentru bilete LR"'
            ).classes("w-full")
            if on_auto_options_change is not None:
                title = "Auto" if on_simple_change is not None else "Auto · alege cele trei opțiuni"
                auto_options = ui.switch(title, value=initial_auto_options is True).props(
                    'aria-label="Alegere automată a biletelor" color=positive'
                ).classes("lr-auto-mode")
        if budget_controls is not None:
            budget_controls.move(form)
        if auto_options is not None:
            if on_simple_change is not None:
                simple_choice = ui.toggle(
                    {"reduced": "Scheme reduse", "simple": "Variante simple"},
                    value="simple" if initial_simple is True else "reduced",
                ).props(
                    'no-caps spread toggle-text-color=dark aria-label="Tipul biletelor în modul manual"'
                ).classes("w-full").bind_visibility_from(
                    auto_options, "value", backward=lambda enabled: not enabled,
                )
            ui.label(
                "Auto compară variantele simple cu schemele reduse în limita bugetului. "
                "Caută mai multe extrageri cu 5+ fără să piardă la 4+ pe istoric."
            ).classes("lr-form-hint").bind_visibility_from(auto_options, "value")
            if on_budget_plan is not None:
                with ui.column().classes("w-full gap-1"):
                    with ui.row().classes("items-center w-full justify-between gap-1"):
                        price_note = ui.label().classes("text-caption")
                        if budget_controls is not None:
                            _scheme_price_picker(game, slider, budget_entry)
                    layout_preview = ui.label().props(
                        'role="status" aria-live="polite" aria-label="Prețul biletelor pentru tragerea următoare"'
                    ).classes("sr-only")
                    preview_rows = ui.element("div").classes("lr-preview w-full empty:hidden")
                    preview_message = ui.label().classes("text-caption empty:hidden")
        manual_hint = ui.label(
            "La scheme reduse primești un singur cod LR, la prețul cu taxă cel mai apropiat de suma introdusă. "
            "Prețul poate depăși suma. La distanțe egale se alege codul mai ieftin."
        ).classes("lr-form-hint")
        simple_hint = ui.label(
            "La variante simple se caută mai multe extrageri cu 5+ fără scăderea scorului de 4+ pe aceeași variantă. "
            "Suma include taxele. Ultimul bilet poate avea zone necompletate."
        ).classes("text-caption")

        experimental = ui.checkbox("Experimental · învățare online", value=False).classes("lr-online-select")
        trial_hint = ui.label(
            "Modelul folosește numai extragerile anterioare fiecărei zile. Variantele acoperă maximul posibil "
            "de rezultate 5+ pentru numărul jucat. Un avantaj de predicție la 5+ nu este confirmat. "
            "Limite în variante simple pentru 6/49, 5/40 și Joker, respectiv 130, 918 și 115."
        ).classes("lr-form-hint")

        def manual_simple_enabled():
            return simple_choice is not None and not auto_options.value and simple_choice.value == "simple"

        with ui.column().classes("w-full gap-1") as manual_box:
            manual_controls = ui.row().classes("w-full flex-wrap items-center gap-x-4 gap-y-1")
        with manual_controls:
            inverse = ui.switch("Metoda inversă", value=initial_inverse is True).props('aria-label="Metoda inversă"').tooltip(
                "Reevaluează metodele pe numerele rămase după excluderea pool-ului normal."
            )
            range_filter = ui.switch(LR_RESTRICTED_LABEL, value=initial_restricted is True).props(
                f'aria-label="{LR_RESTRICTED_LABEL}"'
            ).classes("max-w-full").tooltip(
                "Limitele sunt incluse. La Joker, intervalul se aplică numai numerelor din prima urnă."
            )
            selection_policy = ui.switch("Fixed Share pe bilete", value=initial_fixed_share is True).props(
                'aria-label="Fixed Share pe bilete"'
            ).tooltip(
                "Alege metoda care propune numerele în limitele stabilite de celelalte două opțiuni, "
                "pe baza rezultatelor istorice ale biletelor."
            )
        auto_controls = None
        if auto_options is not None:
            for switch in (inverse, range_filter, selection_policy):
                switch.bind_enabled_from(auto_options, "value", backward=lambda value: not value)
            auto_controls = ui.column().classes("w-full gap-1")
            auto_controls.set_visibility(False)
            manual_controls.bind_visibility_from(
                auto_controls, "visible", backward=lambda showing: not showing and not manual_simple_enabled(),
            )
        with ui.element("details").classes("lr-details w-full") as more:
            with ui.element("summary"):
                ui.label("Criterii de selecție și tarife")
            ui.label("Obiectiv · cel puțin 4 numere pe aceeași variantă").classes("text-body2 text-weight-bold")
            if auto_options is not None:
                ui.label(
                    f"La scheme reduse, Auto testează metoda inversă, pool-ul {LR_RESTRICTED_BASE} și Fixed Share. "
                    "Auto combină învățarea online cu alte clasamente și caută mai multe rezultate de 5+ "
                    "fără pierdere la 4+. Când alege metoda de testat, la egalitate pe istoric la 5+ și 4+, "
                    "Auto verifică acoperirea matematică la 5+ înaintea scorului la 3+. "
                    "Dacă și acoperirea la 5+ este egală, variantele simple au prioritate la 6/49 și 5/40. "
                    "La Joker concurează ambele tipuri fără preferință. Înainte de activare, Auto verifică "
                    "rezultatele recente și acoperirea la ambele praguri."
                ).classes("text-body2").bind_visibility_from(auto_options, "value")
            if on_request_recommendation is not None:
                ui.label("Pentru schemele reduse, generarea verifică Re-Bench și rulează validarea walk-forward. "
                         "Variantele simple se verifică direct pe istoricul încărcat.").classes("text-body2")
            tariff = ui.label(_tariff_note(draw_day)).classes("text-body2 empty:hidden")
            ui.label("Sunt permise câte două numere consecutive. Limita se aplică în pool la schemele reduse "
                     "și separat pe fiecare variantă simplă.").classes("text-body2")

        with ui.column().classes("w-full gap-1 border-l-4 border-primary pl-3") as range_hint:
            low, high = LR_RESTRICTED_RANGE
            ui.label(
                f"Șansa ca toate numerele principale extrase să fie între {low} și {high} inclusiv"
            ).classes("text-subtitle2 text-weight-bold")
            for lot in lotteries:
                in_range = max(0, min(high, lot.max_n) - max(1, low) + 1)
                favorable = comb(in_range, lot.draw_n)
                total = comb(lot.max_n, lot.draw_n)
                percent = f"{100 * favorable / total:.2f}%".replace(".", ",")
                numbers = f"{lot.draw_n} numere din prima urnă" if lot.geo.second else f"{lot.draw_n} numere"
                ui.label(f"{lot.name} ({numbers}) · {percent}").classes("text-body2").tooltip(
                    f"{favorable:,} combinații în interval din {total:,} combinații posibile.".replace(",", " ")
                ).bind_visibility_from(
                    game, "value", backward=lambda selected, game_id=lot.game_id: selected in ("all", game_id),
                )

        range_hint.move(more)

        def update_mode():
            automatic = bool(auto_options and auto_options.value)
            simple = manual_simple_enabled()
            if budget_entry is not None and simple_choice is not None:
                minimum = (minimum_simple_budget_bani(game.value, live_simple_day()) if simple
                           else scheme_budget_bounds_bani()[0])
                budget_entry.min = slider.min = budget_in_lei(minimum)
            manual_hint.set_visibility(not automatic and not simple)
            experimental.set_visibility(simple)
            trial_hint.set_visibility(simple and bool(experimental.value))
            simple_hint.set_visibility(simple and not experimental.value)
            range_hint.set_visibility(not simple)
            manual_controls.set_visibility(not simple and not (auto_controls and auto_controls.visible))
            manual_box.set_visibility(not automatic and not simple)

        update_mode()
        generate = ui.button(
            "Generează recomandarea", icon="confirmation_number", color="positive",
        ).props("no-caps unelevated text-color=dark aria-busy=false").classes("lr-generate w-full sm:w-auto sm:ml-auto")
        pool_summary = ui.column().classes("lr-saved w-full min-w-0 gap-2 empty:hidden").props(
            'id="lr-recommended-pools" role="region" aria-label="Bilete recomandate"'
        )

    with ui.expansion("Bilete și analiză", value=False).classes("w-full min-w-0") as panel:
        output = ui.column().classes("w-full min-w-0 gap-2 empty:hidden")
        last_ticket = ui.column().classes("w-full min-w-0 gap-2 empty:hidden")
        comparison = ui.column().classes("w-full min-w-0 gap-2")
        revision = 0
        running = False
        preview_idle = asyncio.Event()
        preview_idle.set()
        automatic_scope = None
        applied_budget = None
        preview_lock = asyncio.Lock()
        cached_analysis = None
        validated_settings = None
        history_check = asyncio.Lock()
        displayed = None
        manual_choices = {} if base_choices is None else base_choices
        confirm_button = None
        waiting_for_choice = False
        registration = None

        def selected_budget():
            return slider.value, FOUR_PLUS, None if game.value == "all" else game.value

        async def preview_layout():
            nonlocal applied_budget
            settings = selected_budget()
            auto_enabled = auto_options.value
            simple = manual_simple_enabled()
            target_day = live_simple_day()
            key = settings, auto_enabled, simple, target_day
            if key == applied_budget:
                return
            applied_budget = None
            if layout_preview.is_deleted:
                return
            preview_rows.clear()
            draw_label.set_text(_date_label(target_day))
            price_note.set_text("Taxe incluse" + (" · două trageri" if target_day == NEW_YEAR_DAY else ""))
            tariff.set_text(_tariff_note(target_day))
            preview_message.set_text("Se calculează prețul biletelor…")
            layout_preview.set_text("")
            async with preview_lock:
                def current():
                    return (not layout_preview.is_deleted and settings == selected_budget()
                            and auto_enabled == auto_options.value and simple == manual_simple_enabled())

                if not current() or key == applied_budget:
                    return
                try:
                    plans = [] if simple else await run.io_bound(
                        reduced_layouts, *settings, auto=auto_enabled, target_day=target_day,
                    )
                    if not current():
                        return
                    if plans is None:
                        preview_message.set_text("Calculul schemelor a fost întrerupt.")
                        return
                    rows = list(_budget_options(lotteries, settings, plans, target_day, auto=auto_enabled, simple=simple))
                    preview_rows.clear()
                    with preview_rows:
                        _show_budget_options(rows, multiple=settings[2] is None, budget=budget_in_bani(settings[0]))
                    preview_message.set_text("")
                    layout_preview.set_text("\n".join(
                        f"{name} · {kind} · {detail} · {_price(cost) if cost is not None else ''} · {gap}"
                        for name, kind, detail, cost, gap in rows
                    ))
                except (ValueError, OSError) as exc:
                    if current():
                        preview_message.set_text(f"Preț indisponibil. {exc}")
                    return
                applied_budget = key
                if not simple:
                    on_budget_plan(plans)

        def selected_method():
            return bool(inverse.value), bool(range_filter.value)

        def registration_settings():
            return (selected_budget(), selected_method(), bool(selection_policy.value),
                    bool(auto_options and auto_options.value), manual_simple_enabled(),
                    manual_simple_enabled() and bool(experimental.value),
                    tuple(sorted(manual_choices.items())), tuple(control.value for control in scoring_controls))

        def clear_auto_results():
            if auto_controls is not None and not auto_controls.is_deleted:
                auto_controls.set_visibility(False)
                auto_controls.clear()

        def display_auto_results(jobs, plans):
            if auto_options is None or not auto_options.value or auto_controls.is_deleted:
                return
            auto_controls.clear()
            by_game = {plan["game"]: plan for plan in plans}
            with auto_controls:
                for game_id, _, config in jobs:
                    plan = by_game[game_id]
                    if contest := plan["walk_forward"].get("auto_comparison"):
                        ui.label(f"{game_options[game_id]} · {contest['selected']} · "
                                 f"{_recommended_codes(plan['tickets'])}").classes("text-body2")
                        continue
                    if plan.get("budget_mode") == DIVERSE_MODE:
                        evidence = plan["walk_forward"]
                        method = _simple_method(evidence, evidence["selected"])
                        ui.label(f"{game_options[game_id]} · {method} · {_recommended_codes(plan['tickets'])}. "
                                 "Codul 48 a fost folosit pentru comparație.").classes("text-body2")
                        continue
                    if plan["forecast"].get("selection_policy") == PATTERN_POLICY:
                        ui.label(f"{game_options[game_id]} · Model probabilistic direct, pe urna integrală.").classes("text-body2")
                        ui.label("Modelul a câștigat la numărul de extrageri cu 4+. "
                                 "Pragul statistic nu condiționează alegerea.").classes("text-caption")
                        continue
                    with ui.row().classes("w-full flex-wrap items-center gap-x-4 gap-y-1"):
                        ui.label(game_options[game_id]).classes("text-body2 text-weight-bold")
                        for label, selected in (
                            ("Metoda inversă", config["inverse"]),
                            (LR_RESTRICTED_LABEL, config["restricted"]),
                            ("Fixed Share pe bilete", config.get("selection_policy") == ONLINE_TICKET_EXPERTS),
                        ):
                            ui.switch(label, value=selected).props(f'aria-label="{game_options[game_id]} · {label}"').disable()
                    choice = config["auto_options_result"]
                    ui.label(
                        f"Alegerea opțiunilor · {_date_label(choice['first_date'])} – {_date_label(choice['last_date'])}"
                        f" · {_rate_label(choice['hits'], choice['evaluated'])} extrageri cu obiectiv atins."
                    ).classes("text-caption")

            auto_controls.set_visibility(bool(jobs))

        def clear_confirmation():
            nonlocal confirm_button
            if confirm_button is not None:
                if not confirm_button.is_deleted:
                    confirm_button.delete()
                confirm_button = None
                if not generate.is_deleted:
                    generate.set_visibility(True)

        def change_base(game_id, value, actions):
            nonlocal revision, waiting_for_choice, confirm_button, validated_settings
            if not panel.value or actions.is_deleted:
                return
            validated_settings = None
            manual_choices[game_id, bool(inverse.value)] = value
            if on_base_change is not None:
                on_base_change()
            revision += 1
            waiting_for_choice = True
            clear_confirmation()
            generate.set_visibility(False)
            with actions:
                confirm_button = ui.button(
                    "Generează recomandarea", icon="confirmation_number",
                    on_click=confirm_generation if budget_entry is None else None,
                ).props("no-caps").classes("w-full sm:w-auto")
                if budget_entry is not None:
                    on_budget_click(confirm_button, confirm_generation, slider, budget_entry)
            show_status(f"Apasă „Generează recomandarea” pentru a folosi baza aleasă la {game_options[game_id]}.")
            local_button = confirm_button

            def release():
                if confirm_button is local_button:
                    clear_confirmation()

            return release

        shown_pools = saved_filter = None

        def show_pools(records):
            nonlocal shown_pools, saved_filter
            if records is shown_pools or pool_summary.is_deleted:
                return
            pool_summary.clear()
            saved_filter = None
            if records:
                with pool_summary:
                    saved_filter = _saved_tickets(records, game_options, game.value)
            shown_pools = records

        async def refresh_saved_pools():
            if _LATEST_POOLS not in recommendation_state:
                try:
                    saved = await run.io_bound(latest_validated_recommendations)
                except (OSError, ValueError, sqlite3.Error):
                    logging.getLogger(__name__).exception("Citire recomandare LR salvată")
                    saved = []
                # A new generation can finish while this read is in flight.
                recommendation_state.setdefault(_LATEST_POOLS, saved)
            show_pools(recommendation_state[_LATEST_POOLS])

        def show_status(message):
            output.clear()
            with output:
                ui.label(message).props('role="status"').classes("text-caption")

        def display(plans, amount, goal, registered, registration_errors, *, confirmed=False):
            output.clear()
            with output:
                ticket = ui.column().classes("w-full min-w-0 gap-2")
            with ticket:
                if confirmed:
                    ui.label("Ultima recomandare generată").classes("text-subtitle2 text-weight-bold")
                for entry in registered:
                    created = datetime.fromisoformat(entry["captured_at"]).strftime("%d.%m.%Y %H:%M %z")
                    target = date.fromisoformat(entry["target_day"]).strftime("%d.%m.%Y")
                    ui.label(
                        f"{game_options[entry['game']]} · înregistrat la {created} pentru {target}"
                    ).props('role="status"').classes("text-caption")
                for game_key, error in registration_errors.items():
                    label = game_options.get(game_key, "Registru prospectiv")
                    ui.label(f"{label} · {error}").props('role="alert"').classes("text-warning")
                if plans is None:
                    ui.label("Calculul recomandării a eșuat. Poți încerca din nou cu butonul verde.").props(
                        'role="alert"'
                    ).classes("text-warning")
                else:
                    if registered:
                        target_days = {entry["game"]: entry["target_day"] for entry in registered}
                        plans = [
                            {**plan, "target_day": target_days[plan["game"]]} if plan["game"] in target_days else plan
                            for plan in plans
                        ]
                    _render_recommendations(plans, amount, goal)
            if confirmed:
                # Keep the previous ticket in place until its entire replacement has rendered.
                last_ticket.clear()
                ticket.move(last_ticket)

        async def calculate():
            nonlocal revision, running, applied_budget, cached_analysis, displayed, waiting_for_choice
            nonlocal registration, validated_settings
            if automatic_scope is not None and automatic_scope():
                return
            revision += 1
            if layout_preview is not None:
                await preview_layout()
            if validated_settings is not None:
                receipt = validated_settings
                last_selection, current, sources = receipt
                check_revision = revision
                if last_selection == registration_settings() and current():
                    async with history_check:
                        if check_revision != revision or validated_settings is not receipt:
                            return
                        try:
                            same = await run.io_bound(_same_rebench_histories, forecast_inputs, sources)
                        except (OSError, ValueError):
                            same = False
                        if check_revision != revision or validated_settings is not receipt or output.is_deleted:
                            return
                        if same and last_selection == registration_settings() and current():
                            return
                validated_settings = None
            clear_auto_results()
            waiting_for_choice = False
            clear_confirmation()
            if output.is_deleted:
                return
            if not panel.value:
                generate.props("aria-busy=false", remove="loading")
                return
            if on_request_recommendation is None:
                generate.props("loading aria-busy=true")
            show_status(f"Se verifică opțiunile pentru {lei_text(slider.value)}…")
            if running:
                return
            running = True
            preview_idle.clear()
            try:
                while panel.value and not output.is_deleted and not waiting_for_choice:
                    if automatic_scope is not None and automatic_scope():
                        return
                    current = revision
                    budget_settings, method_settings = selected_budget(), selected_method()
                    amount, goal, game_id = budget_settings
                    inverse_mode, forced = method_settings
                    fixed_share = bool(selection_policy.value)
                    auto_enabled = bool(auto_options and auto_options.value)
                    settings_at_start = registration_settings()

                    def obsolete():
                        return (current != revision or not panel.value or output.is_deleted
                                or registration_settings() != settings_at_start)

                    try:
                        if manual_simple_enabled():
                            comparison.clear()
                            if experimental.value:
                                show_status("Generează variantele experimentale pentru a vedea rezultatele testului.")
                            else:
                                show_status("Apasă „Generează recomandarea” pentru a compara clasamentele pe variantele simple.")
                            return
                        if on_budget_plan is not None and layout_preview is None and applied_budget != budget_settings:
                            templates = await run.io_bound(recommend_games, *budget_settings,
                                                           single_scheme=True, allow_portfolio=False)
                            if obsolete():
                                continue
                            if templates is None:
                                raise RuntimeError("Planificarea bugetului a fost întreruptă.")
                            on_budget_plan(templates)
                            applied_budget = budget_settings
                        if auto_enabled:
                            comparison.clear()
                            show_status("Apasă „Generează recomandarea” pentru a alege și valida opțiunile.")
                            return
                        # Reproduce the same code in the range analysis and in the
                        # nominal historical replay, then charge the draw price once.
                        day = live_simple_day() if layout_preview is not None else None
                        fingerprint, inputs = await run.io_bound(
                            _budget_input_snapshot, forecast_inputs, game_id, budget_settings, day,
                        )
                        if obsolete():
                            continue
                        analysis_key = (budget_settings, day, inverse_mode, fixed_share, fingerprint)
                        if cached_analysis is None or cached_analysis[0] != analysis_key:
                            comparison.clear()
                            games = [game_id] if game_id else [key for key in game_options if key != "all"]
                            show_status(f"Se compară bazele de selecție pentru {lei_text(amount)}…")
                            analysis_inputs = {**inputs, "selection_policy": ONLINE_TICKET_EXPERTS} if fixed_share else inputs
                            reports = await run.io_bound(_compare_games, amount, goal, games, analysis_inputs, inverse_mode)
                            if obsolete():
                                continue
                            if reports is None:
                                raise RuntimeError("Analiza intervalelor a fost întreruptă.")
                            if all(refinement_complete(report) and not report.get("retryable") for report in reports):
                                cached_analysis = (analysis_key, inputs, reports)
                        else:
                            _, inputs, reports = cached_analysis
                        if displayed != (id(reports), forced):
                            comparison.clear()
                            with comparison:
                                ui.label("Analiza bazelor de selecție").classes("text-subtitle1 text-weight-bold")
                                for report in reports:
                                    gid = report["game"]
                                    _range_comparison(
                                        report, game_options[gid], lr_base_choice(manual_choices, gid, inverse_mode, forced),
                                        change_base if auto_options is None else None, forced, expanded=len(reports) == 1,
                                    )
                            displayed = (id(reports), forced) if cached_analysis and cached_analysis[2] is reports else None
                        if on_request_recommendation is not None:
                            show_status("Apasă „Generează recomandarea” pentru Re-Bench, validare și bilet.")
                            return
                        selections = {}
                        auto_reports = {}
                        for report in reports:
                            gid = report["game"]
                            choice = lr_base_choice(manual_choices, gid, inverse_mode, forced)
                            if choice == LR_RESTRICTED_BASE:
                                limits = LR_RESTRICTED_RANGE
                            elif choice == "auto":
                                auto_reports[gid] = report
                                limits = report.get("recommended_range")
                            else:
                                limits = None
                            selections[gid] = limits
                        show_status(f"Se generează biletele pentru {lei_text(amount)}…")
                        options = {"selection_policy": ONLINE_TICKET_EXPERTS} if fixed_share else {}
                        plans = await run.io_bound(
                            _generate_selection, amount, goal, selections, inputs, inverse_mode, **options,
                        )
                        if plans is None:
                            raise RuntimeError("Generarea biletelor a fost întreruptă.")
                        plans = _manual_prices(plans, amount, day)
                        if auto_reports:
                            for plan in plans:
                                if report := auto_reports.get(plan["game"]):
                                    plan["portfolio_refinement"] = merge_refinements(plan, report)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Calcul LR la %d lei pentru %s (%s)", amount, goal, game_id or "all"
                        )
                        plans = None
                    if obsolete():
                        continue
                    registered, registration_errors = [], {}
                    if registration is not None:
                        requested = registration
                        registration = None
                        if requested == settings_at_start == registration_settings() and plans is not None:
                            try:
                                stored = await run.io_bound(_register_live_plans, plans, inputs)
                                if stored is None:
                                    raise RuntimeError("Înregistrarea a fost întreruptă.")
                                registered, registration_errors = stored
                            except Exception:
                                logging.getLogger(__name__).exception("Înregistrare prospectivă LR")
                                registration_errors = {"": "Registrul local nu a putut salva generarea."}
                    if obsolete():
                        continue
                    display(plans, amount, goal, registered, registration_errors)
                    return
            finally:
                running = False
                preview_idle.set()
                if not generate.is_deleted and not (automatic_scope is not None and automatic_scope()):
                    generate.props("aria-busy=false", remove="loading")

        async def refresh():
            nonlocal cached_analysis, displayed
            cached_analysis = displayed = None
            await calculate()

        async def show_recommendation():
            if not panel.value:
                panel.set_value(True)
                return
            await refresh()

        async def generate_and_register():
            nonlocal registration
            if automatic_scope is not None and automatic_scope():
                return
            if waiting_for_choice:
                await confirm_generation()
                return
            registration = registration_settings()
            await show_recommendation()

        async def confirm_generation():
            nonlocal registration
            if on_request_recommendation is not None:
                return await on_request_recommendation()
            registration = registration_settings()
            await calculate()

        async def generate_after_rebench(jobs, still_current, profiles, validation_results=None, *,
                                         manual_simple=False, catalog_plans=None):
            nonlocal revision, automatic_scope, registration, cached_analysis, displayed, waiting_for_choice
            nonlocal validated_settings
            if not jobs or automatic_scope is not None or not still_current() or manual_simple != manual_simple_enabled():
                return False
            if manual_simple:
                prior_check = still_current
                chosen = registration_settings()
                def still_current():
                    return prior_check() and chosen == registration_settings()
                if experimental.value:
                    jobs = [(g, h, dict(config, experimental_online=True)) for g, h, config in jobs]
            automatic_scope = still_current
            validated_settings = None
            revision += 1
            registration = None
            cached_analysis = displayed = None
            try:
                if not output.is_deleted:
                    clear_auto_results()
                    waiting_for_choice = False
                    clear_confirmation()
                    panel.set_value(True)
                    generate.props("loading aria-busy=true")
                    show_status("Se pregătesc biletele pentru selecția verificată.")
                await preview_idle.wait()
                if not still_current():
                    return False
                settings = jobs[0][2]
                requested = settings.get("requested_budget_lei", settings["budget_lei"])
                if manual_simple:
                    expected_games = {game for game, _, _ in jobs}
                    result = await run.io_bound(_generate_simple_tickets, jobs, live_simple_day())
                elif catalog_plans is not None:
                    expected_games = {game for game, _, _ in jobs}
                    inputs = dict(histories={g: h for g, h, _ in jobs}, lookback=settings["lookback"],
                                  joker_size=settings["joker_size"], hit_target=4,
                                  requested_budget_lei=requested, target_day=live_simple_day())
                    finalists = await run.io_bound(_auto_finalists, catalog_plans, inputs)
                    if not finalists or not all(p["walk_forward"].get("auto_comparison") for p in finalists):
                        raise ValueError("Lipsește comparația finală Auto pentru selecția salvată.")
                    result = finalists, inputs
                else:
                    expected_games = set(profiles)
                    result = await run.io_bound(_generate_rebench_tickets, jobs, profiles)
                if result is None:
                    raise RuntimeError("Generarea biletelor a fost întreruptă.")
                plans, inputs = result
                if not still_current():
                    return False
                ready = ({plan["game"] for plan in plans if plan.get("tickets") and not plan.get("forecast_error")
                          and refinement_complete(plan)} == expected_games)
                registered, errors = [], {}
                if ready:
                    if (not manual_simple and catalog_plans is None
                            and (validation_results is not None or on_request_recommendation is not None)):
                        if not validation_results or set(validation_results) != set(profiles):
                            raise ValueError("Lipsește validarea pentru unul dintre jocurile selectate.")
                        configs = {game: config for game, _, config in jobs}
                        for plan in plans:
                            game = plan["game"]
                            config = configs[game]
                            plan["walk_forward"] = _ticket_validation(
                                plan, validation_results[game], auto_job=config if config.get("auto_options_result") else None,
                            )
                        if any(config.get("auto_options_result") and selects_official_layout(config.get("budget_mode"))
                               for config in configs.values()):
                            inputs = {**inputs, "requested_budget_lei": requested, "target_day": live_simple_day()}
                            plans = await run.io_bound(_auto_finalists, plans, inputs)
                            if not still_current():
                                return False
                            if plans is None:
                                raise RuntimeError("Comparația finală Auto a fost întreruptă.")
                        else:
                            plans = _manual_prices(plans, requested, live_simple_day())
                    if not await run.io_bound(_same_rebench_histories, forecast_inputs, inputs["histories"]):
                        raise ValueError("Istoricul disponibil s-a schimbat în timpul validării.")
                    if not still_current():
                        return False
                    registered, errors = await run.io_bound(_register_live_plans, plans, inputs)
                if not still_current():
                    return False
                confirmed = ready and not errors and {entry["game"] for entry in registered} == expected_games
                if confirmed and recommendation_state is not None:
                    plans_by_game = {plan["game"]: plan for plan in plans}
                    pools = [
                        {**entry, "tickets": plans_by_game[entry["game"]]["tickets"],
                         "price_bani": plans_by_game[entry["game"]]["price_bani"],
                         "settings": {**(entry.get("settings") or {}), "budget_bani": budget_in_bani(requested)},
                         "walk_forward": plans_by_game[entry["game"]].get("walk_forward")}
                        for entry in registered
                    ]
                    recommendation_state[_LATEST_POOLS] = pools
                    show_pools(pools)
                if not output.is_deleted:
                    if confirmed or on_request_recommendation is None:
                        display(plans, requested, settings["objective"], registered, errors,
                                confirmed=confirmed and on_request_recommendation is not None)
                        if confirmed:
                            display_auto_results(jobs, plans)
                            if on_request_recommendation is not None:
                                validated_settings = registration_settings(), still_current, inputs["histories"]
                            if recommendation_state is not None and not pool_summary.is_deleted:
                                _scroll_to_recommendation(pool_summary)
                    elif ready:
                        reasons = [f"{game_options.get(key, 'Registru prospectiv')} · {error}" for key, error in errors.items()]
                        show_status(" ".join(reasons) or "Înregistrarea noii recomandări nu a fost confirmată integral.")
                    else:
                        reasons = [plan.get("forecast_error") for plan in plans if plan.get("forecast_error")]
                        show_status(" ".join(reasons) or "Biletul nu a putut fi generat pentru selecția validată.")
                return confirmed
            except Exception as exc:
                if not output.is_deleted and still_current():
                    show_status(f"Generarea recomandării s-a oprit. {exc}")
                raise
            finally:
                automatic_scope = None
                if not generate.is_deleted and not running:
                    generate.props("aria-busy=false", remove="loading")

        def change_method(recalculate):
            if on_method_change is not None:
                on_method_change(*selected_method())
            return recalculate()

        def change_selection(callback, control):
            clear_auto_results()
            if callback is not None:
                callback(control.value)
            update_mode()
            return refresh()

        if on_generation_ready is not None:
            on_generation_ready(generate_after_rebench)
        if layout_preview is not None:
            ui.timer(0.01, preview_layout, once=True)
        if recommendation_state is not None:
            ui.timer(0.5, refresh_saved_pools)
        panel.on_value_change(refresh)
        on_budget_click(generate, on_request_recommendation or generate_and_register, slider, budget_entry)
        if auto_options is not None:
            auto_options.on_value_change(lambda: change_selection(on_auto_options_change, auto_options))
        if simple_choice is not None:
            simple_choice.on_value_change(lambda: change_selection(
                lambda value: on_simple_change(value == "simple"), simple_choice,
            ))
        experimental.on_value_change(lambda: change_selection(None, experimental))
        inverse.on_value_change(lambda: change_method(refresh))
        range_filter.on_value_change(lambda: change_method(calculate))
        selection_policy.on_value_change(lambda: change_selection(on_fixed_share_change, selection_policy))
        # A price change alone should not open the expensive analysis panel.
        slider.on_value_change(refresh if on_request_recommendation is not None else show_recommendation)

        def change_game():
            if saved_filter is not None and not saved_filter.is_deleted:
                saved_filter.set_value(game.value if game.value in saved_filter.options else "all")
            return change_selection(on_game_change, game)

        game.on_value_change(change_game)
        for control in scoring_controls:
            control.on_value_change(refresh)
        return refresh
