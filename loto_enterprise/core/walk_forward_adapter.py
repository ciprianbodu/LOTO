"""Walk-forward adapter for a fixed scoring decision.

Înlocuieşte evaluate_variants (care folosea pool-ul azi vs istoric întreg) cu
run_retroactive_backtest care, pentru fiecare extragere t, regenerează pool-ul
folosind DOAR datele < t. Decizia de metodă rămâne cea curentă din
best_methods.json: dacă a fost aleasă folosind și perioada testată, acesta
este un replay retrospectiv, nu validarea externă a selecției metodei.

Cache:
    - Pe disc: D:\\_BUILD\\_LOTO\\.wf_cache\\walk_forward_<ver>_<game>_<csv_hash>
      _pool<N>_d<depth>_<dec_sig>.pkl. Override: ``LOTO_WF_CACHE_DIR``; pe un
      sistem fără directorul runtime Windows există fallback local ``.wf_cache``.
    - Reutilizat la următorul Auto-Pilot dacă (csv_hash, pool_size, decizie bench) match.
      dec_sig = semnătura deciziei (scorer/sim_depth/blacklist/ensemble/target) PLUS
      wheel-ul efectiv (algoritm + garanţia internă a WF) → un Re-Bench care schimbă
      câştigătorul, sau o schimbare de algoritm de wheeling, invalidează automat
      cache-ul. Wheel-ul contează pentru că determină numărul de variante, acoperirea
      şi hiturile per bilet; fără el, raportul ar evalua un wheel care nu mai există.
      Opțiunile de compoziție ale utilizatorului (penalizare recentă, bază
      restrânsă, limită de consecutive) intră în dec_sig numai când sunt active.
    - O extragere nouă schimbă csv_hash. Pașii WF sunt fără stare (fiecare vede
      numai extragerile dinaintea zilei țintei), deci când istoricul nou doar
      adaugă rânduri la coada celui vechi, pașii cache-ului anterior al aceleiași
      chei rămân valabili: se refolosesc (`_previous_history_steps`), iar rularea
      calculează numai pașii lipsă. O corectură în trecut schimbă prefixul și
      reface tot.
    - Un bump de CACHE_VERSION doar schimbă NUMELE fişierului: pickle-urile vechi
      rămân pe disc la nesfârşit. `purge_stale_wf_cache()` le inventariază (implicit
      dry-run) şi le poate şterge; `clear_walk_forward_cache()` şterge TOT, inclusiv
      versiunea curentă.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections import Counter
from dataclasses import MISSING, dataclass, fields, is_dataclass
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from loto_enterprise.benchmark import VALIDATION_PERCENTILES
from loto_enterprise.benchmark.hit_target import current_bench_hit_target, fixed_replay_target
from loto_enterprise.core.backtesting import scored_variant_numbers
from loto_enterprise.core.history import canonical_history_columns, simulation_indices
from loto_enterprise.core.cache_io import pickle_load_path, pickle_store_path_atomic
from loto_enterprise.core.pool_selection import playable_lr_limit
from loto_enterprise.core.wf_sig import (
    ensemble_sig as _ensemble_sig,
    lookback_pct,
    scorer_semantics as _scorer_semantics,
)
from runtime_paths import PROJECT_ROOT, WF_CACHE_DIR

logger = logging.getLogger(__name__)

CACHE_DIR = WF_CACHE_DIR
LEGACY_CACHE_DIR = PROJECT_ROOT / "bench_results"
CACHE_VERSION = "v31"
# v31: `rank_ensemble_core` cu rang mediu la egalitate; penalizarea recentă cu
#      factorul 0 păstrează ordinea scorului; semnătura designurilor fără calea
#      absolută a checkout-ului (audit 2026-10-07).
# v30: swap-uri cu dominanta exacta a profilului de hituri (covere clasice, lotto,
#      buget); sufixul |hp1 in semnatura wheel-ului marcheaza geometria noua.
# v29: geometria coverelor complete de 4 optimizeaza automat hiturile de 5.
# v28: candidați hitcover noi și validare strictă a hiturilor Joker din WF.
# v27: Loto 5/40 numără hiturile pe toate cele 6 numere extrase (n1..n6), nu
#      doar pe primele 5; scorerii învață din extrageri de 6. Biletul rămâne 5.
# v26: SES corect (s_0 = x_0 pe toată seria) și `theta_drift` pe prognoza liniară
#      a ratei glisante. Pool-urile `ses_opt_alpha`, `imapa_agg` și
#      `theta_drift` din v25 nu se mai reproduc.
# v25: tie-break pe frecvență la cele două k-NN (`knn_pattern_self`,
#      `knn_feature_pooled`) și redenumirea `alternating_parity` →
#      `season_period2`. Ambele schimbă pool-ul pe care îl generează scorerul,
#      deci validările v24 confirmă un pool care nu se mai produce.
# v24: chronological loading, earlier-day training, and canonical frequency fallback.
# Changelog (cea mai nouă prima; bump = invalidare cache walk-forward):
# v23: UI validează garanția, condiția lotto și bugetul producției; factorul 0
#      rămâne 0. Cheia include geometria efectivă și conținutul designurilor L.
# v22: Joker Urna 2 are decizie top-1 separată; semnătura WF include acum şi
#      scorerul/ensemble-ul ei, deoarece el schimbă numărul ataşat variantelor.
# v21: Urna 2 Joker validează strict valori întregi 1..20 şi nu mai ataşează o
#      bilă arbitrară când nu are observaţii valide. Lista `variant` din flat se
#      poate schimba pentru CSV-uri corupte, deci v20 nu mai este sigur.
# v20: cheia wheel include hash-ul fișierului covering-design folosit de La Jolla
#      (și union34). Un design actualizat schimbă lista de bilete, costul și
#      hiturile per bilet; cache-urile v19 nu îl puteau observa automat.
# v19: `wheel_union34` nu mai unește două covere redundante; pentru 3+/4+
#      folosește un singur C(v, pick, 4). Se schimbă lista de bilete, costul și
#      rezultatele `hits` per bilet, deci cache-ul v18 ar valida un wheel vechi.
# (v27, ADITIV — FĂRĂ bump): limita de consecutive `max_consecutive_run` intră
#      în dec_sig ca `|mc<semantică>:<n>` DOAR când e activă; cheile fără limită
#      rămân identice, deci cache-urile WF existente (90 de minute) rămân valide.
# (v18, ADITIV — FĂRĂ bump): câmpul `wheel_coverage` pe `WalkForwardResult`.
#      E o ADĂUGIRE cu default, nu o schimbare de semantică a câmpurilor vechi:
#      înregistrările deja pe disc rămân corecte, doar că nu ştiu acoperirea
#      (→ `None` = necunoscut, raportat ca atare, NU 100%). Un bump ar fi aruncat
#      acoperirea WF acumulată între sesiuni pentru zero câştig.
# v18: `hits_union` = hit-uri de POOL (hard_core ∩ extragere), nu uniunea
#      numerelor de pe bilete. Un wheel incomplet omitea numere din pool și
#      WF raporta 3+ mai mic decât pool-ul real (UI/CLAUDE: Nucleu Dur).
#      `hits` (max pe un bilet) e neschimbat. La acoperire 100% și g≥3,
#      3+ pool ⇔ 3+ bilet; sub 100% hits_union supra-numără vs bilete;
#      5+/6 rămân plafon (g intern = max 4). (Acoperirea e persistată de
#      intrarea ADITIVĂ de mai sus — la scrierea acestei linii nu era.)
# v17: `_csv_hash` pe TOATE rândurile numerice + `len(df)` (nu doar tail 500).
#      Corecții/inserări mai vechi de 500, sau CSV mai lung la același tail,
#      serveau cache vechi pe alte date de antrenare/validare.
# v16: `_decision_sig` include lookback-ul efectiv (0 din UI = 100%) + serializare
#      stabilă a ensemble-ului (listă {method, weight}, nu str(dict)). Fără lookback
#      în cheie, un slider „ultimele X%” schimba pool-ul de producție dar WF
#      valida tot istoricul din cache.
# v15: score_sum_affinity rescris (nu mai produce pool consecutiv 18–28 pe Joker).
#      Pool-ul GENERAT se schimbă oriunde metoda e membru activ (Joker k11 = solo
#      winner) → pickle-urile v14 validează un pool care nu se mai generează.
# v14: `_decision_sig` include acum WHEEL-ul efectiv (algoritm + garanția internă a WF).
#      Cheia veche fixa doar scorer/ensemble/target, deci trecerea wheeling-ului de la
#      ILP la designurile La Jolla (6/49 pool 12: ~54 → 41 bilete) NU a invalidat nimic:
#      raportul continua să afișeze număr de variante și hituri pe wheel-ul vechi,
#      alături de rezultate regenerate cu wheel-ul nou.
#      Bump-ul de VERSIUNE (peste schimbarea de sig, care ar fi invalidat oricum) e ca
#      pickle-urile v13 să devină vizibile pentru `purge_stale_wf_cache`, altfel ar fi
#      rămas orfane la nesfârșit sub aceeași versiune.
# v13: (a) câmpuri extra per-draw scoase din flat (structură incompatibilă cu v12);
#      (b) DECORELAREA membrilor de ensemble
#      (method_selector.MAX_MEMBER_CORR=0.95, pe scoruri) + filtrul de redundanță din
#      decizie pot schimba POOL-ul generat față de v12 — deci cache-urile v12 validează
#      un pool care nu se mai generează; (c) `_decision_sig` include acum ensemble-ul
#      (compoziție + ponderi), nu doar `scorer`.
#      Motivul (b) e cel important: (a) singur ar fi fost compatibil la unpickle
#      (dataclass-ul se dezserializează fără __init__), deci NU justifica singur bump-ul.
# v12: tie-break unificat + ponderi engine + registry fără duplicatul 649_top_autocorr (alias → autocorr).
# v11: prime_bias tie-break frecvență + _decision_sig include BENCH_HIT_TARGET + tie-break pool.
# v10: nefolosită (sărită la bump-ul v9→v11).
# v9:  pool top-N pur.
# v8:  649_katz12_gap88 scorer 6/49 k16.
# v7:  nefolosită (sărită).
# v6:  sufix legacy pentru cache-ul celei de-a doua treceri (funcție eliminată).
# v5:  iterare recent→vechi la oprire parțială (buget) — cache-urile v4 parțiale acopereau felia veche.
# v4:  câmpuri extra per-draw pe flat.
# v3:  cheia include semnătura deciziei bench (scorer/sim_depth/blacklist).
# v2:  versiunea inițială.


@dataclass
class WalkForwardResult:
    """Per variant, or first best variant per draw when ``variant_count`` is set."""

    draw_index: int
    draw_date: str | None
    variant: list[int]
    hits: int
    hits_union: int  # POOL ∩ extragere (plafon pt 5+ când g=4; peste acoperire <100% e plafon vs bilete)
    target_draw_date: str | None = None  # alias pt RetroactivePrediction
    # % din ţintele de garanţie acoperite de biletele pasului. None = NECUNOSCUT
    # (înregistrare dintr-un cache scris înainte de introducerea câmpului), NU 0.
    # Contează fiindcă `hits_union` e hit de POOL: „3 în pool" ⇔ „3 pe un bilet"
    # doar la 100% acoperire (şi guarantee ≥ 3); sub 100% e un PLAFON.
    wheel_coverage: float | None = None
    # Joker: numarul din urna 2 a iesit la aceasta extragere (None = alt joc/necunoscut).
    joker_hit: bool | None = None
    # Contextul pool-ului istoric (backtesting._ticket_context), acelasi
    # obiect pe toate intrarile extragerii. None = intrare scrisa inainte de camp.
    ticket_context: dict | None = None
    # None = legacy complete flat; integer = number of wheel variants evaluated.
    variant_count: int | None = None
    virtual_full_system: bool = False
    variant_prize_groups: dict | None = None

    def __post_init__(self):
        if self.target_draw_date is None:
            self.target_draw_date = self.draw_date


def _backfill_new_fields(records) -> None:
    """Completează IN-PLACE câmpurile adăugate în dataclass DUPĂ scrierea cache-ului.

    Unpickle-ul restaurează `__dict__`-ul obiectului vechi FĂRĂ să treacă prin
    `__init__`/`__post_init__`, deci un câmp nou lipseşte din instanţă.

    ⚠️ Pentru un câmp cu default SIMPLU (cazul lui `wheel_coverage: float | None =
    None`) CITIREA merge şi fără asta — cade pe atributul de CLASĂ, iar `hasattr`
    e deja True, deci bucla de mai jos îl SARE: pe câmpul de azi funcţia e un
    no-op deliberat. Ea contează pentru câmpurile care NU au atribut de clasă —
    `default_factory` sau fără default — unde accesul chiar ar da AttributeError.
    E plasa care ţine un câmp ADITIV departe de un bump de `CACHE_VERSION` (care
    ar arunca acoperirea WF acumulată). Acelaşi tipar ca în
    `benchmark/bench_cache.get_cached_fold`.
    """
    # Un cache mare are sute de mii de bilete, de regula toate din aceeasi
    # dataclass. fields() reconstruieste tuplul la fiecare apel; schema clasei
    # este aceeasi pentru toate biletele, deci o citim o data pe incarcare.
    # Cache local: nu retine clase si nu ascunde campuri adaugate intre apeluri.
    fields_by_type = {}
    for obj in records or ():
        if not is_dataclass(obj):
            continue
        record_type = obj if isinstance(obj, type) else type(obj)
        record_fields = fields_by_type.get(record_type)
        if record_fields is None:
            record_fields = fields(obj)
            fields_by_type[record_type] = record_fields
        for fld in record_fields:
            if hasattr(obj, fld.name):
                continue
            if fld.default is not MISSING:
                setattr(obj, fld.name, fld.default)
            elif fld.default_factory is not MISSING:  # type: ignore[misc]
                setattr(obj, fld.name, fld.default_factory())  # type: ignore[misc]
            else:
                setattr(obj, fld.name, None)


def wheel_coverage_summary(flat) -> dict:
    """Acoperirea wheel-ului peste paşii walk-forward, dedusă per EXTRAGERE.

    `flat` are o intrare per (extragere × bilet), iar acoperirea e o proprietate a
    PASULUI, nu a biletului → dedup pe `draw_index`, altfel paşii cu multe bilete
    ar domina numărătoarea.

    Întoarce `{n_draws, known, unknown, min, below_100}`. `min`/`below_100` se
    calculează DOAR pe paşii cu acoperire cunoscută; `unknown > 0` înseamnă
    înregistrări dintr-un cache mai vechi decât câmpul — necunoscut, nu 100%.
    """
    per: dict = {}
    for p in flat or ():
        di = int(getattr(p, "draw_index", 0) or 0)
        if di not in per:
            per[di] = getattr(p, "wheel_coverage", None)
    known = [float(v) for v in per.values() if v is not None]
    return {
        "n_draws": len(per),
        "known": len(known),
        "unknown": len(per) - len(known),
        "min": min(known) if known else None,
        "below_100": sum(1 for v in known if v < 100.0),
    }


def per_draw_hit_summary(flat) -> dict:
    """Agregă rezultatele WF o singură dată pentru fiecare extragere.

    Lista ``flat`` conține o intrare pentru fiecare bilet jucat la o extragere.
    ``hits_union`` este identic pe acele intrări, iar metrica de bilet utilă
    pentru 3+/4+ este maximul pe biletele acelei extrageri. A face media direct
    pe ``flat`` ar pondera artificial extragerile cu wheel-uri mai mari.
    """
    per: dict = {}
    for p in flat or ():
        draw_index = int(getattr(p, "draw_index", 0) or 0)
        row = per.get(draw_index)
        if row is None:
            per[draw_index] = {
                "pool": int(getattr(p, "hits_union", 0) or 0),
                "best_ticket": int(getattr(p, "hits", 0) or 0),
            }
            if getattr(p, "joker_hit", None) is not None:
                per[draw_index]["joker"] = bool(p.joker_hit)
        else:
            row["best_ticket"] = max(
                int(row["best_ticket"]), int(getattr(p, "hits", 0) or 0)
            )
    return per


def _csv_hash(df: pd.DataFrame, game_type: str) -> str:
    """MD5 stabil pe lungime + TOATE rândurile coloanelor de numere.

    Tail-only (500) lăsa corecții/inserări vechi și CSV-uri cu același coadă
    dar lungimi diferite să partajeze cache-ul — WF valida alte date decât
    cele pe care engine-ul antrenează (lookback 100%).
    """
    df = canonical_history_columns(df)
    cols_map = {
        "6/49": ["n1", "n2", "n3", "n4", "n5", "n6"],
        "5/40": ["n1", "n2", "n3", "n4", "n5", "n6"],
        "joker": ["n1", "n2", "n3", "n4", "n5", "joker"],
        "6/45": ["n1", "n2", "n3", "n4", "n5", "n6"],
        "5/50": ["n1", "n2", "n3", "n4", "n5"],
    }
    cols = [c for c in cols_map.get(game_type, []) if c in df.columns]
    if "date" in df.columns:
        cols.append("date")
    if not cols:
        cols = list(df.columns)
    body = df[cols].to_csv(index=False, header=False).encode()
    h = hashlib.md5(f"{len(df)}|".encode() + body).hexdigest()
    return h[:12]


# Câte numere are un BILET (= `pick`-ul wheel-ului). La 5/40 se extrag 6, dar
# biletul are 5; hiturile se numără pe toate cele 6 extrase.
_WF_PICK = {"6/49": 6, "5/40": 5, "joker": 5, "6/45": 6, "5/50": 5}
# (extrase, univers) pentru coverele rafinate pe geometria jocului (`rc<amprenta>`).
_WF_DRAW_UNIVERSE = {"6/49": (6, 49), "5/40": (6, 40), "joker": (5, 45), "6/45": (6, 45), "5/50": (5, 50)}


def _wf_guarantee(pool_size: int, pick: int | None = None) -> int:
    """Garanția cu care walk-forward-ul regenerează wheel-ul la fiecare pas.

    SURSĂ UNICĂ: valoarea e pasată `run_retroactive_backtest(guarantee=...)` mai jos.
    Nu e garanția din setările UI — WF are propria formulă, independentă de ea.

    Plafonată la `pick - 1` când jocul e cunoscut. `guarantee == pick` e o cerere
    DEGENERATĂ: singurul cover 100% e sistemul complet (5/40 pool 15 → C(15,5) =
    3003 bilete), mult peste bugetul unui pas WF. Formula `max(4, pool//3)` atinge 5 de la pool 15, iar la 5/40 și
    Joker `pick` e tot 5 → degenerare la orice pool ≥ 15. Plafonul e intern (WF își
    alege singur garanția); garanția CERUTĂ DE UTILIZATOR în UI rămâne respectată
    întotdeauna, inclusiv `guarantee == pick` = sistem complet, deliberat.
    """
    g = max(4, int(pool_size) // 3)
    if pick:
        g = min(g, int(pick) - 1)
    return max(1, g)


def _wf_geometry(
    pool_size, game_type, guarantee=None, wheel_condition=None, max_variants=0
):
    """Geometria cerută; apelurile vechi păstrează garanția internă implicită."""
    pick = int(_WF_PICK.get(game_type) or 6)
    g = (
        _wf_guarantee(pool_size, pick)
        if guarantee is None
        else max(1, min(pick, int(guarantee)))
    )
    c = int(wheel_condition or 0)
    return g, (g if c <= 0 else max(g, min(pick, c))), max(0, int(max_variants or 0))


def _refined_cover_suffix(method: str, pool_size: int, game_type, guarantee: int) -> str:
    """`|rc<amprenta>` când coverul complet La Jolla e înlocuit de unul rafinat
    pentru geometria jocului (`covering.refined_covers`); altfel nimic."""
    if method != "lajolla" or game_type not in _WF_DRAW_UNIVERSE:
        return ""
    from covering.refined_covers import refined_cover_signature

    draw_n, max_num = _WF_DRAW_UNIVERSE[game_type]
    pick = int(_WF_PICK.get(game_type) or 6)
    stored = refined_cover_signature(int(pool_size), pick, int(guarantee), draw_n, max_num)
    return f"|rc{stored}" if stored else ""


def _sources_digest(*sigs: str) -> str:
    """Amprentă scurtă a semnăturilor wheel-urilor pe care o ramură le poate adopta."""
    return hashlib.sha256("|".join(sigs).encode()).hexdigest()[:12]


def _wheel_sig(
    pool_size: int,
    game_type: str | None = None,
    guarantee=None,
    wheel_condition=None,
    max_variants=0,
    *,
    method_override: str | None = None,
    lr_scheme_code=None,
    _final_refinement: bool = True,
) -> str:
    """Semnătura wheel-ului EFECTIV pe care îl va folosi walk-forward-ul.

    Aceeași ramură ca engine-ul: lotto la condiție > garanție; altfel override
    din env, sau La Jolla fără plafon / hitcover cu plafon.

    DE CE intră în cheia de cache: numărul de BILETE, acoperirea şi hiturile per bilet
    depind de algoritmul de wheeling. Fără wheel în cheie, schimbarea ILP → La Jolla
    (doar 6/49 pool 12 / g4:
    ~54 → 41 bilete; `covering_designs/` are doar C_12_6_4 și C_12_5_4) a servit în
    continuare cache vechi, iar raportul amesteca numărul vechi de variante cu
    rezultate regenerate pe wheel-ul nou.

    Sufixul ``rt1`` marchează tie-break-ul de poziție (scor, apoi numărul mai
    mare). Un pickle de dinainte punea numărul mai mic pe poziția mai bună când
    scorurile erau egale; cheia nouă nu îl mai servește.
    """
    if lr_scheme_code is not None:
        from covering.lr_selection import resolve_lr_scheme, lr_scheme_signature, validate_lr_variants

        scheme = resolve_lr_scheme(game_type, lr_scheme_code, pool_size)
        validate_lr_variants(scheme, max_variants)
        return f"lr-official|strict-run2|{lr_scheme_signature(game_type, scheme.code, pool_size)}"
    requested = (
        method_override
        if method_override is not None
        else os.environ.get("LOTO_WHEEL_METHOD", "").strip().lower()
    )
    g, condition, cap = _wf_geometry(
        pool_size, game_type, guarantee, wheel_condition, max_variants
    )
    geometry = f"g{g}|c{condition}|cap{cap}"
    if int(pool_size) > 19:
        # New large-pool route is independent of La Jolla/hitcover overrides.
        # Separate it from caches created by direct API calls before UI support.
        from covering.large_pool import certified_refinement_applies

        pick = int(_WF_PICK.get(game_type) or 6)
        revision = "lp2"
        if certified_refinement_applies(int(pool_size), pick, g, cap, condition):
            revision = "lp3"
            # The second search and its alternate start can change the
            # certified tickets only within _refine_higher_targets_exact's bound.
            if comb(int(pool_size), g + 1) <= 60_000:
                geometry += "|higher2|ob1"
        return f"constructive_cover|{geometry}|rt1|{revision}"
    try:
        from wheeling_methods import (
            budget_buys_complete_design,
            covering_design_source_signature,
            resolve_wheel_method,
        )

        method = resolve_wheel_method(cap, requested)
        if condition > g:
            design_sig = covering_design_source_signature(
                int(pool_size),
                int(_WF_PICK.get(game_type) or 6),
                g,
                condition,
            )
            # `rl<amprenta>`: designul lotto rafinat, încercat la orice plafon (intră
            # numai certificat, deci când plafonul cuprinde designul întreg);
            # `lc1:<amprenta>`: wheel-ul clasic certificat față de designul livrat,
            # cu fișierele lui (C, R, H) în amprentă.
            extra = ""
            if game_type in _WF_DRAW_UNIVERSE:
                from covering.refined_covers import refined_cover_signature

                draw_n, max_num = _WF_DRAW_UNIVERSE[game_type]
                stored = refined_cover_signature(
                    int(pool_size), int(_WF_PICK.get(game_type) or 6), g, draw_n, max_num, condition
                )
                extra = f"|rl{stored}" if stored else ""
            # Wheel-ul clasic la același număr de bilete: la plafonul care taie
            # designul, cel al plafonului; altfel cel al designului întreg.
            from covering.designs import lotto_design_size

            full = lotto_design_size(
                int(pool_size), int(_WF_PICK.get(game_type) or 6), g, condition
            )
            budget = cap if cap > 0 and (full is None or cap < full) else (full or 0)
            if budget > 0:
                classic = _wheel_sig(
                    pool_size, game_type, g, None, budget, method_override="hitcover",
                    _final_refinement=False,
                )
                extra += f"|lc1:{_sources_digest(classic)}"
            return f"lotto|{geometry}|cd{design_sig}|rt1|hp1{extra}"
        if method == "weighted":
            # Uncapped weighted designs read the same local C file, then relabel
            # its positions. A changed file must invalidate only this geometry.
            design_sig = (
                covering_design_source_signature(
                    int(pool_size), int(_WF_PICK.get(game_type) or 6), g
                )
                if cap == 0
                else "none"
            )
            return f"weighted|{geometry}|cd{design_sig}|wt1|rt1"
        if method == "multihit":
            return f"multihit|{geometry}|mh1|lambda2|rt1"
        if method in {"lajolla", "union34"}:
            design_guarantee = 4 if method == "union34" and g <= 4 else g
            design_sig = covering_design_source_signature(
                int(pool_size),
                int(_WF_PICK.get(game_type) or 6),
                design_guarantee,
            )
            # `tg1`: la egalitate de bilete, greedy-ul care domină designul
            # (union34 trece și el prin wheel_lajolla).
            refined = _refined_cover_suffix(method, int(pool_size), game_type, g)
            hh_ext = (
                "|hh19"
                if 17 <= int(pool_size) <= 19
                and design_guarantee == 4
                and int(_WF_PICK.get(game_type) or 6) == 5
                and _WF_DRAW_UNIVERSE.get(game_type, (0, 0))[0] == 6
                else ""
            )
            return f"{method}|{geometry}|cd{design_sig}|rt1|hp1|tg1{refined}{hh_ext}"
        if method == "hitcover":
            # Designul complet când încape în buget (`bf1`); altfel, peste 64 de
            # bilete, căutarea exactă pe șanse din `covering.budget_climb` (`bc1`).
            pick = int(_WF_PICK.get(game_type) or 6)
            if budget_buys_complete_design(int(pool_size), pick, g, cap):
                design_sig = covering_design_source_signature(int(pool_size), pick, g)
                refined = _refined_cover_suffix("lajolla", int(pool_size), game_type, g)
                hh_ext = (
                    "|hh19"
                    if 17 <= int(pool_size) <= 19
                    and g == 4
                    and pick == 5
                    and _WF_DRAW_UNIVERSE.get(game_type, (0, 0))[0] == 6
                    else ""
                )
                return f"lajolla|{geometry}|cd{design_sig}|rt1|hp1|tg1|bf1{refined}{hh_ext}"
            # `lg2:<amprenta>`: garanția egală cu biletul primește biletele
            # certificate ale unei garanții mai mici (`covering.guarantee_portfolio`);
            # amprenta poartă semnăturile acelor candidați (fișierele C, R, H).
            # `lg2` (2026-10-20): coverul complet al garanției mai mici e
            # completat până la plafon, nu respins pentru că are mai puține bilete.
            lower = ""
            if g >= pick:
                from covering.designs import complete_design_size

                candidates = [
                    _wheel_sig(pool_size, game_type, t, None, cap, method_override="hitcover",
                               _final_refinement=False)
                    for t in range(pick - 1, 2, -1)
                ]
                if (
                    int(pool_size) <= 19
                    and cap > 0
                    and any(
                        (sz := complete_design_size(int(pool_size), pick, t)) is not None and sz < cap
                        for t in range(pick - 1, 3, -1)
                    )
                ):
                    candidates.append("gp-greedy-pad1")
                if (
                    int(pool_size) <= 19
                    and cap > 0
                    and (sz3 := complete_design_size(int(pool_size), pick, 3)) is not None
                    and sz3 < cap
                ):
                    candidates.append("gp-greedy-pad3")
                lower = f"|lg2:{_sources_digest(*candidates)}"
                if int(pool_size) <= 19 and cap > 0 and game_type in _WF_DRAW_UNIVERSE:
                    # `lf1`: wheel-urile finale ale garanțiilor mai mici, certificate.
                    lower += "|lf1"
            # `lr<amprenta>`: schema redusă LR cu exact `cap` variante pe acest
            # pool (`covering_designs/lr/`), adoptată numai certificată.
            from covering.lr_schemes import lr_scheme_signature, padded_lr_signature

            scheme = lr_scheme_signature(int(pool_size), pick, cap) if cap > 0 else None
            lower += f"|lr{scheme}" if scheme else ""
            padded_lr = padded_lr_signature(int(pool_size), pick, cap) if cap > 0 and not scheme else None
            lower += f"|plr{padded_lr}" if padded_lr else ""
            from covering.budget_climb import MAX_EXTENDED_POOL_TICKETS, MAX_TICKETS, MIN_TICKETS
            from covering.final_profile import final_profile_applies

            extended = 17 <= int(pool_size) <= 19
            if extended and (0 < cap <= MAX_EXTENDED_POOL_TICKETS or g >= pick):
                lower += "|ep19"

            draw_n, max_num = _WF_DRAW_UNIVERSE.get(game_type, (pick, 0))
            final = "|fp1" if (cap >= MIN_TICKETS or _final_refinement) and final_profile_applies(
                pool_size, pick, g, cap, condition, draw_n, max_num, method
            ) else ""
            # The worker, full WFV, prefix reuse and other depths all consume
            # this same identity. Preserve complete designs and fixed LR codes.
            # Before the final profile, annealing polishes 6/16 and 17..19;
            # the multi-target climb is active for extended pools. Other
            # budgets can change after the final profile or via a lower wheel.
            if 0 < cap <= (MAX_EXTENDED_POOL_TICKETS if extended else MAX_TICKETS):
                direct = extended or (cap < MIN_TICKETS and pick == 6 and int(pool_size) == 16)
                after_profile = _final_refinement and final and not padded_lr
                if direct or after_profile or g >= pick:
                    geometry += "|polish1|sw1" if cap < MIN_TICKETS else "|climb2|sw1"
            if cap >= MIN_TICKETS:
                # `bd<amprenta>`: designul cu buget precalculat
                # (`covering_designs/budget/`) când există pentru acest buget.
                from covering.budget_designs import budget_design_signature

                stored = budget_design_signature(int(pool_size), pick, g, cap)
                suffix = f"|bd{stored}" if stored else ""
                return f"{method}|{geometry}|rt1|hp1|bc1{suffix}{lower}{final}"
            # `sa1`: recoacerea pe șansa exactă (`covering.anneal_hits`) la
            # 1..64 de bilete, acceptată numai fără scădere la vreun prag.
            return f"{method}|{geometry}|rt1|hp1|sa1{lower}{final}"
        return f"{method}|{geometry}|rt1|hp1"
    except Exception as exc:  # noqa: BLE001
        logger.warning("[WALK-FWD] Nu pot semna covering-design-ul: %s", exc)
        method = (
            "lotto"
            if condition > g
            else requested or ("lajolla" if cap == 0 else "hitcover")
        )
        return f"{method}|{geometry}|cd-error|rt1|hp1"


def _penalty_sig(
    recent_penalty_draws: int = 0, recent_penalty_factor: float = 0.5
) -> str:
    """Sufix de cheie pentru penalizarea recentă; gol când e oprită (chei vechi valide)."""
    n = int(recent_penalty_draws or 0)
    if n <= 0:
        return ""
    # Factorul UI poate avea mai mult de 3 zecimale: 0.5001 și 0.5002 nu sunt
    # aceeași penalizare și nu trebuie să citească același rezultat cached.
    sig = f"|rp{n}:{float(recent_penalty_factor).hex()}"
    if float(recent_penalty_factor) <= 0:
        # Factorul 0 pune penalizatele sub TOATE nepenalizatele, și sub cele cu
        # scor 0 (`loto_engine._below_unpenalized`, audit 2026-10-22): numai
        # cheile cu factor 0 se invalidează, fără bump global.
        sig += "|rpz1"
    return sig


_MAX_NUM = {"6/49": 49, "5/40": 40, "joker": 45, "6/45": 45, "5/50": 50}

# Existing small pools retain their cache keys and full-flat replay behaviour.
# Larger pools keep the first best real variant plus the true number evaluated.
_LEGACY_WF_POOL_MAX = {"5/40": 19}

# Versiunea SEMANTICII de restrângere, nu a formatului cheii. Se incrementează
# când se schimbă ce pool produce un interval dat — altfel un pickle scris sub
# regula veche e servit sub cea nouă. Intră în cheie DOAR când restricția e
# activă, deci un bump nu aruncă cache-urile WF nerestrânse (90 de minute de
# rulare fiecare), pe care schimbarea nu le atinge oricum.
# v2: intervalele mai înguste decât un bilet sunt ignorate, nu aplicate — sub v1
# produceau un pool trunchiat cu variante mai scurte decât biletul.
_RESTRICT_SEMANTICS = "2"


def _effective_pool_size(
    pool_size: int,
    game_type: str | None,
    restrict_base_max: int = 0,
    restrict_base_min: int = 0,
) -> int:
    """Pool-ul pe care îl roțește fiecare pas: un interval mai îngust decât
    pool-ul, dar cel puțin cât un bilet, îl taie (pipeline). Cheia wheel-ului
    (designul complet, hash-ul lui) trebuie să urmeze acest pool, nu cel cerut."""
    max_num = _MAX_NUM.get(game_type or "")
    if not max_num:
        return int(pool_size)
    lo = max(1, int(restrict_base_min or 0))
    hi = min(int(restrict_base_max or 0) or max_num, max_num)
    span = hi - lo + 1
    if span < int(_WF_PICK.get(game_type) or 6):
        return int(pool_size)  # interval inversat sau mai îngust decât un bilet: ignorat
    return min(int(pool_size), span)


def _restrict_base_sig(
    restrict_base_max: int = 0,
    restrict_base_min: int = 0,
    max_num: int | None = None,
) -> str:
    """Sufix de cheie pentru restrângerea bazei; gol când e oprită.

    Capătul de jos apare separat, ca 1..40 și 5..40 să nu împartă același cache.
    Capetele pe care motorul le tratează ca inexistente sunt aduse la aceeași
    formă înainte de hash: `min=1` e identic cu „fără capăt de jos", iar
    `max=max_num` e identic cu „fără capăt de sus" — altfel aceeași rulare
    primea două chei și se recalcula degeaba. Ambele capete libere dau sufix gol,
    deci cheile scrise înainte de existența setării rămân valide.
    """
    hi = int(restrict_base_max or 0)
    lo = int(restrict_base_min or 0)
    if lo <= 1:
        lo = 0
    if max_num and hi >= int(max_num):
        hi = 0
    if hi <= 0 and lo <= 0:
        return ""
    return f"|rb{_RESTRICT_SEMANTICS}:{hi}" + (f":{lo}" if lo > 0 else "")


# Versiunea SEMANTICII limitei de consecutive (opțiunea utilizatorului
# `max_consecutive_run`), cu același contract ca `_RESTRICT_SEMANTICS`: intră în
# cheie DOAR când limita e activă și se incrementează când se schimbă regula
# (parcurgerea după rang, relaxarea). Ținut sincron cu `ui_runtime`.
_CONSECUTIVE_SEMANTICS = "1"


def _consecutive_sig(max_consecutive_run: int = 0) -> str:
    """Sufix de cheie pentru limita de consecutive; gol când e oprită, deci cheile
    scrise înainte de existența opțiunii rămân valide."""
    n = int(max_consecutive_run or 0)
    if n <= 0:
        return ""
    return f"|mc{_CONSECUTIVE_SEMANTICS}:{n}"


def _wf_lottery(game_type: str, game_key: str | None, country: str | None):
    """Jocul STRĂIN al unui WF, sau None pentru România (cu sau fără identitate).

    Identitatea se verifică strict (`loto_engine.resolve_engine_lottery`): țară
    sau cheie necunoscută, cheie din altă țară ori geometrie nepotrivită ridică
    eroare — nu se cade niciodată tăcut pe decizia românească. România explicită
    e tratată exact ca apelul fără identitate, ca cheile să rămână identice."""
    from loto_engine import resolve_engine_lottery

    lot = resolve_engine_lottery(game_type, game_key=game_key, country=country)
    if lot is None or lot.is_romanian:
        return None
    return lot


def _foreign_decision_suffix(lot) -> str:
    """`|country=CC|key=...|dp=<hash>` pentru un joc străin: fișierul de decizie
    al țării intră în cheie prin conținut, ca un Re-Bench al țării să invalideze
    WF-ul ei (iar decizia românească să nu-l atingă)."""
    from loto_enterprise.core.method_selector import decision_path_for

    path = decision_path_for(lot.country)
    try:
        dp = hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        dp = "absent"
    return f"|country={lot.country}|key={lot.bench_key}|dp={dp}"


def _decision_sig(
    game_type: str,
    pool_size: int,
    lookback_percent: float = 100.0,
    recent_penalty_draws: int = 0,
    recent_penalty_factor: float = 0.5,
    guarantee=None,
    wheel_condition=None,
    max_variants=0,
    restrict_base_max: int = 0,
    restrict_base_min: int = 0,
    max_consecutive_run: int = 0,
    *,
    game_key: str | None = None,
    country: str | None = None,
    lr_scheme_code=None,
    dynamic_method: bool = False,
) -> str:
    """Semnătură scurtă a deciziei bench (scorer + target + ensemble + wheel +
    lookback) pentru (joc, pool). La Joker include şi Urna 2, fiindcă bila ei
    este ataşată fiecărei variante şi îi poate schimba evaluarea retrospectivă.
    Opțiunile de compoziție ale utilizatorului (penalizare, bază restrânsă,
    limită de consecutive) intră numai când sunt active.

    `game_key`/`country`: România (lipsă sau explicită) = semnătura de dinainte,
    byte cu byte. Alt joc: decizia se citește din fișierul țării, iar semnătura
    primește `|country=..|key=..|dp=..` (și pe ramura de eroare).
    """
    _wheel_pool = _effective_pool_size(
        pool_size, game_type, restrict_base_max, restrict_base_min
    )
    lot = _wf_lottery(game_type, game_key, country)
    dynamic_version = ""
    if lr_scheme_code is not None:
        from covering.lr_selection import resolve_lr_scheme, validate_lr_variants

        if lot is not None:
            raise ValueError("Schemele oficiale LR sunt disponibile numai pentru România")
        scheme = resolve_lr_scheme(game_type, lr_scheme_code, _wheel_pool)
        validate_lr_variants(scheme, max_variants)
        if dynamic_method:
            from loto_enterprise.core.dynamic_winner import DYNAMIC_VERSION

            dynamic_version = DYNAMIC_VERSION
    from loto_enterprise.benchmark.methods import CATALOG_VERSION

    foreign_sfx = _foreign_decision_suffix(lot) if lot is not None else ""
    compact_sfx = "|compact-wf1" if _wheel_pool > _LEGACY_WF_POOL_MAX.get(game_type, 16) else ""
    try:
        from loto_enterprise.core.method_selector import recommend_optimal_config
        from loto_enterprise.benchmark.hit_target import game_hit_target

        cfg_path = None
        if lot is not None:
            from loto_enterprise.core.method_selector import decision_path_for

            gk = lot.bench_key
            cfg_path = str(decision_path_for(lot.country))
        else:
            gk = {
                "6/49": "loto_6_49",
                "5/40": "loto_5_40",
                "joker": "joker_urna1",
            }.get(game_type, "loto_6_49")
        # România: apelul de dinainte, fără argument nou.
        _cp = {} if cfg_path is None else {"config_path": cfg_path}
        # Only the second Joker urn still uses the current benchmark decision
        # when the main urn elects its scorer from each historical prefix.
        c = ({"scorer": dynamic_version} if dynamic_version
             else recommend_optimal_config(gk, int(pool_size), **_cp))
        _ens_sig = _ensemble_sig(c.get("ensemble") or [])
        # Older process pools could import a different hit target and silently
        # replace the selected scorer with frequency, or vice versa.
        pure_frequency = _ens_sig in ("", _ensemble_sig([{"method": "frequency", "weight": 1.0}]))
        pinned = "|fixed-target1" if not dynamic_version and (
            c.get("scorer") != "frequency" or c.get("target_mismatch") or not pure_frequency
        ) else ""
        urna2_sig = ""
        if game_type == "joker":
            u2_key = (
                (lot.bench_key_urna2 or f"{lot.bench_key}_urna2")
                if lot is not None
                else "joker_urna2"
            )
            c2 = recommend_optimal_config(u2_key, 1, **_cp)
            urna2_sig = (
                f"|u2:{c2.get('scorer', '?')}:{c2.get('hit_target', 1)}:"
                f"{_ensemble_sig(c2.get('ensemble') or [])}{_scorer_semantics(c2)}"
            )
        lb = lookback_pct(lookback_percent)
        target = dynamic_version or game_hit_target(gk, current_bench_hit_target())
        # `use_blacklist` e INERT în producție (engine: blacklist=set()) — nu
        # intra în cheie, altfel un toggle de telemetrie invalida tot cache-ul WF
        # fără să schimbe pool-ul sau wheel-ul.
        raw = (
            f"{c.get('scorer', '?')}|{c.get('sim_depth_pct', 0)}|"
            f"{target}|{_ens_sig}{urna2_sig}|"
            f"{_wheel_sig(_wheel_pool, game_type, guarantee, wheel_condition, max_variants, **({'lr_scheme_code': lr_scheme_code} if lr_scheme_code is not None else {}))}|lb{lb}"
            f"{_penalty_sig(recent_penalty_draws, recent_penalty_factor)}"
            f"{_restrict_base_sig(restrict_base_max, restrict_base_min, _MAX_NUM.get(game_type))}"
            f"{_consecutive_sig(max_consecutive_run)}"
            f"{foreign_sfx}{_scorer_semantics(c)}{compact_sfx}{pinned}|catalog={CATALOG_VERSION}"
        )
        return hashlib.md5(raw.encode()).hexdigest()[:8]
    except Exception as exc:
        logger.warning(
            f"[WALK-FWD] decizie bench indisponibilă ({exc}) — semnătură doar pe wheel"
        )
        return (
            "nd"
            + hashlib.md5(
                (
                    _wheel_sig(
                        _wheel_pool, game_type, guarantee, wheel_condition, max_variants,
                        **({"lr_scheme_code": lr_scheme_code} if lr_scheme_code is not None else {})
                    )
                    + f"|lb{lookback_pct(lookback_percent)}"
                    + _penalty_sig(recent_penalty_draws, recent_penalty_factor)
                    + _restrict_base_sig(
                        restrict_base_max, restrict_base_min, _MAX_NUM.get(game_type)
                    )
                    + _consecutive_sig(max_consecutive_run)
                    + foreign_sfx
                    + compact_sfx
                    + f"|catalog={CATALOG_VERSION}"
                    + (dynamic_version or f"|fixed-target1={current_bench_hit_target()}")
                ).encode()
            ).hexdigest()[:6]
        )


def migrate_legacy_wf_cache() -> dict:
    """Mută cache-urile WF vechi din ``bench_results`` în directorul runtime.

    Operația este idempotentă și restrânsă la ``walk_forward_*.pkl``. Dacă un
    nume există deja la destinație, ambele copii sunt păstrate: cea legacy este
    raportată ca ``skipped``, fără suprascriere sau pierdere de acoperire parțială.
    """
    source = LEGACY_CACHE_DIR
    target = CACHE_DIR
    result = {
        "source": str(source),
        "target": str(target),
        "found": 0,
        "moved": 0,
        "skipped": 0,
        "errors": [],
        "files": [],
    }
    try:
        if source.resolve() == target.resolve() or not source.exists():
            return result
    except OSError:
        return result

    files = sorted(source.glob("walk_forward_*.pkl"))
    result["found"] = len(files)
    if not files:
        return result
    target.mkdir(exist_ok=True, parents=True)
    for old_path in files:
        new_path = target / old_path.name
        if new_path.exists():
            result["skipped"] += 1
            continue
        try:
            shutil.move(str(old_path), str(new_path))
            result["moved"] += 1
            result["files"].append(old_path.name)
        except OSError as exc:
            result["errors"].append(f"{old_path.name}: {exc}")
    return result


def _cache_path(
    game_type: str,
    csv_hash: str,
    pool_size: int,
    depth: int | str,
    dec_sig: str,
    *,
    game_key: str | None = None,
    country: str | None = None,
) -> Path:
    """Fișierul de cache. România: numele de dinainte (după geometrie). Alt joc:
    `<CC>_<game_id>` în locul geometriei, ca un Lotto 6/49 străin să nu stea
    lângă Loto 6/49 românesc sub același prefix."""
    lot = _wf_lottery(game_type, game_key, country)
    safe = (
        game_type.replace("/", "_")
        if lot is None
        else f"{lot.country}_{lot.game_id}"
    )
    CACHE_DIR.mkdir(exist_ok=True, parents=True)
    return (
        CACHE_DIR
        / f"walk_forward_{CACHE_VERSION}_{safe}_{csv_hash}_pool{pool_size}_d{depth}_{dec_sig}.pkl"
    )


def expand_predictions_to_flat(
    preds: list[Any], game_type: str
) -> list[WalkForwardResult]:
    """Flatten full predictions, or keep one counted best variant per draw."""
    flat: list[WalkForwardResult] = []
    for p in preds:
        actual = set(p.actual_numbers)
        for variant in p.variants:
            vset = set(scored_variant_numbers(variant, game_type))
            hits = len(vset & actual)
            flat.append(
                WalkForwardResult(
                    draw_index=p.draw_index,
                    draw_date=p.target_draw_date,
                    variant=list(variant),
                    hits=hits,
                    hits_union=p.hits_union,
                    target_draw_date=p.target_draw_date,
                    wheel_coverage=getattr(p, "wheel_coverage", None),
                    joker_hit=getattr(p, "joker_hit", None),
                    ticket_context=getattr(p, "ticket_context", None),
                    variant_count=getattr(p, "variant_count", None),
                    virtual_full_system=bool(getattr(p, "virtual_full_system", False)),
                    variant_prize_groups=getattr(p, "variant_prize_groups", None),
                )
            )
    return flat


def steps_without_ticket_context(flat) -> set[int]:
    """Extragerile ale caror intrari nu au contextul pool-ului istoric (cache vechi)."""
    return {
        int(getattr(r, "draw_index", -1))
        for r in flat or ()
        if getattr(r, "ticket_context", None) is None
    }


def _merge_partial_coverage(
    cached: dict,
    flat_new: list[WalkForwardResult],
    meta: dict,
) -> tuple[list[WalkForwardResult], dict]:
    """REUNIUNE (pe `draw_index`) între un cache PARȚIAL şi rularea nouă.

    De ce reuniune şi nu „câştigă cel mai lung": acoperirea parţială NU e garantat
    un prefix contiguu al cozii recente. Paşii se lansează în ordine recent→vechi,
    dar un pas care CRAPĂ e sărit (worker-ul loghează şi întoarce None), iar un
    pool fără NICIUN progres în `_WF_STEP_TIMEOUT_S` e oprit forţat cu validare
    parţială (paşii în curs se pierd), deci două rulări pot avea GĂURI diferite:
    o rulare mai lungă în total poate rata extrageri pe care cache-ul le avea.
    Regula veche („păstrez cache-ul dacă are mai multe extrageri") arunca exact
    felia acoperită doar de cealaltă rulare.

    Contract: cheia de cache fixează (csv_hash, joc, pool, depth, decizie), deci
    intrările pentru acelaşi `draw_index` sunt echivalente — la conflict păstrăm
    rularea NOUĂ. Rezultatul e monoton crescător prin construcţie.
    """
    cached_flat = list(cached.get("flat") or [])
    if not cached_flat:
        return flat_new, meta

    new_idx = {int(getattr(r, "draw_index", -1)) for r in flat_new}
    extra = [r for r in cached_flat if int(getattr(r, "draw_index", -1)) not in new_idx]
    if not extra:
        return flat_new, meta

    extra_idx = {int(getattr(r, "draw_index", -1)) for r in extra}
    merged = sorted(flat_new + extra, key=lambda r: int(getattr(r, "draw_index", -1)))
    meta["n_predictions"] = int(meta.get("n_predictions") or 0) + len(extra_idx)
    meta["n_test_draws"] = len(new_idx | extra_idx)
    meta["partial"] = meta["n_test_draws"] < int(meta.get("n_expected") or 0)
    meta["merged_partial_cache"] = len(extra_idx)
    # Dacă rularea nouă n-a produs nimic (anulare imediată), rezultatul e integral
    # din cache → UI-ul trebuie să vadă from_cache=True, nu o „rulare" fantomă.
    meta["from_cache"] = not flat_new
    logger.info(
        "[WALK-FWD] Reuniune cu cache-ul parţial: +%d extrageri din cache → %d/%d.",
        len(extra_idx),
        meta["n_test_draws"],
        meta.get("n_expected"),
    )
    return merged, meta


# Câte rânduri adăugate la coadă caută reutilizarea pentru un cache scris
# înainte de câmpul `history_rows` (numărul de rânduri al istoricului validat).
_PREFIX_SCAN_ROWS = 60
# Câte cache-uri anterioare ale aceleiași chei se încearcă, cele mai noi întâi.
_PREFIX_MAX_CANDIDATES = 4


def _prefix_rows(
    df: pd.DataFrame, game_type: str, old_hash: str, hinted: Any = None
) -> int | None:
    """Câte rânduri de la începutul lui `df` au amprenta istoricului vechi.

    Amprenta include lungimea, deci cu `history_rows` (`hinted`) numai acea
    lungime poate corespunde; fără câmp (cache vechi) se încearcă ultimele
    `_PREFIX_SCAN_ROWS` lungimi."""
    n = len(df)
    if hinted is not None:
        try:
            tried = [int(hinted)] if 0 < int(hinted) < n else []
        except (TypeError, ValueError):
            tried = []
    else:
        tried = list(range(n - 1, max(0, n - 1 - _PREFIX_SCAN_ROWS), -1))
    for k in tried:
        if _csv_hash(df.iloc[:k], game_type) == old_hash:
            return k
    return None


def _previous_history_steps(
    bt,
    df_source: pd.DataFrame,
    game_type: str,
    csv_hash: str,
    cache_file: Path,
    depth: float,
    game_key: str | None = None,
    country: str | None = None,
) -> list | None:
    """Pașii unei validări anterioare a ACELEIAȘI chei, pe un istoric-prefix.

    Un pas walk-forward fără stare (`use_feedback=False`) vede numai
    `df.iloc[:cutoff]` al extragerii țintă. Dacă istoricul intern al
    backtester-ului (sortat, cu rândurile invalide scoase) începe exact cu cel
    vechi, pașii vechi sunt identici cu cei pe care i-ar calcula rularea nouă.
    Se verifică prefixul pe extrageri, date, cutoff-uri și amprentă, apoi data
    țintă a fiecărui pas refolosit. Se întorc numai pașii din fereastra nouă.
    None = nimic refolosibil (corectură în trecut, extragere inserată, alt
    scorer, alte setări: toate schimbă prefixul sau cheia).
    """
    from loto_enterprise.core.backtesting import LotoBacktester

    name = cache_file.name
    parts = name.split(f"_{csv_hash}_")
    if len(parts) != 2:
        return None
    head, tail = parts[0] + "_", "_" + parts[1]
    candidates = []
    try:
        for f in cache_file.parent.iterdir():
            middle = f.name[len(head) : len(f.name) - len(tail)]
            if (
                f.name != name
                and f.name.startswith(head)
                and f.name.endswith(tail)
                and len(middle) == 12
                and all(c in "0123456789abcdef" for c in middle)
            ):
                candidates.append((f.stat().st_mtime, f))
    except OSError:
        return None
    if not candidates:
        return None
    cutoffs = [int(c) for c in bt.df.attrs["training_cutoffs"]]
    window = set(simulation_indices(cutoffs, depth))
    for _, path in sorted(candidates, key=lambda c: c[0], reverse=True)[
        :_PREFIX_MAX_CANDIDATES
    ]:
        try:
            old = pickle_load_path(path)
            old_flat = list(old.get("flat") or [])
            if not old_flat:
                continue
            old_hash = str(old.get("csv_hash") or path.name[len(head) : -len(tail)])
            n_old = _prefix_rows(df_source, game_type, old_hash, old.get("history_rows"))
            if n_old is None:
                continue
            bt_old = LotoBacktester(
                df_source.iloc[:n_old],
                game_type=game_type,
                game_key=game_key,
                country=country,
            )
            m = len(bt_old.draws)
            if (
                m > len(bt.draws)
                or bt.draws[:m] != bt_old.draws
                or bt.dates[:m] != bt_old.dates
                or cutoffs[:m] != [int(c) for c in bt_old.df.attrs["training_cutoffs"]]
                or _csv_hash(bt.df.iloc[:m], game_type) != _csv_hash(bt_old.df, game_type)
            ):
                continue
            _backfill_new_fields(old_flat)
            keep = [
                r
                for r in old_flat
                if int(getattr(r, "draw_index", -1)) in window
                and int(getattr(r, "draw_index", -1)) < m
            ]
            if not keep or any(
                str(getattr(r, "target_draw_date", None))
                != str(bt.dates[int(r.draw_index)])
                for r in keep
            ):
                continue
            logger.info(
                "[WALK-FWD] %s: refolosesc %d extrageri validate pe istoricul "
                "anterior (%d rânduri, %s).",
                game_type,
                len({int(r.draw_index) for r in keep}),
                n_old,
                path.name,
            )
            return keep
        except Exception as exc:  # noqa: BLE001 — un cache ilizibil nu oprește WF
            logger.warning("[WALK-FWD] cache anterior ignorat (%s): %s", path.name, exc)
    return None


def _other_depth_steps(cache_file, meta, dates, missing):
    """Read complete draw groups for the same history/decision at other standard depths."""
    depth = float(meta["backtest_depth_percent"])
    suffix = f"_d{depth.hex()}_{meta['decision_sig']}.pkl"
    if not missing or not cache_file.name.endswith(suffix):
        return []
    stem = cache_file.name.removesuffix(suffix)
    # A containing window may cover all missing targets in one read. Otherwise
    # start with the largest shorter window to cover as much of the suffix as possible.
    candidates = sorted((p for p in VALIDATION_PERCENTILES if p != depth),
                        key=lambda p: (p < depth, abs(p - depth)))
    reused = []
    for pct in candidates:
        # Skip even a large cached suffix if every missing target precedes it.
        first_possible = len(dates) - max(1, int(len(dates) * pct / 100))
        if max(missing) < first_possible:
            continue
        other = cache_file.with_name(f"{stem}_d{float(pct).hex()}_{meta['decision_sig']}.pkl")
        if not other.is_file():
            continue
        try:
            old = pickle_load_path(other)
            if (old.get("csv_hash") != meta["csv_hash"]
                    or old.get("decision_sig") != meta["decision_sig"]
                    or old.get("backtest_depth_percent") != pct
                    or old.get("decision_changed")):
                continue
            flat = old["flat"]
            counts = Counter(r.draw_index for r in flat)
            if len(counts) != old["n_test_draws"]:
                continue
            invalid = steps_without_ticket_context(flat)
            # A reduced scheme has a known row count per draw. A compact draw
            # has one representative carrying the multiplicity of all variants.
            lr_count = (meta.get("lr_scheme") or {}).get("variant_count")
            if lr_count is not None:
                for row in flat:
                    represented = getattr(row, "variant_count", None)
                    complete = (counts[row.draw_index] == lr_count if represented is None
                                else counts[row.draw_index] == 1 and represented == lr_count)
                    if not complete:
                        invalid.add(row.draw_index)
            groups = [r for r in flat if r.draw_index in missing and r.draw_index not in invalid]
            if any(str(r.target_draw_date) != str(dates[r.draw_index]) for r in groups):
                continue
        except Exception as exc:  # An unreadable sibling must not prevent a fresh computation.
            logger.warning("[WALK-FWD] cache la %s%% ignorat (%s): %s", pct, other, exc)
            continue
        reused.extend(groups)
        missing.difference_update(r.draw_index for r in groups)
        if not missing:
            break
    return reused


@fixed_replay_target()
def run_honest_walk_forward(
    df_source: pd.DataFrame,
    game_type: str,
    pool_size: int,
    backtest_depth_percent: float = 5.0,
    lookback_percent: float = 100.0,
    use_cache: bool = True,
    force_refresh: bool = False,
    progress_cb=None,
    should_cancel=None,
    should_skip_cache_write=None,
    recent_penalty_draws: int = 0,
    recent_penalty_factor: float = 0.5,
    guarantee: int | None = None,
    wheel_condition: int | None = None,
    max_variants: int = 0,
    restrict_base_max: int = 0,
    restrict_base_min: int = 0,
    max_consecutive_run: int = 0,
    *,
    game_key: str | None = None,
    country: str | None = None,
    cache_only: bool = False,
    virtual_full_system: bool = False,
    compact_results: bool = False,
    lr_scheme_code=None,
    dynamic_method: bool = False,
) -> tuple[list[WalkForwardResult], dict]:
    """Run walk-forward backtest (or load from cache).

    recent_penalty_*: aceeași penalizare după ultimele extrageri ca în producție;
    intră în cheia de cache doar când e activă.
    guarantee/wheel_condition/max_variants: setările rezultatului generat.
    Fără guarantee explicită se păstrează geometria internă istorică a API-ului.
    restrict_base_min/max: același interval de bază (preferință fără avantaj
    statistic — vezi loto_engine.run_institutional_pipeline) ca în producție;
    intră în cheia de cache doar când e activă (0 = oprit).
    max_consecutive_run: aceeași limită de consecutive ca în producție (cerută,
    nu cea relaxată: relaxarea se decide la fiecare pas). În cheie doar când e
    activă, iar pentru schemele oficiale LR nu poate depăși două consecutive.
    game_key/country: identitatea jocului (keyword-only). Lipsă sau România =
    exact WF-ul de dinainte (aceeași cheie, aceeași decizie). Alt joc: decizia
    țării ajunge pe NUME la fiecare pas (în proces, secvențial și în procesele
    paralele); o identitate necunoscută ridică eroare.

    `should_cancel` oprește DOAR bucla de backtest (rezultat parțial, salvat oricum
    — asta e scopul lui `skip_indices`/acoperirea incrementală). `should_skip_cache_write`
    e un semnal SEPARAT, verificat DOAR chiar înainte de scrierea pe disc: dacă
    apelantul a fost între timp ÎNLOCUIT de o rulare mai nouă pe ACEEAȘI cheie
    (nu doar oprit de bugetul de timp), scrierea cache-ului se sare — altfel o
    rulare veche, superseded, care termină DUPĂ cea nouă, ar suprascrie cache-ul
    mai complet al rulării noi cu propria ei vedere mai veche/incompletă
    (`_merge_partial_coverage` reunește corect DOAR în cadrul unei singure secvențe
    serializate de rulări, nu între rulări concurente care se suprapun pe disc).
    None (implicit) păstrează comportamentul vechi — scriere necondiționată.

    `cache_only`: numai citire, fără niciun pas calculat și fără scriere
    (reafișarea unui rezultat recuperat la pornire). Întoarce cache-ul exact,
    complet sau parțial, altfel `([], meta)` cu `cache_miss=True`.

    Returns:
        (flat_results, meta_dict)
        meta_dict include: from_cache (bool), n_predictions, n_test_draws, csv_hash
    """
    _log_stale_wf_cache_once()
    lot = _wf_lottery(game_type, game_key, country)
    wf_key = lot.bench_key if lot is not None else None
    wf_country = lot.country if lot is not None else None
    lr_metadata = None
    dynamic = bool(dynamic_method and lr_scheme_code is not None)
    selection_validation = "dynamic_walk_forward" if dynamic else "fixed_current_decision"
    if lr_scheme_code is not None:
        from covering.lr_selection import resolve_lr_scheme, lr_scheme_metadata, validate_lr_variants

        if lot is not None:
            raise ValueError("Schemele oficiale LR sunt disponibile numai pentru România")
        scheme = resolve_lr_scheme(game_type, lr_scheme_code, pool_size)
        validate_lr_variants(scheme, max_variants)
        if virtual_full_system:
            raise ValueError("O schemă LR nu poate fi validată ca sistem complet virtual")
        lr_scheme_code = scheme.code
        max_consecutive_run = playable_lr_limit(
            _MAX_NUM[game_type], scheme.n, restrict_base_min, restrict_base_max, max_consecutive_run,
        )
        lr_metadata = lr_scheme_metadata(scheme)
        guarantee, wheel_condition, max_variants = 4, 4, scheme.size
    universe = lot.max_n if lot is not None else _MAX_NUM.get(game_type)
    if universe is not None and int(pool_size) > universe:
        pool_size = universe
    effective_pool = _effective_pool_size(
        pool_size, game_type, restrict_base_max, restrict_base_min
    )
    if lr_scheme_code is not None:
        resolve_lr_scheme(game_type, lr_scheme_code, effective_pool)
    compact_variants = compact_results or virtual_full_system or effective_pool > _LEGACY_WF_POOL_MAX.get(game_type, 16)
    if virtual_full_system:
        pick = _WF_PICK.get(game_type)
        g0, condition0, cap0 = _wf_geometry(
            pool_size, game_type, guarantee, wheel_condition, max_variants
        )
        if pick is None or g0 != pick or condition0 != pick or cap0 != 0:
            raise ValueError("Analiza virtuală cere sistem complet nelimitat")
    if compact_variants and effective_pool > 19 and not virtual_full_system:
        # Use exactly the generator's own resource guard, never a hidden cap.
        from covering.large_pool import validate_large_pool_request
        g0, condition0, cap0 = _wf_geometry(
            pool_size, game_type, guarantee, wheel_condition, max_variants
        )
        try:
            validate_large_pool_request(
                effective_pool, _WF_PICK.get(game_type, 6), g0, cap0, condition0
            )
        except ValueError as exc:
            return [], {
                "game_type": game_type, "pool_size": pool_size,
                "effective_pool_size": effective_pool,
                "backtest_depth_percent": backtest_depth_percent,
                "wheel_guarantee": g0, "wheel_condition": condition0,
                "max_variants": cap0, "from_cache": False,
                "n_predictions": 0, "n_test_draws": 0, "partial": True,
                "selection_validation": selection_validation,
                "large_pool_wf_skipped": True, "skip_reason": "resource_limit",
                "skip_detail": str(exc),
            }
    csv_hash = _csv_hash(df_source, game_type)
    # Amprenta deciziei ÎNAINTE de semnătură: o rescriere oricând după acest punct
    # (inclusiv în timpul căutării pașilor refolosibili) se vede la final.
    uses_bench_decision = not dynamic or game_type == "joker"
    _decision_before = _decision_file_stamp(wf_country) if uses_bench_decision else None
    dec_sig = _decision_sig(
        game_type,
        pool_size,
        lookback_percent,
        recent_penalty_draws,
        recent_penalty_factor,
        guarantee,
        wheel_condition,
        max_variants,
        restrict_base_max,
        restrict_base_min,
        max_consecutive_run=int(max_consecutive_run or 0),
        game_key=wf_key,
        country=wf_country,
        **({"lr_scheme_code": lr_scheme_code} if lr_scheme_code is not None else {}),
        **({"dynamic_method": True} if dynamic else {}),
    )
    if virtual_full_system:
        # The representative ticket is a mathematical witness, not the first
        # ticket of the physical wheel; never share its cache with real wheels.
        dec_sig += "vfs1"
    elif compact_results:
        dec_sig += "csim1"
        if lot is None and game_type in {"6/49", "5/40", "joker"}:
            # Cache separat: rezumatul pe premii nu există în cache-ul vechi.
            dec_sig += "pg1"
    elif compact_variants and lot is None and game_type in {"6/49", "5/40", "joker"}:
        dec_sig += "pg1"
    g, condition, cap = _wf_geometry(
        pool_size, game_type, guarantee, wheel_condition, max_variants
    )
    cache_file = _cache_path(
        game_type,
        csv_hash,
        pool_size,
        float(backtest_depth_percent).hex(),
        dec_sig,
        game_key=wf_key,
        country=wf_country,
    )
    meta = {
        "csv_hash": csv_hash,
        "decision_sig": dec_sig,
        "cache_file": str(cache_file),
        "from_cache": False,
        "game_type": game_type,
        "pool_size": pool_size,
        "backtest_depth_percent": backtest_depth_percent,
        "wheel_guarantee": g,
        "wheel_condition": condition,
        "max_variants": cap,
        "max_consecutive_run": int(max_consecutive_run or 0),
        "selection_validation": selection_validation,
        **({"dynamic_method": True} if dynamic else {}),
        **({"virtual_full_system": True} if virtual_full_system else {}),
        # Rândurile istoricului validat: o extragere nouă găsește direct prefixul.
        "history_rows": int(len(df_source)),
    }
    if lot is not None:
        # Numai în afara României: meta-ul românesc rămâne cel de dinainte.
        meta["game_key"] = wf_key
        meta["country"] = wf_country
        meta["game_id"] = lot.game_id
    if lr_scheme_code is not None:
        meta["lr_scheme_code"] = lr_scheme_code
        meta["lr_scheme"] = lr_metadata

    cached = None
    if use_cache and not force_refresh and cache_file.exists():
        try:
            cached = pickle_load_path(cache_file)
            # Obiectele scrise înainte de un câmp ADITIV nu-l au deloc (unpickle-ul
            # nu trece prin __init__) → completează-l acum, o singură dată.
            _backfill_new_fields(cached.get("flat"))
            missing_ctx = steps_without_ticket_context(cached.get("flat"))
            if not cached.get("partial", False) and not missing_ctx:
                # COMPLET → servim direct (fast path neschimbat).
                meta["from_cache"] = True
                meta["n_predictions"] = cached["n_predictions"]
                meta["n_test_draws"] = cached["n_test_draws"]
                meta["n_expected"] = cached.get("n_expected", cached["n_test_draws"])
                meta["partial"] = False
                meta["wheel_coverage"] = wheel_coverage_summary(cached["flat"])
                logger.info(
                    f"[WALK-FWD] Cache hit pentru {game_type} pool={pool_size} "
                    f"hash={csv_hash} dec={dec_sig} ({len(cached['flat'])} entries)"
                )
                if uses_bench_decision and _decision_file_stamp(wf_country) != _decision_before:
                    meta["decision_changed"] = True
                return cached["flat"], meta
            # PARȚIAL → NU-l servim orbește: re-rulăm ca să EXTINDEM acoperirea
            # (altfel un parțial rămâne înghețat până se schimbă CSV-ul, iar mărirea
            # bugetului WF din UI n-ar avea niciun efect). La final REUNIM rularea
            # nouă cu cache-ul pe `draw_index` (vezi `_merge_partial_coverage`) —
            # acoperirile parțiale sunt cozi RECENTE ale aceleiași ferestre, dar pot
            # avea găuri diferite (pași crăpați/timeout), deci „cel mai lung îl
            # conține pe cel mai scurt" NU e garantat.
            # Pașii fără contextul pool-ului istoric (cache scris înaintea câmpului)
            # se refac pe aceeași cale; până atunci intrările lor vechi rămân.
            if cached.get("partial", False) and not cache_only:
                logger.info(
                    f"[WALK-FWD] Cache PARȚIAL pentru {game_type} pool={pool_size} "
                    f"({cached.get('n_test_draws')}/{cached.get('n_expected')}) → re-rulez "
                    f"pentru a extinde acoperirea (bugetul curent poate fi mai mare)."
                )
            if missing_ctx and not cache_only:
                logger.info(
                    "[WALK-FWD] %s pool=%s: %d extrageri din cache fără contextul "
                    "pool-ului istoric → le refac; intrările vechi rămân până atunci.",
                    game_type,
                    pool_size,
                    len(missing_ctx),
                )
        except Exception as exc:
            cached = None
            logger.warning(f"[WALK-FWD] Cache load failed: {exc} — re-run")

    if cache_only:
        # Numai cache-ul EXACT. Pașii refolosibili ai unui istoric-prefix nu se
        # arată aici: le lipsesc tocmai extragerile cele mai noi, iar eticheta
        # validării parțiale („cele mai recente”) ar spune contrariul.
        if cached is None:
            meta.update(
                cache_miss=True, n_predictions=0, n_test_draws=0, partial=True
            )
            return [], meta
        flat_c = list(cached.get("flat") or [])
        meta["from_cache"] = True
        meta["n_predictions"] = cached.get("n_predictions")
        meta["n_test_draws"] = cached.get("n_test_draws")
        meta["n_expected"] = cached.get("n_expected", cached.get("n_test_draws"))
        meta["partial"] = bool(cached.get("partial", False))
        meta["newest_missing"] = bool(cached.get("newest_missing", False))
        meta["wheel_coverage"] = wheel_coverage_summary(flat_c)
        if uses_bench_decision and _decision_file_stamp(wf_country) != _decision_before:
            meta["decision_changed"] = True
        return flat_c, meta

    # Cache miss → rulează walk-forward genuin
    from loto_enterprise.core.backtesting import LotoBacktester

    logger.info(
        f"[WALK-FWD] Cache miss — rulez walk-forward genuin pentru {game_type} "
        f"pool={pool_size} depth={backtest_depth_percent}%"
    )
    bt = LotoBacktester(
        df_source, game_type=game_type, game_key=wf_key, country=wf_country
    )
    if cached is None and use_cache and not force_refresh:
        # Extragere nouă la coadă: pașii vechi ai aceleiași chei se refolosesc,
        # rularea calculează numai pașii lipsă (de regulă cei noi).
        reused = _previous_history_steps(
            bt,
            df_source,
            game_type,
            csv_hash,
            cache_file,
            backtest_depth_percent,
            wf_key,
            wf_country,
        )
        if reused:
            cached = {"flat": reused}
            meta["reused_previous_history"] = len({int(r.draw_index) for r in reused})
    window = simulation_indices(bt.df.attrs["training_cutoffs"], backtest_depth_percent)
    if use_cache and not force_refresh:
        known = (cached or {}).get("flat") or []
        covered = {r.draw_index for r in known} - steps_without_ticket_context(known)
        reused = _other_depth_steps(cache_file, meta, bt.dates, set(window) - covered)
        if reused:
            replaced = {r.draw_index for r in reused}
            # A legacy incomplete context for the same draw is replaced as a
            # whole group, preserving the multiplicities of real variants.
            cached = {"flat": [r for r in known if r.draw_index not in replaced] + reused}
            meta["reused_other_depth"] = len(replaced)
    # Pașii recitesc decizia la fiecare extragere. Dacă fișierul se rescrie în
    # timpul rulării (Re-Bench terminat, ținta 3+/4+ schimbată), pașii de după
    # folosesc alt scorer decât cheia `dec_sig` calculată la început
    # (`_decision_before`, luată înaintea ei).
    predictions = bt.run_retroactive_backtest(
        pool_size=pool_size,
        guarantee=g,
        wheel_condition=condition,
        lookback_percent=lookback_percent,
        backtest_depth_percent=backtest_depth_percent,
        max_variants=cap,
        simulation_step=1,
        use_feedback=False,  # decuplat pentru a măsura PUR ce face engine-ul
        enable_hard_inversion=False,  # idem
        progress_cb=progress_cb,  # frac 0..1 per simulare → bară de progres în UI
        should_cancel=should_cancel,  # oprire timpurie (anulare/buget timp) → validare parțială
        # Pașii deja validați în cache-ul PARȚIAL se sar: altfel rularea nouă
        # refăcea aceiași pași recent→vechi, se oprea la același buget în același
        # loc și reuniunea nu aducea nimic — bugetul WF se consuma fără câștig.
        skip_indices=(
            {int(getattr(r, "draw_index", -1)) for r in (cached.get("flat") or [])}
            - steps_without_ticket_context(cached.get("flat"))
            if cached is not None
            else None
        ),
        recent_penalty_draws=int(recent_penalty_draws or 0),
        recent_penalty_factor=float(recent_penalty_factor),
        restrict_base_max=int(restrict_base_max or 0),
        restrict_base_min=int(restrict_base_min or 0),
        max_consecutive_run=int(max_consecutive_run or 0),
        **({"compact_variants": True} if compact_variants else {}),
        **({"virtual_full_system": True} if virtual_full_system else {}),
        **({"lr_scheme_code": lr_scheme_code} if lr_scheme_code is not None else {}),
        **({"dynamic_method": True} if dynamic else {}),
    )

    # Câte simulări „ar fi trebuit" (pentru a marca validarea ca PARȚIALĂ în UI).
    # Pe EXTRAGERILE VALIDE (bt.draws), nu pe rândurile brute ale CSV-ului: cu un
    # rând invalid în CSV, backtester-ul simulează len(draws)*depth pași, deci un
    # n_expected calculat din len(df_source) era de neatins → cache-ul rămânea
    # marcat „partial" pentru totdeauna și se re-rula la fiecare Auto-Pilot.
    n_expected = len(window)
    flat = expand_predictions_to_flat(predictions, game_type)
    meta["n_predictions"] = len(predictions)
    meta["n_test_draws"] = len(set(p.draw_index for p in predictions))
    meta["n_expected"] = n_expected
    meta["partial"] = meta["n_test_draws"] < n_expected
    if uses_bench_decision and _decision_file_stamp(wf_country) != _decision_before:
        meta["decision_changed"] = True

    # Cache PARȚIAL existent → REUNIUNE, nu „câștigă cel mai lung": nicio extragere
    # deja validată nu se pierde, iar acoperirea se acumulează între sesiuni chiar
    # dacă rularea curentă a fost oprită devreme (buget/anulare) sau a sărit pași.
    if cached is not None:
        flat, meta = _merge_partial_coverage(cached, flat, meta)
    # Rularea merge recent→vechi, deci o validare parțială are de regulă cele mai
    # noi extrageri. Cu pași refolosiți, o anulare imediată ori un pas recent
    # crăpat lasă tocmai cea mai nouă extragere neevaluată; UI-ul o spune.
    meta["newest_missing"] = bool(
        meta["partial"]
        and window
        and max(window) not in {int(getattr(r, "draw_index", -1)) for r in flat}
    )

    # Acoperirea wheel-ului pe paşii validaţi. Se calculează DUPĂ reuniune, ca să
    # acopere şi paşii veniţi din cache. Sub 100% (sau necunoscută), `hits_union`
    # (hit de POOL) nu mai e egal cu „hit pe un bilet" — UI-ul avertizează.
    meta["wheel_coverage"] = wheel_coverage_summary(flat)
    _cov_sum = meta["wheel_coverage"]
    if _cov_sum["below_100"]:
        logger.warning(
            "[WALK-FWD] %s pool=%s: wheel INCOMPLET la %d/%d paşi (min %.2f%%) — "
            "hiturile de POOL (3+/4+) sunt un PLAFON, nu ce prinde un bilet.",
            game_type,
            pool_size,
            _cov_sum["below_100"],
            _cov_sum["known"],
            _cov_sum["min"],
        )
    elif _cov_sum["unknown"]:
        logger.info(
            "[WALK-FWD] %s pool=%s: acoperire necunoscută la %d/%d paşi "
            "(cache scris înainte de câmpul `wheel_coverage`).",
            game_type,
            pool_size,
            _cov_sum["unknown"],
            _cov_sum["n_draws"],
        )

    # Save cache (rezultatul reunit ⊇ cache → suprascriem; scriere atomică anti-corupere
    # la UI-restart în mijlocul pickle.dump — un cache trunchiat ar crăpa la load).
    try:
        if meta.get("decision_changed"):
            # Pași amestecați (scorer vechi + scorer nou) sub cheia scorerului
            # vechi: o generare ulterioară cu aceeași decizie i-ar servi drept
            # istoricul ei. Nu se salvează; rularea următoare reface pașii.
            logger.warning(
                "[WALK-FWD] %s pool=%s: decizia s-a schimbat în timpul rulării — "
                "nu salvez cache-ul (pașii nu provin dintr-un singur scorer).",
                game_type,
                pool_size,
            )
        elif should_skip_cache_write is not None and should_skip_cache_write():
            logger.info(
                f"[WALK-FWD] Rulare înlocuită de una nouă pentru {game_type} pool={pool_size} "
                "— sar scrierea cache-ului (evit suprascrierea rulării mai noi)."
            )
        else:
            pickle_store_path_atomic(cache_file, {"flat": flat, **meta})
            logger.info(f"[WALK-FWD] Cache saved → {cache_file}")
    except Exception as exc:
        logger.warning(f"[WALK-FWD] Cache save failed: {exc}")

    return flat, meta


def _decision_file_stamp(country: str | None) -> tuple[int, int] | None:
    """(mtime_ns, mărime) a fișierului de decizie citit de pașii WF; None = lipsă."""
    try:
        from loto_enterprise.core.method_selector import decision_path_for

        st = Path(decision_path_for(country or "RO")).stat()
    except Exception:  # noqa: BLE001 — lipsă/țară necunoscută: fără amprentă
        return None
    return (st.st_mtime_ns, st.st_size)


def _stale_wf_cache_files() -> list[Path]:
    """Cache-urile WF scrise de versiuni VECHI de CACHE_VERSION (inaccesibile azi)."""
    if not CACHE_DIR.exists():
        return []
    prefix_now = f"walk_forward_{CACHE_VERSION}_"
    return sorted(
        f
        for f in CACHE_DIR.glob("walk_forward_*.pkl")
        if not f.name.startswith(prefix_now)
    )


def purge_stale_wf_cache(dry_run: bool = True) -> dict:
    """Inventariază (şi opţional şterge) cache-urile WF de la versiuni VECHI.

    Un bump de CACHE_VERSION schimbă doar NUMELE fişierului de cache: pickle-urile
    versiunilor anterioare rămân pe disc la nesfârşit, permanent inaccesibile.
    Funcţia e DRY-RUN implicit: doar LISTEAZĂ şi însumează, ca decizia de ştergere
    să rămână a utilizatorului.

    Spre deosebire de `clear_walk_forward_cache()`, NU atinge versiunea curentă.

    Args:
        dry_run: True (implicit) = doar raportează; False = şterge efectiv.

    Returns:
        {"n_files", "bytes", "mb", "files" (list[str]), "deleted" (bool),
         "n_deleted", "version": CACHE_VERSION}
    """
    files = _stale_wf_cache_files()
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            pass
    n_deleted = 0
    if not dry_run:
        for f in files:
            try:
                f.unlink()
                n_deleted += 1
            except OSError as exc:
                logger.warning("[WALK-FWD] nu pot şterge %s: %s", f.name, exc)
    return {
        "n_files": len(files),
        "bytes": total,
        "mb": round(total / (1024 * 1024), 1),
        "files": [f.name for f in files],
        "deleted": not dry_run,
        "n_deleted": n_deleted,
        "version": CACHE_VERSION,
    }


_stale_cache_logged = False


def _log_stale_wf_cache_once() -> None:
    """Anunţă O SINGURĂ DATĂ pe proces cât spaţiu ocupă cache-urile WF vechi.

    Pur informativ — NU şterge nimic (vezi `purge_stale_wf_cache`). Eşecurile sunt
    înghiţite: igiena de disc nu are voie să pice un walk-forward.
    """
    global _stale_cache_logged
    if _stale_cache_logged:
        return
    _stale_cache_logged = True
    try:
        info = purge_stale_wf_cache(dry_run=True)
        if info["n_files"]:
            logger.info(
                "[WALK-FWD] %d cache-uri WF de la versiuni vechi (≠%s) ocupă %.1f MB în "
                "%s/ — inaccesibile. Curăţare opţională: "
                "walk_forward_adapter.purge_stale_wf_cache(dry_run=False).",
                info["n_files"],
                CACHE_VERSION,
                info["mb"],
                CACHE_DIR,
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("[WALK-FWD] inventar cache vechi eşuat: %s", exc)


def clear_walk_forward_cache() -> int:
    """Şterge toate cache-urile walk-forward (TOATE versiunile, inclusiv cea curentă);
    returnează numărul de fişiere şterse. Pentru a păstra versiunea curentă și a
    șterge doar reziduurile vechi, folosește `purge_stale_wf_cache(dry_run=False)`."""
    if not CACHE_DIR.exists():
        return 0
    deleted = 0
    for f in CACHE_DIR.glob("walk_forward_*.pkl"):
        try:
            f.unlink()
            deleted += 1
        except OSError as exc:
            logger.warning("[WALK-FWD] nu pot şterge %s: %s", f.name, exc)
    return deleted
