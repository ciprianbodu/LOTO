"""Verifică + actualizează mediul aplicației LOTO (exclusiv CPU).

Acoperă:
    • Librării standard sigure, actualizabile automat (nicegui, psutil,
      rich)
    • Stack-ul de scoring, raportat doar ca versiune (numpy, scipy, pandas) —
      C-extensions, nu se actualizează automat
    • Verificare freshness a `best_methods.json` și a istoricului CSV

NOTĂ: pachetele ML grele (scikit-learn, statsmodels, statsforecast, hmmlearn,
xgboost, lightgbm, catboost) au fost ELIMINATE odată cu setul vechi de metode
(14.09.2026) — niciun modul nu le mai importă, deci nu se mai verifică.

NOTĂ: tot suportul GPU/neural (torch / CUDA / TimesFM / Chronos / MOMENT /
NeuralForecast) a fost ELIMINAT din aplicație — nu se mai verifică nimic GPU.
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version as dist_version
from pathlib import Path

from runtime_version import check_python_version

REQUIREMENTS_FILE = Path(__file__).resolve().with_name("requirements_base.txt")

# Consola Windows e cp1252 by default -> diacriticele (ă, ț) arunca UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Librarii standard actualizabile in limitele versiunilor validate din requirements.
# Am exclus intentionat pandas / numpy / scipy (Python C-extensions; wheel-uri
# specifice per versiune de Python — upgrade nesigur poate cere build din sursa).
SAFE_UPGRADE_PACKAGES = [
    "nicegui",
    "psutil",
    "rich",  # bench reporting tables
]

# Stack-ul pe care ruleaza scoring-ul: vrem sa stim DACA e instalat si la ce
# versiune, dar NU il upgradam automat (C-extensions — vezi nota de mai sus).
# Toate cele 52 de metode din registry se sprijina exclusiv pe numpy si scipy;
# pandas e folosit de UI si de citirea istoricului.
SCORING_STACK_PACKAGES = {
    "numpy": "numpy (baza tuturor scorerelor)",
    "scipy": "scipy (lfilter / sparse / cKDTree — 24 din cele 50 de metode noi)",
    "pandas": "pandas (istoric CSV + tabele UI)",
}


def _print_section(title: str) -> None:
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def upgrade_pip():
    print("\n--- Actualizare pip ---")
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        print("-> [OK] pip actualizat (sau deja la zi).")
    except subprocess.CalledProcessError as e:
        print(f"-> [ATENTIE] Actualizarea pip a esuat ({e}).")
        print(f"   Manual: {sys.executable} -m pip install --upgrade pip")


def check_and_upgrade(packages):
    print("\n--- Verificare + Actualizare Librarii Standard ---")
    try:
        # Stack-ul numeric cere wheel-uri; restul prefera wheel-uri, dar poate
        # folosi surse cand inca nu exista un wheel pentru Python-ul curent.
        # Calea absoluta pastreaza contractul si cand scriptul ruleaza din alt CWD.
        # --upgrade-strategy only-if-needed: nu cascadeaza upgrade-uri pe deps
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--prefer-binary",
            "--only-binary=numpy,scipy,pandas",
            "--upgrade-strategy",
            "only-if-needed",
            "--constraint",
            str(REQUIREMENTS_FILE),
        ] + packages
        print(f"Comanda: {subprocess.list2cmdline(cmd)}")
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print("-> [OK] Librariile standard sunt actualizate si compatibile.")
    except subprocess.CalledProcessError as e:
        print(f"-> [ATENTIE] Update partial esuat ({e}). Pachetele existente raman OK.")
    except Exception as e:
        print(f"-> [ATENTIE] Problema neasteptata: {e}")


def _safe_version(modname: str) -> str:
    """Versiunea de distributie (pip) a unui modul importabil.

    Numele de import si cel de distributie pot sa difere doar prin "_" vs "-"
    pentru pachetele ramase; incercam ambele forme inainte de a da "?".
    (Cazul sklearn -> scikit-learn, care cerea un tabel de exceptii, a disparut
    odata cu pachetele ML eliminate la 14.09.2026.)
    """
    candidates = [modname, modname.replace("_", "-")]
    for cand in dict.fromkeys(candidates):  # dedupe, pastreaza ordinea
        try:
            return dist_version(cand)
        except PackageNotFoundError:
            continue
    return "?"


def check_scoring_stack():
    _print_section("STACK DE SCORING (numeric, CPU)")
    for mod, label in SCORING_STACK_PACKAGES.items():
        try:
            importlib.import_module(mod)
            v = _safe_version(mod)
            print(f"-> [OK] {label}: v{v}")
        except ImportError:
            print(f"-> [LIPSA] {label} — pip install {mod.replace('_', '-')}")
        except Exception as e:
            print(f"-> [EROARE] {label}: {type(e).__name__}: {e}")


def check_bench_assets() -> bool:
    """Returneaza False doar la o problema care blocheaza pornirea (lipsa
    `_ISTORIC/`) — restul sunt avertismente informative."""
    _print_section("ASSETS BENCHMARK")
    ok = True
    from pathlib import Path

    bm = Path("best_methods.json")
    if bm.exists():
        size_kb = bm.stat().st_size / 1024
        print(f"-> [OK] best_methods.json prezent ({size_kb:.1f} KB)")
        try:
            from loto_enterprise.benchmark.freshness import (
                check_freshness,
                aggregate_recommendation,
            )

            reports = check_freshness("best_methods.json")
            rec = aggregate_recommendation(reports)
            print(f"   Freshness overall: {rec}")
            for gk, r in reports.items():
                tag = {
                    "fresh": "[FRESH]",
                    "slight_drift": "[+]",
                    "moderate_drift": "[!!]",
                    "stale": "[STALE]",
                    "missing": "[?]",
                }.get(r.status, "[?]")
                print(
                    f"   {tag:>10s} {gk}: cached {r.cached_rows} vs curent {r.current_rows} "
                    f"({r.row_delta_pct:+.1f}%)"
                )
            if rec in ("quick_rebench", "full_rebench"):
                print(
                    "   Recomandat: ruleaza Re-Bench Full (din UI sau "
                    "'python bench_all_methods.py')"
                )
        except Exception as e:
            print(f"   [WARN] Freshness check failed: {e}")
    else:
        print(
            "-> [LIPSA] best_methods.json — ruleaza `python bench_all_methods.py` macar o data"
        )

    istoric = Path("_ISTORIC")
    if istoric.exists():
        csvs = list(istoric.glob("*.csv"))
        print(
            f"-> [OK] folderul _ISTORIC contine {len(csvs)} CSV-uri: "
            f"{[p.name for p in csvs]}"
        )
    else:
        print("-> [LIPSA] folderul _ISTORIC — benchmark-ul nu poate rula fara el")
        ok = False

    return ok


def _is_in_venv() -> bool:
    return (
        hasattr(sys, "real_prefix")
        or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)
    )


def main(*, check_only: bool = False):
    py_ok, py_msg = check_python_version()
    print(f"Python: {sys.version.split()[0]} — {py_msg}")
    if not py_ok:
        print(f"\n[EROARE] {py_msg}")
        sys.exit(21)
    print(f"Exec:   {sys.executable}")
    in_venv = _is_in_venv()
    print(f"Venv:   {'DA' if in_venv else 'NU'}")

    if not in_venv:
        print("\n[EROARE] Ruleaza ACTUALIZARI.bat pentru actualizarea mediului LOTO.")
        print("         Venv-ul proiectului: D:\\_BUILD\\_LOTO\\.venv\n")
        sys.exit(23)

    check_scoring_stack()
    assets_ok = check_bench_assets()

    # ACTUALIZARI.bat a instalat deja versiunile cerute și a validat importurile.
    if not check_only:
        upgrade_pip()
        check_and_upgrade(SAFE_UPGRADE_PACKAGES)

    print()
    print("=" * 72)
    print("  VERIFICARE FINALIZATA")
    print("=" * 72)
    print("  Daca toate sectiunile au [OK] si freshness e 'fresh' / 'use_cache',")
    print("  poti porni aplicatia cu START_8000.bat fara nicio actiune.")
    print("  Daca freshness recomanda re-bench:")
    print(
        "    Re-Bench Full din UI (buton portocaliu) sau: python bench_all_methods.py"
    )
    print("=" * 72)

    if not assets_ok:
        # ACTUALIZARI.bat oprește instalarea dacă verificarea eșuează.
        print(
            "\n[EROARE] Mediul are o problema care blocheaza pornirea (vezi mai sus)."
        )
        sys.exit(22)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verifică mediul LOTO.")
    parser.add_argument("--check-only", action="store_true", help="Verifică fără a instala pachete.")
    main(check_only=parser.parse_args().check_only)
