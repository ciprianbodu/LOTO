"""Gărzi pentru lansatoarele .bat — CMD.EXE pe Windows.

Simptomele reale din START_8000.bat (2026-08-25):
  'f' is not recognized as an internal or external command
  'ho.' is not recognized as an internal or external command
  toate ramurile de sync git tipărite odată, (main) dispărut din echo

Cauze:
  1. .bat cu LF în loc de CRLF — `for /f` e citit ca respectiva comandă `/f`
     (Windows raportează 'f'), iar `echo.` ca 'ho.'.
  2. Paranteze rotunde în `echo` DINĂUNTRUL unui bloc `if (` / `for (` —
     chiar și `^(main^)`: caret-ul e consumat la parse-ul blocului, apoi
     `(main)` închide if-ul. Urmare: stash/reset --hard necondiționat.
  3. Un launcher face `CALL` la helper, iar helperul rulează `git reset` care
     înlocuiește launcherul încă activ. CMD revine la același offset de byte în
     fișierul NOU și execută un fragment de linie (`----------------...`).

Nu putem rula cmd.exe în containerul Linux; testăm contractul care previne
regresia: .gitattributes + CRLF + echo fără paranteze + fără `echo.`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent

# `>> "file" echo.` sau `echo.` de unul singur — nu `echo something.`
_ECHO_DOT = re.compile(
    r"^(?:>{1,2}\s*(?:\"[^\"]+\"|\S+)\s+)?echo\.\s*$",
    re.IGNORECASE,
)
# Comandă echo (nu @echo off/on). Captură restul liniei.
_ECHO_CMD = re.compile(
    r"^(?:@{0,1}(?:>{1,2}\s*(?:\"[^\"]+\"|\S+)\s+)?)echo(?P<body>\s+.*)$",
    re.IGNORECASE,
)


def _bat_files() -> list[Path]:
    return sorted(ROOT.glob("*.bat"))


def test_gitattributes_forces_crlf_on_bat():
    ga = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s*\*\.bat\s+.*eol=crlf", ga), (
        ".gitattributes trebuie să forțeze CRLF pe *.bat — altfel git checkout "
        "pe Windows lasă LF și CMD rupe for /f + echo."
    )


def test_gitattributes_forces_lf_on_git_hooks():
    ga = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s*scripts/git-hooks/\*\s+.*eol=lf", ga)


def test_post_commit_hook_auto_pushes_main_without_force():
    hook = ROOT / "scripts" / "git-hooks" / "post-commit"
    data = hook.read_bytes()
    assert data.startswith(b"#!/bin/sh")
    assert b"\r" not in data, "hook-ul trebuie LF — Git Bash pe Windows"
    text = data.decode("utf-8")
    assert "LOTO_SKIP_AUTO_PUSH" in text
    assert "git push --quiet origin main" in text
    assert "--force" not in text
    assert "GIT_TERMINAL_PROMPT=0" in text
    assert "rebase-merge" in text


def test_launchers_install_versioned_hooks_path():
    text = (ROOT / "scripts" / "launcher_git.ps1").read_text(encoding="utf-8")
    assert "core.hooksPath" in text
    assert "scripts/git-hooks" in text



def test_bat_files_exist_and_use_crlf():
    bats = _bat_files()
    assert bats, "nu am găsit niciun .bat în rădăcină"
    names = {p.name for p in bats}
    assert {"START_8000.bat", "ACTUALIZARI.bat"} <= names
    assert "loto_git_sync.bat" not in names
    for p in bats:
        data = p.read_bytes()
        assert b"\r\n" in data, f"{p.name} nu are CRLF"
        leftover = data.replace(b"\r\n", b"")
        assert b"\n" not in leftover, (
            f"{p.name} are newline LF fără CR — CMD.EXE pe Windows va raporta "
            f"'f' / 'ho.' is not recognized"
        )


def test_bat_echo_has_no_dot_blank_and_no_parentheses():
    """echo. e fragil pe LF; ( ) în echo închide blocurile if din CMD."""
    offenders_dot: list[str] = []
    offenders_paren: list[str] = []
    for p in _bat_files():
        text = p.read_text(encoding="utf-8")
        for i, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line or line.upper().startswith("REM"):
                continue
            if _ECHO_DOT.match(line):
                offenders_dot.append(f"{p.name}:{i}: {line}")
                continue
            m = _ECHO_CMD.match(line)
            if not m:
                continue
            body = m.group("body")
            # @echo off / echo on — nu sunt mesaje
            if body.strip().lower() in {"off", "on"}:
                continue
            if "(" in body or ")" in body:
                offenders_paren.append(f"{p.name}:{i}: {line}")
    assert not offenders_dot, (
        "folosește echo/ în loc de echo. (CMD + LF → 'ho.' is not recognized):\n"
        + "\n".join(offenders_dot)
    )
    assert not offenders_paren, (
        "scoate parantezele rotunde din echo — în bloc if ( ) CMD le tratează "
        "ca delimitatori de bloc, chiar și cu ^ :\n" + "\n".join(offenders_paren)
    )


def test_bat_rem_has_no_parentheses_inside_a_block():
    """Aceeasi capcana ca la echo (linia de mai sus), dar pentru REM: un `(`/`)`
    dintr-un comentariu care sta ÎN INTERIORUL unui bloc `if (`/`for (` inca
    deschis inchide blocul la fel de "orb" ca un echo cu paranteze — REM nu e
    tratat special de parserul cmd.exe cand vine vorba de paranteze nebalansate.

    Testul de mai sus interzice paranteze in echo PESTE TOT (blanket), dar sare
    peste REM complet — desi genereaza EXACT acelasi risc. O interdictie blanket
    si pe REM ar cere rescrierea a ~28 de comentarii top-level deja sigure (in
    afara oricarui bloc) din aceste fisiere; in loc de asta, verificam adancimea
    reala de bloc: un `(`/`)` intr-un REM conteaza DOAR cand REM-ul e deja
    in interiorul unui bloc deschis de un `if (`/`for (` anterior si inca
    neinchis. Regresie: exact bug-ul asta a fost scris (si prins la recitire,
    inainte de commit) in timpul verificarii globale din 2026-09-07, de doua ori,
    in doua fisiere diferite — REM-uri explicative adaugate langa un fix real,
    cu paranteze, in interiorul unui `if errorlevel 1 (`."""
    depth = 0
    offenders: list[str] = []
    for p in _bat_files():
        text = p.read_text(encoding="utf-8")
        depth = 0
        for i, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            if line.upper().startswith("REM"):
                if depth > 0 and ("(" in line or ")" in line):
                    offenders.append(f"{p.name}:{i} (adancime {depth}): {line}")
                continue
            # Linie de cod (nu REM): actualizeaza adancimea din delta net de
            # paranteze — o pereche echilibrata pe acelasi rand (ex. un
            # subshell `('cmd')` intr-un `for /f`) se anuleaza reciproc, deci
            # doar dezechilibrul net (ex. `if X (` sau `) else (` sau `)` simplu)
            # schimba adancimea, exact cum le interpreteaza cmd.exe.
            delta = line.count("(") - line.count(")")
            depth = max(0, depth + delta)
    assert not offenders, (
        "scoate parantezele din REM cat timp e INTERIOR unui bloc if(/for( deschis "
        "— cmd.exe nu trateaza REM diferit de orice alt text cand numara parantezele "
        "unui bloc nebalansat:\n" + "\n".join(offenders)
    )


_SELF_CLOSED_QUOTED_LINE = re.compile(r'^"[^"]*"\s*\^?\s*$')


def test_no_caret_escaped_pipe_inside_self_closed_quoted_segments():
    """Un rand care e ÎN ÎNTREGIME un string dublu-cotat autonom (se deschide și
    se închide pe același rând, eventual urmat de ^ de continuare pentru rândul
    următor) NU tratează caret-ul ca escape — un "^|"/"^<"/"^>"/"^&" acolo ajunge
    LITERAL la programul apelat (ex. PowerShell -Command), nu devine "|"/"<"/">"/"&".

    Regresie (verificare globală 2026-09-07): ACTUALIZARI.bat detecta ultimul
    patch Python 3.14 online printr-un -Command PowerShell scris ca 5 segmente
    dublu-cotate autonome, îmbinate cu ^ la capăt de linie — unul din ele avea
    "^|" în loc de "|", ceea ce strica silențios (>nul 2>&1) parsarea PowerShell
    de fiecare dată, dezactivând permanent fallback-ul fără winget."""
    offenders = []
    for p in _bat_files():
        text = p.read_text(encoding="utf-8")
        for i, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if _SELF_CLOSED_QUOTED_LINE.match(line) and re.search(r"\^[|<>&]", line):
                offenders.append(f"{p.name}:{i}: {line}")
    assert not offenders, (
        "caret inutil (si daunator) inaintea unui operator, DINTR-UN string "
        "dublu-cotat autonom — caret-ul nu e escape in interiorul ghilimelelor:\n"
        + "\n".join(offenders)
    )


_ENDLOCAL_EXIT_LINE = re.compile(r"endlocal\s*&\s*exit\s*/b\s+(\S+)", re.IGNORECASE)


def test_endlocal_exit_never_uses_delayed_expansion_variable():
    """`endlocal & exit /b !VAR!` pe un singur rând: `endlocal` oprește delayed
    expansion ÎNAINTE ca `exit` să ruleze pe același rând (comenzile legate prin
    & rulează secvențial, dar !VAR! se rezolvă la EXECUȚIE, nu la parse) — deci
    !VAR! s-ar rezolva gol/literal, pierzând codul de retur real. Trebuie %VAR%
    (rezolvat o dată, la PARSE-ul întregului rând, înainte ca endlocal să ruleze).

    Regresie: START_8000.bat propaga astfel gresit RC-ul real al
    verify_imports.py — cel mai sigur pas de verificare din pornire putea lasa
    scriptul sa continue si sa lanseze aplicatia peste un mediu stricat."""
    offenders = []
    for p in _bat_files():
        text = p.read_text(encoding="utf-8")
        for i, raw in enumerate(text.splitlines(), 1):
            m = _ENDLOCAL_EXIT_LINE.search(raw)
            if m and m.group(1).startswith("!"):
                offenders.append(f"{p.name}:{i}: {raw.strip()}")
    assert not offenders, (
        "endlocal & exit /b !VAR! pierde valoarea reala — foloseste %VAR%:\n"
        + "\n".join(offenders)
    )


def test_no_external_git_helper_bat():
    """Codul se publica pe GitHub din mediul de audit; lansatoarele nu mai apeleaza un .bat helper."""
    assert not (ROOT / "loto_git_sync.bat").exists()
    for name in ("START_8000.bat", "ACTUALIZARI.bat"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "loto_git_sync" not in text, name
        assert "--bootstrap-sync" not in text, name
        assert "git reset --hard" not in text, name


def test_updates_installs_latest_python315_without_hardcoded_patch():
    """Fallback-ul fără winget detectează online patch-ul; nu îmbătrânește în cod."""
    text = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    compact = text.replace(" ", "").lower()

    assert "call :ensure_latest_python315" in text
    assert text.index("call :ensure_latest_python315") < text.index(
        'if not exist "%VENV_PY%"'
    ), "Python trebuie instalat înainte de prima creare a venv-ului"
    assert "winget upgrade -e --id Python.Python.3.15 --source winget" in text
    assert "winget install -e --id Python.Python.3.15 --source winget" in text
    assert "https://www.python.org/ftp/python/" in text
    assert r"(3\.15\.\d+)/" in text
    assert "python-!py_latest!-amd64.exe" in compact
    assert not re.search(r"python-3\.15\.\d+-amd64\.exe", text, re.IGNORECASE)
    assert "choice /C YN" not in text, "migrarea venv-ului trebuie să fie automată"


def test_python315_detection_validates_the_real_interpreter():
    """Textul de eroare al launcherului nu poate deveni o versiune fictivă."""
    updater = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    detector = (ROOT / "scripts" / "find_python315.ps1").read_text(encoding="utf-8")

    assert "call :detect_python315" in updater
    assert "py -3.15 --version 2^>^&1" not in updater
    assert "py -3.15 -m venv" not in updater
    assert '"%PY315_EXE%" -m venv' in updater
    assert "v[:2] == (3, 15) and v.releaselevel == 'final'" in detector
    assert "sys.executable + '|' + '.'.join(map(str, v[:3]))" in detector
    assert "Python315\\python.exe" in detector


def test_updates_preserves_archival_requirements_snapshot_and_checks_installer():
    text = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    assert "requirements_before_upgrade.txt" in text
    assert "set REQ_SNAPSHOT=requirements_snapshot.txt" not in text
    assert "Get-AuthenticodeSignature" in text
    assert "Python Software Foundation" in text
    assert "PY_INSTALL_RC" in text


def test_updates_cannot_treat_two_missing_versions_as_success():
    text = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    start = text.index('if "!PY_LATEST!"=="" (', text.index("winget install"))
    end = text.index("call :python315_current_enough", start)
    no_online = text[start:end]
    assert 'if not "!SYS_VER!"=="" (' in no_online
    assert "goto :ep_download_latest" in no_online


def test_start_requires_prepared_venv_instead_of_creating_an_empty_one():
    text = (ROOT / "START_8000.bat").read_text(encoding="utf-8")
    verify = text[text.index("\n:verify_phase") : text.index("\n:launch_phase")]
    assert "-m venv" not in verify
    assert "ACTUALIZARI.bat" in verify


def test_startup_log_uses_external_runtime_dir():
    text = (ROOT / "START_8000.bat").read_text(encoding="utf-8")
    assert 'set "RUNTIME_DIR=%LOTO_RUNTIME_DIR%"' in text
    assert 'set "RUNTIME_DIR=D:\\_BUILD\\_LOTO"' in text
    assert 'set "LOGFILE=%RUNTIME_DIR%\\startup_8000.log"' in text
    assert 'set "LOGFILE=%PROJECT_DIR%startup_8000.log"' not in text


def test_start_stops_when_queue_reset_fails():
    text = (ROOT / "START_8000.bat").read_text(encoding="utf-8")
    launch = text[text.index("\n:launch_phase") : text.index("\n:push_istoric")]
    reset_pos = launch.index('reset_jobs.py" --force')
    failure_guard = launch.index("if errorlevel 1", reset_pos)
    worker_pos = launch.index('start "LOTO WORKER"')
    assert reset_pos < failure_guard < worker_pos
    assert "exit /b 30" in launch[failure_guard:worker_pos]


def test_environment_check_uses_canonical_history_directory():
    text = (ROOT / "verifica_mediu.py").read_text(encoding="utf-8")
    assert 'Path("_ISTORIC")' in text
    assert 'Path("ISTORIC")' not in text


def test_updates_integrity_check_matches_cpu_requirements():
    """Smoke testul din ACTUALIZARI.bat importă EXACT ce se instalează.

    Lista e fixată intenționat, nu relaxată: scoaterea unui pachet din
    `requirements_base.txt` fără să-l scoți și de aici trece neobservată pe
    stația de dezvoltare (unde pachetul e deja în venv) și lovește abia la o
    instalare NOUĂ, unde linia raportează [ATENTIE] pentru ceva ce nimeni nu
    mai instalează. Exact așa au supraviețuit `sklearn,statsmodels` după
    14.09.2026. Dacă adaugi sau scoți o dependență, actualizează ambele
    locuri și acest test."""
    text = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    active = "\n".join(
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().upper().startswith("REM")
    ).lower()
    assert "import numpy,pandas,scipy,nicegui" in active
    for gone in ("sklearn", "statsmodels", "numba", "torch"):
        assert f",{gone}" not in active, (
            f"ACTUALIZARI.bat importă {gone}, care nu mai e în requirements_base.txt"
        )
    assert "taskkill /f /t /im streamlit.exe" not in active


def test_launchers_do_not_install_removed_ml_packages():
    """Niciun lansator nu are voie să instaleze pachetele ML eliminate la
    14.09.2026 pe lângă requirements_base.txt (un `pip install xgboost` rătăcit
    ar readuce ~1 GB de dependențe pe care nimic nu le importă)."""
    removed = (
        "scikit-learn",
        "statsforecast",
        "hmmlearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "matplotlib",
    )
    offenders = []
    for p in _bat_files():
        for i, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if line.upper().startswith("REM") or "pip install" not in line.lower():
                continue
            for pkg in removed:
                if pkg in line.lower():
                    offenders.append(f"{p.name}:{i}: {line}")
    assert not offenders, "pip install pentru pachete eliminate:\n" + "\n".join(
        offenders
    )


def test_updates_migrates_wf_cache_out_of_onedrive():
    text = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    assert "migrate_legacy_wf_cache" in text
    assert "purge_stale_wf_cache(dry_run=False)" in text
    assert text.index("migrate_legacy_wf_cache") < text.index(
        "purge_stale_wf_cache(dry_run=False)"
    )


def test_python_version_check_has_no_stale_patch_constant():
    from runtime_version import PYTHON_SERIES

    assert PYTHON_SERIES == (3, 15)


def test_launchers_sync_only_from_immutable_copy():
    for name in ("START_8000.bat", "ACTUALIZARI.bat"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert 'copy /Y "%~f0"' in text
        assert '" --sync-copy ' in text
        assert '" --post-sync ' in text
        assert 'call "%BOOT_DIR%' not in text.lower()
        assert "raw.githubusercontent.com" not in text
        assert "curl.exe" not in text
        assert "del /f /q" not in text
        assert "-Mode Sync" in text
    helper = (ROOT / "scripts" / "launcher_git.ps1").read_text(encoding="utf-8")
    assert "'merge', '--ff-only', 'origin/main'" in helper
    assert "reset', '--hard" not in helper



def test_start8000_checks_cleanup_before_resetting_queue():
    """The Python cleanup owns the LOTO tree and checks the local UI address."""
    text = (ROOT / "START_8000.bat").read_text(encoding="utf-8")
    launch = text[text.index("\n:launch_phase") : text.index("\n:push_istoric")]
    cleanup_pos = launch.index('cleanup_old_processes.py" --venv')
    reset_pos = launch.index('reset_jobs.py" --force')
    cleanup_guard = launch[cleanup_pos:reset_pos]
    assert "--port 8000" in cleanup_guard
    assert "if errorlevel 1" in cleanup_guard.lower()
    assert "exit /b" in cleanup_guard.lower()
    assert "CommandLine -like '*%~dp0*'" not in launch
    assert "Stop-Process" not in launch
    assert "taskkill" not in launch.lower()


def test_history_commit_is_scoped_and_guarded():
    for name in ("START_8000.bat", "ACTUALIZARI.bat"):
        text = (ROOT / name).read_text(encoding="utf-8")
        push = [line for line in text.splitlines() if "-Mode PushHistory" in line]
        # Python-ul venv-ului, pentru verifica_istoric.py pe CSV-urile schimbate.
        assert len(push) == 1 and "-PythonExe" in push[0], name
    helper = (ROOT / "scripts" / "launcher_git.ps1").read_text(encoding="utf-8")
    private_index = helper.index("$env:GIT_INDEX_FILE = Join-Path $historySnapshot")
    read_tree = helper.index("@('read-tree', 'HEAD')", private_index)
    stage_snapshot = helper.index("('--work-tree=' + $historySnapshot), 'add', '--') + $accepted", read_tree)
    commit = helper.index("@('commit', '-m', 'auto: update istoric extrageri')", stage_snapshot)
    restore_index = helper.index("$env:GIT_INDEX_FILE = $previousIndex", commit)
    assert private_index < read_tree < stage_snapshot < commit < restore_index
    assert "$branch.Text -ne 'main'" in helper
    assert "LOTO_SKIP_AUTO_PUSH" in helper
    # Numai fisierele urmarite; orice nu e rand adaugat ramane local.
    assert "'add', '-u', '--', '_ISTORIC'" in helper
    assert "'add', '-A'" not in helper
    assert "'diff', '--cached', '--numstat'" in helper
    assert "verifica_istoric.py" in helper and (ROOT / "verifica_istoric.py").exists()



def test_start8000_opens_ipv4_loopback_not_localhost():
    """Chrome pe Windows rezolvă localhost ca ::1; NiceGUI ascultă IPv4."""
    text = (ROOT / "START_8000.bat").read_text(encoding="utf-8")
    launch = text[text.index("\n:launch_phase") : text.index("\n:push_istoric")]
    assert "http://127.0.0.1:8000" in launch
    assert "start http://localhost:8000" not in launch
    assert "timeout /t 12" in launch


def test_launchers_preserve_unrelated_local_bats():
    for name in ("START_8000.bat", "ACTUALIZARI.bat"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "*.bat" not in text
        assert "del /f /q" not in text


def test_sync_keeps_startup_and_update_steps_reachable():
    start = (ROOT / "START_8000.bat").read_text(encoding="utf-8")
    main = start.split("\n:main\n")[1].split("\n:verify_phase\n")[0]
    assert "call :verify_phase" in main
    assert "call :launch_phase" in main
    assert "goto :eof" not in main
    update = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    main = update.split("\n:main\n")[1].split("\n:fatal_setup\n")[0]
    assert "call :push_istoric" in main
    assert "migrate_legacy_wf_cache" in main
    assert "check_freshness" in main
    assert "goto :eof" not in main


def test_updates_ensures_git_for_windows_before_the_sync():
    """Sync-ul si push-ul istoricului au nevoie de Git; ACTUALIZARI il verifica
    (instalat + la zi) INAINTE sa predea executia copiei temporare care face sync."""
    raw = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    # Numai liniile active: un REM in fata apelului ar opri verificarea.
    text = "\n".join(
        line for line in raw.splitlines() if not line.lstrip().lower().startswith("rem ")
    )
    assert "-Mode EnsureGit" in text
    assert text.index("-Mode EnsureGit") < text.index('" --sync-copy ')
    helper = (ROOT / "scripts" / "launcher_git.ps1").read_text(encoding="utf-8")
    assert "'EnsureGit'" in helper.split("\n", 4)[2]
    block = helper[helper.index("if ($Mode -eq 'EnsureGit')") : helper.index("function Resolve-LotoGit")]
    assert "'Git.Git', '-e'" in block
    assert "--accept-package-agreements" in block and "--accept-source-agreements" in block
    assert "-1978335189" in block and "-1978335212" in block
    # Git for Windows propriu-zis: git-ul portabil din Codex nu conteaza ca instalare.
    assert "codex-primary-runtime" not in block
    assert r"$codex = '[\\/]codex-runtimes[\\/]'" in block and "-notmatch $codex" in block
    assert block.rstrip().endswith("exit 0\n}") or block.rstrip().endswith("exit 0\r\n}")


def test_git_check_runs_once_even_on_the_first_run_after_the_update():
    """Prima rulare dupa actualizare porneste din ACTUALIZARI-ul vechi, fara pas;
    faza de dupa sync il face atunci. Marcajul din copia temporara impiedica
    dublarea, iar Cleanup il sterge, ca folderul temporar sa nu ramana."""
    raw = (ROOT / "ACTUALIZARI.bat").read_text(encoding="utf-8")
    text = "\n".join(
        line for line in raw.splitlines() if not line.lstrip().lower().startswith("rem ")
    )
    head, post = text.split("\n:post_sync\n", 1)
    post = post.split("\n:main\n", 1)[0]
    marker = 'type nul >"%BOOT_DIR%\\git-checked" 2>nul'
    assert head.index('mkdir "%BOOT_DIR%"') < head.index(marker) < head.index('" --sync-copy ')
    guarded = [line for line in post.splitlines() if "-Mode EnsureGit" in line]
    assert guarded == [
        line for line in guarded if line.startswith('if not exist "%BOOT_DIR%\\git-checked" powershell ')
    ] and len(guarded) == 1
    assert post.index("-Mode EnsureGit") < post.index("-Mode Cleanup")
    helper = (ROOT / "scripts" / "launcher_git.ps1").read_text(encoding="utf-8")
    cleanup = helper[helper.index("if ($Mode -eq 'Cleanup')") : helper.index("if ($Mode -eq 'EnsureGit')")]
    assert "'git-checked'" in cleanup
