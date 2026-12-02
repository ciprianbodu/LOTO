@echo off
setlocal DisableDelayedExpansion
REM Transfer fara CALL: nicio copie .bat din repo nu ramane activa la sync.
if /I "%~1"=="--sync-copy" goto :sync_copy
if /I "%~1"=="--post-sync" goto :post_sync
set "PROJECT_DIR=%~dp0"
REM Git for Windows instalat si la zi INAINTE de sincronizare: fara el, sync-ul si
REM push-ul istoricului cad pe un git portabil sau nu ruleaza deloc. Nu blocheaza.
powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%scripts\launcher_git.ps1" -Mode EnsureGit -ProjectDir "%PROJECT_DIR%."
set "BOOT_DIR=%TEMP%\loto-launch-%RANDOM%-%RANDOM%"
mkdir "%BOOT_DIR%" >nul 2>&1 || goto :bootstrap_failed
REM Marcaj pentru faza de dupa sync: verificarea Git a rulat deja.
type nul >"%BOOT_DIR%\git-checked" 2>nul
copy /Y "%~f0" "%BOOT_DIR%\ACTUALIZARI.bat" >nul || goto :bootstrap_failed
copy /Y "%PROJECT_DIR%scripts\launcher_git.ps1" "%BOOT_DIR%\launcher_git.ps1" >nul || goto :bootstrap_failed
"%BOOT_DIR%\ACTUALIZARI.bat" --sync-copy "%PROJECT_DIR%." "%BOOT_DIR%"
exit /b 99

:bootstrap_failed
echo [GIT] Copia temporara nu poate fi pregatita - continui cu versiunea locala.
goto :main

:sync_copy
set "PROJECT_DIR=%~2\"
set "BOOT_DIR=%~3"
REM Sync, nu pull: aplica origin/main si peste modificarile necomise (cele
REM atinse si de actualizare se combina din copie), repune commit-urile
REM locale netrimise peste el si le trimite. Nimic local nu se pierde.
powershell -NoProfile -ExecutionPolicy Bypass -File "%BOOT_DIR%\launcher_git.ps1" -Mode Sync -ProjectDir "%PROJECT_DIR%."
REM Chiar la eroare de retea, repo-ul ramane integral pe versiunea locala.
"%PROJECT_DIR%ACTUALIZARI.bat" --post-sync "%PROJECT_DIR%." "%BOOT_DIR%"
exit /b 98

:post_sync
set "PROJECT_DIR=%~2\"
set "BOOT_DIR=%~3"
REM Fara marcaj, faza de dinainte de sync era o versiune fara verificarea Git
REM (prima rulare dupa actualizarea care o aduce): verificarea ruleaza acum.
if not exist "%BOOT_DIR%\git-checked" powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%scripts\launcher_git.ps1" -Mode EnsureGit -ProjectDir "%PROJECT_DIR%."
powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%scripts\launcher_git.ps1" -Mode Cleanup -ProjectDir "%PROJECT_DIR%." -SnapshotDir "%BOOT_DIR%"

:main
if "%PROJECT_DIR%"=="" set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"
set "RUNTIME_DIR=%LOTO_RUNTIME_DIR%"
if "%RUNTIME_DIR%"=="" set "RUNTIME_DIR=D:\_BUILD\_LOTO"
if not exist "%RUNTIME_DIR%" mkdir "%RUNTIME_DIR%"
setlocal enabledelayedexpansion

set VENV_DIR=D:\_BUILD\_LOTO\.venv
set VENV_PY=%VENV_DIR%\Scripts\python.exe
set SITE_PACKAGES=%VENV_DIR%\Lib\site-packages
set "REQ_SNAPSHOT=D:\_BUILD\_LOTO\requirements_before_upgrade.txt"
set "PY315_EXE="

echo ============================================================
echo   ACTUALIZARE MEDIU LOTO ENTERPRISE
echo   Venv vizat: %VENV_DIR%
echo ============================================================
echo/

REM Asigura directorul de build (in afara OneDrive) exista.
if not exist "D:\_BUILD\_LOTO" mkdir "D:\_BUILD\_LOTO"

REM Curatare resturi din versiuni vechi (backup-uri venv cu sufix, orice _backup,
REM plus venv-ul vechi relativ .venv din folderul de proiect — acum mutat la D:\_BUILD\_LOTO\.venv).
for /d %%D in (".venv_ALF-LUPTATORI_backup" ".venv_backup" ".venv_ALF-LUPTATORI" ".venv") do (
    if exist "%%D" (
        echo [CLEANUP] Sterg folder vechi: %%D
        rmdir /s /q "%%D" >nul 2>&1
    )
)

REM Asigura ULTIMUL patch stabil Python 3.15.x inainte de a crea/compara venv-ul.
REM Detectia online vine de pe python.org; winget face upgrade-ul cand e disponibil,
REM iar fallback-ul descarca dinamic installer-ul acelei versiuni (fara patch hardcodat).
call :ensure_latest_python315
if "%SYS_VER%"=="" (
    echo [EROARE] Python 3.15 nu poate fi instalat/detectat. Oprire.
    pause
    exit /b 1
)

if not exist "%VENV_PY%" (
    echo [INFO] Venv lipsa la %VENV_DIR% — il creez cu Python %SYS_VER%...
    if not exist "D:\_BUILD\_LOTO" mkdir "D:\_BUILD\_LOTO"
    "%PY315_EXE%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [EROARE] Creare venv esuata cu %PY315_EXE%.
        pause
        exit /b 1
    )
    echo [OK] Venv creat la %VENV_DIR%.
)

REM ============================================================
REM [-1/4] Detectie Python: daca patch-ul de sistem (actualizat mai sus la
REM ultimul 3.15.x disponibil) difera de venv, recream venv-ul automat.
REM ============================================================
echo [-1/4] Detectie versiune Python venv vs sistem...
set "VENV_VER="
for /f "tokens=2 delims= " %%V in ('"%VENV_PY%" --version 2^>^&1') do set VENV_VER=%%V
call :detect_python315
if "%SYS_VER%"=="" goto :fatal_setup
"%PY315_EXE%" -c "import sys, venv, ensurepip; sys.exit(not (sys.version_info[:2] == (3, 15) and sys.version_info.releaselevel == 'final'))"
if errorlevel 1 goto :fatal_setup
echo   Venv:    %VENV_VER%
echo   Sistem:  %SYS_VER%

if "%VENV_VER%"=="%SYS_VER%" (
    echo   [OK] Acelasi patch — niciun upgrade Python necesar.
    echo/
    goto :skip_python_upgrade
)

echo/
echo   [INFO] Versiune Python noua detectata pe sistem.
echo          Migrez automat venv-ul de la %VENV_VER% la %SYS_VER%.
echo          Recreeaza venv-ul + reinstaleaza CURAT din requirements; FARA backup venv.
echo/
echo   Migrare in curs ...

REM Kill TOATE procesele care folosesc venv-ul vechi
powershell -NoProfile -Command "$venv='%VENV_DIR%'; Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='pythonw.exe'\" | Where-Object { $_.ExecutablePath -and ([IO.Path]::GetDirectoryName($_.ExecutablePath) -eq (Join-Path $venv 'Scripts')) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 3 /nobreak >nul

REM Snapshot pachete instalate
echo   Snapshot pachete -^> %REQ_SNAPSHOT%
"%VENV_PY%" -m pip freeze > "%REQ_SNAPSHOT%"

REM Sterg venv-ul vechi DIRECT (fara backup - ai cerut sa nu mai ramana .._backup).
REM Snapshot-ul de mai sus + reinstall-ul recreeaza acelasi mediu in venv-ul nou.
echo   Sterg venv vechi: %VENV_DIR%
rmdir /s /q "%VENV_DIR%"
if exist "%VENV_DIR%" (
    echo   [EROARE] Nu pot sterge venv-ul vechi - procese active inca? Abandonez upgrade.
    goto :fatal_setup
)

REM Creez venv nou cu cea mai noua 3.15.x
"%PY315_EXE%" -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo   [EROARE] Creare venv nou esuata. Ruleaza din nou ACTUALIZARI.bat.
    goto :fatal_setup
)
"%VENV_PY%" --version

echo/
echo   Upgrade pip in venv-ul nou. Pachetele se instaleaza mai jos, CURAT,
echo   din requirements_base.txt - exclusiv CPU.
"%VENV_PY%" -m pip install --upgrade pip --quiet

echo/
echo   [OK] Venv %SYS_VER% creat - gol. Pachetele se instaleaza in pasii [1b]+.
echo        Snapshot vechi pastrat ca referinta: %REQ_SNAPSHOT%.
echo/

:skip_python_upgrade
"%VENV_PY%" -c "import sys; sys.exit(not (sys.version_info[:2] == (3, 15) and sys.version_info.releaselevel == 'final'))"
if errorlevel 1 (
    echo   [EROARE] Venv-ul nu foloseste Python 3.15 stabil. Actualizarea se opreste.
    goto :fatal_setup
)

REM ============================================================
REM [0/4] Kill procese venv + cleanup
REM ============================================================
echo [0/4] KILL worker/UI + python.exe din venv...
powershell -NoProfile -Command "$venv='%VENV_DIR%'; Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='pythonw.exe'\" | Where-Object { $_.ExecutablePath -and ([IO.Path]::GetDirectoryName($_.ExecutablePath) -eq (Join-Path $venv 'Scripts')) } | ForEach-Object { Write-Host ('  - {0} PID {1} oprit' -f $_.Name, $_.ProcessId); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

echo/
echo Astept 5s pentru release DLL-uri...
timeout /t 5 /nobreak >nul

echo/
echo [0b/4] Curatare ghost-uri pip '~xxx' din site-packages - runda 1...
call :CleanGhosts
timeout /t 2 /nobreak >nul
echo [0b/4] Runda 2 - capturare DLL-uri eliberate intre timp...
call :CleanGhosts
echo/

echo [0c/4] Verificare INTEGRITATE Python + librarii - OneDrive poate corupe .dll/.pyd...
call :check_integrity
echo/

echo [1/4] Pip upgrade + pachete benchmark...
"%VENV_PY%" -m pip install --upgrade pip --quiet
if errorlevel 1 (
    echo   [EROARE] Upgrade pip esuat.
    goto :fatal_setup
)
echo/

echo [1b] Install pachete din requirements_base.txt - exclusiv CPU...
if not exist "requirements_base.txt" (
    echo   [EROARE] requirements_base.txt lipseste.
    goto :fatal_setup
)
REM PyYAML foloseste implementarea Python; extensia optionala LibYAML nu cere compilator.
set "PYYAML_FORCE_LIBYAML=0"
"%VENV_PY%" -m pip install --upgrade --prefer-binary --only-binary=numpy,scipy,pandas --upgrade-strategy only-if-needed -r requirements_base.txt
if errorlevel 1 (
    echo   [EROARE] Instalarea dependentelor obligatorii a esuat.
    goto :fatal_setup
)
echo   [OK] Pachete instalate / actualizate.

echo/
echo [1c] Curatare ghost-uri post-install - 3 runde cu wait...
timeout /t 3 /nobreak >nul
call :CleanGhosts
timeout /t 2 /nobreak >nul
call :CleanGhosts
timeout /t 2 /nobreak >nul
call :CleanGhosts
echo/

echo [2/4] Verificare mediu CPU: metode statistice/ML + assets benchmark...
"%VENV_PY%" -u "%PROJECT_DIR%verify_imports.py"
if errorlevel 1 (
    echo   [EROARE] Verificarea importurilor obligatorii a esuat.
    goto :fatal_setup
)
"%VENV_PY%" "%PROJECT_DIR%verifica_mediu.py"
if errorlevel 1 (
    echo   [EROARE] Verificarea mediului a esuat.
    goto :fatal_setup
)
echo/

echo   Verificare finala a dependentelor instalate...
"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo   [EROARE] Dependente lipsa sau incompatibile dupa actualizare.
    goto :fatal_setup
)
echo/

echo [2b/4] Descarcare extrageri romanesti exclusiv de pe loto.ro si actualizare istorice externe UE...
set "UPDATE_LOG=%TEMP%\loto_update_%RANDOM%.log"
"%VENV_PY%" "%PROJECT_DIR%update_csv.py" > "%UPDATE_LOG%" 2>&1
REM Istoricele externe din _ISTORIC\externe, inainte de push_istoric. Mereu exit 0.
"%VENV_PY%" "%PROJECT_DIR%update_externe.py" >> "%UPDATE_LOG%" 2>&1
powershell -NoProfile -Command "Get-Content -LiteralPath $env:UPDATE_LOG -Encoding UTF8 | ForEach-Object { if ($_ -match 'extrageri noi') { Write-Host $_ -ForegroundColor Green } else { Write-Host $_ } }"
findstr /C:"EROARE" "%UPDATE_LOG%" >nul 2>&1
if not errorlevel 1 (
    echo [WARN] update_csv.py sau update_externe.py a intampinat erori - offline? Continui cu istoricul existent.
)
del "%UPDATE_LOG%" >nul 2>&1

REM Auto-commit + push extrageri noi din _ISTORIC pe GitHub (best-effort).
REM Detectia Git este centralizata in helper, inclusiv cand lipseste din PATH.
call :push_istoric
echo/

REM Muta cache-ul WF legacy din OneDrive in D:\_BUILD\_LOTO\.wf_cache, apoi
REM curata doar versiunile stale. NU clear_walk_forward_cache: pastreaza versiunea curenta.
echo [2c/4] Migrare si curatare cache walk-forward...
"%VENV_PY%" -c "import sys; sys.path.insert(0, '.'); from loto_enterprise.core.walk_forward_adapter import migrate_legacy_wf_cache, purge_stale_wf_cache, CACHE_DIR, CACHE_VERSION; m=migrate_legacy_wf_cache(); r=purge_stale_wf_cache(dry_run=False); print('  Director:', CACHE_DIR); print('  CACHE_VERSION curenta:', CACHE_VERSION); print('  Mutate din OneDrive:', m.get('moved', 0), 'sarite:', m.get('skipped', 0), 'erori:', len(m.get('errors', []))); print('  Fisiere stale gasite:', r.get('n_files', 0), '('+str(r.get('mb', 0))+' MB)'); print('  Sterse efectiv:', r.get('n_deleted', 0))" 2>nul
if errorlevel 1 (
    echo   [WARN] Purge cache WF esuat - continui, import/disk?
)
echo/

echo [2d/4] Stergere fisiere reziduale care nu mai sunt necesare...
REM Allow-list explicita in cleanup_residual.py; nu atinge fisiere urmarite de git. Mereu exit 0.
"%VENV_PY%" "%PROJECT_DIR%cleanup_residual.py"
echo/

echo [3/4] Verificare freshness best_methods.json...
"%VENV_PY%" -c "import sys; sys.path.insert(0, '.'); from loto_enterprise.benchmark.freshness import check_freshness, aggregate_recommendation; r = check_freshness(); print('Overall recommendation:', aggregate_recommendation(r)); [print(f'  {gk}: {rep.status} (delta {rep.row_delta_pct:.1f}%%)') for gk, rep in r.items()]" 2>nul
if errorlevel 1 (
    echo [WARN] Freshness check esuat - probabil benchmark nu a rulat inca.
    echo        Ruleaza: %VENV_PY% bench_all_methods.py
    echo/
)

echo/
echo [4/4] Curatare finala ghost-uri si recomandari
timeout /t 2 /nobreak >nul
call :CleanGhosts
echo/

echo ------------------------------------------------------------
echo  Python: ACTUALIZARI.bat instaleaza/migreaza automat la ultimul 3.15.x stabil
echo    prin winget sau installer python.org. Daca instalarea auto esueaza, ia-l de la
echo    https://www.python.org/downloads/  - bifeaza Add to PATH - si reruleaza.
echo/
echo  Daca freshness recomanda re-bench:
echo    Re-Bench Full: din UI - butonul portocaliu - sau %VENV_PY% bench_all_methods.py
echo  Pentru a porni aplicatia:  START_8000.bat
echo ------------------------------------------------------------
echo/
pause
endlocal
exit /b 0


:fatal_setup
echo/
echo [EROARE] Actualizarea mediului s-a oprit. Corecteaza eroarea de mai sus si reruleaza ACTUALIZARI.bat.
pause
endlocal
exit /b 1


:push_istoric
powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%scripts\launcher_git.ps1" -Mode PushHistory -ProjectDir "%PROJECT_DIR%." -PythonExe "%VENV_PY%"
goto :eof


:CleanGhosts
set GHOSTS=0
if exist "%SITE_PACKAGES%" (
    for /d %%G in ("%SITE_PACKAGES%\~*") do (
        rmdir /s /q "%%G" 2>nul
        if not exist "%%G" (
            echo   Sters ghost: %%~nxG
            set /a GHOSTS+=1
        )
    )
)
if !GHOSTS! EQU 0 (
    echo   [OK] Fara ghost-uri pip.
) else (
    echo   [OK] Sterse !GHOSTS! ghost-uri pip.
)
exit /b 0


:check_integrity
REM Integritate venv: Python ruleaza? dependinte coerente (pip check)? librariile
REM critice se importa (prinde coruptie binara .dll/.pyd de la sync OneDrive)?
"%VENV_PY%" -c "import sys; print('  Python venv:', sys.version.split()[0])" 2>nul
if errorlevel 1 (
    echo   [EROARE] Python din venv NU ruleaza - corupt/incomplet.
    echo            Sterge venv-ul si reruleaza ACTUALIZARI.bat: rmdir /s /q "%VENV_DIR%"
    goto :eof
)
echo   - pip check - dependinte lipsa/incompatibile = install corupt...
"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo   [ATENTIE] pip check a gasit probleme - le repara pasii [1b]+ reinstall.
) else (
    echo   [OK] Dependinte coerente.
)
echo   - smoke test import librarii critice - CPU...
"%VENV_PY%" -c "import numpy,pandas,scipy,nicegui" 2>nul
if errorlevel 1 (
    echo   [ATENTIE] O librarie critica NU se importa - posibil corupta OneDrive
    echo            SAU prima instalare - normal, se instaleaza la pasii [1b]+.
    echo            Daca persista dupa install: %VENV_PY% -m pip install --force-reinstall ^<pachet^>
) else (
    echo   [OK] Librarii critice importate curat - numpy/pandas/scipy/nicegui.
)
goto :eof


:ensure_latest_python315
REM ============================================================
REM Instaleaza/actualizeaza AUTOMAT la ultimul patch stabil Python 3.15.x.
REM  1. python.org/ftp + installer-ul final existent stabilesc patch-ul curent.
REM     Directoarele numai cu alpha/beta/rc nu sunt versiuni stabile.
REM  2. winget instaleaza/actualizeaza pachetul cand este disponibil.
REM  3. Daca winget lipseste sau nu gestioneaza instalarea existenta, descarcam
REM     dinamic installer-ul oficial al versiunii detectate.
REM Offline: pastreaza runtime-ul existent; o instalare noua necesita retea.
REM La final seteaza SYS_VER pentru fluxul principal.
REM ============================================================
echo/
call :detect_python315
set "PY_LATEST="
set "PY_VER_FILE=%TEMP%\loto-python-3.15-%RANDOM%-%RANDOM%.version"
del "%PY_VER_FILE%" >nul 2>&1

echo   [PYTHON] Verific ultimul patch stabil 3.15.x pe python.org...
REM Fiecare segment de mai jos e un string dublu-cotat AUTONOM (se deschide
REM si se inchide pe acelasi rand) - caret-ul NU e caracter de escape in
REM interiorul ghilimelelor, deci un "^|" acolo ajunge LITERAL "^|" la
REM PowerShell (eroare de parsare, silentioasa din cauza >nul 2>&1) - pipe-urile
REM raman simple "|", fara caret, exact fiindca sunt deja protejate de ghilimele.
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$r=Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/' -UseBasicParsing -TimeoutSec 30;" ^
  "$versions=[regex]::Matches($r.Content,'(?:[^0-9.]|^)(3\.15\.\d+)/') | ForEach-Object {$_.Groups[1].Value} | Sort-Object {[version]$_} -Descending -Unique;" ^
  "$v=$null; foreach($candidate in $versions){try{Invoke-WebRequest -Uri ('https://www.python.org/ftp/python/'+$candidate+'/python-'+$candidate+'-amd64.exe') -Method Head -UseBasicParsing -TimeoutSec 30 | Out-Null; $v=$candidate; break}catch{}};" ^
  "if(-not $v){throw 'Nu am gasit un installer stabil 3.15.x'};" ^
  "Set-Content -LiteralPath '%PY_VER_FILE%' -Value $v -NoNewline -Encoding ascii" >nul 2>&1
if exist "%PY_VER_FILE%" set /p PY_LATEST=<"%PY_VER_FILE%"
del "%PY_VER_FILE%" >nul 2>&1

if not "!PY_LATEST!"=="" (
    echo   [PYTHON] Sistem: !SYS_VER! ^| online: !PY_LATEST!
    call :python315_current_enough
    if not errorlevel 1 (
        echo   [OK] Python !SYS_VER! este cel putin patch-ul stabil publicat.
        goto :eof
    )
) else (
    echo   [ATENTIE] Nu pot determina versiunea online. Incerc winget.
)

REM Oprim doar procesele venv-ului proiectului inainte de upgrade-ul runtime.
powershell -NoProfile -Command "$venv='%VENV_DIR%'; Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='pythonw.exe'\" | Where-Object { $_.ExecutablePath -and ([IO.Path]::GetDirectoryName($_.ExecutablePath) -eq (Join-Path $venv 'Scripts')) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
timeout /t 2 /nobreak >nul

where winget >nul 2>&1
if errorlevel 1 goto :ep_download_latest
if "!SYS_VER!"=="" (
    echo   [PYTHON] winget install Python.Python.3.15...
    winget install -e --id Python.Python.3.15 --source winget --silent --accept-package-agreements --accept-source-agreements
) else (
    echo   [PYTHON] winget upgrade Python.Python.3.15...
    winget upgrade -e --id Python.Python.3.15 --source winget --silent --accept-package-agreements --accept-source-agreements
)
call :detect_python315
if "!PY_LATEST!"=="" (
    if not "!SYS_VER!"=="" (
        echo   [OK] Python disponibil dupa winget: !SYS_VER!
        goto :eof
    )
    goto :ep_download_latest
)
call :python315_current_enough
if not errorlevel 1 (
    echo   [OK] Python actualizat prin winget: !SYS_VER!
    goto :eof
)

:ep_download_latest
if "!PY_LATEST!"=="" (
    if not "!SYS_VER!"=="" (
        echo   [ATENTIE] Raman pe Python !SYS_VER! - versiunea online nu poate fi verificata.
        goto :eof
    )
    echo   [EROARE] Fara winget si fara versiune online; Python 3.15 nu poate fi instalat.
    goto :eof
)
set "PY_URL=https://www.python.org/ftp/python/!PY_LATEST!/python-!PY_LATEST!-amd64.exe"
set "PY_EXE=%TEMP%\loto-python-!PY_LATEST!-%RANDOM%-%RANDOM%-amd64.exe"
echo   [PYTHON] Descarc installer-ul oficial !PY_LATEST!...
del "!PY_EXE!" >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-WebRequest -Uri '!PY_URL!' -OutFile '!PY_EXE!' -UseBasicParsing } catch { exit 1 }"
if errorlevel 1 (
    echo   [EROARE] Descarcare installer esuata - verifica conexiunea.
    goto :ep_verify_latest
)
if not exist "!PY_EXE!" (
    echo   [EROARE] Installer-ul descarcat lipseste.
    goto :ep_verify_latest
)
echo   [PYTHON] Verific semnatura digitala a installer-ului...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=Get-AuthenticodeSignature -LiteralPath '!PY_EXE!'; if($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch 'Python Software Foundation'){exit 1}"
if errorlevel 1 (
    echo   [EROARE] Semnatura installer-ului Python nu este valida.
    del "!PY_EXE!" >nul 2>&1
    goto :ep_verify_latest
)
echo   [PYTHON] Instalare silentioasa !PY_LATEST! - user-scope + py launcher...
"!PY_EXE!" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0 SimpleInstall=1
set "PY_INSTALL_RC=!ERRORLEVEL!"
del "!PY_EXE!" >nul 2>&1
if not "!PY_INSTALL_RC!"=="0" if not "!PY_INSTALL_RC!"=="3010" (
    echo   [EROARE] Installer-ul Python a esuat cu RC=!PY_INSTALL_RC!.
    goto :ep_verify_latest
)

:ep_verify_latest
call :detect_python315
if "!SYS_VER!"=="" (
    echo   [EROARE] Python 3.15 este indisponibil dupa instalare.
) else if not "!SYS_VER!"=="!PY_LATEST!" (
    echo   [ATENTIE] Python detectat !SYS_VER!, dar online este !PY_LATEST!.
    echo              Inchide/redeschide terminalul si reruleaza ACTUALIZARI.bat.
) else (
    echo   [OK] Python instalat/actualizat: !SYS_VER!
)
goto :eof



:detect_python315
set "PY315_EXE="
set "SYS_VER="
for /f "tokens=1,2 delims=|" %%P in ('powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%scripts\find_python315.ps1" 2^>nul') do (
    set "PY315_EXE=%%P"
    set "SYS_VER=%%Q"
)
goto :eof


:python315_current_enough
REM Nu retrogradeaza un patch stabil instalat daca sursa online ramane in urma.
powershell -NoProfile -ExecutionPolicy Bypass -Command "if ('%SYS_VER%' -and '%PY_LATEST%' -and [version]'%SYS_VER%' -ge [version]'%PY_LATEST%') { exit 0 }; exit 1"
exit /b %ERRORLEVEL%
