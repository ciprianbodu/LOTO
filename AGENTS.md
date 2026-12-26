# AGENTS.md - ghid operational si roadmap

## 1. Scop

Aplicatia optimizeaza pool-uri si sisteme de acoperire pentru Loto 6/49, Loto
5/40 si Joker. Fluxul este exclusiv CPU:

1. valideaza istoricul;
2. compara metode de scoring prin walk-forward;
3. alege un scorer sau ensemble pentru fiecare joc si dimensiune de pool;
4. genereaza pool-ul prin top-N canonic pe toate numerele urnei (§6);
5. transforma pool-ul in bilete prin covering design;
6. raporteaza separat hiturile de pool, hiturile pe bilet, acoperirea si costul.

Aplicatia nu prezice extrageri si nu poate garanta mai multe castiguri. Pentru un
pool aleator de aceeasi marime, probabilitatea de a contine cel putin trei numere
depinde de geometria jocului si de marimea pool-ului. Scoring-ul este evaluat ca
ipoteza empirica; wheeling-ul optimizeaza acoperirea numerelor deja selectate.

## 2. Starea curenta

### Interfața și benchmarkul general

Interfața necesită NiceGUI 4.2.0 sau ulterior. Această versiune folosește
`meteorjson` în locul bibliotecii vulnerabile `orjson`
([GHSA-v8r2-w4jh-4x2g](https://github.com/zauberzeug/nicegui/security/advisories/GHSA-v8r2-w4jh-4x2g)).
`ACTUALIZARI.bat` elimină dependența rămasă în mediul virtual după upgrade.
Verificarea importurilor și pornirea directă a aplicației controlează versiunea.

Benchmarkul complet pentru registrul actual cuprinde 13 jocuri și 14 serii.
Catalogul oferă nouă metode pentru cele patru serii românești și cinci
pentru fiecare serie externă, inclusiv martorii `random` și `frequency`.
Cu ferestrele 10%, 30%, 70%, 100%, recalculare înaintea fiecărei extrageri
și control pe istoricul amestecat, rezultă 688 de evaluări. Re-Bench LR
pentru biletele românești se execută separat, cu bugetul și opțiunile din UI.

### Verificarea schemelor LR și a tiparelor la 16.12.2026

În modul fix se păstrează decizia luată înainte de prima zi de test.
`low_confidence` indică o metodă evaluată care nu a trecut pragul de
consistență. `fallback` indică folosirea unei metode de rezervă sau
pierderea unui membru al ansamblului. Verifică separat urna principală,
bila Joker și referința directă folosită pentru excluderi în modul invers.
La 5/40 se păstrează prețul cel mai apropiat, inclusiv peste suma
introdusă. La distanțe egale se preferă prețul mai mic.

Raportul `_TESTE/Scheme_LR_2026-12-16/Raport.md` compară cele 33 de
coduri, cele opt opțiuni pentru fiecare preț și validarea configurației Auto.
Pentru repetare, folosește un director separat în afara proiectului pentru
fiecare comandă, în locul valorii OUT.

```text
python scripts/analysis/lr_catalog_benchmark.py --output OUT --parity
python scripts/analysis/lr_catalog_options.py --output OUT --parity
python scripts/analysis/lr_paid_coverage_2026_12_16.py --output OUT
python -m scripts.analysis.lr_pattern_study --out OUT
```

Re-Bench general verifică separat modelul probabilistic în ultimele 10%
din fiecare serie, cu zile întregi. În interfață, secțiunea de validare
cronologică afișează scorurile și estimările experimentale. La înlocuirea
istoricului, regenerează raportul pentru a păstra aceeași amprentă a datelor.

În Auto LR, selecția celor opt configurații rămâne primul pas. Pentru
următorul bilet, modelul probabilistic direct, cu istoricul integral anterior
fiecărei zile, înlocuiește configurația câștigătoare dacă obține strict mai
multe extrageri cu 4+ pe aceeași variantă plătită. Se compară aceleași
extrageri din fereastra cerută, aceleași coduri, același preț și același număr
de variante. O zi cu două trageri folosește un singur clasament. La egalitate
se păstrează selecția inițială. Scorul Brier și pragul statistic nu blochează
alegerea. Perioada folosită pentru departajare este istoric de selecție.
Pentru 6/49 pe 12 variante simple, modelul concurează cu perechile în
fereastra proprie de 30% din zile. Modul manual rămâne separat.

### 6/49 în Auto, când referința este codul 48

Dacă suma introdusă acoperă 12 variante simple și taxele celor patru
bilete, Auto compară exact pragurile 3+, 4+, 5+ și 6/6 cu cele 12
variante din codul 48. Alege repartizarea simplă numai dacă pragul 4+
crește și toate celelalte sunt cel puțin egale. La tariful curent, suma
este 98 lei cu taxe. Modul manual păstrează schema LR unică.

La „Generează recomandarea” pentru 6/49, această strategie se validează
direct. La Re-Bench explicit sau la selecția tuturor jocurilor se evaluează
și codul de referință. Biletele simple au propria simulare zilnică, inclusiv
la salvarea în registrul prospectiv. Zona simplă are șase numere și niciun
cod de schemă redusă. Registrul evaluează variantele efective la extragere.

Scorul unui număr este frecvența celei mai frecvente perechi din care
face parte. Se aplică departajarea canonică. Primele 23 de numere apar pe
câte două variante, celelalte 26 pe câte una. Zonele unui bilet sunt
disjuncte. Două variante de pe bilete diferite au cel mult un număr comun.
Limita de două consecutive se aplică separat pe fiecare variantă simplă.

Simularea compară frecvențele multiscală și perechile pe codul 48, apoi
perechile pe cele patru bilete. Rezervă ultimele 30% din zile, actualizează
clasamentul înainte de fiecare zi și folosește aceeași selecție la toate
extragerile zilei. Fereastra de istoric respectă procentul ales și include
integral ziua de la limită. Creșterea acoperirii rezultă din geometria
variantelor. Avantajul predictiv al perechilor rămâne neconfirmat.

Simularea calculează o singură dată frecvențele zilnice și refolosește
clasamentul perechilor pentru cele două repartizări din aceeași zi. La data
evaluată, calculul scorului folosește numai zilele anterioare din fereastra aleasă.

Testele dedicate sunt în `tests/test_{diverse_649,pair_rank_649,diverse_forecast_649}.py`.
Verificarea acoperirii enumeră toate cele 13.983.816 extrageri posibile.

### Scheme reduse LR

Validarea zilnică fără Fixed Share reutilizează planul de buget, cu o copie
separată pentru fiecare zi. Verifică amprenta catalogului la început și la
sfârșit, iar între zile controlează tarifele și reviziile observate de alte
calcule. Dacă acestea se schimbă, validarea cere reluarea rulării.

În Auto, generatorul LR încearcă mai întâi să folosească zonele libere.
Apoi compară și alte combinații de coduri întregi pe același număr de
bilete fizice, inclusiv atunci când toate zonele sunt ocupate. La fiecare
pas păstrează prețul cu taxe și numărul de variante distincte. Distribuie
pozițiile cât mai uniform între zone și limitează suprapunerile dintre
perechile de zone. O poziție poate aparține și la trei sau mai multe zone.

A doua etapă cere o creștere strictă atât la 4+ pe aceeași variantă, cât
și la obiectivul ales, față de rezultatul primei etape. Verifică prin
numărare exactă toate pragurile de la 3 până la mărimea variantei, precum
și orice premiu și exact 2+J la Joker. Dacă vreunul scade, păstrează
soluția anterioară. Un pool mai larg poate schimba garanția condiționată.
Alegerea manuală păstrează codul unic.

[Verificarea pe variantele plătite](scripts/analysis/lr_same_cost_hits_2026_12_13.py)
acceptă `--rebalance --through 2026-12-06` pentru cele 31 de configurații
4+ îmbunătățite față de `a0f2e04`. Se rulează același script din ambele
copii, cu directoare de lucru și cache-uri separate, apoi `--compare` pe
cele două fișiere JSONL. Opțiunea `--window 600` repetă comparația pe
ultimele 600 de extrageri. Istoricul intervine doar la verificarea
rezultatelor acestei căutări, după alegerea pozițiilor.

[Acoperire, costuri și comparații istorice](scripts/analysis/lr_same_cost_hits_2026_12_13.md)

Din 26.11.2026, generatorul pe buget și validarea folosesc rafinarea pozițiilor în scheme LR întregi. La cost egal, verificarea din bilete a confirmat un câștig combinatoric în 8/42 de cazuri din grilă și 7/24 din generator. La Joker, numărul bilelor eligibile și atribuirea lor fiecărei zone fac parte din geometria certificatului. [Rezultate și comenzi de reproducere](scripts/analysis/lr_acoperire_certificata_2026_11_26.md)

Registrul prospectiv păstrează observațiile sursei, inclusiv reconfirmările. O observație întârziată nu poate înlocui ultima confirmare acceptată. Când sursa revine la o combinație mai veche, registrul verifică ediția oficială sau consemnează conflictul pentru audit. Fiecare predicție are cel mult o evaluare activă pentru aceeași tragere.

Dacă rafinarea LR se întrerupe, biletele de rezervă pot fi afișate cu mențiunea „provizoriu”. La cererea următoare, selecția se reface pe rețetele validate. O căutare ajunsă la termen cu o soluție verificată rămâne utilizabilă. Regula privește și comparația bazelor, profilurile Re-Bench și pregătirea experților Fixed Share.

Catalogul de bază este comun tuturor jocurilor și include trei metode:
frecvențe pe ferestre (`compact_multiscale_shrink`), tranziții între zile
(`compact_transition_prior`) și intervale de reapariție (`compact_renewal_hazard`).
Din 21.11.2026, catalogul `compact-v2` adaugă `markov_lag2` pe toate cele patru
fluxuri ale Loteriei Române. Formula reproduce metoda anterioară pe același
prefix de extrageri, iar Re-Bench și selectorul dinamic LR o evaluează în
același clasament cu celelalte metode. Joker Urna 2 folosește selecția top-1
din Re-Bench. `frequency` servește și ca rezervă. `random` este martorul.
[Validarea catalogului compact inițial](scripts/analysis/compact_catalog_2026_11_20.md)

Snapshot istoric verificat la 2026-09-15:

- branch de productie: `main`;
- UI: NiceGUI, `app_nicegui.py` + `ui_runtime.py` / `ui_results.py` / `ui_bench.py` / `ui_hits.py`, port 8000;
- runtime tinta: ultimul Python 3.15.x stabil;
- venv: `D:\_BUILD\_LOTO\.venv`, in afara OneDrive;
- runtime scris frecvent: `D:\_BUILD\_LOTO` (`.wf_cache`, `loto.log`,
  `bench_full.log`, `startup_8000.log`), cu override prin `LOTO_RUNTIME_DIR` si
  `LOTO_WF_CACHE_DIR`;
- registry: 52 de intrari in `METHODS` = `random` (martor structural, interzis
  in productie) + `frequency` (fallback determinist) + 50 de metode noi
  (14.09.2026), grupate in patru module cu utilitare comune in `methods_common`:
  `methods_recency` (16), `methods_relational` (10), `methods_learning` (4),
  `methods_wave2` (20). Cele ~183 de metode vechi (clasice/ml/coverage/graph/
  revived/search_649/top649/math_extra) au fost sterse, impreuna cu mecanismul
  de tombstone (`disabled_methods.json`, `disabled.py`, `prune_methods.py`);
  `METHOD_ALIASES` pastreaza redenumirea `alternating_parity` -> `season_period2`. `neighbor_adjacent` (vecinii numerici ±1/±2 ai
  ultimei extrageri), `repeat_last_draw` (naive last), `rwr_last_draw` (RWR
  semanat din ultima extragere, prefix last-draw) si `haar_multiscale` (pe
  Urna 2 top-1 ≡ repeat) raman in METHODS ca martori de bench — top-K e o
  clasa geometrica, nu un ranking (audit 2026-09-15 / 2026-09-16); din
  2026-10-31 NU mai sunt excluse din productie (liste goale, vezi mai jos);
- curare reversibila: toate cele 50 + `frequency` in `active` si in `per_game`
  pe fiecare joc, fara preselectie pe istoric; Re-Bench ruleaza matricea completa
  (52 pe fiecare joc, cu `random` adaugat de runner);
- `EXCLUDED_FROM_PRODUCTION` si `EXCLUDED_FROM_SINGLE_PICK` sunt **GOALE din
  2026-10-31**, la cererea explicita a utilizatorului („nu mai excluzi nimic”):
  nicio metoda din registry nu mai e interzisa in productie, pe niciun joc —
  inclusiv `random` si filtrele last-draw. Istoric, aici erau `random`,
  `neighbor_adjacent`, `repeat_last_draw`, `rwr_last_draw`, `haar_multiscale`,
  `interval_extrema_k16`, iar pe Urna 2 `markov_self_state` + `vlmm_self_k3`.
  Avertismente pastrate: `random` ca scorer = pool NEDETERMINIST (seed-ul se
  schimba cu fiecare extragere noua); filtrele last-draw au top-K clasa
  geometrica; pe Urna 2 cele patru metode „bila precedenta” au share 0,71–1,00
  pe extrageri uniforme (masurat 2026-10-31). `random` ramane REFERINTA de
  sanity in bench (ferestre comune + poarta de consistenta). Vezi addendumul
  „Golirea listelor de excludere — 2026-10-31” la „Interval adaptiv
  experimental”. Vechile filtre de clasa (parity_balance, prime_bias,
  649_decade_hot etc.) nu mai exista ca metode. Un nume NECUNOSCUT din
  `best_methods.json` cade determinist pe `frequency` (`_sanitize_production_name`);
- covering designs locale: 55 covere clasice `C_v_pick_t.txt` (pool 6..16,
  plus `C_17..19_5_4` = LR Cod 46-48 pentru Loto 5/40) si 99 lotto designs
  `L_v_pick_p_t.txt` (pool 6..16, pick 5 si 6), toate validate la 100% la
  ultimul audit; separat, cele 33 de scheme reduse oficiale LR
  (`covering_designs/lr/`, §6), candidate certificate in motor la plafonul egal
  cu marimea lor (§7);
- cache benchmark: `v23` (DMD cu subspatiile singulare la egalitate, 2026-10-18; v22 `rank_ensemble_core` cu rang mediu la egalitate; v21 Loto 5/40 citeste toate cele 6 numere extrase);
- cache walk-forward: `v31` (sufixele `rc`, `rl`, `lc1`, `lg1` din 2026-10-16 si `bf1`, `bc1`, `tg1` din 2026-10-08, fara bump, §8; rang mediu in `rank_ensemble_core`, ordinea scorului la factorul 0 al penalizarii, semnatura designurilor fara cale absoluta; v30 swap-uri cu dominanta exacta a profilului de hituri, sufix `|hp1`; v29 optimizarea 5+ a coverelor complete de 4; v28 candidati hitcover si validare stricta Joker; v27 corecteaza cele 6 numere extrase la 5/40);
- Loto 5/40 = 6 numere extrase din 40, bilet de 5. Istoricul scorerilor,
  hiturile de bench/WF/UI si baseline-ul random folosesc n1..n6 (`draw_n = 6`);
  biletul, garantia, sistemul complet, costul si pool-ul de baza (k5) folosesc
  `pick_n`/`play_n = 5`. Categoria I (5 din primele 5 extrase) nu este modelata
  separat. `folds.csv` scris inainte de v21 are randuri 5/40 pe n1..n5 si este
  marcat `stale` de `check_freshness` pana la Re-Bench;
- cache rezultat worker: `v23` (limitele zilelor pentru interval_extrema_k16; v22 factorul 0 al penalizarii recente pune numerele penalizate sub toate cele nepenalizate, si sub cele cu scor 0, 2026-10-22; v21 schemele LR adoptate certificat la plafonul egal cu marimea lor si coverul garantiei mai mici completat pana la plafon, 2026-10-20; v20 DMD cu subspatiile singulare la egalitate; v19 `hit_forecast` cu pool-ul minim, 2026-10-17; v18 garantia egala cu biletul cu plafon, designurile cu buget pe garantia mai mica, ramura lotto cu universul jocului, 2026-10-16; v17 coverele complete rafinate; v16 covere complete La Jolla mai mici si rafinarea designurilor cu buget, 2026-10-15; v15 designurile cu buget precalculate peste 64 de bilete, §7; v14 recoacerea pe sansa exacta la 1..64 de bilete; v13 bugetul care cuprinde designul complet, cautarea exacta peste 64 de bilete, greedy-ul care domina designul la egalitate; v12 aceleasi schimbari de pool si auditul rezervei `frequency`; v11 swap-uri cu dominanta exacta a profilului; v10 optimizarea 5+ a coverelor complete de 4; v9 candidati hitcover; v8 activeaza hitcover implicit la buget pozitiv, v7 corecteaza auditul Joker al numerelor nejucate, v6 aduce identitatea jocului);
- teste: 89 fisiere `test_*.py`, 1977 de teste (renumarat la 2026-10-02). Pe
  Python 3.14.7, Linux cu `pwsh` (`LOTO_PWSH`): 1952 trec, 25 sarite (integrarea
  reala a lansatorului, numai pe Windows), 0 esecuri. Pe Windows, cele 15 teste
  `test_launcher_ensure_git.py` sunt sarite (git-ul simulat e script shell). In
  containerele de audit, `uv` mai vechi de 0.9 stie doar 3.14.0rc2, pe care
  pydantic pica la importul `nicegui` (`prefer_fwd_module` lipseste din
  `typing._eval_type`); un `uv` recent instaleaza 3.14.7. Cele doua
  esecuri raportate anterior ca PRE-EXISTENTE in
  `test_wf_generation_settings` erau un defect al TESTULUI, nu al motorului — vezi
  §Audit global 2026-09-15.

Nu copia aceste numere in cod. Renumara inainte de a le cita:

```powershell
python -c "from loto_enterprise.benchmark.methods import METHODS; print(len(METHODS))"
python -c "from loto_enterprise.benchmark.curated import load_curated,load_per_game; print(len(load_curated()), {k:len(v) for k,v in load_per_game().items()})"
```

### Audit cod și scheme reduse — 2026-11-13

- Mesajul deciziei pe țintă diferită descrie rezerva `frequency` pentru
  poolurile afectate de trecerea la 5+/6+, conform `method_selector`.
- Costul jocurilor străine și poolul efectiv din raport preferă numerele
  distincte din `hard_core`, inclusiv la rezultate vechi cu `pool_size` cerut.
- `PoolPrizeBinding` refolosește estimările LR numai când contextul istoric
  și snapshotul oficial sunt identice. Benchmark local: 300 rânduri Cod 48,
  zece actualizări asincrone, 1,079 s → 0,043 s; sumele sunt identice.
- Audit exhaustiv: 277 fișiere / 519 designuri, 33 indici LR, 53.557
  comparații exacte, diferență zero. Oracolul premiilor: 829.050 variante,
  zero diferențe. Worker real 13 jocuri și UI HTTP 200, izolate.
- Generatorul păstrează certificarea pragurilor 3+ și mai sus; ținta
  principală de evaluare rămâne 5+ în pool, distinctă de garanția wheel-ului.
  Interfața explică faptul că la Joker acest criteriu poate reduce șansa
  categoriei cu două numere și Joker pe bugete mici. Nu se modifică schemele,
  scorerii, deciziile sau istoricele de producție. Extinderea locală pentru
  5+ nu a fost adoptată: o schimbare aparent mai bună a redus șansa finală.
- Raport: `scripts/analysis/code_audit_reduced_schemes_2026-11-13.md`.
  Regresiile noi și corecția fixture-ului porții rămân locale în `_TESTE/`.
- Validare finală pe Python 3.15.2: toate cele 214 fișiere locale, 7.170
  teste trecute, 25 omise, zero eșecuri. SHA-256 confirmă cele 16 fișiere
  protejate ale stației neschimbate; portul 8000 nu a fost repornit.

### Minimul UI al pool-ului = cel mai mic cod LR — 2026-11-11

- La cererea utilizatorului, „2. Setări algoritm" nu mai acceptă pool-uri sub
  cel mai mic cod LR oficial al jocului: **9 la 6/49** (Cod 48, 12 variante),
  **7 la 5/40** (Cod 15, 9 variante), **7 la Joker** (Cod 45, 5 variante)
  — sursă: `covering_designs/lr/index_oficial.json`.
- `Lottery.min_pool` (registry, lângă `max_pool`) poartă regula; widgeturile
  `ui.number` folosesc `min=min_pool` și eticheta „(9–49 numere)" etc.;
  `ui_runtime._pool_size_for` plafonează acum la `min_pool..max_pool` —
  valorile sub minim (inclusiv cele tranzitorii de la tastare, 0/1) urcă la
  minimul jocului. Jocurile altor țări rămân la 6..16.
- Motorul, workerul și bench-ul NU se schimbă: pool-urile mici de referință
  (6..8) rămân evaluabile programatic (`worker._task_norm` acceptă 6), doar
  calea UI nu le mai oferă. Implicitele 16/19/15 și resetul de la pornire
  sunt neschimbate; nu e nevoie de migrarea setărilor salvate.
- Verificare: teste locale noi/actualizate în `_TESTE/test_full_pool_settings.py`
  (min_pool vs catalogul LR, clamp sub minim, worker neschimbat) și
  `_TESTE/test_base_threshold.py` (tabelele de bază pornesc de la minimul LR);
  330 de teste țintă verzi pe cele două fișiere + regresia UI/worker/setări.

### Poarta preînregistrată weibull_k0.85 (garanție 6) — 2026-11-09

- La 21.11.2026, panoul și evaluarea automată la deschiderea aplicației au
  fost retrase din NiceGUI. Protocolul se poate evalua separat prin script.
- La cererea utilizatorului, candidatul direcțional din ecranul valului 4
  (`weibull_k0.85`, 19 vs 8,0 așteptate la 6/49 pool 16 ținta 5+, dar fără
  Holm) primește o POARTĂ PREÎNREGISTRATĂ pe extrageri viitoare:
  `scripts/analysis/preregister_weibull_k085_gate_2026_11_09.py` + raportul
  `preregister_weibull_k085_gate_2026-11-09.md`. Protocolul este înghețat prin
  commit; numără strict extragerile cu data > 2026-11-09 (prima eligibilă:
  joi 2026-11-12).
- Regula fixă: traiectorie Weibull κ=0,85 cauzală pe zi, pool top-16 canonic,
  garanție 6 = sistem complet C(16,6)=8008 variante (6 în pool ⇒ exact o
  variantă cu 6, garantat combinatorial); distribuția variantelor exactă prin
  C(h,j)·C(16−h,6−j); cost 64064 lei/extragere cumulat. Premiile în bani nu
  sunt preînregistrate.
- Poarta: H0 uniform (p0 5+ = 0,0108805779), orizont 104 extrageri, succes =
  ≥5 evenimente 5+ (P=0,00576 ≤ α=0,01). Putere onestă: 0,134 la rata din
  screening (2,59%), 0,403 la 4%. Ținte secundare descriptive: 4+, 6, media,
  distribuția variantelor.
- Starea se acumulează LOCAL în `RUNTIME_ROOT/gate_weibull_k085_2026_11_09_state.json`
  (nu în Git); `update` este idempotent. La înregistrare: 0/104 extrageri,
  386 teste locale verzi (combinatorică garanție 6, prag, cauzalitate,
  idempotență). Registry (55) și deciziile de producție neschimbate — poarta
  nu promovează nimic; deschiderea ei ar fi doar începutul unei confirmări.

### Ecranul valului 4 — 356 de metode × tipare 5+ — 2026-11-09

- La cererea utilizatorului („sute de metode avansate de statistică și
  probabilități, tipare de predicție pentru +5, începând cu pool 6"), studiu
  offline nou, separat de registry: `scripts/analysis/methods_wave4_bank_2026_11_09.py`
  (356 de predictori — Dirichlet/Beta-Bernoulli/EWMA/Holt/Weibull/Markov/
  Hawkes/BOCPD/Fourier/faze/CUSUM/KDE/entropie/logistic online/Hedge + mixturi
  liniare, geometrice, triple, agregatori de rang; semnalele de bază memoizate
  per istorie) și `scripts/analysis/wave4_pattern_screen_2026_11_09.py`
  (protocol fixat a priori în docstring: cauzalitate pe zi, warmup 200,
  confirmare = ultimele 30%, binom exact vs hipergeometric + z pe medie,
  Holm per celulă, două controale shuffle cu semințe fixe).
- Putere a priori: 6/49 pool 6, ținta 5+ are baseline 1,85e-5/extragere ⇒
  0,014 evenimente așteptate în fereastra de confirmare — NEVALIDABIL empiric;
  ecranul raportează acolo 3+/4+/media hiturilor. Pool 16, ținta 5+ cere ≥22
  evenimente pentru Holm (baseline 1,09%).
- Rezultat (`wave4_pattern_screen_2026_11_09_results.json`, ~8,5 min, 9
  istorii × 356 metode): real = 1 semnificație Holm în 72 de celule (Joker
  pool 10 ținta 3+, p=1,01e-4, NU se replica pe fereastra completă);
  controalele shuffle = 2 semnificații în 144 de celule — podea de zgomot
  identică. Holm global (prag 1,95e-6): nimic. Celulele 5+: 6/49 k16 max 19
  vs 8,0 așteptate (`weibull_k0.85`, p=5,8e-4, sub pragul Holm 1,4e-4);
  5/40 k19 max 41 vs 33,9 (p=0,12); Joker k15 max 6 vs 1,49 (p=4,3e-3).
  Concluzie: nicio metodă nu depășește baseline-ul după corecție; consistent
  cu studiile 2026-11-04/05.
- Registry (55), deciziile de producție (16/15/19) și schemele rămân
  NESCHIMBATE: promovarea din ecran este interzisă (ar cere Re-Bench oficial
  și decizia separată a utilizatorului). Testele ecranului sunt locale în
  `_TESTE/test_wave4_bank.py` (380 teste: shape/rânduri=1, cauzalitate prin
  invarianță la prefix, determinism, echivalență resolver) — nu intră în Git.
- Raport: `scripts/analysis/wave4_pattern_screen_2026-11-09.md`.

### Valul methods_bayes și Re-Bench 2026-11-08

- Registry: 55 de metode (`methods_bayes.py`, al treilea val):
  `bayes_dirichlet_forget` (Dirichlet-multinomial online, uitare λ=0.997,
  prior Jeffreys) și `hedge_experts_mixture` (Hedge η=1 pe log-loss peste 6
  experți online). Deterministe, cauzale; ipoteze de bench, nu promovate.
  `curated_methods.json`: `active` 55; `per_game` 54/53/53/49.
- Re-Bench complet 2026-11-08 (ținta 5, percentile 10/30/60/100, block 1,
  fără control amestecat; ~2,5 min prin cache-ul WF v31): decizia oficială
  cu poartă Holm a ales `hedge_experts_mixture` pe joker_urna1 k12/k17/k18.
  Câștigătorii de producție rămân cei dinainte pe restul poolurilor
  (6/49 k16 `drift_linear`, 5/40 k19 `neighbor_adjacent`, Joker k15
  `holt_forecast`, Urna 2 `ridge_pooled_feats`). `methods_hash` din
  `best_methods.json._meta.engine_signature` e din nou sincronizat (55).
- `hedge_experts_mixture` lipsește din `per_game` al Urnei 2 (aceeași
  convenție ca `naive_bayes_last`/`markov_self_state`/`vlmm_self_k3`): cu o
  singură bilă extrasă, log-loss-ul favorizează strict expertul uniform
  (Jensen), ponderile converg corect la el și mixtura devine plată —
  scorer neevaluabil, nu eroare de cod.
- Protocoale înghețate înainte de val: studiul LR 2026-11-04 rămâne la 53
  de metode (`_METHODS_AFTER_STUDY`), iar experimentul preînregistrat
  2026-10-02 exclude explicit valul; semnăturile arhivate nu se invalidează.
- `best_methods.json` este ignorat de Git (produs local); `bench_results/`
  rămâne necomis pe stație. Suita locală `_TESTE/` este verde integral,
  inclusiv noul `test_methods_bayes.py` și gardianul conftest care izolează
  `LOTO_BENCH_TARGET`/`decision.BENCH_HIT_TARGET` între teste.

### Dependențe CPU fixate — 2026-11-06

- `requirements_base.txt` fixează NiceGUI 4.0.0, psutil 7.2.2, pandas 3.1.1,
  NumPy 2.5.4, SciPy 1.18.1, rich 15.0.0 și pytest 9.2.0.
- `ACTUALIZARI.bat` actualizează efectiv pachetele declarate (`--upgrade`),
  cere wheel-uri pentru NumPy/SciPy/pandas și rulează `pip check` după toate
  instalările, înainte de istorice și cache-uri. Se păstrează setarea existentă
  `PYYAML_FORCE_LIBYAML=0` pentru instalarea fără compilator a PyYAML.
- Upgrade-ul separat din `verifica_mediu.py` respectă aceleași versiuni printr-o
  cale absolută de constraints; numericele rămân în afara listei sale automate.
  Verificările noi și adaptările testelor rămân locale, fără a intra în commit.
- Validare cumulată pe Python 3.15.2: 6842 teste trecute, 16 omise, zero
  eșecuri rămase. Auditul verifică 13 istorice, 848 comparații de scoruri,
  26 de fluxuri, worker pentru 13 jocuri și UI HTTP 200; fișierele de producție
  rămân intacte. `pip check` și cele șase importuri obligatorii trec.
- Patchul local `TESTE/dependency-update-2026-11-06.patch` păstrează adaptările
  testelor la 3.15 și implicitul 5+, cele două verificări noi ale updaterului
  și izolarea țintei globale/env între teste, fără a modifica ținta la intrare.

### Runtime Python 3.15 stabil — 2026-11-06

- Tinta curenta este ultimul Python 3.15.x stabil; validarea a folosit
  CPython 3.15.2. `ACTUALIZARI.bat` determina online patch-ul final din seria
  3.15 prin existenta installerului final; la instalare verifica semnatura si
  nu retrogradeaza un patch stabil instalat mai nou. Detectorul alege numeric
  cel mai nou candidat stabil 3.15; versiunile alpha/beta/rc si alte serii sunt respinse.
- Venv-ul se recreeaza la schimbarea versiunii, cu snapshotul extern al
  pachetelor vechi. O eroare de recreare opreste actualizarea. START verifica
  mediul inainte de update_csv/PushHistory; UI si worker cer release stabil.
  Portile din lansatoare raman active inclusiv cu `PYTHONOPTIMIZE`/`-OO`.
- `pandas>=3,<4` inlocuieste limita 2.x, fara wheels cp315. Instalarea CPU a
  fost verificata cu pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1 si NiceGUI 4.0.0.
  Updaterul dezactiveaza extensia optionala LibYAML, evitand compilatorul C.
  Arhiva requirements_snapshot a fost pastrata.
- Cele 13 istorice / 47438 randuri pastreaza validarea, cronologia, hashurile
  si roundtrip-ul JSON fata de pandas 2.3.3. Pickle/Zstd vechi este citibil.
  Nu se modifica scorerii, schemele, tintele 5/6 sau formatele cache.
- Validare cumulata Linux pe 3.15.2: 6840 teste trecute, 16 omise, toate cele
  206 fisiere / 6856 identitati pastrate. Cele zece adaptari locale acopera
  contractul 5/6 anterior si asteptarile 3.14 devenite 3.15; niciun test nu
  intra in commit. Probele PowerShell si portile BAT trec; installerul nu a
  fost executat pe Windows. Cele 63 dependinte Windows sunt rezolvate,
  inclusiv wheelul PyYAML pur construit si verificat separat.
- UI HTTP 200, configurare -> coada -> worker pe pooluri 16/15/19 si K7;
  WF cu doua procese reale, paritate serial/paralel si serializare verificate.
  Pandas 3.1.1 emite doar avertismentul de depreciere viitoare convert_dates.
  Aplicatia statiei nu a fost repornita; migrarea se face cu ACTUALIZARI.bat.

### Tinta principala 5+ in pool si afisarea sistemului — 2026-11-06

- La cererea utilizatorului, UI si CLI pornesc cu tinta principala 5+ in pool;
  selectorul accepta 3/4/5/6. La prima incarcare se migreaza setarea veche 3/4
  la 5, cu revizie persistata; alegerile ulterioare explicite raman salvate.
  Helperii programatici vechi pastreaza implicitul 3 pentru compatibilitate.
- Benchmarkul masoara efectiv `rate_5plus_kN` si `rate_6plus_kN` pentru toate
  dimensiunile existente. Prioritatea de raportare/decizie este K>=7, separat
  pentru fiecare K; Urna 2 ramane top-1. Joker principal are maximum 5, iar
  5/40 poate avea 6 numai in pool, deoarece varianta are cinci numere.
- Metadata distinge `priority_pool_sizes` de `lr_pool_sizes`: catalogul actual
  are 6/49 K9/10/11/12/16, Joker K7..13 si15, 5/40 K7..19. Se pastreaza si
  dimensiunile mici de referinta, precum si poolurile implicite 16/15/19.
- Cache bench v24: un cache fara masuratorile 5/6 se recalculeaza. Tinta 5/6
  nu cade pe metrica 4. Pana la Re-Bench, o decizie veche 3/4 foloseste explicit
  frequency, cu nepotrivirea tintei in recomandare si audit. Cheile worker cu
  tinta >=5 au sufix `tail1`; cele legacy 3/4 raman compatibile.
- UI si raportul identifica sistemul generat din variantele reale: complet,
  wheel sau LR exact. Costul, probabilitatile si acoperirea lui apar separat
  de referinta LR si de reconstituirea istorica. Numarul variantelor si
  generarea nu se schimba prin aceasta clarificare de afisare.
- Nota intervalului experimental arata motivul excluderii din clasamentul
  curent; permisiunea generala de productie nu inseamna calificare in acel bench.
- Testele noi si adaptarile testelor la contractul 5/6 se pastreaza LOCAL,
  in afara commiturilor/main, la cererea expresa a utilizatorului. Nu muta
  din nou testele in Git; preferinta locala TESTE nu schimba structura urmarita.
  Rulare si probe de integrare in copii izolate, fara rescrierea deciziilor,
  istoricelor sau rezultatelor benchmarkului de productie dintr-un run redus.

### Obiectiv exact 5+/6+ pe scheme LR — 2026-11-05

- Cercetare offline in `scripts/analysis/lr_tail_2026_11_05.py`: doua modele
  regularizate ale extragerii complete (global si EWMA256), amestec cu uniform,
  normalizare exacta prin polinoame simetrice elementare si actualizare numai
  dupa ziua completa. Protocol fixat inaintea rezultatelor noi, pooluri/costuri
  16/112, 15/118 si 19/930, consecutive 2.
- `lr_tail_objective_2026_11_05.py` calculeaza exact P5+/P6 pentru randurile
  oficiale, inclusiv suprapunerile Cod48. Cel mult 48 de schimburi locale,
  mapare numerica oficiala; orice castig este numai sub modelul ipotetic.
  Cod59 atinge deja limita uniforma la 5+, iar P6 este fixata de cele 112
  variante distincte. Alegerea altor etichete nu imbunatateste sansele uniforme.
- 5798 tinte, ultimele 30% dintre zile drept fereastra principala, 54 de
  comparatii: zero rezultate Holm semnificative. LR5+ fata de frequency:
  2 vs 2 / 0 vs 0 / 4 vs 7; LR6 la 6/49: zero pentru toate regulile.
  Poarta BF60 nu se deschide niciodata. Productia, registry-ul, deciziile si
  schemele raman neschimbate; nu se promoveaza un candidat din arhive reutilizate.
- Comparatiile pe perechi sunt diagnostice exploratorii: conditionarea pe
  numarul discordantelor cere ipoteze suplimentare pentru reguli adaptive.
  Limita BF presupune regula fixata anterior fluxului; o confirmare viitoare
  cere flux nou de evidenta, nu reutilizarea BF acumulat retrospectiv.
- Raport si toate rezultatele: `scripts/analysis/lr_tail_2026-11-05.md` si
  `lr_tail_2026_11_05_results.json`; 53 de teste specifice pentru calculul exact,
  excluderea zilei-tinta, poarta si constrangeri.
- Suita completa: 6840 passed, 16 skipped, zero esecuri, Python 3.14.8;
  cele 53 de teste specifice si studiul integral au fost repetate pe runnerul
  final dupa completarile de raportare si verificare a amprentelor.

### Eliminarea variantelor simple separate — 2026-11-05

- La cererea utilizatorului au fost eliminate controalele, generatorul si
  reluarea „Bilet complet”, lista de variante simple din rezultate/raport,
  numarul configurabil, butoanele „Arata toate”/„Ascunde” si starea aferenta.
- Poolurile, desfasurarile oficiale LR, costurile, acoperirea, istoricul
  variantelor din scheme si calculul premiilor raman disponibile. Variantele
  interne ale unui sistem sunt necesare acestor calcule si nu sunt sterse
  din payload-uri. Contextul poolurilor istorice si cache-urile raman compatibile.
- Testele functiei eliminate au fost retrase; verificarile independente ale
  covering-ului si ale contextului/cache-ului WF au fost pastrate.
- Verificarea completa pe Linux a cerut fixarea CRLF in `.gitattributes`
  pentru cele 271 de designuri semnate astfel de manifest; cele sase exceptii
  LF raman. Blocurile si manifestul nu se schimba. `kill_pid_tree` refuza
  radacinile protejate inainte de a selecta descendentii, pentru a nu opri
  procesele auxiliare ale propriului apelant.

### Gruparea variantelor LR mari — 2026-11-05

- Pentru schemele cu cel putin 256 de variante si cel mult sase numere
  nimerite in pool, `scheme_prize_groups` partitioneaza indicii variantelor
  prin masti binare pe pozitii. Indicii se memoreaza pe instanta schemei;
  fiecare apel construieste cel mult 64 de grupe. Schemele mai mici si
  intersectiile mai mari pastreaza parcurgerea liniara.
- Reprezentantii raman primele variante in ordinea oficiala, cu aceleasi
  multiplicitati si aceleasi numere nimerite. Premiile, costul, maparea
  terminalului, poolurile 16/15/19 si deciziile de productie sunt neschimbate;
  nu este necesara invalidarea cache-urilor.
- Importul canonizeaza numerele din fiecare varianta inainte de verificarea
  duplicatelor: o copie cu numerele permutate nu mai poate umfla numarul
  variantelor si premiile. Ordinea variantelor distincte se pastreaza.
- Masuratori si validare: `scripts/analysis/lr_optimization_2026-11-05.md`.
- Validare finala pe Python 3.14.8: 6787 teste trecute, 16 omise, zero esecuri,
  toate cele 204 fisiere incluse in trei copii izolate. Paritate exhaustiva
  pe 63633 de intersectii LR, 119 comparatii ale recoacerii; UI HTTP 200 si
  flux real configurare → coada → worker → rezultat pe poolurile 16/15/19.

### Schemele LR pe pool 16 / 15 / 19 — 2026-11-04

- La cererea utilizatorului, optimizarea si studiul separat urmaresc 6/49
  pool 16, Cod 59 (112 variante); Joker pool 15, Cod 12 (118); 5/40 pool 19,
  Cod 48 (930). Implicitul Joker la pornire este acum 15, din registrul
  jocului; anuleaza suprascrierea anterioara cu 12. Celelalte setari salvate
  se pastreaza, iar istoricele salvate isi pastreaza poolul propriu.
- `covering.lr_schemes` memoreaza mastile pe instanta, evita hash-ul repetat
  al tuturor variantelor si opreste cautarea primei variante maxime la limita
  matematica. `ui_prizes` foloseste grupe de premii cu reprezentanti reali,
  multiplicitati si numerele exacte nimerite, inclusiv variantele pierzatoare.
  Ordinea primelor cinci la 5/40, bila Joker si validatorul raman respectate;
  ordinea 5/40 necunoscuta pastreaza lista completa si diagnosticul vechi.
- Blocurile oficiale, maparea crescatoare ca la terminal, scorurile si decizia
  de productie raman identice. Optimizarea reluarii nu schimba generatorul
  general in generator obligatoriu al unui cod LR. Nu necesita chei cache noi.
  Benchmark local al premiilor: 2,66x / 3,79x / 15,26x mai rapid; nu reprezinta
  cresterea hiturilor sau accelerarea intregii aplicatii.
- Enumerare independenta a 622592 submultimi: Cod 59 atinge limita
  combinatorica la 3..6, iar Cod 48 la 4+. Diferenta fata de o limita pentru
  alte praguri nu dovedeste existenta unei scheme mai bune. Studiul celor
  53 de metode foloseste numai trecutul fiecarei tinte si evalueaza direct
  variantele LR; arhivele reutilizate raman cercetare exploratorie.
- Studiu complet: 5798 tinte x 53 metode, doua moduri de consecutive,
  1650 celule / 3300 teste; zero rezerve frequency, minim p Holm binomial
  0,38287. Selectia cronologica dupa LR nu confirma un avantaj robust si nu
  este promovata: la 6/49, 4+ scade 54 -> 42 fata de frequency; la Joker
  creste 7 -> 9, iar la 5/40 132 -> 133, dar 5+ scade 7 -> 3.
- Raport si probe reproductibile: `scripts/analysis/lr_optimization_2026-11-04.md`.
  Verificat pe Python 3.14.10 in patru copii izolate: 6561 teste trecute,
  22 sarite, zero esecuri; 845 cazuri noi. Audit aplicatie pe 13 jocuri,
  UI HTTP 200 si eticheta Joker 15; 53557 comparatii exacte ale designurilor.
  Revizia independenta confirma 188 blocuri / 18392 alegeri din studiul LR.
  Aplicatia activa nu a fost repornita.

### Optimizare certificata a hiturilor si a calculelor — 2026-11-04

- `covering.large_pool` calculeaza exact castigul unui schimb de bilet:
  grupele comune biletului vechi si celui nou nu sunt pierderi. Candidatul
  porneste din rezultatul algoritmului anterior si este adoptat numai daca
  numaratorile exacte pentru 3+/4+/5+/6 nu scad la nicio intersectie de pana
  la sase numere, iar acoperirea g si g+1 este pastrata. Aceasta certificare
  se aplica numai poolului 20, coverelor clasice partiale, cu plafon 2..4096
  si garantie sub marimea biletului (cel mult 6). Toate jocurile inregistrate
  au cel mult sase numere principale extrase; exista test pentru aceasta limita.
- Celelalte pooluri pastreaza variantele anterioare. Calculul subgrupelor
  refoloseste candidatii si pierderile, accelerand cautarea compatibila.
  Schemele LR, scorerii si dimensiunile implicite nu se schimba.
- Semnatura WF adauga `lp3` numai unde noua rafinare se poate aplica;
  workerul include aceeasi semnatura in hash. Restul cheilor raman identice,
  fara stergerea cache-urilor. `lp2` exterior al workerului ramane marcajul
  extinderii poolurilor, distinct de revizia wheel-ului din hash.
- `covering.probability` foloseste formula combinatorica pentru zero/un bilet
  si temporare NumPy mai compacte. Profilurile intregi si probabilitatile
  sunt identice, deci optimizarea aceasta nu cere invalidare de cache.
- Bateria exploratorie: 31 de ipoteze, 1488 de celule, 2976 de teste pe
  istorice, cu excluderea intregii zile tinta si corectie Holm. Nicio ipoteza
  nu trece corectia. Arhivele au fost deja folosite in cercetare; impartirea
  cronologica nu este un lot nou nevazut. Nicio metoda nu este promovata.
- La acelasi numar B de variante distincte de sase numere, sansa de 6/6
  ramane B/C(49,6). Rafinarea poate imbunatati 4+ si 5+, fara promisiune de
  castig la o extragere viitoare. Detalii si verificari:
  `scripts/analysis/optimization_2026-11-04.md`.
- Verificat pe Python 3.14.10 in trei copii izolate: 5716 teste trecute,
  22 sarite, zero esecuri, inclusiv 1505 cazuri noi. Audit independent:
  277 fisiere de design, 519 designuri/sectiuni, 53557 numaratori exacte;
  232 covere complete la 100%, 33 indici LR verificati. Audit aplicatie:
  13 istorice, 848 comparatii de paritate, 26 fluxuri, worker pe 13 jocuri,
  UI HTTP 200; fisierele protejate intacte. Aplicatia activa nu a fost repornita.

### Premii pe variantele generate in istoricul WF — 2026-11-01

- La cererea utilizatorului, tabelul POOL si istoricul simulat arata premiul
  brut estimat numai pentru variantele generate la fiecare pas, la sumele
  unitare loto.ro; costul foloseste numarul de variante si tariful actual, fara
  taxa pe bilet. Nu sunt bilete dovedite ca jucate; valorile unitare efective
  ar fi putut fi diferite daca se modifica numarul castigatorilor.
- WF compact pastreaza `variant_prize_groups`: numar si reprezentanti reali
  grupati dupa numerele extrase si bila Joker, suficienti pentru toate categoriile
  si primele cinci la 5/40. `pg1` separa cache-ul compact romanesc vechi, care
  nu poate justifica suma; se recalculeaza in bugetul WF. Cheile jocurilor
  straine raman identice. Sistemul complet exclusiv virtual nu a generat
  variante, deci nu afiseaza suma aferenta unei scheme concrete.
- `loto_enterprise.core.generated_prize` verifica fiecare varianta sau rezumat,
  identitatea extragerii, categoriile, reportul, Joker complet si ordinea 5/40.
  `ui_prizes` incarca in fundal premiile oficiale pentru pagina vizibila.
  Datele incomplete si premiile reportate apar ca indisponibile. Calculul
  combinatoric mai vechi `pool_prize` nu mai este folosit in tabel.
- Reconstituire izolata 22.10.2026 din sursele originale ale jobului #28,
  metoda corespunzatoare deciziei actuale, pool identic: g4, 3750 variante,
  7 cu 4 si 157 cu 3, nicio varianta cu 5; la 238,46 si 50 lei inseamna
  9519,22 lei brut estimat, cost 30000 lei la tariful actual fara taxa pe bilet.
  Este reconstituire cu motorul actual, nu dovada variantelor jucate atunci.
- Verificat pe Python 3.14.10: suita completa impartita in 3 loturi izolate,
  4131 teste trecute, 22 sarite, zero esecuri. Testul vechi al coloanelor POOL
  a fost actualizat. Comparatie independenta: lista completa de 3750 variante
  si 31 de grupe, cache oficial si interfata; runtime si LOTO_JOBS_DB izolate.
  Aplicatia activa nu a fost repornita. Raport: `scripts/analysis/audit_2026_11_01_pool30.md`.

### Istoric automat dupa Re-Bench — 2026-11-01

- Tabelul de premii afisat automat dupa Re-Bench arata numai extragerile cu
  minimum 4 numere in pool (4/5/6, dupa joc), inclusiv pentru cache recuperat.
  Procentele pastreaza toate extragerile validate la numitor. In lipsa unui
  cod LR, premiul insumeaza toate variantele efectiv generate ale randului.
- Numerele nimerite din poolul de atunci sunt verzi. Daca exista cod LR,
  tabelul reconstituie codul cu cele mai putine variante pentru acel pool si
  recalculeaza impreuna numarul de variante, maximul de hituri, premiul si costul
  acelui cod. In lipsa codului raman variantele simulate. Butoanele manuale de
  calcul istoric au fost eliminate; Re-Bench continua calculul automat.

- Corectie Windows 2026-11-02: lansatorul Python din venv poate avea alt PID
  decat interpretorul care executa benchmarkul. Confirmarea finala identifica
  procesul returnat de `Popen` prin lantul parintilor, pastrand separat PID-ul
  interpretorului. Interfata asteapta terminarea lansatorului inainte de claim;
  respingerea unei confirmari are mesaj persistent in Analiza & Clasament.
  Test de regresie cu procese reale, esuat pe codul anterior; suita completa:
  4178 trecute, 22 sarite. Re-Bench real in copie izolata, cu istoricul si
  cache-ul de bench ale statiei: 779/660/524 extrageri la poolurile 16/12/19,
  variante efective 8008/792/11628, premii si costuri afisate in browser.
  Schimbarea manuala a poolului Joker la 6 a produs un istoric cu 6 numere
  si 6 variante pe extragere. Nicio coada sau stare activa nu a fost modificata.
- Actualizare 2026-11-02: istoricul Re-Bench foloseste dimensiunile poolurilor
  fixate la lansare, inclusiv pentru jocuri selectate ulterior. Datele initiale
  sunt pastrate in contextul rulării; un context lipsa sau alterat nu este
  inlocuit tacit cu setarile curente, inclusiv dupa reatasarea UI.
- In Analiza & Clasament, istoricul Re-Bench este afisat pe fila jocului,
  inclusiv fara job generat; rezultatul recuperat este separat si etichetat cu
  propriul pool. Istoricul anterior ramane marcat ca atare pana la un calcul nou.
- Istoricul Re-Bench se pastreaza local in `RUNTIME_ROOT/rebench_history.sqlite3`,
  inclusiv variantele reprezentative si grupele de premii. La pornire se citesc
  numai datele salvate, fara un nou WF; lipsa sau coruperea bazei este tratata
  explicit. Publicarea atomica tine cont de identitatea ultimei rulari; o rulare
  fara pasi nu sterge istoricul precedent. Baza este locala statiei, nu in Git.
- Sistemele complete fezabile sunt simulate pe variante efectiv generate, cu
  rezultate compacte si grupe pentru premii. Cele care depasesc limita fizica
  sunt analizate virtual, fara premiu; modul se stabileste per joc. Bugetul WF
  poate opri calculul, iar istoricul partial este marcat. Un context nepreluat
  cand UI a fost inchis pe toata durata benchului poate ramane in runtime pentru
  a nu impiedica preluarea de catre o alta instanta.
- Verificat pe Python 3.14 in patru loturi izolate: 4172 teste trecute si 22
  sarite. Probe independente pe istoricul real si pe toate cele trei pooluri
  implicite, comparatie cu enumerarea variantelor, doua reporniri in browser cu
  istoric restaurat fara recalcul; coada si runtime-ul au fost izolate.
- La pornirea procesului, poolurile romanesti revin la 16 pentru 6/49, 19
  pentru 5/40 si 12 pentru Joker Urna 1, indiferent de valorile salvate;
  celelalte setari raman salvate, iar campurile pot fi modificate in sesiune.
- Pornirea nu calculeaza automat istoricul unui rezultat recuperat si nu
  relanseaza un Re-Bench incheiat inainte de pornire. Cache-ul disponibil se
  afiseaza, iar calculul manual ramane disponibil. Un Re-Bench inca activ este
  urmarit si isi porneste istoricul la incheierea reusita.
- Verificat izolat: suita impartita in patru loturi (4136 trecute, 22 sarite;
  un test al handlerului executat separat avea nevoie de noul helper in
  contextul simulat si a trecut dupa corectare), plus 132 de teste tinta si
  proba HTTP cu setari salvate. Aplicatia activa nu a fost repornita.
- La Re-Bench confirmat reusit, istoricul porneste automat si deschide Analiza &
  Clasament. Sistemele complete fara plafon sunt virtuale; pentru cele cu plafon
  sau garantie redusa se simuleaza variantele, daca Auto-Pilot nu genereaza un
  rezultat fizic. Selectia este per joc si procentele se raporteaza la extrageri.
  Jocurile selectate care lipsesc din sesiune sunt incarcate din registru la
  lansare si la finalizare, fara a inlocui sursele deja incarcate.
- Pool 30 cu g6/5/5 si plafon 0 depaseste limita generarii fizice; analiza
  virtuala ruleaza fara bilete sau premii. Un sistem fizic imposibil este aratat
  cu motivul refuzului si nu este trimis ca job sortit esecului.
- Un rezultat recuperat poate avea istoricul lipsa/partial calculat manual pe
  sursele originale, fara mail sau shutdown. Anularea opreste reluarile amanate.
- `bench_outcome.py`: marker unic cu PID, UUID si rezultat, revendicat o singura
  data; pentru un bench activ la restart asteapta sursele si setarile identice,
  cu termen de 10 minute.
  Bench esuat/anulat sau decizie pe tinta nerefacuta nu porneste automatizarea.
  Doua UI-uri care lanseaza bench simultan nu au lacat comun.
- WF de generare nu programeaza oprirea PC cand un bench/istoric este in curs
  sau asteptare; o oprire suprimata astfel nu este reprogramata automat.
- Verificat izolat pe Python 3.14.10: 324 teste trecute, 1806 avertismente de
  depreciere in testele existente; runtime si LOTO_JOBS_DB separate. Aplicatia
  activa nu a fost repornita. Raport: `scripts/analysis/audit_2026_11_01_pool30.md`.

### Audit si istoric pool mare — 2026-11-01

- `interval_extrema_k16` foloseste aceleasi limite de zi in bench, motor si WF;
  cheia WF se schimba selectiv, cache worker v23. Nicio metoda nu a fost exclusa.
- Istoric hits pentru pooluri mari: variantele sunt calculate efectiv, dar se
  retine compact primul bilet maxim si numarul real de variante. Istoricul
  rezultatului recuperat se poate calcula manual.
- Analiza separata a sistemului complet virtual, in Analiza & Clasament: poolul
  fiecarui pas, best=min(hiturile poolului, marimea biletului), numar exact de
  combinatii, exemplu construit dupa extragere; 30% sau 100%, cache separat,
  fara bilete generate, premii, mail sau shutdown. Pool 30/g6 (6/49) respectiv
  g5 (Joker, 5/40) ramane peste limita generatorului fizic de 100.000 variante.
- Setarea comuna salvata a fost schimbata la 6 la cererea utilizatorului;
  workerul aplica 6/5/5. Aplicatia deja pornita nu a fost repornita.
- Auditul mai corecteaza validarea istoricului descarcat, mesaje WF si protectia
  identitatii proceselor. Limitele concurentei la shutdown si ale markerelor
  pentru mai multi supravietuitori sunt documentate in raport.
- Teste finale: 494 trecute, UI izolat cu calcul 779/660/524 pasi; suita generala
  a fost intrerupta la 43% si nu este raportata drept reusita. Primele probe au
  deschis coada reala din cauza lipsei LOTO_JOBS_DB; nicio anulare nu apare in
  jurnal, iar jobul #28 era deja complet. Probe ulterioare cu coada izolata.
- Raport: `scripts/analysis/audit_2026_11_01_pool30.md`.

### Rafinarea locala a coverului cu plafon la pool > 19 — 2026-10-31

- Un cover large-pool oprit de plafon (`len(tickets) == cap`, `guarantee < pick`,
  `cap <= 4096`, design clasic fara conditie peste garantie) trece prin
  `covering.large_pool._refine_capped_cover`: schimbari de cate un bilet care cresc
  lexicografic (grupe de g noi acoperite, grupe de g+1 noi acoperite), pastrand
  numarul de bilete, distinctia si pozitiile jucate. Determinista (RNG local, seed
  din geometrie), buget de evaluari; fara scoruri/date. Designul lotto „g daca c”
  peste 19 nu se rafineaza. Cheile WF/worker peste 19 trec la `lp2`.

### Pool pana la universul jocului — 2026-10-30

- In „2. Setari algoritm”, cele trei jocuri romanesti accepta pool pana la
  49 / 40 / 45 de numere. Implicitele raman 16 / 19 / 15, separate de maxim;
  valorile salvate se pastreaza. Celelalte tari raman la maxim 16.
- Peste 19 numere, motorul foloseste `covering.large_pool`: cover constructiv
  determinist pe pozitii, fara enumerarea tuturor biletelor sau vectori 2^v.
  Un plafon pozitiv limiteaza variantele; fara plafon, constructia termina
  acoperirea clasica daca numarul de grupe este acceptabil. Nu este un cod
  LR si nu se afirma ca numarul de variante este minim.
- Garanteaza exact acoperirea raportata, numarata pe grupele distincte.
  Conditia „g daca c” se verifica exact in loturi cu memorie limitata.
  Cererile prea mari sunt refuzate cu explicatie si cer un plafon explicit;
  nu se reduce pool-ul si nu se aplica un plafon ascuns.
- Istoric hits cere plafon pozitiv peste vechile maxime (16 / 19 / 16) si cel mult 1,5 milioane
  de randuri estimate (numar pasi x plafon). Daca nu poate rula, explica
  motivul fara hituri sau procente inventate. „Bilet complet” pastreaza
  limita explicita de 16 numere. Sansele exacte comune ale variantelor
  raman limitate la pool 20; pentru pool mai mare se afiseaza separat
  baseline-ul matematic al pool-ului si limita calculului pe bilete.
- Daca bench-ul nu a evaluat marimea ceruta, metoda provine de la cel mai
  apropiat pool decis, cu nota explicita. Cifrele acelui bench nu sunt
  prezentate ca rezultate ale pool-ului mai mare. Workerul separa prin `lp2`
  noile marimi (peste 16 / 19 / 16); semnatura wheel-ului WF adauga `lp2`
  numai peste 19, unde se schimba algoritmul. Cheile vechi valide se pastreaza.
- Rafinarea coverului cu plafon peste 19 (2026-10-31): dupa constructia greedy
  din `covering.large_pool`, cand coverul e partial (oprit de plafon, plafon
  <= 4096, garantie < bilet), `_refine_capped_cover` schimba cate un bilet pentru
  mai multe grupe de g si g+1 acoperite la acelasi numar de bilete (lexicografic,
  deci acoperirea raportata nu scade), pastrand biletele distincte si pozitiile
  jucate; determinist, fara scoruri/date, cache-uit per proces. `lp1` -> `lp2`
  peste 19 in WF si worker. Castig masurat (exact, extragere uniforma): 6/49
  pool 20 plafon 152 -> 4+ 9,2742% -> 9,5691% (+3,2%), 5+ +0,8%; 5/40 pool 20
  plafon 404 -> 4+ +2,6%; Joker pool 20 plafon 404 -> 4+ +3,3%. Detalii:
  `scripts/analysis/large_pool_refine_2026-10-31.md`.
- Limita de consecutive se relaxeaza cand nu incape pool-ul cerut, ca
  inainte, cu limita efectiva in audit; alegerea intregii urne o impune.
- Detalii si verificari: `scripts/analysis/full_pool_2026-10-30.md`.
  Validare cumulata: 3896 teste distincte trecute, 20 sarite. Asertiunea veche
  de plafonare din tabelul de intervale, gasita de suita completa, a fost
  actualizata si reluata cu succes. Auditul general, proba worker pe toate
  cele trei pool-uri maxime si browserul au trecut in runtime-uri izolate.
  Aplicatia activa nu a fost repornita; noile limite intra la repornirea normala.

### Premii oficiale in Istoric hits — 2026-10-30

- `VARIANTA 4+` / `VARIANTA 5+` arata categoria si valoarea unitara publicata
  de Loteria Romana in paranteza la Nimerite, pentru varianta afisata. Pool-ul
  nu primeste premiu; nu se calculeaza un castig total sau ROI.
- Surse: arhiva oficiala lunara 6/49, 5/40 si Joker, filtrata prin POST.
  `official_prizes.py` pastreaza datele in `RUNTIME_ROOT/official_prizes.db`,
  local statiei, cu identitate data + numere + Joker, sume intregi, provenienta,
  lease si intervale de reincercare. Datele verificate nu se sterg la erori.
- `prize_categories.py` verifica varianta reala: 6/49 6=I,5=II,4=III;
  la 5/40 I cere primele cinci extrase; la Joker se verifica ambele urne.
  REPORT nu este premiu platit. Fara context sau fara corespondenta exacta in
  arhiva se afiseaza indisponibil, inclusiv la trageri suplimentare omise.
- `ui_prizes.py` face I/O numai in fundal, la deschiderea sectiunii si pe
  pagina vizibila. Filtrele/paginarea se pastreaza la actualizare. Exista
  reincercare manuala pentru lipsuri. Linkul duce la arhiva, cu luna exacta
  indicata in tooltip. Valorile istorice ambigue nu sunt convertite presupus.
- Import optional: `python -m scripts.sync_official_prizes --year 2026 --month 10`.
  Detalii si probe: `scripts/analysis/official_prizes_2026-10-30.md`.
- Verificat pe Windows / Python 3.14.10: suita completa 3801 trecute, 20
  sarite, zero esecuri; dupa corectura de actualizare NiceGUI, 94 de teste
  UI/regresii trecute, inclusiv un test cu tabel real care cade fara fix.
  Audit: 13 istorice, 848 comparatii de scoruri, 154 designuri, 26 fluxuri,
  13 profile complete, worker pe 13 jocuri, UI HTTP 200; fisierele protejate
  intacte. Probe oficiale live si cache redeschis fara retea, 51 de extrageri
  pregatite local. Browser: cele trei jocuri si 390 px. Aplicatia activa nu a
  fost repornita; noua afisare intra la repornirea normala.

### Optimizari pentru Python 3.14 — 2026-10-30

- Runtime verificat: CPython 3.14.10 x64, venv-ul existent din
  `D:\_BUILD\_LOTO\.venv`, folosit explicit de UI si worker. Lucrul si
  verificarea s-au facut intr-un snapshot local, separat de aplicatia activa.
- `methods_common.last_seen_index` evita matricea temporara de indici int64;
  `vector_to_scores` foloseste conversia in C prin `tolist()`. Scorurile,
  ordinea si tratarea numerelor nevazute/non-finite sunt identice.
- `covering.probability` foloseste algoritmul NumPy intreg existent de la
  pool 9 (inainte 17); pool-urile de cel mult 8 pastreaza bucla Python.
  Numaratorile exacte, biletele, garantiile si cheile cache nu se schimba.
- `_backfill_new_fields` citeste schema dataclass o data pe clasa si pe apel,
  pastrand fabricile de valori per obiect si compatibilitatea cache-urilor.
- Raport si limite: `scripts/analysis/python314_optimization_2026-10-30.md`.
  Benchmarkuri reproductibile cu referintele vechi incluse; castigurile sunt
  locale functiilor masurate, nu o promisiune pentru intregul flux.
- Validare cumulata pe Python 3.14.10: 3695 teste distincte trecute, 20 sarite.
  Prima rulare a avut 12 esecuri ale lansatorului Git din cauza caii temporare
  prea lungi; intregul modul reluat pe o cale scurta: 111 trecute, 2 sarite.
  Auditul aplicatiei: 13 istorice, 848 comparatii de scoruri, 154 de designuri,
  26 de fluxuri, 13 profile complete, worker pe 13 jocuri, UI HTTP 200;
  fisierele protejate ale copiei testate au ramas intacte. Aplicatia activa
  nu a fost repornita; schimbarile intra la repornirea normala.

### Audit global pe module, runda a doua — 2026-10-22

- Cerinta: inca o verificare globala completa, dupa pool-ul pe joc si 5/40 pe
  17-19 numere. Zece zone (date, metode, bench si decizie, motor, wheeling, WF,
  worker si coada, UI, „Bilet complet” si scheme LR, lansatoare si git), fiecare
  constatare reprodusa de auditor si verificata separat pe HEAD. 15 confirmate,
  toate reparate, fiecare cu test care pica pe codul vechi; plus doua probleme
  intalnite azi pe al doilea calculator (identitate si autentificare git).
  Reparatiile s-au facut intr-o clona locala, apoi s-au copiat o data in
  proiect: aplicatia rula din acelasi folder Google Drive pe celalalt calculator.
- Date: Slovacia (`sk_loto`) are extragere si vinerea din 07-03-2025: zilele
  din registru sunt (2, 4, 6), deci data extragerii din mail e corecta (Austria
  ramane (2, 6): extragerile ei de vineri sunt la doua saptamani). Un CSV
  romanesc fara nicio data lizibila (trunchiat, gol, codare stricata) apare
  acum in NEACTUALIZATE, deci START_8000 avertizeaza, in loc de „toate la zi”.
  `verifica_istoric` refuza celulele pe care actualizatoarele nu le pot citi cu
  `int()` („1.0”, „1e0”), inainte ca PushHistory sa le publice pe toate statiile.
  `scan_all_methods_hits.py` exclude, ca bench-ul, extragerile din ziua tintei.
- Bench: un Re-Bench in care numai unele istorice nu se incarca nu mai rescrie
  decizia (celulele jocului cazut deveneau erori, stampilate proaspete, iar
  productia juca `frequency` fara marcaj de rezerva). `report.json` numeste
  jocurile (`games_load_failed`, numai cand exista), `best_methods.json` ramane
  neatins, iar bench-ul iese cu 1. Panoul bench al altor tari numara `random`
  o singura data.
- Motor si worker: o celula Urna 2 ilizibila in primele sau ultimele 3
  extrageri Joker nu mai opreste jobul (devine None in contextul afisat). O eroare
  SQLite trecatoare la oricare scriere de progres sau verificare de anulare a
  worker-ului se logheaza si nu mai pierde rezultatul terminat (inainte, la 99%
  sau dupa rulare, jobul devenea FAILED, cu rezultatul aruncat). Un editor sau un
  shell care are `worker.py` in linia de comanda nu mai trece drept worker, nici
  un Python pornit cu `-m`/`-c` (IDLE: `pythonw -m idlelib worker.py`).
  Rezerva `frequency` a motorului (scorerul deciziei a crapat sau a dat scoruri
  goale la generare) nu mai e raportata drept decizie schimbata: WF ramane sarit,
  fiindca pasii ar fi scorati de alta metoda decat cea care a dat pool-ul, dar
  panoul si raportul spun motivul adevarat; auditul numeste scorerul incercat
  (`attempted`).
- Teste: `bench_all_methods.py` si `scan_all_methods_hits.py` reconfigurau
  consola cu handler „strict” la import; importate la colectare, faceau strict
  fisierul de captura al pytest, iar un WF paralel care scria octeti ne-UTF-8
  dobora restul sesiunii. Acum `errors="replace"`, ca celelalte scripturi.
- Lansatoare (§4.5): o actualizare ff/drop oprita la limita de timp se
  anuleaza (lacatele lasate de git sterse, fisierele sterse de git puse la loc)
  si o spune; fixarea offline se decide pe bitul PINNED (Google Drive accepta
  `attrib +P` fara efect), cu marcaj pe calculator; PushHistory spune corect cand
  integrarea ramane manuala; un repository refuzat de git arata motivul lui git;
  hook-ul post-commit, la push respins, spune sa integrezi intai. Commit-ul
  automat esuat al istoricului scoate fisierele din index; fara nume si email,
  sau fara autentificare GitHub salvata, mesajul spune comenzile exacte.
- Revizia adversariala a reparatiilor (4 zone, fiecare constatare verificata
  separat): 7 confirmate, toate reparate, cu teste. Prima forma a reparatiei
  pentru rezerva `frequency` lasa WF sa ruleze cu metoda deciziei pe un pool
  facut de rezerva (acum ramane sarit, cu motivul adevarat); anularea unei
  actualizari oprite rula sub aceeasi limita de timp, fara verificarea
  rezultatului; IDLE (`pythonw -m idlelib worker.py`) trecea inca drept worker;
  linia pentru CSV-ul ilizibil nu continea „EROARE”, deci ACTUALIZARI nu
  avertiza; mesajele PushHistory si ale hook-ului post-commit promiteau
  integrarea automata si cand ea ramane manuala (commit de merge, commit trimis
  rescris).
- Verificat pe Windows / Python 3.14.8, runtime izolat, in proiect dupa copierea
  din clona: 149 fisiere `test_*.py`, 3521 de teste trecute, 20 sarite, zero
  esecuri (31 min 13 s); 92 teste noi in `test_audit_2026_10_22b_*.py`, plus
  cele noi din `test_launcher_git.py` (fisierul complet: 111 trecute, 2 sarite).
  `audit_application.py`: 13 istorice, 848 verificari de paritate, 154 de
  designuri, 26 de pipeline-uri, 13 profile de cover complet, worker separat pe
  13 jocuri si UI HTTP 200, fisierele de productie neatinse. Aplicatia reala nu
  a fost repornita; schimbarile intra la repornirea normala.

### Pool pe joc si Loto 5/40 pana la 19 numere — 2026-10-22

- Cerinta: utilizatorul joaca numai scheme reduse LR. Optiunea „Pool extins
  pentru 4+” (17-18 numere pe variantele coverului complet de 16), livrata mai
  devreme in aceeasi zi, a fost scoasa la cererea lui: variantele ei ar fi fost
  bilete simple, nu un cod LR. Raman, ca studiu, sansa exacta pana la 20 de
  numere, `covering/extended_pool.py`, `covering_designs/extended/` si
  `scripts/analysis/extended_pool/`; aplicatia nu le foloseste.
- In loc: un camp de pool pentru fiecare joc romanesc (`pool_size_649_val`,
  `pool_size_540_val`, `pool_size_joker_val`), cu maximul jocului
  (`Lottery.max_pool`: 19 la Loto 5/40, 16 in rest) si implicit cel mai mare cod
  LR al jocului: 16 la 6/49 (Cod 59), 19 la 5/40 (Cod 48), 15 la Joker. Numai
  5/40 are coduri peste 16 numere: Cod 45 (17, 488 de variante, garantia 4 in
  94,96% din cazuri), Cod 46 (17, 562), Cod 47 (18, 732), Cod 48 (19, 930), ultimele
  trei covere complete de 4. Jocurile altor tari folosesc campul comun
  `pool_size_val` (6..16). Taskul, Auto-Pilot, clasamentul din bench, tabelul de
  intervale si nota deciziei citesc pool-ul jocului (`ui_runtime._pool_size_for`).
  Worker-ul plafoneaza pe joc (`_normalize_task(..., pool_max=lot.max_pool)`).
- Motorul la 17-19 numere (numai 5/40):
  - Cod 46/47/48 sunt designuri locale `C_17_5_4.txt`, `C_18_5_4.txt`,
    `C_19_5_4.txt` (blocurile coincid cu codurile; provenienta in
    `covering_designs/README.md`). Fara ele, ILP-ul consuma 15 s pe proces si
    pierdea oricum in fata greedy-ului;
  - ILP-ul nu se mai incearca peste 16 numere (`covering.ilp._ILP_MAX_POOL`):
    garantia 3 pe 17-19 ia direct greedy-ul;
  - etapa LR merge pana la 19 (`lr_schemes.MAX_POOL`): Cod 45 intra la plafonul
    488 pe 17 numere (4+ 18,37% -> 18,93%);
  - garantiile mai mici la garantia egala cu biletul merg pana la 19
    (`guarantee_portfolio.MAX_POOL`): plafonul 50 pe 19 numere, 3+ 18,02% ->
    42,09% (oricare ar fi scorurile);
  - hitcover, recoacerea, `budget_climb`, schimburile de profil si `higher_hits`
    raman pana la 16; la 17-19 nu rearanjeaza variantele unui cod.
  - Greedy-ul cu scoruri inlocuieste designul cand acopera tot cu mai putine
    variante: la 17 numere motorul da uneori 553-561 de variante in loc de 562.
    Pozitiile se pun pe clasament, nu crescator ca terminalul: aceleasi sanse,
    alte variante. Codul insusi, ca la terminal, apare in panou si in „Istoric hits”.
- Exact, extrageri uniforme, 5/40: 4+ 19,72% / 23,81% / 28,27% la 17 / 18 / 19
  numere (cat rata pool-ului), 5 0,497% / 0,648% / 0,820%. Cod 45: 4+ 18,93%.
  Mai multe numere inseamna mai multe variante, deci cost mai mare, nu avantaj.
- „Istoric hits” valideaza fiecare joc pe pool-ul rezultatului, cu decizia de
  bench pentru acea marime (5/40 are celulele k17-k19 in `best_methods.json`,
  local, refacute la fiecare Re-Bench) si reia codul LR al marimii pe fiecare
  pas. Un pas la 19 numere: ~0,2 s. Cu „g daca c” (conditia peste garantie) nu
  exista fisiere L peste 16: designul se construieste o data pe proces, acum in
  2-10 s (`designs._lotto_block_masks` enumera direct tintele fiecarui bloc,
  aceleasi masti bit cu bit; inainte 37-185 s la 17-19). Prima validare dupa
  schimbare are cheie noua (pool-ul e in nume) si se calculeaza de la zero.
- „Bilet complet” pe 17-19 numere se face pe cele mai bine clasate 16
  (`full_ticket.TICKET_POOL_MAX`), cu restul numit in nota: etapele exacte ale
  biletului merg pana la 16 (pe 17-19, 2 bilete: 4+ 0,569% fata de 0,626% pe 16).
- Memoria: reluarea „Bilet complet” din „Istoric hits” tine, pe langa listele WF
  afisate, cel mult 1,5 milioane de randuri ale listelor vechi
  (`ui_hits._REPLAY_MAX_ROWS`); un WF 5/40 pe 19 numere are ~490 de mii. O lista
  afisata nu iese niciodata: temporizatorul panoului ar cere-o din nou.
- Fara bump de cache: cheile de 17-19 numere n-au existat (UI-ul si worker-ul
  plafonau la 16), iar pool-urile de cel mult 16 dau aceleasi bilete si chei.
- Revizia adversariala (4 zone, fiecare constatare verificata separat): 10
  confirmate, toate reparate, cu teste. Designurile „g daca c” pe 17-19 numere
  se construiau in 37-185 s pe proces (acum 2-10 s, aceleasi masti); tabelul de
  intervale al altor tari citea campul 6/49 ascuns in locul celui comun; plafonul
  de randuri al reluarii scotea liste inca afisate si panourile le recalculau la
  nesfarsit; un test care trecea si fara reluarea Cod 48; cifrele portofoliului
  (18,02% -> 42,09%), numarul adoptarilor LR, textele studiului.
- Verificat pe Windows / Python 3.14.8, runtime izolat: 146 fisiere `test_*.py`,
  3401 teste trecute, 20 sarite, zero esecuri (24 min 33 s); teste noi in
  `test_pool_540_up_to_19.py`. `audit_application.py`: 13 istorice, 848
  verificari de paritate, 154 de designuri, 26 de pipeline-uri, 13 profile de
  cover complet, worker separat pe 13 jocuri si UI HTTP 200, fisierele de
  productie neatinse; pagina randata are cele trei campuri de pool. Aplicatia
  reala nu a fost repornita: campurile apar la repornirea normala.

### Audit pe module si mai multe hituri 4+ — 2026-10-22

- Cerinta: verificare globala pe module si optimizare pentru mai multe hituri
  4+. Zece zone auditate in paralel; fiecare constatare reprodusa de auditor,
  apoi verificata separat (reproducere pe HEAD) si de un arbitru pe
  contractele de aici. 14 reparate, fiecare cu test care pica pe codul vechi
  (`test_audit_2026_10_22.py`); 15 respinse (intrare imposibila din productie,
  comportament documentat). Raport: `scripts/analysis/audit_hits_2026-10-22.md`.
- Reparatii:
  - bench: scrierea finala a `folds.csv` refuzata (fisier tinut deschis fara
    partajare la stergere) se loga la DEBUG, iar decizia se construia din
    `folds.csv` vechi, stampilata proaspata; acum 10 incercari, apoi bench-ul
    se opreste (`runner._flush_folds(final=True)`); flush-urile periodice
    raman best-effort, cu WARNING;
  - bench: consola 5/40 scria „hits@k6” pentru media pe k5; tabelul regresiv
    primeste `base_k`; `_ISTORIC` si `_istoric` (acelasi folder pe Windows)
    nu mai dau trei avertismente false la fiecare bench;
  - motor: factorul 0 al penalizarii (§6), cheia WF `|rpz1`, worker `v22`;
  - covering: scorul lipsa merge la coada pozitiilor (`_pool_rank_key`); o
    linie ne-ASCII strica numai sectiunea H a ei, cu amprentele celorlalte
    neschimbate;
  - date: `update_csv` respinge randul cu o celula in plus (la Joker al
    saselea numar devenea Joker-ul); pe paginile reale loto49.ro, 3.155 de
    randuri citite la fel, zero respinse. `update_externe.plan_update`
    refuza copia randului anterior (§4.1). `analiza_4plus` si
    `analiza_escalada` scriu UTF-8 si cu iesirea redirectionata;
  - UI: legenda clasamentului live spune „+4 si +5”; linia „Cod X fata de
    wheel-ul nostru” foloseste `_lr_pct_pair`;
  - worker: o eroare SQLite trecatoare la `complete_job` se reincearca, apoi
    rezultatul se salveaza pe disc (`_complete_with_retry`); la progres,
    eroarea doar se logheaza. Curatarea de la START_8000 nu mai lasa un PID
    reciclat sa adopte procese mai vechi (`create_time`, ca psutil) si
    potriveste calea proiectului ca segment de cale.
- Revizia adversariala a diff-ului (4 zone, fiecare constatare verificata
  separat): 5 confirmate, toate reparate, cu teste. Un bench fara niciun fold
  (istoricele cazute la incarcare) nu mai reconstruieste decizia din
  `folds.csv` vechi si iese cu 1; la factorul 0, penalizatele urmeaza
  aparitiile, apoi scorul, si cand un scor e 0; Ctrl+C in pauza dintre
  incercari nu mai lasa copia tmp; testul UTF-8 al scripturilor de analiza;
  cifrele intervalului H_16_5_4 in documentatie.
- Testele lansatorului modeleaza mediul Explorer-ului: scot
  `NoDefaultCurrentDirectoryInExePath` (setata de terminalele de agent) si
  folosesc `Git\cmd\git.exe` in locul binarului MSYS din PATH-ul Git Bash.
  Inainte, 8 cazuri picau rulate din Claude Code, fara defect in lansator.
- Hituri 4+ (exact, extrageri uniforme; cifrele cheie recalculate independent):
  - contabilizarea WF e corecta (zero diferente pe 180 de pasi, trei jocuri);
    configuratia pool 16 / g4 fara plafon e la plafonul oricarei asezari pe
    16 numere (6/49 7,960002%, 5/40 16,026553%, Joker 4,677518%);
  - „Bilet complet” cu 2 bilete: 4+ dovedit optim la toate trei jocurile;
  - livrat: `H_16_5_4.txt` (§7), +1,0..4,0% la 4+ cu plafon in principal
    321..403 (92 de bugete, de la 270);
  - livrat ca optiune si scos in aceeasi zi, la cererea utilizatorului (joaca
    numai scheme LR; sectiunea „Pool pe joc”): un pool de 17-20 numere pe acelasi
    numar de variante bate orice asezare pe 16 la 4+ (6/49, 152 de variante:
    8,50% / 9,32% / 10,01% la 17 / 18 / 20 numere; 5/40 si Joker, 404:
    17,55% si 5,17% la 18), fara prag in scadere, dar garantia „4 sigur” devine
    partiala (72% din grupe la 18 numere). Portofoliile de coduri LR pe
    pool-uri disjuncte (6/49 Cod 49+57+59: 10,32% la 149 de variante) ies din
    pool, ca variantele dispersate scoase la 2026-10-10.

### Schemele LR in motor si optimalitatea lor — 2026-10-20

- Cerinta: cod care sa dea mai multe hituri. Utilizatorul joaca la 6/49 Cod 59
  (16 numere, 112 variante). Rata pool-ului ramane hipergeometrica; parghia e
  asezarea pe variante, la acelasi cost.
- Cod 59 e o impachetare perfecta (fiecare grupa de 4 pe cel mult o varianta,
  1.680 din 1.820; fiecare pozitie pe 42 de variante) si atinge marginea
  superioara (`lr_schemes._upper_bound`) la 3+, 4+, 5+ si 6: nicio asezare de
  112 variante pe 16 numere nu prinde mai des la vreun prag. Completarea lui
  pana la 4 sigur cere cel putin 47 de variante (orice varianta noua acopera cel
  mult 3 din cele 140 de grupe ramase), deci peste cele 152 ale coverului complet.
- Marginea nu e mereu atinsa: o schema sub ea nu e neaparat sub maxim (Joker
  Cod 45 la 4+). Pragurile sub margine trec prin `prove_lr_optimality.py`
  (exhaustiv sau ILP HiGHS, `covering_designs/lr/optimal_offline.json`). Optime
  la fiecare prag: 6/49 Cod 48, 50, 56-59; 5/40 Cod 15, 16, 17, 25; Joker Cod 15,
  23, 25, 45. 6/49 Cod 49 e optim la 3+ si 4+ (ILP), la 5+ aplicatia da mai mult.
- Motorul (§7): la plafonul egal cu marimea unei scheme LR cu tot atatea numere
  si acelasi bilet, de la oricare joc, schema e candidat certificat; pool peste
  16 nu trece prin etapa. Adopta in 8 configuratii (tabelul din raport), de
  exemplu 6/49 pool 10 g5 plafon 30, Cod 50: 5+ +3,3%; 5/40 pool 16 g4 plafon
  348, Cod 37: 4+ 14,58% -> 14,91%; 5/40 pool 11 g4 plafon 22, Joker Cod 15: 4+
  +5,9%; Joker pool 16 g4 plafon 348, 5/40 Cod 37: 4+ +3,3%. Niciun prag nu scade.
- Garantia egala cu biletul, cu plafonul peste coverul complet al garantiei mai
  mici: coverul se completeaza pana la plafon (`guarantee_portfolio._padded`) si
  intra certificat. Inainte, certificarea il respingea pentru ca avea mai putine
  bilete: 5/40 pool 16 g5 dadea 4+ 16,03% la 404 variante si 8,30% la 405; acum
  16,03% de la 404 in sus (plafonul 500: 5 0,352% -> 0,429%); Joker plafonul
  450: 4+ 2,45% -> 4,68%. La 6/49 g6 ramane wheel-ul (5+ ar scadea). Cheia WF
  `lg2` (§8); worker `v21`.
- Panoul (§6): pragurile dovedit optime, cele unde se stie o asezare mai buna
  (cu sursa), cele nedovedite (cu marginea, „nu e mereu atinsa”), si ce da
  aplicatia la acelasi cost (`covering_designs/lr/app_same_size.json`, garantii
  2..bilet, cu profilul garantiei). Recomanda variantele simple numai de la 1%
  castig relativ si spune garantia pierduta (Joker: codul da 4 sigur cand ies 5
  din cele jucate; aplicatia, in 97,67-99,33% din cazuri). La Joker aplicatia
  bate codurile 35, 34, 14, 13, 12; la 5/40, 16 numere, coverul de 404 da 3+ si
  4+ cat Cod 38, cu 195 lei mai putin.
- Revizia adversariala (4 zone, fiecare constatare verificata separat): „sub
  maximul posibil” la o margine neatinsa; doua valori afisate la fel (Cod 18:
  0,0452% si 0,0453%); eroarea la pool 17-19 (schemele 5/40 mari); lista
  incompleta a adoptarilor; recomandarea pentru castiguri sub 1%; garantia
  pierduta nespusa; comanda de reproducere. Toate reparate, cu teste.
- Raport: `scripts/analysis/lr_optimality_2026-10-20.md`; date
  `lr_schemes_2026-10-20.json`.
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 143 fisiere `test_*.py`,
  3313 teste trecute, 11 sarite, zero esecuri (20 min 14 s). Aplicatia reala, pe
  o copie izolata (Playwright, 390 si 1440 px): panoul 6/49 spune Cod 59 optima,
  5/40 arata pragurile nedovedite ale Cod 37 si 38 si coverul de 404; fara
  derulare orizontala.

### Extindere 5/40 si Joker; Istoric hits numai 4+ — 2026-10-19

- Extinderea ceruta: Loto 5/40, pool 9..15 (toate cele sase numere
  extrase din 40, bilet de 5), si Joker Urna 1, pool 9..19 (cinci din 45).
  Aceleasi 16 ipoteze adaptive, adaptate geometriei, plus 16 combinatii
  de rang 50% cu Markov pentru fiecare joc; Markov si frequency separat.
  Nu s-au adaugat alte state sau o cautare de pool pe Urna 2.
- Protocolul, parametrii si sursele au fost semnate inaintea evaluarii.
  Scoruri strict din zile anterioare; selectie pe ferestre anterioare de
  20% la originile 70/80/90%, criteriu media ratelor 4+ peste poolurile
  jocului, consecutive 2. Ultimele 20% sunt evaluare retrospectiva
  prequentiala pe istorice reutilizate, nu holdout virgin. Top-N brut este
  diagnostic si foloseste aceleasi alegeri. Fiecare K foloseste selectorul
  canonic real, fara a presupune pooluri incluse unele in altele.
- 5/40, 361 de extrageri: selector 6.133755%, Markov 5.856747%, diferenta
  +0.277008 pp, p unilateral 0.424950, Holm pe cele doua jocuri 0.849900,
  CI95 al diferentei -2.240954..+2.817112 pp. Joker, 446 de extrageri:
  3.872809% fata de 4.810436%, diferenta -0.937627 pp, p 0.888300,
  Holm 0.888300, CI95 -2.472142..+0.573365 pp. Niciun selector nu trece
  poarta; 0/32 definitii fixe trec Holm in fiecare joc, 0/64 impreuna.
  Nu s-a promovat nicio metoda si nu s-a rescris decizia de productie.
- Metodele din configuratia curenta, inregistrate per pool in protocol,
  au 7.162643% la 5/40 si 4.790053% la Joker. Sunt DOAR diagnostic pe
  istoricul reutilizat, cu selectie standardizata: nu reprezinta o reluare
  a deciziilor si setarilor istorice de productie sau o validare externa.
  Zero hituri creste numeric fata de Markov: 12.623664% / 10.961615% la
  5/40 si 14.859356% / 13.575214% la Joker. Nu se afirma avantaj fata de
  hazard sau cresterea tuturor indicatorilor. Inferenta paired pe zile
  este conditionata pe traseele observate, fara calibrarea intregii
  cautari adaptive sub un nul IID.
- Validator separat: 37419 controale, zero discrepante; toate cele 576
  de randuri ale candidatilor si 11118 din traseu coincid cu JSON/NPZ.
  Per joc: noua tinte canonice, trei prefixe pentru toate cele 32 de
  definitii, 21 de prefixe directe de experti, perturbarea tintei.
  Cache-ul si jurnalele raman locale in TEMP; fisierele operative
  protejate au aceleasi amprente inainte/dupa.
- In Clasament, Istoric hits afiseaza numai pragurile 4+ si 5+ si
  extragerile cu minimum patru numere, pentru toate jocurile, indiferent
  de tinta bench. La fel sumarul reluarii Bilet complet. Procentele
  pastreaza toate extragerile evaluate la numitor; filtrul ≥4/≥5 revine
  la pagina 1. Nu se modifica scorerii, setarile sau cache-ul. Schimbarea
  intra la repornirea normala (reload=False); aplicatia reala nu a fost
  repornita si nu s-a trimis mail de test.
- Audit in copie izolata: 13 istorice, 848 verificari de paritate,
  151 designuri, 26 de pipeline-uri, 13 profile complete; worker separat
  pe 13 jocuri si UI HTTP 200, fara modificarea fisierelor protejate.
- Suita completa, Windows / Python 3.14.8, copie locala izolata:
  3182 passed, 20 skipped, 272 warnings in 1310.41s (0:21:50).
  Cele 47 de surse stiintifice coincid cu manifestul si copia testata;
  UI-ul si testele au aceleasi surse, sintaxa celor 19 fisiere Python si
  git diff --check trec. Ulterior cercetarii, raportul local are alta
  amprenta, cu data dinaintea suitei finale; este pastrat, fara a atribui
  cauza. Decizia, setarile, istoricul poolurilor si Re-Bench-ul statiei
  coincid in continuare cu amprentele inregistrate.
- Dovezi: `scripts/analysis/pool_extension_2026-10-19.*`, protocolul,
  CSV-urile, validarea si auditul aplicatiei cu acelasi prefix.
  Reproducere: `python -m scripts.analysis.validate_pool_extension_2026_10_19
  --verify scripts/analysis/pool_extension_2026-10-19.json` din radacina.

### Metode adaptive noi si clarificarea mailului — 2026-10-19

- Cautare noua numai Romania si Bulgaria: 16 definitii in trei familii
  (BOCPD zilnic, interactiuni cu doua antecedente lag2, calibrare bilineara
  online a rangurilor), plus 16 combinatii 50% cu Markov. Parametrii,
  amprentele si regulile sunt fixate inainte de calcularea hiturilor.
  Markov si frequency sunt controale separate; scoruri strict din trecut.
- Acelasi obiectiv primar: media ratelor 4+ peste poolurile 9..16, limita
  de consecutive 2, selector pe ferestre anterioare la originile 70/80/90%.
  Ultimele 20% sunt o evaluare retrospectiva prequentiala pe istorice deja
  explorate. Scorurile parintilor sunt reutilizate numai dupa verificarea
  semnaturilor si alinierii; noul cache si jurnalele raman in TEMP.
- Romania, 529 de extrageri: selector 3.355388%, Markov 3.827977%,
  p unilateral 0.763640, CI95 al diferentei -1.813054..+0.858902 pp.
  Bulgaria, 142 de extrageri: 4.665493% fata de 2.200704%, p 0.066370,
  CI95 -0.528169..+5.545775 pp. Selectorul nu trece poarta fixata;
  0/32 definitii trec Holm in fiecare tara (minim Holm 1.00).
  Nicio metoda promovata si nicio decizie de productie rescrisa.
- Zero hituri este numeric mai frecvent pentru selector in ambele tari:
  Romania 17.107750% fata de 16.824197%, Bulgaria 20.070423% fata de
  16.109155%. Nu se afirma imbunatatirea tuturor obiectivelor sau un
  avantaj fata de hazard. Testele paired sunt conditionate pe traseele
  observate, fara calibrarea tuturor rundelor adaptive sub un nul IID.
- Validator independent: 12861 controale, zero discrepante, doua tari;
  4896 de verificari canonice de pool pe tara, trei prefixe pentru toate
  cele 32 de definitii, noua prefixe directe ale expertilor si perturbarea
  tintei. Cele 66 de teste specifice noi trec; rezerva frequency invalida
  nu contamineaza o metoda care nu a consumat-o.
- Mailul numea „a batut hazardul” simpla rata numeric peste referinta in
  ferestre suprapuse. Acum spune explicit „rata observata peste media
  aleatoare ... (comparatie descriptiva)”, pastrand cifrele si aceeasi nota
  Holm ca panoul. Decizia locala 6/49 k9: logit_pooled_feats, 43 de candidati,
  Holm p=1.00, deci avantaj nedemonstrat. low_confidence=False nu inlocuieste
  testul Holm. Textul nou intra la repornirea normala (reload=False);
  aplicatia reala nu a fost repornita si nu s-a trimis mail de test.
- Audit intr-o copie izolata: 13 istorice, 848 verificari de paritate,
  151 designuri, 26 de pipeline-uri; worker separat pentru toate cele 13
  jocuri si UI HTTP 200. Fisierele protejate au ramas intacte.
- Suita completa, Windows / Python 3.14.8, copie locala izolata:
  3015 passed, 20 skipped, 272 warnings in 1464.59s (0:24:24).
  Cele 50 de surse stiintifice ale copiei coincid cu manifestul; aceeasi
  sursa a aplicatiei cu mailul corectat. Sintaxa celor 11 fisiere Python
  modificate si git diff --check trec. Toate cele 512 randuri ale
  candidatilor si 8048 de randuri din traseu coincid cu JSON/NPZ.
- Raport, protocol, JSON, CSV-uri si validare:
  `scripts/analysis/pool_adaptive_649_2026-10-19.*`.
  Validatorul se lanseaza ca modul din radacina proiectului:
  `python -m scripts.analysis.validate_pool_adaptive_2026_10_19 --verify ...`.

### Alte combinatii pentru pool 9..16, Romania si Bulgaria — 2026-10-19

- La cererea explicita a utilizatorului, aceasta continuare compara Romania
  si, in plus, NUMAI Bulgaria. Alte state se adauga numai daca le cere.
  Protocolul si runnerul initial sunt arhivate; amendamentul de scop este
  inregistrat inainte de prima evaluare bulgareasca. Germania terminase si
  Cehia era la scoruri cand au fost oprite celelalte tari; rezultatele lor
  nu intra in raportul acestei continuari.
- 208 combinatii din 47 de scoreri de productie: 138 de perechi ponderate
  Markov+expert, 8 agregari robuste, 12 RRF, 4 medii geometrice si 46 de
  corectii reziduale de rang. Scoruri numai din trecut, rang mediu la
  egalitate, fallback frequency explicit; nicio schimbare in productie.
- Selector fixat anterior: origini 70/80/90% din zilele CSV, fereastra
  anterioara de 20%, alegere fixa in blocul urmator, tinta media ratelor
  4+ peste poolurile 9..16 cu limita de consecutive 2. Perioada 70..80%
  este diagnostic; 80..100% este evaluare retrospectiva prequentiala,
  nu holdout virgin. Top-N brut foloseste aceleasi alegeri.
- Romania, 529 de extrageri: selector 4.584121%, Markov 3.827977%,
  p unilateral 0.125440, CI95 al diferentei -0.470944..+2.011724 pp.
  Bulgaria, 142 de extrageri: 2.992958% fata de 2.200704%, p 0.316360,
  CI95 -2.024648..+3.697183 pp. Diferente numerice pozitive, fara
  superioritate demonstrata; 0/208 statice trec Holm in fiecare tara.
- Cea mai mare rata statica romaneasca, observata DUPA rezultate:
  `combo_rank_m025__dmd_forecast`, 5.482042%, p brut 0.040570, Holm 1.
  Nu inlocuieste selectorul si nu este o metoda confirmata. Nici toate
  obiectivele nu cresc: zero hituri in Romania 17.060491% fata de
  16.824197% la Markov. Statisticile sunt conditionate pe traseele
  observate; nu calibreaza toate rundele adaptive sub un nul IID.
- Validare independenta: 57099 controale, zero discrepante, numai doua
  tari; refacerea integrala a selectorului/statisticilor si noua prefixe
  directe pe tara. Toate cele 3328 de randuri CSV statice si 6344 de
  randuri din traseu coincid cu NPZ; fisierele operative protejate au
  aceleasi amprente. Cele 62 de teste specifice trec si dupa amendament.
- Suita completa, Windows / Python 3.14.8, copie locala izolata: 2949 passed, 20 skipped, 272 warnings in 1402.42s (0:23:22).
  NumPy 2.5.2, SciPy 1.18.1; sursele stiintifice ale copiei coincid cu
  manifestul. Sintaxa si git diff --check trec.
- Raport si dovezi: `scripts/analysis/pool_combinations_649_2026-10-19.md`,
  JSON, CSV-uri, protocoale si validare cu acelasi prefix. Cache-ul ramane
  local; jurnalele de durata sunt locale, dupa intreruperea I/O pe G:.

### Cautare pool 9..16 la 6/49 fata de Markov — 2026-10-19

- 47 de metode existente + patru agregari online noi, scoruri strict anterioare zilei tinta, limita de consecutive 2; top-N brut separat. Protocol si amprente fixate inainte de numararea hiturilor; amendament numai pentru verificarea CRLF/LF, fara retuning.
- Split pe zile 60/20/20: 532 de extrageri pe dezvoltare, 529 pe confirmare. Finalistul unic `cusum_burst` are pe confirmare media ratelor 4+ 2.599244% fata de 3.827977% pentru Markov; Holm 1.000000. Avantaj confirmat dupa Holm: 0/45 candidati eligibili.
- Extern, sase tari / 30176 de extrageri: 3.543793% fata de 3.700374%; p 0.908140. Istorice reutilizate retrospectiv; nu sunt dovezi prospective. Nicio metoda noua promovata, decizia si output-urile de productie ramase intacte.
- Validator independent: 32216 controale, zero discrepante; noua prefixe pentru fiecare finalist/baseline. Suita completa: 2887 passed, 20 skipped, 272 warnings in 1591.20s (0:26:31).
- Raport, protocol, JSON, CSV per extragere si validare: `scripts/analysis/pool_selection_649_2026-10-19.*`. Cache NPZ separat si local.

### Continuarea workflow-ului Claude si audit pe module — 2026-10-18

- Registry renumarat: 53 de intrari active (include experimentul exclus
  `interval_extrema_k16`); per_game 52/51/51/48. Foldurile locale au 824 de
  randuri, 28 failed (sapte metode de co-aparitie pe Urna 2, patru ferestre).
  Snapshotul se opreste la 15 octombrie, istoricele includ 18 octombrie.
- Markov calculeaza numai randurile sursa folosite, pastrand scorurile si
  clasamentele exact: 2.728 prefixe si cazuri speciale; lag2 pe cele trei jocuri
  cu pool, ~2,1..2,46x mai rapid numai scorerul, nu aplicatia intreaga.
- Validarea coloanelor deja numerice evita conversia redundanta: matrice si
  masca identice pe 13 istorice si 4.000 de randuri sintetice / opt dtype;
  ~1,54x la 6/49, 2,19x la 5/40, 1,82x la Joker numai validarea.
- DMD include intreg blocul singular egal la limita de rang si nu transforma
  roundoff-ul unei prognoze nule in clasament. Defect reprodus independent
  din HEAD pe Urna 2; rangul poate creste peste sase. Copiile inghetate ale
  testelor prospective raman intacte. Bench v23, worker v20; WF ramane v31,
  cu `|dmd-svd-ties1` numai pentru deciziile cu DMD (si ensemble/Urna 2).
  Re-Bench complet necesar pentru un clasament actualizat; decizia si
  output-urile locale ale utilizatorului nu sunt rescrise de audit.
- Coada: progres monoton atomic; un worker nu poate fura jobul revendicat
  de alt token nici inaintea primului callback. Requeue si recuperarea
  randurilor legacy fara token raman functionale.
- Workflow-ul Claude: exportul ILP restaurat; `weighted` si `multihit`
  integrate numai ca override-uri experimentale explicite. Metodele automate
  raman La Jolla fara plafon / hitcover cu buget. La pool16 g4, 3 jocuri x
  3 bugete (10/30/65) x 2 metode, toate cele 18 comparatii pierd la 4+ fata
  de automat. Ponderarea scorurilor nu este o probabilitate predictiva.
  Refinarile generice nu ating aceste metode (ar putea rupe multiplicitatea).
  Cheile WF: `weighted` semneaza fisierul C fara plafon; `multihit|mh1|lambda2`.
- Designul Claude H(11,5,4), 65 de variante, este certificat strict in sase
  comparatii: scoruri descrescatoare, plate si mixte pe 5/40 si Joker. La
  scor descrescator, P4+ pe cel putin o varianta creste 3,375643% -> 3,797982%
  la 5/40 (+12,51% relativ), 0,900505% -> 0,942166% la Joker (+4,63%), fara
  pierderi la alte praguri 3..5. Acoperirea de 4 ramane partiala, 98,48%.
  Fisierul H si sectiunea lui intra deja in amprenta cache-ului afectat.
- Toate cele 46 de celule ale deciziei tinta4 coincid cu snapshotul
  recalculat (16 campuri, zero nepotriviri); avantaj Holm demonstrat 0/46,
  p ajustat minim 0,102454. Sunt 20 de scoreri distincti selectati. DMD era
  ales numai la 6/49 k6/k7/k8, care cer reevaluare dupa fix. Nu se
  promoveaza scoreri noi.
  Toate cele 52 de covere C locale coincid ca marime cu cele mai bune din
  arhiva oficiala La Jolla, Zenodo 19735294, versiunea1.2 din 24 aprilie2026
  (baza inghetata in martie). Nu este o dovada a minimalitatii globale.
- Auditul aplicatiei: 13 istorice, 848 verificari de paritate, 151 designuri,
  26 pipeline-uri, 13 profile complete; worker separat pe 13 jocuri si
  UI HTTP200; fisierele de productie protejate au aceleasi amprente.
- Verificare finala Windows / Python 3.14.8: 2.853 teste trecute, 20 omise,
  zero esecuri (24 min 31 s); sintaxa si git diff --check trec.
- Dovezi: `scripts/analysis/scoring_audit_2026-10-18.md`,
  `claude_wheeling_2026-10-18.md`, `audit_application_2026-10-18.json`,
  `cover_source_check_2026-10-18.json`; comparatia de geometrie se reface
  prin `audit_claude_wheeling_2026_10_18.py`.

### Schemele reduse ale Loteriei Romane — 2026-10-17

- Cerinta: utilizatorul joaca la 6/49 schemele reduse LR, deci analiza trebuie
  facuta pe ele. Panoul stia numai codul si numarul de variante si avertiza ca
  garantia nu e documentata.
- Desfasurarile vin din brosurile loto.ro (`extras_brosura-649.pdf`,
  `extras_brosura_Loto540.pdf`, `extras_brosura_joker.pdf`).
  `scripts/analysis/import_lr_schemes.py` citeste grila (`pdftotext -bbox`) si
  scrie o schema numai daca indexul de castiguri recalculat coincide exact cu
  cel tiparit. Au trecut toate cele 33 de scheme cu variante intregi:
  - 6/49: 7 scheme;
  - 5/40: 16 scheme;
  - Joker: 10 scheme.
  Cele 18 scheme 6/49 cu variante de 2-4 numere (combinate compuse) sunt sarite
  si listate. Fisierele sunt `covering_designs/lr/LR_<joc>_cod<NN>.txt` (pozitii
  1..n, 1 = cel mai mic numar jucat; brosura 6/49, exemplul 3, o arata, iar la
  5/40 si Joker e presupusa si spusa in panou). `index_oficial.json` tine
  indexurile tiparite si amprenta variantelor verificate (`rows_sha256`): indexul
  nu fixeaza singur desfasurarea (o reetichetare il pastreaza, tabelul Joker pe
  intervale accepta si cateva variante schimbate). `test_lr_schemes.py`
  recalculeaza indexul si compara amprenta.
- Analiza (`scripts/analysis/lr_schemes_2026-10-17.md`):
  - Cod 59 (6/49, 16 numere, 112 variante, 896 lei) are exact sansele celui
    mai bun wheel al aplicatiei cu 112 variante: 4+ 7,43%, 5+ 0,207%;
  - 4 numere iesite din 16 dau 4 pe o varianta in 92,31% din cazuri;
  - coverul complet g4 (152 de variante, 1.216 lei) da 4+ 7,96% si 5+ 0,251%,
    dar costa mai mult pe extragerea cu 4+;
  - pe 777 de extrageri WF, Cod 59 pe pool-ul de atunci: 4+ in 60, 5 in 0;
    coverul de 152: 65 si 1.
  - La 5/40 pool 16, Cod 37 bate wheel-ul de 348 de variante la 4+, iar Cod 38
    ajunge la 4+ cat coverul complet de 404, cu 39 de variante in plus si 5 mai
    mare.
  - La Joker nu exista cod pentru 16 numere.
- Aplicatia (§6), fara schimbare de pool, scorer, variante sau cache:
  - panoul arata codul, garantia, sansele exacte, comparatia cu wheel-ul si
    desfasurarea pe pool;
  - „📜 Istoric hits” rejoaca schema pe pool-ul fiecarui pas;
  - raportul si mailul numesc codul.
- Revizia adversariala a diff-ului (5 zone, fiecare constatare verificata
  separat): 17 confirmate, minore sau marunte, toate reparate, cu teste care pica
  pe commit-ul anterior. Amprenta variantelor; geometria 5/40 si Joker testata;
  incarcarea accepta BOM, respinge schemele goale si codurile dublate, iar un
  fisier necitibil e numit ca atare, nu drept „fara schema”; sansele mici fara
  exponent (`_five_plus_pct`: 0,000086%, nu „8.6e-05%”); „cel putin o varianta”
  si urna 1 la Joker; „fara schema cu variante intregi” (la 6/49 exista si scheme
  cu variante de 2-4 numere); pool gol si baza restransa cu aceeasi marime in tot
  panoul; Istoric hits nu mai neaga codul cand pasii n-au pool-ul in context;
  raportul: derivarea celor 60 de extrageri cu 4+ (57 cu exact 4 in pool, 52
  prinse; 8 cu 5, toate), datele pe praguri in JSON, nota Joker 5 -> 4 (sigur la
  LR, 92,86-99,33% la wheel-ul aplicatiei).

### Istoric hits cu pool-ul de atunci si audit pe module — 2026-10-17

- Cerinta: la „📜 Istoric hits”, langa „5 hits”, cu ce pool s-au prins. Tabelul
  „🗓️ POOL” arata acum extragerea si pool-ul jucat la acel pas (din
  `ticket_context`, ales numai din extragerile de dinainte), cu numerele iesite
  ingrosate; tabelele de variante 4+/5+ arata varianta cu cele mai multe numere
  prinse. Titlul spune cate extrageri are fiecare nivel, iar selectorul „toate /
  ≥4 / ≥5” le filtreaza de la pagina 1 (§6). Pe 6/49, „un singur 5” era prima
  pagina din 16: WF are 8 extrageri cu 5 in pool, fata de 8,45 la intamplare.
- Auditul WF pe toate jocurile (6/49 777, 5/40 523, Joker 658 de pasi): niciun
  defect de logica sau de numaratoare. Fara date viitoare, pool-urile refacute
  independent din CSV-ul taiat coincid, cache-ul (partial, reluat, fara context,
  `cache_only`) da acelasi rezultat ca o rulare noua, paralel = serial.
  Distributia hiturilor de pool urmeaza legea hipergeometrica (6/49 chi-patrat
  p 0,87; 5/40 5+ 26 fata de 15,4, exces, nu lipsa, Holm 0,07; Joker 0,07-0,11).
- Auditul pe module (texte, asezare, generare, verificarea rezultatelor,
  semantica istoricului, clasament), fiecare constatare verificata adversarial;
  cele confirmate sunt reparate, fiecare cu test care pica pe codul vechi
  (`test_audit_2026_10_17.py`):
  - garantia efectiva in „Garantia g nu asigura g+1” (inainte mereu „4 nu
    asigura 5”); sansele Joker si fara numarul Urnei 2;
  - fiecare urna cu nota ei Holm in panou, raport si notificarea Auto-Pilot;
    rezerva Urnei 2 se spune si pe randul top-1;
  - Istoric hits si raportul spun ca metoda e aleasa pe aceleasi extrageri
    (nu e validare externa), si peste hazard, cu p-ul binomial; antetul spune
    ca se numara pool-ul de atunci, cu setarile rezultatului afisat;
  - mailul „CEL MAI BUN REZULTAT” are numarul asteptat pentru un pool oarecare;
    sub RATING, mailul spune ca ratingul e al top-K brut cand pool-ul jucat
    are limita de consecutive, penalizare sau restrangere (ca nota de bench);
  - sub 1024 px, butonul plutitor „☰” deschide sertarul cu comenzile (antetul
    neschimbat); pe telefon, tabelele din Istoric hits incap (un rand pe prag);
  - clasamentul: numai `random` e realizarea hazardului, filtrele excluse sunt
    martori; o generare de dinaintea deciziei de acum e numita ca atare;
  - la pornire, cu decizia mutata, „Walk-forward sarit” in loc de sectiune lipsa;
  - ETA-ul Re-Bench imparte la procesele paralele (`runner.bench_worker_count`);
    tabelul de intervale pe tinta jocului (5/40: 4+); `hit_forecast` recomanda
    pool-ul minim (worker `v19`); sume in lei cu spatiu ingust la mii; fara
    `g_range`; acordul numeralelor („777 de extrageri”, „1 extragere noua”).
- Ramase de decis, nereparate: `pair_lift_last` (5/40 pool 16) pune numerele
  ultimei extrageri la coada (0 din 6 in top-16 la 97% din pasi); la fel, in
  sens invers sau acelasi, metodele de gap (`gap_current`, `croston_interval`)
  si de recenta (`ewma_hl30`, `imapa_agg`). Decizia din 2026-10-07 (§4.2) nu pune
  poarta pe extragerea precedenta la jocurile cu pool; o schimbare cere
  Re-Bench. La plafon 64 -> 65 de bilete (Joker g4), 3+ pe variante scade
  22,49% -> 22,16%: certificarea e fata de wheel-ul aceluiasi buget, nu fata de
  bugetul anterior.
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 116 fisiere `test_*.py`,
  2743 teste trecute, 11 sarite, zero esecuri (14 min 40 s). `audit_application.py`:
  13 istorice, 848 verificari de paritate, 151 designuri, 26 de pipeline-uri,
  13 profile de cover complet, worker separat pe 13 jocuri si UI HTTP 200,
  fisierele de productie neatinse. Aplicatia reala (Playwright, 390/1000/1440 px):
  butonul „☰” deschide sertarul, fara derulare orizontala a paginii, tabelele
  din Istoric hits incap in 326 px; „≥5” pe 6/49 arata cele 8 extrageri.

### Audit si mai multe hituri pe bilete, runda a treia — 2026-10-16

- Cerinta: audit pe ultimul `main` si cod care sa dea mai multe hituri, cu
  accent pe pool-ul extins (la 6/49 maximum 16). Rata pool-ului ramane
  hipergeometrica; parghia e asezarea numerelor pe bilete, la acelasi pool si
  acelasi numar de bilete. Audit pe 6 zone (designuri, limita de consecutive,
  „Bilet complet”, motor si worker, date, UI), fiecare constatare reprodusa si
  verificata adversarial; cele confirmate sunt reparate, fiecare cu test care
  pica pe codul vechi.
- Configuratia utilizatorului (6/49 pool 16, g4, fara plafon: C(16,6,4), 152
  de variante) e la frontiera: 3+ si 4+ pe un bilet sunt deja maximul
  pool-ului, iar pentru 5+ nicio rearanjare certificata a coverului complet
  (recoacere in C, 6 x 3M si 4 x 10M mutari). La fel la pool 15 si la 5/40 si
  Joker pe pool 16. Granita 151/152 e un compromis documentat in §7.
- Livrat, fiecare certificat la fiecare apel (acelasi numar de bilete
  distincte, numerele jucate raman, niciun prag 3..extrase in scadere, castig
  strict, garantia nu scade):
  - covere complete rafinate, pool 9..14 (`covering/refined_covers.py`,
    `covering_designs/refined/R_*`): 12 geometrii, g+1 +0,26..+7,33%;
  - designuri lotto „g daca c” rafinate, pool 10..16 (`RL_*`): 66 din 84 de
    geometrii, mediana +4,65% la pragul garantiei, maxim +12,72% (6/49 pool 16,
    3 daca 5, 10 bilete); cu plafon, wheel-ul clasic certificat in locul
    designului trunchiat, cu acoperirea lotto nedescrescatoare (5/40 4 daca 5,
    64 de bilete: 3+ +25,5%, 4+ +18,9%);
  - garantia 5 si 6 peste 64 de bilete ia designul cu buget al garantiei 4
    (6/49 pool 16 g5, 100 de bilete: 4+ 6,06% -> 6,73%);
  - garantia egala cu biletul, cu plafon: biletele unei garantii mai mici
    (`covering/guarantee_portfolio.py`), motor si „Bilet complet” (6/49 30 de
    bilete: 3+ 24,10% -> 27,00%; 5/40 100: 3+ 32,99% -> 45,56%);
  - „Bilet complet” cu garantia completa: designul canonic e al doilea
    candidat; pe 77 de pasi 15 castiga (pana la +5,1% la g+1), niciunul nu pierde.
- Reparatii: o sectiune H invalida e sarita singura; memoria designurilor pe
  data si marime; reluarea „Bilet complet” pe pool 16 ~0,11 s pe pas (inainte
  0,8-0,9 s); butonul „🎟️ Bilet complet” nu mai blocheaza bucla NiceGUI;
  scorurile rotunjite egale nu mai inverseaza pozitiile din design; motorul
  livreaza biletele in ordinea scorului; cheia worker-ului pe pool-ul jucat;
  WF oprit de buget spus in panou, raport si stare; RATING din mail cu o
  zecimala; 5+ mic in reluare cu cifre semnificative; auditul limitei de
  consecutive in ordinea clasamentului; singularul in testele pe extrageri
  viitoare; jurnalul `cache_only`.
- Chei: WF `rc`, `rl`, `lc1:`, `lg1:` (§8), fara bump global; worker `v18`.
  Revizia adversariala a diff-ului (4 zone, fiecare constatare verificata
  separat, doua runde): `lc1` si `lg1` semneaza fisierele pe care ramura le
  poate adopta; pe ramura lotto, fara plafon si la orice plafon care cuprinde
  designul, aceleasi bilete (rafinat sau clasic certificat, cel mai bun; pool 9
  „3 daca 4” la 5/40 si Joker: 3+ +1,7% si +1,9%); candidatii canonici sunt
  memorati si pe amprenta fisierelor C, R, H; generatorul lotto refacut si
  verificat octet cu octet pe doua geometrii.
- Rapoarte: `scripts/analysis/audit_hits_2026-10-16.md`,
  `refined_covers_2026-10-16.md`, `refined_lotto_2026-10-16.json`;
  generatoare `gen_refined_covers.py`, `gen_refined_lotto.py` (gcc).
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 114 fisiere `test_*.py`,
  2708 teste trecute, 11 sarite, zero esecuri (16 min 15 s). `audit_application.py`:
  13 istorice, 848 verificari de paritate, 151 designuri, 26 de pipeline-uri,
  13 profile de cover complet, worker separat pe 13 jocuri si UI HTTP 200,
  fisierele de productie neatinse.

### Optimizare cover design si hituri pe bugete fixe (pool 14, 15, 16) — 2026-10-16

- Dupa reducerea coverelor complete La Jolla C(14,6,4) la 80 de variante si C(15,6,4)
  la 117 variante, designurile cu buget `H_14_6_4.txt` si `H_15_6_4.txt` au fost
  re-prunate si extinse recursiv din noile baze, iar `H_16_6_4.txt` a fost optimizat
  suplimentar prin pasul fin de extindere si pasul unitar de prunare.
- `scripts/analysis/refine_budget_designs.py` a primit suport pentru iterare
  automata pana la convergenta (`--max-rounds`), cu default pe bazinele 14, 15, 16.
- 62 de sectiuni de buget sunt imbunatatite strict si certificate:
  - Pool 14: 14 din cele 15 sectiuni (65..79) imbunatatite (93,3%), castig 4+ pana la +1,795%;
  - Pool 15: 38 din cele 52 de sectiuni (65..116) imbunatatite (73,1%), castig 4+ pana la +5,014% si 5+ pana la +2,082%;
  - Pool 16: 10 din cele 87 de sectiuni (65..151) imbunatatite suplimentar prin cautare exhaustiva iterativa.
- Fiecare sectiune respecta strict certificarea exacta pe 6/49 si 6/45: acelasi numar de
  variante, toate pozitiile jucate, nicio probabilitate in scadere la vreun prag 3+..6+,
  acoperirea garantiei pastrata la nivelul incumbentului sau 100%.
- Semnaturile existente ale sectiunilor H invalideaza numai cheile WF afectate,
  fara bump global de WF. Raport complet: `scripts/analysis/budget_refinement_2026-10-16.md`
  si datele in `scripts/analysis/budget_refinement_2026-10-16.json`.

### Audit consecutive si selectie mai rapida — 2026-10-16

- Problema verificata pe ultimul job local 6/49: clasamentul initial contine
  2..6 si 14..16, dar pool-ul jucat si toate cele 152 de variante respecta
  limita 2. UI-ul are deja optiunea pornita implicit si salvata; taskul,
  worker-ul si WF primesc aceeasi limita. Nu s-a gasit o pierdere a setarii.
- Scorerul curent `markov_lag2` are 49 de scoruri distincte, inclusiv la
  granita pool-ului 16; seriile nu provin din departajare. Pentru un pool
  uniform de 16 din 49, probabilitatea unei serii de minimum 3 este 74,458%,
  fata de 4,770% la 6 numere. Istoricul: 123/2593 = 4,744%. Seria observata
  nu justifica modificarea scorerului sau promovarea filtrului ca avantaj.
- Capacitatea din `ranking._max_addable` foloseste acum eliminarea celui
  mai din dreapta numar optional la prima secventa prea lunga (intersectare
  exacta de intervale), in locul programarii dinamice. Nicio schimbare de
  pool, limita aplicata sau numere sarite: 78.732 cazuri de capacitate si
  1.500 selectii comparate cu versiunea anterioara. Pool 16 / univers 49:
  1,537 -> 0,235 ms, 6,53 ori mai rapid NUMAI calculul limitei.
- UI-ul si raportul disting secventa maxima consecutiva in pool-ul jucat de
  cea din selectia initiala inregistrata. Nu reconstruiesc clasamentul brut
  din top25 rotunjit si nu folosesc bifa curenta pentru rezultate vechi.
  Optiunea spune explicit ca este activata implicit, se memoreaza si se
  aplica la generarea urmatoare. Preferintele salvate nu se modifica.
- Fara bump de cache: rezultatele, scorurile si biletele sunt identice.
  Raport reproductibil: `scripts/analysis/audit_consecutive_2026_10_16.md`.
- Verificat pe Python 3.14.8 / Windows, copie izolata: 109 fisiere de teste,
  2560 teste trecute, 20 omise, zero esecuri (16 min 29 s). Auditul aplicatiei:
  13 istorice, 848 verificari de paritate, 151 designuri, 26 pipeline-uri,
  13 profile de cover complet, worker separat pe 13 jocuri si UI HTTP 200.
  Fisierele si preferintele locale ale utilizatorului au ramas intacte.

### Cover design, prioritar Loto 6/49 — 2026-10-15

- Cele 52 de covere clasice au fost comparate cu arhiva oficiala La Jolla,
  Zenodo 19735294 (CC BY 4.0). 12 fisiere mai mici, fiecare verificat
  exhaustiv la 100%: 6/49 g4, pool 14: 86 -> 80, pool 15: 130 -> 117,
  pool 16: 172 -> 152 (-11,63%); g5 pool 16: 986 -> 808 (-18,05%).
  Pick 5 g4 pool 16: 416 -> 404. Provenienta, contributorii, intervalele
  exacte din arhiva si amprentele sunt in
  `scripts/analysis/ljcr_designs_2026_10_15.json`; import verificabil prin
  `import_ljcr_designs.py`, fara descarcari la pornirea aplicatiei.
- Coverele complete reduc costul aceleiasi garantii. Nu afirma dominanta
  la pragurile mai mari: de exemplu, 6/49 pool 16 g4 pastreaza P(4+)
  7,960002%, dar P(5+) a fisierelor brute scade 0,292188% -> 0,251434%
  cand se cumpara 152 in loc de 172 variante. Raport:
  `scripts/analysis/complete_covers_2026-10-15.md`.
- La buget fix, 6/49 pool 16 g4: 51 din cele 87 de sectiuni (65..151)
  imbunatatite prin eliminari/adaugari marginale din designuri existente;
  38 cresc 4+, 13 cresc numai 5+. La 150 variante: P(4+) 7,616405% ->
  7,861831%; maxim relativ +5,046% la 136 variante. Certificare exacta,
  inclusiv independenta de motor, pe 6/49 si 6/45: acelasi numar de variante
  distincte, toate pozitiile jucate, niciun prag 3..6 si nicio acoperire a
  grupelor de 4 in scadere. Cautarea este numai offline (~225 s), prin
  `scripts/analysis/refine_budget_designs.py`; productia citeste designurile
  si le certifica la fiecare apel. Nu apare un cost suplimentar de cautare.
- Semnaturile existente ale fisierelor C si sectiunilor H invalideaza numai
  cheile WF afectate, fara bump global v31. Bugetul care cuprinde acum
  coverul complet trece automat pe garantia 100%. Sectiunile H la sau peste
  noua dimensiune completa sunt eliminate (nu mai sunt accesate).
  Worker v16 acopera inclusiv apelantii vechi fara configuratie; UI-ul
  continua sa trimita `use_cache=False`. Modul automat „Bilet complet”
  nu citeste aceste fisiere si ramane neschimbat.
- Testul Joker pentru zero extrageri viitoare foloseste acum o copie temporara
  a celor 2.194 de randuri inregistrate, verificata prin amprenta protocolului.
  Apelul pe istoricul curent esua dupa prima extragere noua din 15 octombrie;
  metoda inghetata, evaluatorul, protocolul si istoricul real raman intacte.
- Verificat pe Python 3.14.8 / Windows, intr-o copie izolata: 107 fisiere
  `test_*.py`, 2533 teste trecute, 20 omise, zero esecuri (22 min 17 s).
  Audit: 13 istorice, 848 verificari de paritate, 151 designuri C/L,
  26 de pipeline-uri, 13 profile de cover complet, worker separat pentru
  13 jocuri si UI HTTP 200. Benchmarkul local in curs ramane separat; suita
  foloseste fixture-urile complete versionate.

### Mai multe hituri pe bilete, runda a doua — 2026-10-12

- Cerinta repetata: cod care sa dea mai multe hituri. Cautare exhaustiva pe
  cinci parghii (mai mult calcul in recoacerea existenta, bugete peste 64,
  biletul fizic cu garantia completa, contabilizarea hiturilor, configuratia
  la cost egal), 23 de agenti, fiecare constatare reprodusa de un verificator
  independent. Contabilizarea: zero hituri pierdute (27 de pasi WF reali
  recalculati din CSV). Configuratia: pool 16 / g4 e la 0-1,07% de cea mai
  buna din UI; nimic de schimbat. Mai mult calcul la 1..64 de bilete:
  castiguri reale, dar mediana 0,16% la cost 5x; varianta „cel mai bun design
  certificat” castiga in 3 din 155 de configuratii si nu pierde nicaieri —
  nu merita invalidarea cache-ului WF; calea ramane bit cu bit cea veche.
- Livrat 1, „Bilet complet” cu garantia completa inainte de umplere (§6, §7):
  toate variantele trec prin recoacere cu pragul urmator intai si acoperirea
  100% tinuta (`improve_full_cover_variants`); castig la g+1 in 39 din 67 de
  configuratii cu parghie, maxim +6,92% (6/49 g4 pool 10, 10 bilete, 5+),
  +5,87% la 6/49 g3 pool 10 cu 5 bilete (4+), 0 la 5/40 g4; 0,5-1,3 s; fara
  bump de cache. Garantia o asigura apoi toate variantele (`refined`).
  Raport: `scripts/analysis/full_cover_anneal_2026-10-12.md`.
- Livrat 2, designuri cu buget pentru 65+ bilete (§7, §8): 6/49 g4, pool
  13..16, toate cele 194 de bugete sub designul complet, cautate offline in C
  si certificate la fiecare apel; pool 16 mediana +7,25% la 4+, maxim +15,56%
  (112 bilete), pool 15 +3,63%, pool 14 +5,48%; niciun prag nu scade. Cheia
  WF `bd<amprenta>` dupa `bc1`; worker `v15`. Biletul de 5 masurat si
  nelivrat (cel mult +2,6%). Raport: `scripts/analysis/budget_designs_2026-10-12.md`.
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 105 fisiere `test_*.py`,
  2502 teste trecute, 11 sarite, zero esecuri.

### Recoacere pe sansa exacta a biletelor — 2026-10-11

- Cerinta: cod care sa dea mai multe hituri. Rata pool-ului nu se poate
  ridica prin cod (hipergeometrica, extrageri uniforme pe toate testele);
  singurul loc e asezarea numerelor pe bilete, la acelasi pool si acelasi
  numar de bilete. Masurat pe 155 de configuratii (3 jocuri, pool 10-16,
  garantie 3-4, bugete sub designul complet, inclusiv bugetele „Biletului
  complet”): etapele de pana acum lasau loc de 0-2,8% relativ la pragul tinta.
- Etapa noua, `covering/anneal_hits.py` (§7): recoacere simulata pe
  probabilitatea exacta a geometriei jocului, pornita din wheel-ul hitcover,
  memorata pe geometrie, determinista. Intra in productie numai certificata:
  acelasi numar de bilete distincte, numerele jucate raman jucate, P(>= t pe
  un bilet) nu scade la niciun t de la 3 la numarul extras, creste strict la
  cel putin unul, acoperirea garantiei nu scade. Se aplica la bugete de 1..64
  de bilete pe calea motorului si pe „Bilet complet” sub garantia completa;
  `greedy` explicit ramane referinta.
- Rezultat (`scripts/analysis/anneal_hits_2026-10-11.md`): bilete schimbate
  in 98 din 155 de configuratii, castig la tinta in 83, maxim 2,76%
  (Joker pool 14, 40 de bilete), mediana 0,20%; nicio scadere la vreun prag
  afisat. Bilet complet 6/49 pool 16: un bilet 3+ 5,466% -> 5,530%, trei
  bilete 13,431% -> 13,554%. 1,6 s pe geometrie in medie, cel mult 3,9 s.
- Chei: WF sufixul `sa1` pe bugetele 1..64 ale hitcover (§8); worker `v14`.
  Primul WF dupa actualizare recalculeaza cheile cu plafon (partial, apoi
  `skip_indices`).
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 104 fisiere `test_*.py`,
  2477 teste trecute, 11 sarite, zero esecuri.

### Test pe extrageri viitoare, Joker Urna 1 — 2026-10-11

- La cererea utilizatorului, candidatul ramas deschis din ecranul de pe
  2026-10-10 e inregistrat ca test pe extrageri viitoare
  (`scripts/analysis/forward_test_joker/`, protocolul in `PREREGISTRATION.md`):
  `ens_win100+winall+ewma0.01`, Joker Urna 1, pool 8, 3+, SPRT cu α 0,025 si
  β 0,20, H0 3,269% (hipergeometric), H1 4,959% (30/605, confirmarea din
  ecran), plafon 1.000 de extrageri cu test binomial final. Se evalueaza numai
  extragerile cu data dupa 2026-10-11.
- Regula e copia inghetata `frozen_ens.py` (trasaturi pe zile de extragere,
  rang mediu la egalitate, departajare scor / aparitii totale / numar mai
  mare), verificata la inregistrare: pool-ul de 8 al ecranului la fiecare
  dintre cele 2.194 de extrageri. `test_forward_test_joker.py` cade daca
  regula, parametrii sau istoricul de dinaintea inregistrarii se schimba;
  mecanica SPRT, verdictul si avertismentele sunt importate din testul
  `dmd_forecast`.
- Caracteristici de operare exacte (`sprt_operating.py` pe fisierul de aici):
  fara avantaj real, respins in 89,8% din rulari (mediana 312 extrageri, ~3
  ani); cu avantajul afirmat real, confirmat in 71,4% cu testul final (mediana
  735 extrageri, ~7 ani). Nu atinge productia; pana la verdict metoda nu se
  promoveaza.
- Evaluatorul se numeste `forward_test_joker.py`: pytest colecteaza si
  `*_test.py`, iar al doilea `forward_test.py` ar intra in coliziune cu cel
  din 2026-09-27. Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 103
  fisiere `test_*.py`, 2467 teste trecute, 11 sarite, zero esecuri.

### 1.002 metode noi fata de liderul clasamentului — 2026-10-10

- Cerinta: metodele care depasesc clasamentul intra in aplicatie. Ecran cu
  protocol fixat inainte de rulare (`scripts/analysis/method_screen_2026-10-10.py`,
  raport `method_screen_2026-10-10.md`): 1.002 scoreri noi in 19 familii (840
  la Urna 2), toti verificati fara date viitoare si echivarianti; 16 celule ca
  in clasament (6/49 si Joker Urna 1 pe trei pool-uri la 3+ si 4+, 5/40 la 4+,
  Urna 2 top-1), liderul = decizia din `folds.csv`, rulat ca in productie.
- 48 de candidati inghetati pe dezvoltare. Pe confirmare (ultimele 30%):
  McNemar fata de lider Holm minim 1,00, binomial fata de hazard Holm minim
  0,84. Nimic in aplicatie. Nulul cautarii: p 0,18-1,00 in 14 din 16 celule;
  la Joker Urna 1 pool 16 (4+ p 0,010, 3+ 0,055) candidatii cad pe confirmare.
- De urmarit, nepromovat: `ens_win100+winall+ewma0.01` la Joker Urna 1, pool 8,
  3+: confirmare 4,96% fata de lider 3,14% si hazard 3,27%, extern p 0,010.
- Rulare: 6.473 s pe 4 nuclee, cu amprentele CSV-urilor si ale `folds.csv`.
  Suita: 102 fisiere `test_*.py`, 2451 teste trecute, 11 sarite, zero esecuri.

### Bilet complet numai din pool — 2026-10-10

- Bifa „🎯 Variante dispersate pe bilet” e scoasa, la cererea utilizatorului:
  „Bilet complet” face variantele numai din pool (§6). Dispersia iesea din
  pool (6/49, 2 bilete: 36 de numere, V5-V6 din numere nealese de metoda), iar
  avantajul ei, 3+ 11,14% fata de 10,05% la 6 variante pe extrageri uniforme,
  nu se vede pe 778 de extrageri WF: diferenta asteptata 8-9 extrageri,
  abaterea standard 11; istoricul arata pool-ul egal sau inainte in 24% din
  cazuri cu 2 bilete si 48% cu un bilet. O dispersie strict in pool da 10,03%,
  cat modul normal.
- „📜 Istoric hits” reface numai „Bilet complet” din pool; dialogul nu mai
  compara cu celalalt mod. `covering/spread.py` ramane: `ticket_hit_probabilities`
  da sansele exacte, iar `spread_variants` studiul din 2026-10-05.
- Fara bump de cache: nici worker-ul, nici WF nu depindeau de bifa.
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 101 fisiere `test_*.py`,
  2446 teste trecute, 11 sarite, zero esecuri.

### Teste pentru rata de hit — 2026-10-09

- Ecran nou, protocol fixat inainte de rulare
  (`scripts/analysis/hit_screen_2026-10-09.py`, raport `hit_screen_2026-10-09.md`):
  - aleatorism: 131 de teste pe 14 serii (Romania si 10 straine). 7 au
    p < 0,05, cat se asteapta din intamplare (6,6); Holm 1,00. Nicio abatere:
    frecventa, deriva, zi, pozitie, repetari, perechi, serii, legaturi intre
    jocurile romanesti;
  - puterea: un dezechilibru de bile care ar ridica 4+ la pool 16 cu 20-26%
    relativ ar fi fost detectat cu probabilitate de 65-82%;
  - metode noi: semnale intre jocurile romanesti, „urmareste liderul” peste
    cei ~490 de scoreri din 2026-10-05 si frecventa pe era curenta. 492 de
    combinatii, p-ul cautarii 0,28-0,92, Holm minim 0,099 pe confirmare.
    Nimic promovat.
- Joker Urna 1: cele mai frecvente 16 numere pe tot istoricul ating 4+ in
  7,34% din extrageri, peste maximul obtinut pe istorii aleatoare (p 0,002;
  Holm pe 13 serii 0,026). Efectul nu e stabil: pool-ul ales pe prima jumatate
  pierde pe a doua, iar frecventa cauzala sta la nivelul hazardului pana in
  2023 si urca la 8,84% in 2024-2026. Productia joaca deja `frequency` la
  Joker k16 4+; fara schimbare.
- 5/40 -> 6/49 la pool 16 (frecventa 5/40 pe 50 de zile): 10,94% fata de
  7,96% pe confirmare, Holm pe eveniment 0,056, pe hituri 0,795. Nu trece;
  o extragere in plus il muta peste prag. `shared_bias_2026-10-09.py`:
  frecventele jocurilor romanesti nu sunt corelate pe blocuri de timp.
- Rezultatul poarta amprentele CSV-urilor (`data_sha256`) si nu se scrie daca
  istoricul se schimba in timpul rularii. Ecranul complet: 56 min pe 4 nuclee.

### Pool 16 tinta 4+ si audit global — 2026-10-08

- Rata 4+ a pool-ului nu se ridica prin cod: e hipergeometrica (16 numere:
  7,96% la 6/49, 16,03% la 5/40, 4,68% la Joker). La k16, tinta 4+, metoda
  aleasa nu trece Holm pe niciun joc (6/49 `markov_lag2` p 0,435; 5/40
  `pair_lift_last` 1,000; Joker `frequency` 0,125). Nimic promovat.
- Biletele: covere complete mai mici, cautate offline prin recoacere simulata
  (`scripts/analysis/cover_anneal.c`) si validate exhaustiv la 100%:
  C(16,6,4) 198 -> 172, C(16,5,4) 467 -> 416 (5/40 si Joker), plus 14 covere
  de pool 11..16 (tabelul din raport). Garantia ramane; la garantia 3, mai
  putine bilete inseamna 4+ ceva mai mic pe bilete. Rafinarea 5+
  (`higher_hits`) nu mai gaseste schimburi pe C(16,6,4); testele ei verifica
  mecanismul pe un cover greedy.
- Motorul, cu `max_num` (§7): bugetul care cuprinde designul complet il ia
  (6/49 pool 16, garantie 3, buget 45: 99,46% -> 100%); peste 64 de bilete,
  `covering/budget_climb.py` ridica 4+ pe bilete cu 4-23% relativ, fara
  scadere la vreun prag; la egalitate de bilete, greedy-ul care domina exact
  designul il inlocuieste. „Bilet complet” ramane neschimbat.
- Chei: worker v13; WF ramane v31, cu sufixele `bf1`, `bc1`, `tg1` si designul
  pool-ului rotit efectiv (§8). Primul WF dupa actualizare recalculeaza cheile
  fara plafon si pe cele cu buget peste 64 sau cat designul (partial, apoi
  continuat prin `skip_indices`).
- Auditul: 18 constatari confirmate, toate reparate, fiecare cu test care pica
  pe codul vechi. Grava: parserul spaniol pierdea zilele 1-9 ale fiecarei
  luni. Celelalte: actualizatoarele (§4.1), `reset_jobs`, ora locala si
  scrierea unica a deciziei (§4.4), datele in PushHistory (§4.5), tinta
  stampilata si nota Holm (§5), butoanele, data mailului si limita ceruta la
  variantele dispersate (§6), WF sarit cand decizia s-a mutat (§8).
  Reparatiile au trecut prin revizie adversariala: randuri necitibile, chei pe
  data canonica, refuzul vizibil in START_8000 (inclusiv NEACTUALIZATE),
  decizia recalculata dupa deschiderea portului, marcajul WF al rezultatului
  anterior sters, union34 cu `tg1`.
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 101 fisiere `test_*.py`,
  2451 teste trecute, 11 sarite (lansatoarele CMD si PATH-ul Windows), zero
  esecuri.
  `audit_application.py`: 13 istorice, 848 verificari de paritate, 151
  designuri, 26 de pipeline-uri, 13 profile de cover complet de 4, worker
  separat pe 13 jocuri si UI HTTP 200, fisierele de productie neatinse.
- Rapoarte: `scripts/analysis/audit_application_report_2026-10-08.md`,
  `scripts/analysis/pool16_4plus_2026-10-08.md`.

### Sincronizarea lansatoarelor — 2026-10-07

- START_8000 si ACTUALIZARI nu mai raspund „origin/main are commit-uri noi.
  Nu le aplic peste modificarile necomise”. Sync (`launcher_git.ps1 -Mode
  Sync`) aplica `origin/main` si peste modificarile necomise, repune
  commit-urile locale netrimise si le trimite (planurile si garantiile in
  §4.5): copie octet cu octet in `.git\loto-sync-backup\`, fuziune
  `git merge-file`, `bench_results/` ramane al statiei, fara `git stash` si
  fara reset fortat. Cand nu poate integra, spune de ce si nu atinge nimic.
- Cinci runde de review adversarial pe Sync si PushHistory; fiecare
  constatare confirmata are test care pica pe versiunea anterioara.
  `test_launcher_git.py` ruleaza si pe Linux, sub PowerShell 7 (`LOTO_PWSH`).
- Prima pornire dupa actualizare ruleaza tot helper-ul vechi: lansatorul il
  copiaza din checkout-ul local inainte de sync. O statie cu modificari
  necomise porneste deci sync-ul nou o data, manual (comanda din PR).
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2: 97 fisiere `test_*.py`,
  2374 teste trecute, 11 sarite (lansatoarele CMD si PATH-ul Windows), zero
  esecuri.

### Validarea WF tinuta minte — 2026-10-07

- Ultimul rezultat reapare la fiecare pornire, cu avertismentul „Rezultate
  RECUPERATE” si validarea WF citita din cache-ul exact (`cache_only`): fara
  pas calculat, fara scriere, fara mail sau oprire, si numai daca decizia de
  acum alege aceeasi metoda ca rezultatul. Pana acum, un job preluat de UI nu
  se mai afisa dupa repornire, deci „📜 Istoric hits” ramanea gol (§4.4, §8).
- La o extragere noua, WF refoloseste pasii validarii anterioare a aceleiasi
  chei si calculeaza numai pasii noi (§8); o corectura in trecut reface tot.
  Fara bump de cache.
- Cost pe 6/49 (2590 de randuri): gasirea prefixului dupa `history_rows`
  ~4 ms, o singura amprenta pe candidat; un cache scris fara camp, ~0,3 s pe
  candidat (cel mult 4).
- Review adversarial pe diff: constatarile confirmate sunt reparate, cu
  teste: validarea altei metode la pornire, eticheta „cele mai recente” cand
  lipsesc tocmai cele mai noi extrageri, raportul rescris fara WF la
  repornire, cautarea inutila a prefixului, amprenta deciziei luata prea
  tarziu. Testele acopera si cheia: alta metoda, garantie, limita de
  consecutive sau interval nu imprumuta pasi (pica daca potrivirea ignora
  semnatura); `test_wf_incremental.py` importa UI-ul la nivel de modul, ca
  izolarea marcajului din `conftest.py` sa se aplice si unui test rulat singur.
- Verificat pe Python 3.14.7 / Linux cu pwsh: 97 fisiere `test_*.py`, 2301
  teste trecute, 38 sarite (lansatorul, numai pe Windows), zero esecuri.
  Cap-coada pe o baza izolata, cu worker si UI reale: jobul preluat intr-o
  sesiune anterioara reapare la doua porniri succesive cu validarea din cache
  (36/36 pasi), fara „Cache miss”, fara pickle rescris; o extragere adaugata
  refoloseste 35 de pasi si calculeaza unul.

### Audit global 2026-10-07, runda 2

- Randul 5/40 din 24-10-2024 a fost corectat separat (PR #144, sectiunea
  urmatoare), iar PushHistory publica numai randuri adaugate din PR #145
  (§4.5); runda 2 trateaza celelalte puncte ramase de decis si nu modifica
  lansatorul.
- Decizie: `multiplicity` pe fiecare celula, test binomial pe fereastra
  completa cu corectia Holm peste candidati (§5, punctul 10). Scorerul ales nu
  se schimba; pe `folds.csv` versionat, 45 din 46 de celule raman cu avantaj
  nedemonstrat.
- Urna 2: `EXCLUDED_FROM_SINGLE_PICK` (`markov_self_state`, `vlmm_self_k3`,
  bila precedenta in 66% si 63% din pasi pe extrageri uniforme, §4.2);
  `per_game.joker_urna2` are 48 de metode, fara cele doua si fara
  `naive_bayes_last` (duplicat al `markov_pairs`). Pe jocurile cu pool nu s-a
  introdus poarta pe extragerea precedenta: ocupa cel mult 6 din K locuri, iar
  restul pool-ului ramane clasamentul metodei. **Din 2026-10-31 lista de
  excludere e goală** (vezi §2 și addendumul „Golirea listelor de excludere —
  2026-10-31”); cele două metode rămân în afara candidaturii automate pe Urna 2
  doar prin curarea `per_game` (48 de metode), nu prin excludere.
- Jobul preluat de UI se marcheaza in baza statiei, nu in checkout-ul
  sincronizat (§4.4).
- Swap-urile de profil dau acelasi rezultat de ~7 ori mai repede la garantia
  egala cu biletul (pool 16, plafon 10: 9,41 s -> 1,43 s la pick 6), §7. Fara
  bump de cache.
- Panoul de rezultate ramane neredesenat la esecul recalcularii deciziei,
  intentionat (§5, „Coerenta outputului”).
- Verificat pe Python 3.14.7 / Linux cu pwsh 7.6.2, impreuna cu PR #145: 96
  fisiere `test_*.py`, 2283 teste trecute, 38 sarite (lansatorul, numai pe
  Windows), zero esecuri;
  `audit_application.py`: 13 istorice, 848 verificari de paritate, 151
  designuri, 26 de pipeline-uri, worker separat pe 13 jocuri si UI HTTP 200,
  fisierele de productie neatinse. Marcajul, cap-coada pe o baza izolata:
  worker real, prima pornire UI recupereaza jobul o data si il marcheaza,
  a doua nu-l mai reia, iar cheia veche dispare din `.ui_state.json`.
- Raport: `scripts/analysis/audit_application_report_2026-10-07.md`, „Runda 2”.

### Corectura istoricului 5/40 — 2026-10-07

- `_ISTORIC/loto_5_40.csv`, linia 1538 (antetul = linia 1): 24-10-2024 copia
  extragerea din 27-10-2024 (13,34,11,16,10,39, in aceeasi ordine). Corect:
  14,15,28,10,25,26, in ordinea extragerii, dupa arhiva oficiala loto.ro,
  fanatik.ro si stiripesurse.ro. Pe loto.ro, octombrie 2024 coincide acum
  integral cu CSV-urile la toate trei jocurile (9 extrageri fiecare). Copia
  exista în 2026 și pe sursa secundară folosită atunci de actualizator.
- `test_externe_history.py::test_no_draw_repeats_the_previous_one` respinge doua
  randuri consecutive cu aceleasi numere principale in toate cele 13 CSV-uri din
  `_ISTORIC/` si `_ISTORIC/externe/` (§4.1). Era singura pereche.
- Experimentul preinregistrat din 2 octombrie: `ERRATA` in
  `pool_hit_experiment.py` (fisier -> {linie: (rand inregistrat, rand
  corectat)}). `prefix_hash` si `load` refac in memorie randul inregistrat,
  deci amprentele raman valide si `run` evalueaza datele preinregistrate; o
  linie documentata cu alt continut e refuzata. Erata, masurata cu
  `erratum_2026-10-07.py`, e in `RESULTS_2026-10-02.md`: pe fisierul corectat,
  `ro_540_k11` da 17/23/23/21 din 522 (pe cel inregistrat 20/24/26/21, exact
  tabelul publicat), p brut minim 0,28. Verdictul ramane: niciun supravietuitor.
- Bench si WF: cheile includ datele (`draws_2d.tobytes()`, continutul `df`),
  deci foldurile si cache-ul WF 5/40 se refac. Prospetimea (hash pe numere si
  date) vede 5/40 schimbat fara randuri noi (`moderate_drift`), iar UI-ul cere
  Re-Bench. Decizia 5/40 si `bench_results/` raman cele de dinainte pana la un
  Re-Bench complet, neexecutat aici.
- Verificat pe Python 3.14.8 / Windows: 95 fisiere `test_*.py`, 2191 teste
  trecute, 17 sarite, zero esecuri. Sesiunile Claude Code seteaza
  `NoDefaultCurrentDirectoryInExePath=1`; cu ea, 6 cazuri din
  `test_launcher_git.py` nu gasesc lansatorul in directorul curent. Variabila se
  scoate pentru procesul pytest.

### Audit global 2026-10-07

- Sapte zone revizuite in paralel (motor, covering si bilete, bench si
  decizie, metode, walk-forward, worker si actualizatoare, UI); fiecare
  constatare reprodusa, fiecare reparatie cu test care pica pe codul vechi
  (`test_audit_2026_10_07.py`). Nucleul a rezistat: fara look-ahead, fara
  mutatii ale intrarii, WF paralel = serial, hituri recalculate fara
  diferente, 151 designuri la 100%, top-K bench = pool de productie.
- Regresie din PR #142: `ui_bench._pct` inlocuia `ui_results._pct` prin
  `_sync_ui_namespace` (5+ la 5/40, 0,00365%, aparea „0.00%”). Acum
  `_rate_pct`; un test interzice doua definitii diferite sub acelasi nume
  privat in modulele UI.
- Date: `update_csv.py` refuza pagina care nu mai ajunge la ultima extragere
  stocata (gaura permanenta), adauga a doua extragere a unei zile deja
  stocate (deduplicare pe data + numere sortate), iar un fisier blocat nu mai
  opreste celelalte jocuri. `update_externe.py` cere toti anii la Germania.
- Decizie: scorer interzis/necunoscut → `frequency`, nu vechii castigatori
  dupa `avg_hits`; schimbarea tintei cere un `folds.csv` complet si asteapta
  finalul bench-ului; `--block-size` > 1 e rulare redusa; prospetimea
  stampileaza CSV-urile de dinaintea bench-ului; rata pooled nu depinde de
  ordinea randurilor (decizia pe `folds.csv` versionat ramane identica).
- Motor: auditul marcheaza rezerva si la Romania (`no_decision`, `attempted`);
  `rank_ensemble_core` folosea rangul dupa pozitie la egalitate (numerele mari
  castigau, productie la 5/40 k6) — acum rang mediu, echivariant, cu test de
  reetichetare pe toate metodele de productie; factorul 0 al penalizarii
  pastreaza ordinea scorului. Bump bench `v22`, WF `v31`, worker `v12`.
- WF si concurenta: pasii scorati de doua decizii nu se mai salveaza; cursa din
  `_load_config` intre fire; semnatura designurilor fara cale absoluta;
  reluarea „Bilet complet” o singura data; worker-ul altui checkout nu mai
  trece drept al nostru.
- Afisare: acoperirea 99,95% nu mai apare 100.0%; pool-ul jucat in Istoric
  hits; raportul spune PARTIAL; variantele dispersate respecta limita de
  consecutive cand baza o permite, altfel nota spune limita atinsa.
- Ramasele de decis au fost tratate in aceeasi zi: randul 5/40 in „Corectura
  istoricului 5/40”, PushHistory in §4.5 (PR #145), celelalte in runda 2
  (sectiunile de mai sus).
- Verificat pe Python 3.14.7 / Linux, fara PowerShell: 95 fisiere `test_*.py`,
  2152 teste trecute, 40 sarite (lansatorul, numai pe Windows), zero esecuri;
  `audit_application.py`: 13 istorice, 848 verificari de paritate, 151
  designuri, worker separat si UI HTTP 200, fisierele de productie neatinse.
- Raport: `scripts/analysis/audit_application_report_2026-10-07.md`.

### Studiu rate de hit si variante dispersate — 2026-10-05

- Predictie: 491 de scoreri noi (16 familii, inclusiv 288 pe geometria grilei
 biletului) x 4 jocuri x 4 pool-uri = 6.355 de teste, nul = 200 de istorii
 sintetice uniforme cu reluarea completa a cautarii. Pe fiecare joc, cel mai
 bun z de dezvoltare ramane in nulul cautarii (p 0,55-0,67). Cei 20 de
 candidati inghetati: Holm minim 0,228 pe ultimele 30% romanesti, fara
 replicare pe 30.067 extrageri 6/49 si 8.290 extrageri 6/45 si 5/50 straine.
 Nimic promovat. Ecranul `spatial_math_screen_2026-10-05.md` din aceeasi zi
 folosea permutarea etichetelor, care nu e nul pentru scorerii echivarianti.
 Concluzia lui negativa ramane.
- Geometrie, exact prin enumerarea tuturor extragerilor: la acelasi numar de
 variante, variantele dispersate pe tot universul domina la FIECARE prag si
 FIECARE buget testat (41, 1..40 variante) cea mai buna configuratie de
 productie (pool 6..16, garantie 2..4) si „Bilet complet”. Exemplu 6/49,
 9 variante, 3+: 16,54% fata de 8,77% (Bilet complet). Media variantelor
 castigatoare si sansa marelui premiu sunt identice in orice aranjare.
- Implementat ca optiune, implicit OPRITA (`covering/spread.py`), scoasa la
 2026-10-10 (§6). Nu schimba scorerul, pool-ul, wheel-ul principal, bench-ul,
 WF sau coada. Nu necesita bump de cache.
- Teste: 93 fisiere `test_*.py`. Pe Python 3.14.7 / Windows: 2073 trec,
 17 omise, zero esecuri.
- Raport: `scripts/analysis/hit_rate_study_2026-10-05.md`.

### Audit global 2026-10-05

- „📜 Istoric hits” afiseaza, sub tabelul WF, „Bilet complet” din pool si
  dispersat pe aceleasi extrageri: context aditiv pe pas (`ticket_context`,
  fara bump v30), reluare in fundal, coloana 🎲 de sansa exacta uniforma.
  Cache-ul vechi isi pastreaza hiturile; pasii fara context se refac la
  urmatoarea validare (`skip_indices`).
- Corecturi din audit: jurnalul greedy nu mai umple consola la reluare
  (logger de modul, WARNING pe durata calculului); UI-ul nu mai porneste
  din copiii ProcessPoolExecutor (`__mp_main__`); nota de sub tabel nu
  mai prezinta un pool peste hazard drept validare externa.
- Verificat pe UI izolat (HTTP 200, worker separat, runtime temporar):
  3 bilete si 10 bilete pe 6/49, Joker, 5/40; temporizatorul reface
  blocul la schimbarea lui „Bilete”; procesele aplicatiei reale au ramas
  neatinse. 151 designuri locale. Registry: 53 metode; curare 53 active,
  per_game 52/51/51/51 (interval_extrema numai la 6/49).
  Python 3.14.7 / Windows: 94 fisiere `test_*.py`, 2100 teste trecute,
  17 omise, zero esecuri.
- Raport: `scripts/analysis/audit_application_report_2026-10-05.md`.

### Interval adaptiv experimental — 2026-10-03

- `interval_extrema_k16`, in `methods_experimental.py`, este un filtru de
  interval explicit experimental, inregistrat in METHODS si exclus din
  productie prin `EXCLUDED_FROM_PRODUCTION`. Curarea il adauga automat numai
  la Re-Bench pentru Loto 6/49. Setul anterior de metode ramane intact.
- Formula fixa: top16 dupa frecventa simpla pe 50 de extrageri, intr-un
  interval ales din rezultatele 4+ ale ultimelor 300 de extrageri, conditionat
  de minimul/maximul ultimei zile complete; warmup200 si regularizare50.
  Alte pool-uri din benchmark masoara prefixele acestui ranking, nu o
  optimizare pentru fiecare K. Fara tinte interne eligibile, scorul este plat
  si pasul ramane ne-evaluat; nu se contabilizeaza un fallback ca metoda.
- `call_method(..., history_cutoffs=...)` este context optional, transmis
  numai scorerilor marcati `_uses_history_cutoffs`. Runnerul furnizeaza
  inceputul zilei fiecarui rand, taiat la prefixul anterior tintei. Lipsa
  datelor inseamna contractul explicit un rand = un pas. Nu schimba schema
  cozii, decizia sau apelul scorerilor existenti. Nu necesita bump global de
  cache: numele e nou, iar cache-ul bench include deja cutoff-urile.
- UI eticheteaza rezultatele drept experimentale si afiseaza rata4+ separat
  de eligibilitatea pentru productie. Un nume fortat in best_methods nu poate
  reactiva experimentul.
- Studiul retrospectiv pe 791 extrageri 6/49 (2019-01-13..2026-10-01):
  87 evenimente pool4+ si 11 pool5+; p4+ brut0,001556, Holm51=0,07935.
  Nu este confirmare externa, nici rata pe bilete. Rezultatul nu include
  limita de consecutive a utilizatorului si nu se promoveaza automat.
- Replay-ul integrat reproduce toate791 pool-uri si clasamentele studiului.
  Rangurile16/17 sunt egale in481/791 pasi (60,81%); egalitatile nu sunt
  mascate. Se pastreaza poarta existenta de dependenta de tie-break.
- Inventar renumarat: 53 metode in registry/active; matricea efectiva
  Re-Bench are 53 la6/49 si52 la fiecare dintre celelalte trei jocuri.
  Integrare verificata pe Python3.14.7/Windows:2038 teste trecute,17 omise,
  zero esecuri. Benchmark real in procese separate:32/32 pasi evaluati.
- Detalii: `scripts/analysis/interval_extrema_method.md`.

#### Reactivare în producție — 2026-10-31 (cerere explicită a utilizatorului)

- `interval_extrema_k16` a fost scoasă din `EXCLUDED_FROM_PRODUCTION`
  (decision.py): `_sanitize_production_name` o acceptă acum, engine-ul o poate
  rula. Motorul transmite limitele zilelor calculate pe istoricul valid și
  restrâns la lookback, ca în bench: istoricul 6/49 conține extrageri cu aceeași
  dată, astfel că ipoteza anterioară „o extragere pe zi” era greșită. UI-ul o afișează ca
  candidată eligibilă (caption „Eligibilă în producție din 2026-10-31", rang
  numeric când e eligibilă, nu doar 🧪). Rămâne family=`experimental_interval`.
- Numai Loto 6/49 are folduri pentru ea (per_game). Decizia automată tot nu o
  alege singură: poarta de completețe (`_complete_windows`, n_eval<n_test la
  fereastra 100% din cauza warmup-ului de 200) o raportează în
  `incomplete_methods` cu reason `unevaluated_draws`. Forțarea ei ca scorer se
  face acum legal prin `best_methods.json` (scorer=interval_extrema_k16 la
  k16/k20), anterior blocată de excludere.
- Avertisment păstrat: avantajul predictiv rămâne NEDEMONSTRAT statistic
  (audit retrospectiv Holm51=0,07935; filtru de interval dependent de axa
  valorilor prin construcție — testul de echivarianță la reetichetare îl sare
  explicit). Decizia refăcută din folds.csv curent nu schimbă niciun câștigător
  per pool (metoda nu câștigă niciun pool automat).
- Teste: `test_interval_extrema_integration.py` (contract nou: permisă în
  producție), `test_methods_registry.py::test_interval_extrema_reenabled_in_production_2026_10_31`,
  `test_no_structural_filters.py` (sari peste filtrele de clasă/echivarianță
  pentru family experimental_interval, cu motiv).

#### Golirea listelor de excludere — 2026-10-31 (cerere explicită: „nu mai excluzi nimic”)

- `EXCLUDED_FROM_PRODUCTION` și `EXCLUDED_FROM_SINGLE_PICK` din
  `loto_enterprise/benchmark/decision.py` sunt acum **frozenset() goale**;
  la fel setul hardcodat `_production_forbidden` din
  `loto_enterprise/core/method_selector.py` și literalul de fallback din
  `ui_bench._baseline_methods()`. Nicio metodă din registry nu mai e
  interzisă în producție, pe niciun joc: `random`, `neighbor_adjacent`,
  `repeat_last_draw`, `rwr_last_draw`, `haar_multiscale`, `interval_extrema_k16`,
  iar pe Urna 2 `markov_self_state` și `vlmm_self_k3`. Toate porțile care le
  verifica (sanitize, `get_scorer_for_game`, `rejected_decision_scorer`,
  candidația deciziei, baseline UI) citesc acum liste goale. Un nume
  NECUNOSCUT tot cade pe `frequency`.
- Decizia refăcută din folds.csv curent (`update_best_methods_with_auto_pilot`)
  alege acum și foste filtre last-draw: `neighbor_adjacent` pe 5/40
  k12/k15/k16/k17, `rwr_last_draw` pe Joker Urna 1 k6/k8/k10. `random` nu a
  câștigat niciun pool, dar e acum legal ca scorer. Urna 2 k1 rămâne
  `ridge_pooled_feats`.
- Consecințe măsurate/atinse (păstrate ca avertismente):
  - `random` ca scorer de producție = pool **nedeterminist** (seed-ul se
    schimbă când intră o extragere nouă în istoric);
  - filtrele last-draw au top-K cu formă geometrică (clasa de vecini/ultima
    extragere domină primele poziții);
  - pe Urna 2, pe 100 de istorice uniforme (seed 20261007), clasa „bila
    precedenta” are share `{haar_multiscale 1,00, repeat_last_draw 1,00,
    markov_self_state 0,71, vlmm_self_k3 0,71}`; doar `neighbor_adjacent`
    pică testul de echivarianță la reetichetare (Δ=1,0), celelalte trei îl trec;
  - urna2 single-pick: cele două metode „bila precedenta” rămân în afara
    candidaturii automate doar prin curarea `per_game` (48), nu prin excludere.
- Teste: `test_methods_registry.py::test_no_method_is_excluded_from_production_since_2026_10_31`,
  `test_no_structural_filters.py::test_single_pick_previous_ball_class_is_characterized_not_excluded`,
  cele 4 teste rescrise din `test_method_selector.py`, plus ajustările din
  `test_benchmark_production_mode.py`, `test_pool_hit_experiment.py`,
  `test_pool_combinations_validator_2026_10_19.py` (232×3 combinații, 53 nume) și
  `test_audit_2026_10_07.py`.

### Audit global 2026-10-03

- Reverificare dupa sincronizarea PR #133-135: istorice, scoreri, designuri,
  pipeline-uri, worker separat si UI, pe copie locala izolata.
- Bilet complet 5/40 rafineaza acum locurile suplimentare pentru toate cele
  sase numere extrase. Pastreaza intai constructia livrata, apoi accepta numai
  dominanta exacta; baza garantiei si numarul variantelor raman neschimbate.
  Nu necesita bump worker/WF: actiunea este calculata la cerere, iar cache-ul
  geometric include deja draw_n.
- Nota bruta a selectiei pool-ului nu mai afirma tinta fixa 3+.
- Runnerul experimentului de pool respinge scorurile plate prin validatorul
  comun, numara fallback-urile si semneaza checkpointurile cu datele/codul/
  registry-ul. Protocolul si JSON-ul original raman intacte; rezultatele din
  2 octombrie NU au fost recalculate cu runnerul corectat. Nu se promoveaza
  metode. Rerularile scriu implicit un rezultat separat.
- Python 3.14.7 / Windows: 1978 teste trecute, 17 omise, zero esecuri.
  Starea de productie si sursele verificate sunt intacte.
- Raport: `scripts/analysis/audit_application_report_2026-10-03.md`.

### Audit global 2026-10-01, runda 3

- Corectate explicatiile UI: tinta 3+/4+ per joc, minimum 4+ la 5/40,
  top-1 la Joker Urna 2, cinci numere JUCATE la 5/40, comparatia pe ultima
  extragere dupa antrenare si Wilson z=1 ca scor euristic de selectie.
- UI si raportul afiseaza probabilitatile uniforme exacte 5+ pentru pool si
  pentru cel putin un bilet. WF numara 5+ pe EXTRAGERI distincte si arata
  separat datele/intervalele 4+/5+ pe bilet. Garantia 4 nu este garantia 5.
- Coverele clasice complete de 4, fara plafon, primesc automat schimburi
  geometrice pentru 5+: acelasi pool, acelasi numar de bilete distincte,
  aceeasi acoperire de 4 si profil exact nedescrescator la FIECARE prag si
  FIECARE marime a intersectiei. Limite: pool<=16, pick5/6, draw_n=6,
  cel mult 512 bilete, doua treceri si 16384 candidati, cache-uri limitate.
  Joker draw5/pick5 este exceptat: la acelasi numar de bilete distincte,
  probabilitatea de 5 este invarianta. Explicit greedy si lotto conditional
  raman neschimbate. Dispatch primeste draw_n optional, fara schema noua.
- Worker v10 si WF v29 invalideaza geometria veche. Activarea este automata;
  pornirea normala si o generare noua sunt suficiente.
- Replay temporal retrospectiv: scorerul vede numai extragerile de dinaintea
  zilei tintei; selectia vede numai rezultate de dinaintea blocului evaluat.
  Compara tinta 3/4 si limita de consecutive pe o perioada ulterioara selectiei.
  Nu constituie holdout extern al formulelor dezvoltate pe istoricul disponibil.
  Nicio metoda nu este promovata pe rezultatele perioadei de evaluare.
- Verificare finala: Python 3.14.7 / Windows, 1932 teste trecute, 17 omise,
  zero esecuri. Copie locala stabila; scrierile UI si reset din teste sunt izolate.
- Raport si limite: `scripts/analysis/audit_application_report_2026-10-01_round3.md`.

### Audit global 2026-10-01, runda 2

- Decizia si clasamentul UI calculeaza toate statisticile numai pe ferestrele
  comune de evaluare (`common_window_percentiles` / `filter_window_percentiles`).
  Ferestrele suplimentare ale unui candidat nu-i pot creste rata, Wilson,
  consistenta sau sansele de selectie; nici fallback-ul si ensemble-ul.
- UI, raportul si WF folosesc snapshot-ul dataset-ului din config_json al
  jobului terminat, inclusiv la recuperare. Un upload ulterior nu schimba
  istoricul rezultatului afisat; identitatea tara/joc ramane cea a jobului.
  Snapshot corupt => indisponibil, fara substitutie tacita cu dataset-ul live.
  Decodarea foloseste convert_dates=False, identic workerului, ca ZZ-LL sa
  nu se transforme tacit in LL-ZZ pentru datele ambigue.
- Auditorul WF recalculeaza hiturile pe aceeasi cronologie validata si acelasi
  index dupa eliminarea randurilor invalide; sursa originala pentru hash ramane
  intacta. Ultima extragere UI este ultima cronologic si valida, nu ultimul rand CSV.
  Hitul Joker Urna 2 valideaza strict intregii 1..20, fara trunchiere.
- Hitcover adauga candidati geometrici deterministi, cu 4-subset prioritar si
  3-subset secundar, trei ordini locale si trei treceri de schimburi. Acceptarea
  verifica profilul COMPLET dupa repararea pool-ului: aceleasi bilete distincte,
  fara scadere la vreun prag/intersectie si crestere stricta la 3+/4+.
  Candidatii vechi sunt evaluati primii; 15 din 32 configuratii masurate cresc,
  restul raman identice. Scorerul si pool-ul nu se schimba. Memoizare limitata;
  prima constructie pool 16/plafon 64 a durat pana la 6,752 s local.
- Worker v9 si WF v28 invalideaza geometria si semantica vechi. Activarea
  ramane automata la buget pozitiv, fara comanda PowerShell.
- Raport si limite: `scripts/analysis/audit_application_report_2026-10-01_round2.md`.
  Auditul ruleaza pe o copie izolata cand un Re-Bench scrie in paralel; starea
  si fisierele benchmarkului utilizatorului sunt excluse din commit.

### Audit global 2026-09-15

Audit de cod si de logica, cu accent pe cerinta „niciun filtru deghizat in
metoda". Ce s-a masurat si ce s-a reparat:

- **Metodele nu contin filtre.** Cele 52 de intrari au fost verificate si prin
  citire, si prin masurare, pe 6/49 si 5/40, pe patru ferestre de istoric
  fiecare: 0 din 52 suspecte. Detectorul a ramas in suita ca
  `test_no_structural_filters.py`, deci o metoda noua scrisa neatent nu mai poate
  intra tacut.
- **`alternating_parity` -> `season_period2`.** Metoda lucreaza pe paritatea
  INDEXULUI extragerii (sezonalitate de perioada 2), nu pe paritatea numarului;
  numele vechi se citea ca filtru. Alias in `METHOD_ALIASES`, iar
  `_sanitize_production_name` rezolva alias-ul INAINTE de a verifica registry-ul,
  deci o decizie salvata sub numele vechi nu cade pe `frequency`.
- **Tie-break la cele doua k-NN.** Media a `k` tinte binare are doar `k+1`
  nivele: pe 6/49, `knn_pattern_self` producea 6-8 nivele distincte si 6 din cele
  12 locuri ale pool-ului cadeau pe regula canonica „numarul cel mai mare dintre
  cele egale", nu pe metoda. Cu un termen de frecventa plafonat la un sfert din
  pasul `1/k` (deci incapabil sa rearanjeze doua nivele vecine): 33-43 nivele si
  1 din 12 locuri. Acelasi tratament ca la bump-ul v12, pe vechile metode de
  clasa. Bump `v18 -> v19` (bench) si `v24 -> v25` (WF).
- **Cele doua esecuri „pre-existente" erau ale testului, nu ale motorului.**
  `training_cutoffs` scoate din istoric toate extragerile din ziua tintei —
  istoricul nu retine ordinea intrazilnica. Coada CSV-ului are doua extrageri pe
  13-09-2026, iar testul compara walk-forward-ul cu o generare directa pe
  `df.iloc[:index]`, care dadea pipeline-ului exact extragerea pe care WF n-are
  voie s-o vada; de acolo penalizarea recenta lovea alte numere si pool-ul
  diverga. Testul foloseste acum aceeasi regula de taiere. Comportamentul
  motorului era deja corect si ramane aparat de
  `test_budget_cover.test_same_day_draws_are_not_visible_to_scorer`.
- **Pragul random se realiniaza la metrica pe care se judeca efectiv.** Cand
  `folds.csv` nu are coloana 3+, decizia cade pe 4+, dar `baseline_rate` ramanea
  P(>=3) ~ 0,11 fata de rate de 4+ de ~0,02: nicio metoda nu putea trece poarta,
  toata matricea iesea `low_confidence`, iar `lift` scadea doua marimi diferite.
  Latent pe un folds.csv curent, viu pe unul vechi. Blocat de
  `test_decision_baseline.test_rate_column_fallback_realigns_the_random_threshold`.
- **Acoperirea nu mai poate raporta 100% fals.** Doua gauri in poarta de
  validare: (a) `round(coverage, 2)` ducea 53129/53130 la exact `100.0`, iar
  portile compara `coverage < 100.0`, deci un design cu gaura trecea drept
  complet — sub 20000 de tinte pragul nu se atinge, adica geometriile livrate
  scapau din noroc geometric, nu prin constructie; acum o acoperire incompleta se
  opreste la 99,99; (b) multimea de tinte goala (pool gol, pool mai mic decat
  garantia, conditie peste pool) raporta `100.0` — acum `0.0`, fiindca „nicio
  tinta" nu inseamna „garantie indeplinita". Pool-ul se dedupliceaza inainte de
  numarare.
- **Numerele din pool care nu ajung pe niciun bilet sunt raportate.** 18 din cele
  99 de designuri lotto nu folosesc toate cele `v` pozitii; garantia ramane
  matematic adevarata, dar `hits_union` (hit de POOL) numara numere care nu se
  joaca. Apar acum in `audit["pool_numbers_not_on_tickets"]` si in UI. NU se
  forteaza pe bilete: o substitutie ar strica exact garantia pentru care a fost
  ales designul.
- **UI-ul descrie metodele care ruleaza.** `ui_results._METHOD_DESC` era un
  dictionar paralel ramas cu ~20 de metode sterse — printre care vechile filtre
  `parity_balance` („echilibru par/impar") si `sum_affinity` — si fara niciuna
  dintre cele 50 curente. Descrierea se citeste acum din registry
  (`method_meta`), deci nu mai poate ramane in urma.
- **`get_ensemble_for_game` respecta plafonul de productie.** Implicitul era 3,
  desi `ENSEMBLE_MAX_METHODS` e 1; `ui_bench` explica diferenta 3 -> 1 prin
  „decorelare pe scoruri", ceea ce nu era adevarat (plafonul se aplica in
  `engine/scoring.py`). Implicit e acum chiar `ENSEMBLE_MAX_METHODS`; testele
  care verifica mecanismul de blend cer explicit plafonul.
- **Documentatie aliniata la cod** in `decision.py` si `method_selector.py`:
  „decizia GARANTEAZA ..." (fals pe `low_confidence`, pe celula degeneratii, pe
  substitutia de pool si pe ramura fara intrare), garda de esantion descrisa ca
  „inerta" desi se declanseaza practic la fiecare celula, experimentul de
  reproducere pentru `MIN_CONSISTENCY_WINDOWS` valabil doar pe ramura
  `empirical_random`, si calea gresita pentru `blacklist = set()` (e in
  `engine/pipeline.py`). `avg_hits` e marcat explicit ca statistica selectata
  prin maxim.

Ramase de decis (nu s-au schimbat):

- Acoperirea 100% a unui lotto design „t daca p" nu e acelasi lucru cu 100%
  clasic t-din-t (masurat: L(12,6,4,3) da 54,09% pe metrica clasica). Panoul de
  rezultate, sumarul WF si nota de hituri o spun explicit.

### Audit global 2026-09-13

- `core/history.py` normalizeaza coloanele de numere/date, respinge numele
  ambigue si datele invalide, apoi ordoneaza stabil istoricul. CSV fara date:
  ordinea randurilor ramane contractul cronologic al apelantului.
- Benchmark si WF exclud TOATE extragerile din ziua tintei. Istoricul nu
  inregistreaza ordinea intrazilnica. Cutoff-urile intra in cache-ul de bench;
  datele intra in hash-ul WF si in verificarea de prospetime.
- O metoda cu `n_eval < n_test` pe oricare fereastra nu poate castiga nici
  poarta principala, nici fallback-ul deciziei (`unevaluated_draws`).
- Frecventa este vectorizata cu aceleasi ponderi float32 si aceleasi sume
  float64. Scorurile sunt identice bit cu bit cu referinta; fallback-ul din
  engine apeleaza aceeasi functie. Masurare locala pe istoricul complet:
  30-34x mai rapid pentru aceasta functie, nu pentru intreaga aplicatie.
- Clasamentul fiecarui scorer se calculeaza o singura data pe bloc, apoi se
  folosesc prefixele pentru toate dimensiunile de pool.
- Fara suficiente numere pentru un bilet, wheeling-ul returneaza `([], 0.0)`;
  pipeline-ul refuza un pool mai mic decat biletul. Nu raporta 100% pentru
  bilete goale sau cu numere lipsa.
- Cache-ul WF distinge adancimi si lookback-uri fractionare. Numarul asteptat
  de simulari exclude inceputul fara cinci extrageri anterioare, ca validarea
  de 100% sa poata deveni completa. Cache-ul worker include configuratia,
  decizia, metoda wheel si continutul designului efectiv.
- Testele izoleaza istoricul pool-urilor prin `LOTO_POOL_HISTORY_FILE`;
  scriptul de integrare dezactiveaza explicit tracking-ul.
- `analiza_patterns_last10.py` emite UTF-8 si foloseste universul jocului
  cunoscut, nu maximul observat accidental. Logurile CRLF se citesc ca LF.
- Verificat: 83 combinatii active metoda-joc cu acceptare si top-N identice
  bench/productie; 151 designuri validate exhaustiv; 6 pipeline-uri identice
  inainte/dupa (trei jocuri, buget 0/7); UI HTTP 200 si coada-worker-decodare,
  inclusiv cache-hit, intr-o baza izolata.
- Re-Bench de audit: toate cele 332 folduri reale ale matricei curate,
  percentile 10/30/60/100, block_size=1, fara erori totale; 12 folduri partial
  evaluate sunt explicit excluse din selectie. Rezultatele sunt livrate
  separat: fisierele bench locale deja modificate la inceput nu se suprascriu.
- WF valideaza o decizie fixa curenta. Daca metoda a fost aleasa folosind
  perioada testata, aceasta nu este o validare externa a selectiei metodei.
  `selection_validation="fixed_current_decision"` documenteaza limita.

### Validarea cronologică după Re-Bench — 2026-11-20

După publicarea deciziei, Re-Bench din interfață rulează automat comparația cronologică pentru jocurile țării. În România, panoul marchează regula care a găsit cel mai des cel puțin patru numere pe aceeași variantă a codului LR ales. La jocurile externe se folosește în clasament pragul 4+ în pool, iar pentru Joker Urna 2 se numără bilele ghicite. Comparația include regula dinamică a generatorului pentru urna principală, când raportul are toate metodele acelei reguli. Fiecare politică eligibilă folosește la alegerea metodei numai zilele anterioare. În validarea românească, pool-ul principal permite cel mult două numere consecutive. Panoul afișează separat pragurile 5+ și 6 unde sunt posibile. Regulile retrospective servesc comparației. Rezultatele se păstrează local, împreună cu obiectivul folosit în rulare.

În România, codurile LR și dimensiunile pool-urilor sunt fixate la lansarea Re-Bench, inclusiv pentru jocurile al căror fișier se încarcă ulterior. Tabelul 4+ arată numărul de bile din pool-ul salvat pe fiecare rând. Costul și premiul estimat folosesc codul LR al rulării, iar codurile deduse din istoricul vechi sunt marcate ca atare.

### Pool informativ pentru Joker Urna 2 — 2026-11-20

În setările pentru România, glisorul „Pool Joker (Urna 2)” controlează câte bile din clasamentul urnei a doua apar în rezultat. Setarea acceptă 1–20 și pornește de la 5. Lista și frecvențele candidaților se calculează din istoricul Urnei 2. Prima bilă din listă este cea atașată fiecărei variante a schemei LR. Costul, premiile și verificarea walk-forward se calculează pe combinațiile jucate.

### Arhivele extragerilor din România

Actualizările curente pentru Loto 6/49, Loto 5/40 și Joker folosesc exclusiv loto.ro. Comanda
`python scripts/analysis/rearchive_lr.py DIRECTOR_NOU` salvează răspunsurile oficiale,
amprentele, CSV-urile cu extragerile publicate și o copie reconciliată a istoricului local.
Opțiunea `--replay` repetă verificarea din capturile salvate. Raportul identifică separat
lunile indisponibile, paginile care afișează altă perioadă și rândurile fără confirmare
lunară. La început de lună, data din antetul jocului poate fi confruntată cu numerele
și data din ultima lună publicată. Paginile consultate sunt cele oficiale pentru
[6/49](https://www.loto.ro/?p=3872), [5/40](https://www.loto.ro/?p=3917) și [Joker](https://www.loto.ro/?p=3899).

Pentru extragerile anterioare lui 1998, `python scripts/analysis/rearchive_lr_secondary.py
ARHIVA VERIFICARE --witnesses verificare_reviste.json` confruntă datele și ordinea
bilelor de pe loto49.ro cu combinațiile transcrise din revistele oficiale. Scrie o
copie separată și consemnează sursa fiecărei confirmări. Conflictele și martorii
nedatați rămân în raport. `--replay` folosește capturile secundare salvate.

### Selecția dinamică a metodei pentru scheme LR — 2026-11-19

În setările algoritmului pentru România, „Alege dinamic metoda pentru schema LR” este activată implicit la o generare nouă. La debifare se aplică metoda fixată prin Re-Bench. Un rezultat sau un job salvat își păstrează modul de selecție. La Joker selecția dinamică se aplică celor cinci numere principale, iar urna a doua își folosește propria decizie.

Motorul compară cele trei metode compacte, `markov_lag2` și `frequency` pe variantele codului LR ales. După 250 de extrageri inițiale, folosește cel mult ultimele 104 zile de extragere, cu minimum 26 de zile evaluate. Pentru fiecare zi generează pool-urile înainte de a vedea rezultatele zilei și aplică variantele codului pe numerele ordonate crescător. Walk-forward folosește același istoric disponibil metodei și configurația jobului afișat. O extragere cu cel puțin patru potriviri pe aceeași variantă se numără o singură dată, inclusiv când atinge 5 sau 6. Candidatul trebuie să depășească martorul `random` la acest prag. Egalitățile se rezolvă în ordinea fixă a băncii, cu `frequency` prima. Metoda de rezervă este `frequency`. Auditul consemnează versiunea selectorului, codul, candidații, metoda aleasă și numărătorile la toate pragurile posibile. [Auditul din 21 noiembrie](scripts/analysis/audit_global_2026-11-21.md)

Studiul din 19 noiembrie măsoară regula dinamică anterioară. Pe 1.775 de extrageri până la 15 noiembrie, a înregistrat 17 evenimente 4+ pe variante, față de 10 pentru `random` și 12 pentru `frequency`. La hazard uniform se așteptau 11,05 evenimente 4+, cu probabilitate 0,0569 pentru cel puțin 17. Comanda `python -m scripts.analysis.validate_dynamic_lr_2026_11_19 --help` descrie reluarea studiului. [Rezultatele și comparațiile pereche](scripts/analysis/dynamic_lr_validation_2026_11_19.json)

### Sugestii LR după buget — 2026-11-21

În ecranul României, butonul „Buget” de lângă formular deschide glisorul verde
din partea de sus a barei laterale, înainte de schemele reduse. Pe telefon,
„Înapoi la recomandare” închide bara. Bugetul inițial este 200 lei. Glisorul și câmpul numeric acceptă sume de la
costul celei mai ieftine scheme oficiale până la cel al celei mai scumpe din catalogul celor trei
jocuri, inclusiv taxa unui bilet (în catalogul actual, de la 35,50 la 4.650,50 lei). Suma se păstrează la redeschidere, cu precizie de un ban.
Obiectivul recomandărilor noi este minimum patru numere principale pe aceeași variantă plătită. La 6/49 o variantă poate avea 4, 5 sau 6 potriviri, iar la 5/40 și Joker poate avea 4 sau 5. Glisorul
de buget și butonul verde „Generează recomandarea” deschid panoul „Bilete și
analiză”. Schimbarea bugetului actualizează glisoarele. Alegerea manuală a unui cod LR actualizează imediat
câmpul și glisorul de buget la costul complet al acelui cod. La Joker, codul 34 are nouă variante
și costă 63,50 lei cu taxa inclusă. Dimensiunea urnei a doua nu schimbă bugetul. Numerele de jucat apar după validarea istorică.
În Auto, portofoliile certificate care încap în suma introdusă sunt comparate împreună,
inclusiv cele cu zone suprapuse. Calculul exact al suprapunerilor se face după verificarea costului
cu taxe. Criteriul principal este probabilitatea de 4+ pe aceeași variantă plătită.
Pragurile secundare se verifică față de schema individuală de referință.
TXT-ul recomandării preia data țintă din înregistrarea acelei generări. În CSV-ul walk-forward,
fiecare rând păstrează zonele și bilele Joker asociate, costul în bani, numărul de variante
premiate pe categorie și câștigul brut când suma oficială este disponibilă la export.
Numerele din „Pool recomandat” apar cu verde, sus în formular, lângă joc, codul LR, cost și data tragerii. La Joker, bila de pe bilet apare separat sub Urna 2. La redeschidere, formularul citește din registrul prospectiv ultima recomandare salvată care are validare walk-forward.
Rezumatul de lângă pool folosește validarea salvată cu acea recomandare și indică extragerile cu 4+, 5+ și, la 6/49, 6 pe aceeași variantă. În tabelul walk-forward se pot filtra extragerile cu minimum patru potriviri pe o variantă. Rezultatele generatorului general, inclusiv cele recuperate, au o secțiune separată. În tabel, verdele identifică potrivirile dintre numerele extrase și pool, iar coloana cu varianta LR arată numerele potrivite pe aceeași variantă. Câștigul potențial brut însumează premiile oficiale ale tuturor variantelor câștigătoare din acea extragere. Când valoarea nu este disponibilă, tabelul indică motivul.
Lângă pool apar variantele jucate pe extragere, numărul extragerilor cu 4+ pe o variantă și totalul variantelor premiate în simulare. Filtrul după dată păstrează extragerile speciale și se poate combina cu filtrul 4+. Când două validări complete consecutive au coduri LR diferite, același obiectiv, același istoric și exact aceleași extrageri în ordine, tabelul arată câte extrageri câștigătoare (4+ sau orice premiu, după obiectiv) sunt comune și câte apar numai la fiecare configurație. Comparația include prețul fiecărui bilet.
În modul manual, Fixed Share impune validare zilnică. Formularul păstrează protocolul ales pentru celelalte metode și îl reafișează la dezactivarea Fixed Share. Un raport walk-forward complet, salvat cu semnătură compatibilă, se poate reutiliza la o cerere identică. Rezultatele vechi fără semnătură, erorile, folosirea unei metode de rezervă și calculul provizoriu cer reevaluare. La validarea zilnică Fixed Share se pot refolosi evaluările experților pentru zile deja încheiate, cu același istoric și aceeași configurație de joc. Ponderile se recalculează pentru fereastra fiecărei predicții.
Ultima recomandare generată rămâne vizibilă când se schimbă Auto sau bifele. Biletul afișat se înlocuiește
după validarea și înregistrarea noii recomandări. Suma introdusă este orientativă. Pentru fiecare joc, recomandarea pornește de la o singură zonă cu acel cod LR al cărui cost total (variantele și taxa unui bilet) este cel mai apropiat de sumă. Dacă două costuri sunt la aceeași distanță, se alege costul mai mic. Cu Auto oprit, recomandarea folosește o singură zonă. Cu Auto pornit, formularul arată codurile propuse pentru fiecare joc și prețul total cu taxe. Generatorul înlocuiește zona unică cu mai multe zone oficiale (atât pentru 4+, cât și pentru Orice premiu) numai când prețul rămâne în suma introdusă, toate pragurile de la 3 până la bilet (precum și orice premiu și categoria 2+J la Joker) sunt cel puțin egale, obiectivul selectat crește strict, suprapunerea dintre oricare două zone păstrează numărătoarea exactă a pragurilor 4..bilet și pool-ul încape în baza 5–40 fără trei consecutive. Căutarea evaluează direct toate combinațiile eligibile, fără a se opri la un candidat nefezabil care ar depăși lățimea sau ar scădea 5+/6. La Joker, primele bile din clasamentul Urnei 2 sunt atribuite în ordinea descrescătoare a mărimii zonelor. Altfel rămâne zona cea mai apropiată, inclusiv când costul ei depășește suma. Re-Bench, validarea walk-forward, selecția Auto și generarea folosesc aceleași zone și același preț. Pool-ul și bilele Joker au lățimea portofoliului, iar ancora metodei rămâne zona cu cele mai multe numere. La 5/40, pentru 500 lei se alege codul 26, cu 12 numere și 113 variante, la 565,50 lei cu taxă, pentru că portofoliul din sumă scade pragul 5. Comparațiile istorice ale portofoliilor cu plafon strict își păstrează regula de cost.

„Metoda inversă” pornește de la pool-ul normal pentru același joc, cod,
istoric și aceeași bază de selecție. Cu intervalul 5–40 activ, calculează
pool-ul normal între 5 și 40 inclusiv, apoi alege numerele inverse dintre
cele rămase în interval. Excluderea se aplică tuturor zonelor biletului. În modul dinamic, candidații și martorul sunt
evaluați pe variantele schemei oficiale. În modul fix, Re-Bench reevaluează
metodele pe numerele eligibile în ferestrele istorice obișnuite, în memorie.
La Joker, excluderea se aplică separat și pool-ului Urnei 2. Dacă numerele
rămase sunt insuficiente, panoul arată câte sunt disponibile și câte ar trebui.
Înainte de generarea biletelor, panoul compară baza completă cu numerele între
5 și 40 inclusiv, separat pentru fiecare joc. Bugetul stabilește
aceleași scheme reduse pentru toate bazele. În modul invers, fiecare comparație
folosește complementul pool-ului normal disponibil înainte de extragerea
respectivă. Intervalul 5–40 cuprinde 36 de numere și restrânge numai urna principală. Rapoartele salvate pentru 10–40 păstrează intervalul evaluat. În detaliile biletului
apar pool-ul exclus și numerele de jucat.

Pentru jocurile românești, pool-ul principal se formează în ordinea scorurilor.
Un candidat care ar forma o serie de trei numere consecutive este sărit.
Pe o bază restrânsă, fiecare alegere trebuie să permită și completarea pool-ului
la lățimea jucată: a portofoliului, sau a codului când rămâne o singură zonă.
Metoda normală, cea inversă, Re-Bench LR și validarea walk-forward folosesc
aceeași regulă. O bază insuficientă este semnalată la generare.

Pentru jocurile românești, butonul „RE-BENCH” evaluează metoda normală sau
inversă cu schema din recomandarea LR, pe istoricul încărcat la lansare.
Cu Auto oprit, utilizatorul stabilește separat metoda inversă, intervalul 5–40
și Fixed Share. Bifele manuale se păstrează când se revine din Auto. Cu Auto pornit,
aplicația compară cele opt combinații pentru fiecare joc pe zonele alese la suma introdusă, pe cel mult
12 zile complete anterioare validării finale. Numără extragerile cu cel puțin o
variantă de 4+, păstrează explicația cazurilor imposibile și, la egalitate, preferă
în ordine metoda normală, baza completă și selecția standard. Rezultatul arată cele
trei opțiuni alese pentru fiecare joc. Fixed Share selectează regula de ordonare
a numerelor după istoricul biletelor, respectând baza și excluderile decise.
Cu ambele bife active, la fiecare zi de
test se exclud din 5–40 numerele pool-ului direct calculat pe același
interval din extragerile anterioare. Toate extragerile din ferestrele de
test participă la evaluare. La Joker, intervalul privește prima urnă.
„Generează recomandarea” aplică metodele și ponderile rezultate din Re-Bench
când coincid jocul, schema, istoricul, ipoteza și setările de calcul. Pentru
Joker verifică ambele urne. Pe bilet apare sursa metodei folosite. O modificare
a istoricului cere o nouă evaluare pentru a aplica decizia Re-Bench acelui istoric.
Panoul „Rezultate Re-Bench pe baza aleasă” păstrează ultimul raport și deciziile
pentru fiecare ipoteză în `.nicegui/lr_rebench_latest.json` din directorul de
rulare. În România, „RE-BENCH” recalculează selecția la cerere. „Generează
recomandarea” reutilizează decizia salvată pentru fiecare joc cu același istoric,
aceleași opțiuni, reguli și bilete evaluate. Auto verifică și adâncimea și protocolul
comparației. Jocurile fără o decizie compatibilă trec mai întâi prin Re-Bench.
Validarea walk-forward măsoară pe extrageri ulterioare antrenării rezultatul biletelor istorice la pragul 4+.
Aplicația generează și înregistrează apoi biletul pentru tragerea viitoare,
împreună cu rezultatul istoric al acelei validări. Sunt necesare extrageri
evaluabile. Dacă niciuna dintre acestea nu atinge obiectivul, raportul și biletul
arată zero reușite. Aplicația indică separat jocurile omise. Toate etapele
folosesc bugetul, setările și istoricul capturate la pornire. Anularea întrerupe
secvența. „Pornește Re-Bench general” evaluează întâi catalogul general, apoi
continuă cu aceeași secvență pentru selecția curentă.

Panoul „Validare walk-forward pentru selecția LR” afișează progresul și
rezultatele pentru jocul, bugetul, obiectivul, metoda și baza selectate. Procentul de istoric stabilește perioada de test de la sfârșitul
istoricului. Validarea alege metodele Re-Bench și, dacă este cazul, baza automată
din perioada anterioară testului. La fiecare dată de test actualizează scorurile
folosind numai extragerile din zilele precedente. În modul invers, tabelul arată
pool-ul normal exclus și pool-ul jucat pe aceeași bază. Rezultatele numără
separat potrivirile în pool și pe cea mai bună variantă oficială a biletelor.
Raportul arată și la câte extrageri din perioada de test toate numerele
principale au fost între 5 și 40, indiferent de metoda folosită.

Pentru fiecare interval, panoul numără extragerile în care toate numerele
principale au fost în interval, dintre ultimele 100 de extrageri valide. Arată
data ultimei apariții cunoscute, pauza până la ultima extragere din istoric și
distanța mediană între aparițiile din fereastră, în zile și în extrageri.
La 5/40 sunt luate în calcul toate cele șase numere extrase. Tragerile din
aceeași zi au aceeași informație disponibilă înainte de evaluare.

Selecția automată evaluează rezultatele pe variantele oficiale în ordine
cronologică și compară rezultatele fiecărui interval cu baza completă la aceleași
extrageri. Verifică avantajul intervalului 5–40 la pragul statistic de 5%,
stabilitatea în ambele jumătăți ale perioadei și rezultatele recente. Verifică
și cum s-au comparat biletele la pauze similare în trecut, folosind grupe de
0–7, 8–14, 15–28 și cel puțin 29 de zile. Când lipsesc datele calendaristice,
folosește pauza în extrageri. Pentru această verificare cere cel puțin opt
date comparabile și un bilanț cel puțin egal. Dacă dovezile sunt insuficiente,
recomandă baza completă disponibilă în modul ales. Utilizatorul poate alege
manual baza completă sau intervalul 5–40, dacă schema încape în baza aleasă. În modul
fix, comparația estimează efectul filtrului păstrând pentru ambele baze metoda
Re-Bench aleasă înaintea perioadei evaluate. În modul dinamic, selectorul se
recalculează pentru fiecare dată. La Joker, pentru obiectivul „Orice premiu”,
simularea asociază fiecărei zone bila din urna secundară și arată câte rezultate
au putut fi evaluate cu informațiile disponibile despre acea bilă.

În mailul de rezultate, fiecare joc românesc are și o singură alternativă de
joc, „Pool invers · baza redusă 5–40 inclusiv”. Aceasta exclude exact pool-ul
normal afișat în același mesaj, inclusiv când bugetul cere o altă schemă pentru
alternativă. Bugetul, obiectivul și istoricul provin din jobul de generare.
Mesajul arată numerele selectate, câte au fost eligibile, codurile LR și zonele
de jucat. La Joker arată separat bilele din urna secundară. Când baza este prea
mică pentru schemă, mesajul păstrează pool-ul normal și explică de ce alternativa
respectivă este indisponibilă.

Când configurația cere mai multe numere decât oferă pool-urile disponibile,
panoul caută în buget completări cu zone care se pot suprapune. Șansa se
calculează prin reuniunea evenimentelor de câștig, inclusiv pentru Urna 2.
Se afișează „Maxim demonstrat” când biletul atinge limita superioară.

### Setări simplificate de generare — 2026-11-21

Generările noi din UI includ și numerele extrase recent. Pool-urile principale
ale jocurilor românești permit maximum două numere consecutive. Încărcarea setărilor ignoră cheile retrase
pentru aceste filtre, intervalul de numere, fereastra de telemetrie și
bugetul walk-forward. Walk-forward are un termen intern de 90 de minute.
Generarea manuală folosește 40% pentru telemetria bench, iar Auto-Pilot
folosește fereastra din decizia jocului. Alegerea adâncimii de validare
continuă să se facă în „Analiză & Clasament”. Datele din joburile salvate
rămân sursa de adevăr pentru reluarea și afișarea istoricului.

### Portofolii de scheme reduse la același buget — 2026-11-18

- Panoul românesc „Compară schemele LR la același buget” folosește
  `covering.lr_portfolio.compare_portfolios`. Pentru codul ales calculează
  șansa de 4+/5+ pe cel puțin o variantă, costul cu taxa pe bilet și limita
  superioară peste combinațiile de coduri oficiale complete. Optimul este
  certificat numai când construcția realizabilă atinge limita.
- La 6/49, în același buget de 528,50 lei, trei Cod 57 pe pooluri disjuncte
  au șansă 5,363515% la 4+ față de 1,787838% pentru Cod 56. În fluxul de
  generare se folosește codul ales de utilizator. La schimbarea codului 6/49
  se afișează inclusiv orice scădere a șansei de premiu la 3+.
- Rezultatele pe 13 jocuri pentru selecția după ratări la o bilă, după 4+/3+
  și după suma scorurilor cu limită de consecutive, precum și reproducerea
  celor 66 de comparații de scheme sunt în
  `scripts/analysis/audit_portofolii_si_reguli_2026-11-18.md`.

### Validarea alegerii metodei și reluarea WF — 2026-11-18

- Reluarea cu decizia de azi reconstruiește variantele și premiile acelei
  metode. Panoul „Walk-forward cu alegerea metodei înainte de test” compară
  separat selecția cronologică și selecția retrospectivă, pentru toate cele
  13 jocuri și Urna 2. La jocurile românești folosește codul LR ales în UI.
- Pe nouă metode și 12.339 de extrageri principale, alegerea după hiturile
  pe variantă a obținut 10 rezultate de 5+ retrospectiv și 4 când s-a
  făcut înainte de test. Frecvența simplă a obținut 6. Protocolul complet,
  codurile, datele pe fiecare joc și comanda de reproducere se află în
  `scripts/analysis/audit_logica_wfv_2026-11-18.md`.
- Ținta WF este transmisă și proceselor Windows. Ferestrele 10/30/70/100%
  pot reutiliza extragerile calculate cu aceeași configurație și același
  istoric. Benchmarkul amestecat respectă granițele zilelor. În UI și TXT,
  comparația cu hazardul ține cont de mărimea poolului la fiecare extragere.

### Lungimea istoricului de validare — 2026-11-18

- Re-Bench testează implicit ferestrele 10/30/70/100% în CLI și UI. Deciziile
  salvate păstrează grila cu care au fost măsurate. Reluarea istorică acceptă
  aceleași patru procente, cu implicitul 30% și procentul fixat în cererea de
  generare. Istoricul de antrenare se stabilește separat.
- Panoul „Cât istoric ajută?” compară rezultatele pe 13 jocuri și pe bila
  Joker. La 5+ pe variantele oficiale din România, selecția după 10% obține
  2 evenimente pe perioada finală, iar 30/70/100% câte zero. Datele nu
  justifică alegerea automată a unei ferestre pentru predicție.
- Metodologie, numărători pe joc și comenzi de reproducere în
  `scripts/analysis/audit_ferestre_istoric_2026-11-18.md`.

### Predicții evaluate pe variantele LR efective — 2026-11-18

- Modelul experimental pe perechi și două reguli EWMA de optimizare directă
  au fost evaluate pe 5.810 extrageri românești la codurile 48/16/24. Modelul
  pe perechi a fost verificat separat pe 30.288 extrageri din șase istorice
  străine 6/49, cu aceeași geometrie Cod 48 simulată. Dovezile nu susțin
  promovarea vreunui predictor. Parametrii și experimentul rămân în analiză.
- La Joker, avertismentul de schimbare de cod include orice premiu și
  categoria exactă 2+J. Reuniunile de două coduri LR cu pooluri disjuncte sunt
  documentate prin enumerare și includ compromisurile 4+/5+ și taxele pe bilet.
  Mailul separă costul variantelor generice de exemplele LR din catalog.
- Raport: `scripts/analysis/audit_lr_predictii_2026-11-18.md`.

### Audit hituri și optimizare a generatorului generic 6/49 — 2026-11-18

- Rafinare exactă după alegerea candidatului final, pentru hitcover generic
  6/49, pool 7–12 și plafon 2–64, garanție clasică. Constructorii interni,
  sistemele complete și schemele LR rămân pe traseele lor. Cache-ul worker/WF
  include `fp1` doar pe traseul eligibil. Același număr de variante și niciun
  prag în scădere. În 144 configurații, șase cresc strict cel puțin un prag.
- Martorul pool 10, garanție 6, 32 variante a fost confirmat prin worker real:
  7.230 → 7.386 rezultate favorabile 5+ din C(49,6), +2,16% relativ.
  Catalogul LR: 53.557 comparații exacte fără diferențe și nicio alternativă
  dominantă pentru schemele implicite la cost cel mult egal. Nicio promovare
  de scoreri pe același istoric.
- Parserul premiilor importă două luni oficiale anterior refuzate (`REPORT *`
  și sume cu formatare mixtă), iar nota benchmark distinge Holm istoric de
  p-ul brut. UI și worker păstrează datele din JSON prin `dtype=False`.
  Lansatorul salvează fluxurile UI și codul de ieșire, cu sesiunea precedentă.
- Validare pe 227 fișiere locale: 7.470 trecute, 25 omise după reluarea
  grupurilor afectate de fixture. Worker pe 13 jocuri și toate cele 47 de
  variante ale jobului 42 confruntate cu UI. Toate cele patru decizii sunt
  `fresh`. Testele rămân în `_TESTE/`.
- Raport: `scripts/analysis/audit_hits_2026-11-18.md`.

### Mail legat de job și ratinguri exacte — 2026-11-16

- La finalul jobului se capturează numerele, codul LR, auditul, sursele,
  data, deciziile și ratingurile înaintea threadului SMTP. Un rezultat nou
  sau modificarea UI nu mai poate înlocui conținutul mesajului deja pregătit.
- Ratingul folosește foldurile numerice și funcțiile canonice de agregare,
  Wilson și baseline, cu verificarea celulei exacte și a consistenței fișierelor.
  Nu se recuperează cifre din `rationale`; datele incompatibile dau rating
  indisponibil. Textul distinge hiturile în pool, Urna 2 și costul variantelor
  de taxa pe bilet. Rezultatele goale/invalide nu declanșează trimiterea.
- Validare finală: 7.376 trecute, 25 omise, zero eșecuri, 224 fișiere,
  Python 3.15.2; worker pe 13 jocuri, UI HTTP 200 și preview real capturat
  prin transport simulat. SMTP blocat, zero trimiteri reale. Testele rămân
  locale în `_TESTE/`; cele 19 căi protejate sunt neschimbate. Verificarea
  vizuală finală confruntă toate cele 47 de variante ale jobului 42 cu workerul.
- Raport: `scripts/analysis/mail_output_fix_2026-11-16.md`.

### Audit global hituri și rezultate UI — 2026-11-16

- Semnătura motorului de benchmark include reviziile numerice per-metodă
  din `method_cache_semantics`; deciziile anterioare corecției Hedge nu mai
  sunt declarate actuale doar pentru că lista metodelor și v24 coincid.
- Un istoric precedent restaurat nu mai stabilește poolul clasamentului
  rezultatului curent. Istoricul își păstrează poolul propriu și este etichetat.
  Dimensiunea efectivă din numere distincte este comună etichetei, clasamentului,
  costului și raportului; `pool_size` este rezervă pentru payloaduri fără numere.
- Revalidate: 277 fișiere/519 designuri, 33 LR, 53.557 comparații exacte;
  57 metode, 912 probe de paritate, worker pe 13 jocuri și UI HTTP 200.
  Verificarea vizuală confruntă toate cele 47 de variante afișate cu workerul.
- Validare finală: 7.327 trecute, 25 omise, zero eșecuri, 222 fișiere locale,
  Python 3.15.2. Testele rămân locale în `_TESTE/`; schemele și scorerii sunt
  păstrați. Benchmarkul pornit separat în aplicație nu a fost oprit/restaurat.
- Raport: `scripts/analysis/global_hits_audit_2026-11-16.md`.

### Glisoare pe coduri LR, generare fizică și istoric — 2026-11-16

- La cererea explicită nouă a utilizatorului, fiecare poziție a glisoarelor RO
  identifică un cod LR complet: 7 coduri la 6/49, 10 la Joker și 16 la 5/40.
  Codurile sunt ordonate după pool, apoi după numărul variantelor și cod.
  Două coduri pentru același pool sunt poziții distincte, cu helper pentru
  cod, numere, variante, cost standard și garanțiile condiționate exacte.
- Alegerea automată doar după pool folosește cel mai mic cost; alegerea
  explicită din glisor păstrează exact codul, inclusiv unul mai scump.
  Startupul rămâne 48/16/24 la 6/49/5/40/Joker, cu pooluri 9/8/10.
- UI trimite `lr_scheme_code` în job și hash. Flagul este opțional pentru
  compatibilitatea joburilor/API-ului legacy, dar noua generare UI RO îl
  transmite întotdeauna. Acest lucru înlocuiește vechea limitare prin care
  generatorul UI producea wheeluri generale și LR era doar o referință.
  Fără flag, motorul general și jocurile străine își păstrează contractul.
- Codul, țara, poolul complet și plafonul integral 0/size sunt validate;
  rândurile provin numai din `scheme_tickets`, cu mapare numerică oficială.
  Nu se trunchiază/completează schema și nu există fallback generic la o
  cerere LR invalidă. O bază restrânsă prea mică produce o eroare clară.
- Setările generice de garanție/condiție/plafon sunt ascunse în România,
  păstrate pentru alte țări. Garanția LR este profilul oficial complet;
  metrica auxiliară la pragul 4 nu poate fi prezentată drept «4 sigur dacă 4».
  Cod 49 acoperă 195/210 grupe de patru, iar Cod 50 acoperă 210/210.
- Workerul, WF serial/paralel și cache-urile păstrează codul și semnătura
  rândurilor oficiale; Cod 49/Cod 50 pe pool 10 sunt sisteme distincte.
  Rezultatele, raportul și premiile folosesc codul rulării, nu sidebarul
  mutat ulterior și nici schema cea mai ieftină dedusă doar din pool.
- Simularea fizică păstrează LR; referința separată completă virtuală omite
  flagul și este etichetată ca referință. LR+virtual_full_system este refuzat.
  Metadata este păstrată și în istoricul standard/simulat; profilul salvat
  nu este înlocuit cu garanția generică din opțiunile ascunse.
- Tarife standard confruntate cu pagina oficială la 16.11.2026: 8/7/5 lei pentru
  6/49/Joker/5/40; 0,50 lei/bilet se adaugă separat. Tragerile speciale pot avea
  alt tarif. Helperul spune «lei în variante», nu un total fizic necunoscut.
- Schemele, metodele de scoring, istoricele și deciziile sunt păstrate.
  Nu se promite o creștere monotonă a hiturilor: un cod mai ieftin poate
  pierde unele praguri sau garanții; helperul arată schimbările reale.
  Raport: `scripts/analysis/lr_scheme_sliders_2026-11-16.md`.
  Validare finală: 7.312 teste trecute, 25 omise, zero eșecuri/erori, 220 fișiere, Python 3.15.2.
  UI/worker real și verificare în browser trecute; testele rămân locale.

### Obiectiv 4+/5+/6+ exclusiv pe scheme LR — 2026-11-15

Utilizatorul joacă numai schemele reduse oficiale LR la toate cele trei jocuri.
Evaluarea privește variantele codului LR, cu maparea numerică crescătoare a
terminalului: 4+/5+/6 la 6/49, 4+/5 la 5/40 și Joker, inclusiv bila Joker
la evaluarea premiilor. Hiturile de pool și wheel-ul intern sunt indicatori
diferiți și nu stabilesc numărul variantelor LR efectiv jucate.

Extinderea poolului este autorizată numai în limita aceluiași număr real de
variante, folosind coduri oficiale, cu garanția condiționată recalculată.
Codurile confirmate sunt 6/49 Cod 48 (9 numere, 12 variante), 5/40 Cod 16
(8 numere, 21 variante), Joker Cod 24 (10 numere, 14 variante). Pornirea UI
revine la aceste dimensiuni 9/8/10; câmpurile rămân editabile în sesiune.
`Lottery.default_pool` păstrează reperele maxime LR 16/19/15 folosite și
pentru nota poolurilor mari. Configurația jobului păstrează poolul, fără
un cod LR ales explicit; bugetul LR nu se deduce din wheel-ul intern.

Catalogul actual cu 33 de scheme nu conține două coduri ale aceluiași joc
cu exact același număr de variante. Nici înlocuirea unui singur cod cu un
alt cod mai ieftin nu domină simultan pragurile 4+/5+/6+. O creștere 4+
însoțită de pierdere la 5+/6+ nu satisface obiectivul. Această comparație
a codurilor este completată, pentru bugetele confirmate 12/21/14, cu toate
partițiile în coduri oficiale întregi. Limita reuniunii evenimentelor exclude
o îmbunătățire simultană și pentru aceste portofolii, oricare ar fi numerele
alese în ipoteza extragerilor uniforme. Concluzia nu se extinde la alte bugete.

Fluxul folosește panourile și desfășurările LR existente. Acțiunea separată
pentru 21 de variante simple și etapa specială de distribuire pe 40 de
numere au fost retrase. Schemele oficiale, deciziile, poolurile istorice
și extragerile curente rămân intacte. Cache-urile baseline sunt compatibile;
semnăturile worker/WF separă rezultatele fostei etape speciale.

Studiile LR din 4–5 noiembrie nu justifică promovarea unui scorer nou:
rezultatele retrospective nu confirmă un avantaj stabil la hiturile LR.
Raport și comparație reproductibilă: `scripts/analysis/lr_only_2026-11-15.md`.
Validare: 7.223 teste trecute, 25 omise, zero eșecuri și erori, 218 fișiere, Python 3.15.2. UI HTTP 200 și worker real pe 9/8/10,
în runtime-uri izolate. Testele noi/adaptate rămân locale.
Suita a identificat și corectat numeric mixtura Hedge; tagul
`hedge-center1` separă numai cache-urile metodei afectate.
Detaliile și limitele sunt consemnate în raport.

## 3. Arhitectura

```text
app_nicegui.py
  -> submit_job(config_json)
  -> job_queue.py / loto_jobs.db
  -> worker.py, proces separat
  -> loto_engine.run_institutional_pipeline()
  -> scoring -> pool -> wheeling
  -> rezultat comprimat in coada
  -> ui_shared.decode_queue_result()
  -> UI + raport + walk-forward
```

Worker-ul este independent de UI si poate termina jobul dupa inchiderea paginii.
UI-ul face polling la o secunda, fara reload complet.

### Module cu responsabilitate unica

| Modul | Responsabilitate |
|---|---|
| `app_nicegui.py` | UI facade: configurare, submit, polling, orchestrare WF |
| `ui_runtime.py` / `ui_results.py` / `ui_bench.py` / `ui_hits.py` | Panouri NiceGUI extrase; `_sync_ui_namespace` leaga numele `_` |
| `worker.py` | consumator SQLite, executie pipeline, cache rezultat, requeue la oprire |
| `job_queue.py` | contractul persistent UI-worker |
| `loto_engine.py` | validare productie, scoring, pool unic, wheeling si audit |
| `covering/` + `wheeling_methods.py` | algoritmi de covering design; fatada publica `wheeling_methods` |
| `ui_shared.py` | I/O atomic, lock-uri, payload queue, worker si loguri |
| `loto_enterprise/benchmark/runner.py` | folduri walk-forward si metrici per pool |
| `loto_enterprise/benchmark/methods*.py` | registry (`methods.py`) + `methods_common` si cele 4 module de metode (`methods_recency`, `methods_relational`, `methods_learning`, `methods_wave2`) |
| `loto_enterprise/benchmark/decision.py` | gate vs random, Wilson, ensemble si decizie per pool |
| `loto_enterprise/core/method_selector.py` | citire decizie, sanitizare, decorelare si blend runtime |
| `loto_enterprise/core/ranking.py` | singurul tie-break acceptat pentru top-N |
| `loto_enterprise/core/score_validation.py` | validarea comuna a scorurilor bench/productie |
| `loto_enterprise/core/walk_forward_adapter.py` | WF onest, cache, agregare si acoperire |
| `loto_enterprise/core/draw_validation.py` | contract comun pentru extrageri valide |
| `loto_enterprise/core/lotteries.py` | registrul loteriilor: identitate (tara, `game_id`, cheia de bench), geometrii, tarife, cai de decizie/bench per tara |
| `_ISTORIC/` | sursa versionata a datelor de benchmark |

## 4. Contracte care nu se negociaza

### 4.1 Date

- O extragere valida are exact `draw_n` valori intregi, distincte si in interval.
- Păstrează fiecare extragere distinctă din aceeași zi, principală sau suplimentară.
  Un duplicat are aceeași dată și aceleași numere în fiecare urnă. La 5/40
  compară primele cinci ca mulțime și a șasea bilă separat. La Joker compară
  și bila din urna a doua. Păstrează ordinea oficială în fișier.
- Engine, benchmark si walk-forward folosesc `draw_validation.py`.
- La pornire, `update_csv.py` consultă exclusiv loto.ro pentru jocurile românești.
  Compară extragerile din cele 60 de zile care preced ultima dată salvată și parcurge
  lunile următoare până în prezent. Citește bilele în ordinea publicării chiar când
  un premiu din tabel nu poate fi interpretat. Dacă pagina publică o dată sau numere
  incompatibile, verificarea oprește scrierea pentru acel joc și indică motivul.
  O tragere suplimentară distinctă din ultima zi se poate adăuga după verificarea
  extragerii deja salvate. Scrierea este atomică și revalidează fișierul sub lock.
- `update_externe.py`: parserul spaniol accepta ziua si luna fara zero in fata
  (`Jue-1-10-2026`); inainte pierdea zilele 1-9 ale fiecarei luni (CSV-ul
  versionat nu are 01, 03 si 05-10-2026; prima rulare ACTUALIZARI le adauga).
  `plan_update` refuza si o zi stocata, din fereastra de 60 de zile si din
  intervalul acoperit de sursa, pe care sursa n-o mai listeaza.
- Joker Urna 2 accepta numai valori intregi 1..20.
- `_ISTORIC/` este versionat; fisierele de stare si cache nu sunt surse de adevar.
- `_ISTORIC/externe/` tine istorice ale altor loterii din UE, in acelasi format
  (`date,n1..n6`, ZZ-LL-AAAA), cu sursa si verificarea fiecarui fisier in
  README-ul folderului. Nu pune un CSV strain direct in `_ISTORIC/`:
  `discover_games` ia primul fisier cu „649” in nume, in ordine alfabetica, si
  ar inlocui pe tacute Loto 6/49 in bench. `test_externe_history.py` permite la
  nivelul de sus numai cele trei fisiere romanesti, iar numele straine nu contin
  „joker”, „649”, „6_49”, „5_40”, dupa care codul vechi ghiceste jocul.
- Identitatea unui joc (tara ISO, `game_id`, cheia de bench) vine NUMAI din
  registrul `loto_enterprise/core/lotteries.py`; `game_type` ramane GEOMETRIA
  („6/49”, „5/40”, „joker”, „6/45”, „5/50”). Jocurile romanesti pastreaza
  id-urile si cheile de dinainte (`6/49` → `loto_6_49` etc.). Un task fara
  `country` este Romania, exact ca inainte; un task strain are `game_label` =
  id-ul jocului si `country`, iar o tara/un joc necunoscut face jobul FAILED.
  Decizia unei alte tari se citeste numai din `decisions/<CC>/best_methods.json`
  (cu `_meta.country` = tara; altfel e tratata ca lipsa → `frequency`, marcat
  in audit cu `fallback`/`no_decision`). Cheile pool_history/adaptive primesc
  prefixul `<CC>_<game_id>_` numai in afara Romaniei.
  `test_lotteries_registry.py` verifica fiecare tabel romanesc vechi fata de
  registru.

### 4.2 Scoruri si ranking

- Scorer: `fn(draws_2d, max_num) -> {numar: scor}`.
- Scorurile goale, plate, ne-numerice sau ne-finite sunt inutilizabile.
- Validarea trece prin `has_usable_score_variance`.
- Orice top-N dupa scor trece prin `core.ranking.rank_by_score`. Limita de
  consecutive (`limit_consecutive_run`) parcurge iesirea lui, fara sortare proprie.
- Maparea pozițiilor unui covering design pe pool folosește aceeași ordine,
  fără frecvență: scor descrescător, la egalitate numărul mai mare
  (`covering.common._sorted_pool`).
- Nu adauga sortari locale care pot schimba tie-break-ul dintre bench si productie.
  Nici in interiorul unei metode: o metoda de productie urmeaza numerele, nu
  etichetele lor (reetichetarea istoricului muta scorul odata cu numarul,
  `test_no_structural_filters.test_production_method_follows_the_numbers_not_their_labels`).
- Fallback-ul de productie este `frequency`, determinist. O intrare Auto-Pilot
  al carei scorer e interzis sau necunoscut cade pe `frequency`, nu pe vechii
  castigatori dupa `avg_hits` (`winners_per_pool_best`, `overall_winner`), care
  n-au trecut poarta fata de random; acestia raman rezerva numai fara
  `auto_pilot_per_pool`. Auditul (`bench_winner`) marcheaza rezerva: `fallback`,
  `no_decision` (si la Romania fara decizie) sau `attempted` (numele respins,
  sau scorerul deciziei care a crapat ori a dat scoruri goale la generare).
- Istoricul pe care îl primește fiecare scorer compact se termină înaintea zilei țintă.
  Toate extragerile din aceeași zi împart prefixul. Pentru Urna 2 intră în
  calcul numai bilele ei. Scorul poate fi apelat cu `history_cutoffs` când
  fișierul conține mai multe tiraje în aceeași zi.
- Martorul `random` rămâne în tabelul de benchmark. O decizie salvată care îl
  numește drept câștigător folosește rezerva `frequency`.

### 4.3 Metode active si curate

- Registrul activ încarcă cele trei metode CPU din `methods_compact.py`.
  Pentru Loteria Română încarcă și `markov_lag2` din `methods_markov.py`.
  Metodele retrase sunt disponibile studiilor datate prin
  `scripts.analysis.legacy_methods_2026_11_20`.
- Limita de consecutive din §6 se aplică la construirea poolului. Testele
  verifică și comportamentul scorerilor la reetichetarea numerelor.
- Lista `active` din `curated_methods.json` controlează metodele evaluate.
  Configurația implicită include metodele compacte, `frequency` și
  `random` pentru fiecare joc, plus `markov_lag2` pentru România. O intrare
  `per_game` restrânge lista jocului.
- Un run CLI cu `--quick`, `--methods`, sub trei ferestre (`--percentiles`),
  pe alt `--istoric` sau cu `--block-size` diferit de 1 nu trebuie sa rescrie
  decizia de productie fara `--force-decision` (`reduced_run_reason`).

### 4.4 Persistenta si concurenta

- JSON-urile de stare se scriu numai atomic, prin `ui_shared`.
- Progresul cozii se actualizeaza numai pentru un job `RUNNING`, printr-un
  singur UPDATE atomic; `CANCELLED`, `PENDING` reprogramat sau jobul disparut
  cer workerului sa se opreasca si nu au voie sa-si piarda logul de stare.
- Nu scrie `pool_history.json` din pasi WF/backtest.
- Ultimul job COMPLETED se reafiseaza la fiecare pornire a UI-ului
  (`_recover_completed_job`), cu avertismentul „Rezultate RECUPERATE” si
  validarea WF din cache (§8); finalizarea (WF calculat, mail, shutdown) se
  face cel mult o data. Jobul preluat de UI se marcheaza pe randul lui din
  baza statiei (`jobs.ui_finalized_at`, `mark_job_finalized`), nu in
  `.ui_state.json`: checkout-ul se poate sincroniza intre statii, iar id-urile
  pornesc de la 1 pe fiecare. Un job marcat se reafiseaza fara un nou marcaj
  si fara a rescrie `raport_complet.txt` (raportul sesiunii care l-a
  finalizat, cu WF-ul de atunci, ramane).
  Golirea cozii sterge marcajul odata cu jobul.
  Cheia veche `last_finalized_job_id` se migreaza o data la pornirea UI
  (ultimul job COMPLETED cu acel id) si dispare din fisier numai dupa ce
  marcajul a ajuns in baza; daca baza refuza scrierea, cheia ramane, iar
  recuperarea din pornirea curenta trateaza jobul ca preluat (numai afisare).
  In teste, `conftest.py` redirectioneaza marcarea spre o baza temporara.
- `reset_jobs.py --force` (START_8000, pasul [2b/4]) pastreaza ultimul job
  COMPLETED, preluat sau nu de UI: marcajul `ui_finalized_at` opreste deja un
  al doilea mail, WF calculat sau oprire. Sterge joburile COMPLETED mai vechi
  si resturile PENDING/RUNNING; numerotarea reincepe de la #1 numai fara niciun
  job COMPLETED. Pana la 2026-10-08 il stergea dupa prima afisare, deci a doua
  zi START_8000 pornea fara pool si cu „📜 Istoric hits” gol.
- Avertismentul „Rezultate RECUPERATE” arata ora locala a finalizarii
  (`completed_at` e UTC, CURRENT_TIMESTAMP), ZZ-LL-AAAA HH:MM
  (`_completed_local_text`).
- Bench-ul scrie `best_methods.json` o singura data (`write_bench_decision`):
  matricea Auto-Pilot se construieste in memorie, apoi castigatorii, matricea
  si semnaturile (`freshness.stamp_signatures`) intra intr-o singura scriere
  atomica sub `file_lock`. Inainte fisierul aparea intai fara
  `auto_pilot_per_pool` (productia juca `winners_per_pool_best`, fara poarta
  fata de random), cu semnaturile deja stampilate. Daca matricea esueaza,
  decizia anterioara ramane neatinsa, fara semnaturi noi, iar bench-ul iese cu
  1. La fel cand numai unele istorice nu se incarca (`report.json`:
  `games_load_failed`). Regulile de rulare redusa (§4.3) raman neschimbate.
- Nu schimba schema `config_json` sau payload-ul queue fara migrare si teste E2E.
- Nu folosi fisiere temporare cu nume fix pentru scrieri concurente.
- Pasii walk-forward paraleli primesc setarile pe NUME (`_wf_worker_step` ia un
  dict). Nu reintroduce tuplul pozitional: o setare noua ajungea in parametrul
  vecin daca unul dintre cele trei locuri care il consumau ramanea nesincronizat.
  Ramura paralela reala (`_stateless`, adica `use_feedback=False` si
  `enable_hard_inversion=False`) e activata in teste numai explicit; restul
  suitei forteaza `_wf_max_workers` la 1, deci o regresie acolo nu apare de la
  sine. Mai rau, handler-ul exterior prinde exceptia si reia TOT secvential, cu
  rezultate corecte — paralelizarea dispare in tacere. Un test pe ramura aceea
  trebuie sa verifice ca avertismentul „WF rapid indisponibil" LIPSESTE, nu doar
  ca rezultatele sunt bune. O eroare per pas (parametru lipsa in semnatura) nu
  declanseaza fallback-ul: pasul e prins si sarit, iar WF iese cu zero
  predictii. Testul cere deci si predictii nenule, plus invariantul setarii
  (ex. `max_consecutive_run`: cel mult 2 consecutive in `hard_core`).

### 4.5 Git

- Lucrul de productie se integreaza pe `main`.
- In checkout-ul statiei (`G:\My Drive\_CODING\_LOTO`) se lucreaza direct pe
  `main`, fara alta ramura: lansatoarele ruleaza din acelasi folder si refuza
  sincronizarea in afara lui `main` („Ramura curenta nu este main - nu modific
  repository-ul”). Cerut explicit de utilizator la 2026-10-22. Intre pasi
  indexul ramane curat (Sync se opreste pe o versiune din index diferita de disc).
- Utilizatorul a cerut sincronizarea automata dupa verificarea oricarei
  schimbari LOTO (reconfirmata la 2026-11-21). Nu se asteapta o cerere separata
  de Git sync. Din mediul cloud se creeaza PR, se integreaza pe `main`, apoi
  se sincronizeaza checkout-ul. Testele specifice trebuie sa treaca. Daca
  suita are esecuri preexistente, compara cu baza si raporteaza-le dupa ce
  verifici ca schimbarea nu introduce regresii.
- `scripts/git-hooks/post-commit` face push pe `origin/main` dupa fiecare commit
  pe `main` (fara force; `LOTO_SKIP_AUTO_PUSH=1` il opreste; nu retrimite
  commit-uri retrase de pe `origin/main`). La un push respins (origin/main s-a
  mutat) spune sa integrezi intai (START_8000, ACTUALIZARI sau `git pull
  --rebase`), nu sa reincerci. `START_8000.bat` si
  `ACTUALIZARI.bat` setea `core.hooksPath` la `scripts/git-hooks`.
- Lansatoarele transfera executia FARA CALL intr-o copie temporara imuabila.
  `scripts/launcher_git.ps1 -Mode Sync`, copiat impreuna cu lansatorul, face un
  sync, apoi ruleaza lansatorul din repo actualizat. Codul si lansatoarele se
  actualizeaza impreuna; nu se descarca fragmente cu curl. Sync si PushHistory
  ruleaza sub un lacat exclusiv (`.git\loto-sync.lock`, deschis fara partajare,
  eliberat de sistem si la oprirea brusca); un al doilea lansator nu atinge
  nimic. Sync alege un plan:
  - `ff`: numai commit-uri noi pe `origin/main` -> `merge --ff-only`;
  - `push`: numai commit-uri locale -> push (si cu un commit de merge);
  - `rebase`: ambele -> commit-urile locale se repun peste `origin/main`, numai
    daca nu contin merge-uri si niciun commit nou de pe `origin/main` n-a fost
    varful lui `main` local (reflog-ul `refs/heads/main`: amend sau reset al
    unui commit trimis); altfel integrare manuala, cu motivul; un conflict
    lasa codul neschimbat si spune pasii (`git rebase origin/main`, apoi
    `--continue` si push);
  - `drop`: `main` trece pe `origin/main` (`reset --keep`, vechiul `main` in
    `refs/loto-sync/main-<data-ora>`) cand toate commit-urile locale au fost
    retrase de pe `origin/main` (force-push) sau numai adauga la
    `_ISTORIC/*.csv` randuri deja prezente acolo (doua statii au trimis
    aceleasi extrageri). Un rand sters, modificat sau mutat e o corectura si
    merge la `rebase`. Commit-urile retrase se recunosc din reflog-ul
    `refs/remotes/origin/main` si se tin minte in `refs/loto/withdrawn/`, ca
    regula sa nu expire; amestecate cu commit-uri proprii raman manuale. Nici
    Sync, nici PushHistory, nici hook-ul post-commit nu le retrimit;
    PushHistory nu comite extragerile noi peste ele (verificare inaintea
    commit-ului automat si inaintea rebase-ului).
  Modificarile necomise nu blocheaza si nu se pierd. La `ff`, fisierele pe
  care actualizarea nu le atinge raman pe loc; cele schimbate si local, si pe
  `origin/main` (la `rebase`/`drop`, toate cele modificate) se copiaza octet
  cu octet in `.git\loto-sync-backup\<data-ora>-<pid>\local\`, cu versiunea
  din HEAD in `base\`, revin la HEAD, apoi revin peste actualizare: un fisier
  neatins de ea isi ia copia exacta (si binar); celelalte se combina cu
  `git merge-file` pe copii temporare, cu sfarsitul de linie normalizat (CRLF
  din checkout fata de LF salvat de editor nu e conflict). Niciun marker de
  conflict nu ajunge pe disc. La conflict real codul ia `origin/main`, copia
  locala ramane in `local\`, iar marcajul `CONFLICTS` o reaminteste la
  fiecare pornire pana la stergerea folderului; `bench_results/` (Re-Bench-ul
  statiei) nu se combina, ramane cel local. La pornire, fisierele lui apar
  separat („Re-Bench-ul statiei ramane local”), nu printre „Modificari locale
  necomise”, si nu intra in numaratoarea de la final („celelalte N fisiere”). Fisierele noi din index revin cu
  `git add -f`; starea din index a celor modificate nu se pastreaza
  (continutul, da). Sync-ul se opreste, cu motivul si fara sa atinga ceva,
  pentru: un folder in locul unui fisier urmarit sau un fisier in locul unui
  folder din cale, o versiune in index diferita de disc, un fisier scos din
  index cu `git rm --cached`, o redenumire doar de majuscule, un fisier
  neurmarit sau ignorat pe care `origin/main` il aduce cu alt continut (la
  orice plan si inaintea rebase-ului PushHistory: rebase-ul scrie tacut peste
  cele ignorate; cel identic, ramas dintr-o actualizare oprita, se sterge si
  revine daca actualizarea nu se face; un fisier urmarit sub alte majuscule nu
  se numara), un fisier scos din urmarire de commit-urile locale si pastrat pe
  disc (la `rebase`, repunerea stergerii l-ar lua). Dupa integrare se verifica
  starea reala: un rebase oprit (conflict, limita de timp) se anuleaza intai;
  fisierele se pun la loc numai cu HEAD pe `main`, la commit-ul de start sau
  la cel nou. Altfel copia ramane cu `PENDING`, iar mesajul spune pasii
  (`git rebase --abort`). Un `ff`/`drop` refuzat la jumatate (un CSV tinut
  deschis in Excel) readuce la HEAD numai ce a scris git (continutul exact de
  pe `origin/main`; o salvare facuta intre timp de Re-Bench sau de editor
  ramane), scoate fisierele aduse si o spune. La
  pornirea urmatoare, inaintea verificarii ramurii, un rebase neterminat se
  anunta, iar o copie `PENDING` (fereastra inchisa la jumatate) se pune la loc
  automat prin aceeasi fuziune; commit-ul de start, scris in `HEAD` inaintea
  oricarei atingeri, recunoaste si fisierul readus la HEAD inainte de copia
  `base\`; cel inca nereadus are deja continutul local. `RESTORE-FAILED` se
  reaminteste. Iesirea git se citeste in UTF-8 (diacritice
  in numele fisierelor). `LOTO_GIT_TIMEOUT_SECONDS` scade limita de timp numai
  in teste. Alta ramura decat `main` nu se atinge. Nu se sterg fisierele .bat
  personale si nu exista reset fortat sau `git stash`.
- Pe un folder sincronizat in cloud (Google Drive, OneDrive, Dropbox),
  `launcher_git.ps1` cere o data pe calculator fixarea offline (`attrib +P /S
  /D`, marcaj `.git\loto-offline-pin-<COMPUTERNAME>`; folderul `.git` poate fi
  impartit de doua calculatoare) si ridica limita pe comanda git de la 45 la
  180 s. Reusita se judeca pe bitul PINNED al elementelor vizibile din proiect:
  Google Drive accepta `attrib +P` cu cod 0 fara efect. Fixarea esuata se
  raporteaza cu pasul manual si nu opreste sincronizarea. In teste,
  `LOTO_ATTRIB_EXE` inlocuieste `attrib`.
  Recomandarea ramane repository-ul pe disc local.
- `ACTUALIZARI.bat` verifica Git for Windows inainte de sincronizare
  (`launcher_git.ps1 -Mode EnsureGit`): lipsa -> `winget install --id Git.Git`,
  prezent -> `winget upgrade`, apoi raporteaza versiunea. Git-ul portabil din
  Codex nu conteaza ca instalare. Un Git ales prin `LOTO_GIT_EXE` sau aflat in
  PATH, instalat altfel (scoop, alt folder), se pastreaza, fara un al doilea Git.
  Un cod winget necunoscut cu versiunea neschimbata se raporteaza neutru
  (verificare esuata, confirmare de administrator refuzata sau instalare
  esuata), nu drept „nu a putut verifica". Pasul nu blocheaza niciodata (iese
  cu 0); fara winget indica instalarea manuala. `Resolve-LotoGit` (Sync,
  PushHistory) pastreaza ordinea `LOTO_GIT_EXE`, PATH, Git for Windows, dar
  git-ul Codex din PATH-ul unui editor trece dupa Git for Windows. Prima rulare dupa
  actualizarea care aduce pasul porneste din versiunea veche, deci faza de dupa
  sync il face atunci; marcajul `git-checked` din copia temporara impiedica
  dublarea, iar Cleanup il sterge odata cu copia. START_8000 nu verifica Git.
  Testele de lansator folosesc un winget simulat (`LOTO_WINGET_EXE`), ca sa nu
  actualizeze Git-ul statiei, si numara rularile EnsureGit dupa linia de antet
  „[GIT] Verific Git for Windows", nu dupa apelurile winget.
- Auto-commit-ul de istoric (`launcher_git.ps1 -Mode PushHistory`) publica numai
  extrageri ADAUGATE. Pregateste doar fisierele urmarite (`git add -u -- _ISTORIC`):
  o copie de conflict din cloud (`loto_6_49 (1).csv`) sau orice fisier nou ramane
  local. Apoi `git diff --cached --numstat --no-renames -z` refuza, per fisier,
  calea care nu e CSV, continutul binar, fisierul sters si orice linie stearsa sau
  modificata (rand sters ori trunchiat, CSV rescris de Excel cu `;` si date
  `10.09.2026`): actualizatoarele doar adauga randuri. CSV-urile ramase trec prin
  `verifica_istoric.py` (registrul loteriilor, antetul geometriei, date
  ZZ-LL-AAAA scrise canonic, nedescrescatoare si cel mult cu o zi dupa azi (un
  an tastat gresit, 2062, devenea ultima extragere si oprea `update_csv` pe
  toate statiile), `valid_draw_matrix` pe tot fisierul, inclusiv a doua urna, fără
  duplicarea aceleiași combinații din aceeași zi, conform §4.1), cu Python-ul venv-ului primit
  de la lansatoare prin `-PythonExe`. Publicarea automată verifică pe loto.ro zilele adăugate
  în CSV-urile românești, inclusiv numerele și ordinea din fiecare urnă. Lipsa
  interpretului sau a confirmării oficiale oprește publicarea jocului afectat.
  Fiecare refuz apare ca
  `[GIT] [REFUZAT] <fisier> - <motiv>`, iese din index (`reset -q`; fisierul
  ramane neatins pe disc, iar un commit manual nu-l preia pe tacute) si nu
  opreste pornirea (exit 0); refuzul se repeta la fiecare pornire, pana la
  rezolvare. O corectura voita (un rand gresit) se comite manual.
  Pentru commit, lansatorul construiește un index Git temporar pornind de la HEAD
  și adaugă exclusiv fișierele acceptate din copia verificată. Rulează commitul
  din rădăcina proiectului, unde se aplică hookurile Git configurate. Push-ul esuat se reincearca chiar fara
  extrageri noi, inclusiv langa o schimbare refuzata. Inainte de push face
  `fetch`. Daca doar `_ISTORIC` a divergat si arborele e curat, commit-ul este
  repus peste `origin/main`; la conflict, `rebase --abort`. Modificarile
  necomise, inclusiv o schimbare refuzata a unui fisier urmarit, opresc numai
  acest rebase al PushHistory; Sync le pune deoparte si integreaza oricum. Un
  `packed-refs.lock` fara proces `git` este sters. Un commit automat esuat scoate
  fisierele acceptate din index (raman pe disc si se reiau la pornirea
  urmatoare); fara nume si email in git, mesajul da cele doua comenzi `git config
  --global`, iar un push fara autentificare GitHub salvata (Sync sau
  PushHistory) spune sa rulezi o data `git push origin main` intr-un terminal
  obisnuit, care deschide login-ul si il salveaza. Hook-ul de auto-push este
  oprit pentru acest commit: push-ul este executat o data. Testele
  (`test_launcher_git.py`) ruleaza validarea cu Python-ul suitei, pe un
  `loto_6_49.csv` din registru. Pe Linux/macOS helper-ul ruleaza sub PowerShell
  7 (`pwsh` in PATH sau `LOTO_PWSH`), cu Git dat prin `LOTO_GIT_EXE`; numai
  lansatoarele CMD si modelul PATH-ului Windows raman teste de Windows.
- Nu include in commit stari locale sau cache-uri fara cerere explicita.
- `best_methods.json`, `pool_history.json`, `raport_complet.txt`, logurile,
  baza SQLite si pickle-urile WF sunt runtime state.
- `bench_results/folds.csv` si `bench_results/report.json` sunt tracked, dar se
  comit numai cand reprezinta un Re-Bench complet si intentionat.
- Nu suprascrie modificarile locale ale utilizatorului.

## 5. Benchmark si decizie

### Jocuri si tinte

| Cheie | Geometrie | Tinta deciziei |
|---|---:|---|
| `loto_6_49` | 6/49 | 4+ implicit, reglabil 3–6 |
| `loto_5_40` | 6 extrase din 40, bilet de 5 | 4+ implicit, reglabil 4–6 în pool |
| `joker_urna1` | 5/45 | 4+ implicit, reglabil 3–5 |
| `joker_urna2` | 1/20 | top-1, independent de tinta globala |

`LOTO_BENCH_TARGET` acceptă 3, 4, 5 sau 6 pentru jocurile de pool, cu 4 implicit.
Ținta efectivă per joc vine din
`hit_target.game_hit_target`: 5/40 are minim 4 (`GAME_MIN_HIT_TARGET`), deci
selectorul global 3 nu il coboara, iar 4 il lasa pe 4. Geometria
(extrase, bilet) per joc este `hit_target.GAME_DRAW_PICK`; decizia o ia de acolo
pentru jocurile cunoscute, chiar daca un `best_methods.json` vechi are
`draw_n = 5` la 5/40. Urna 2 scrie si consuma `rate_1plus_k1`; baseline-ul
aleator exact este 5%.

### Selectia unei metode

Pentru fiecare joc si pool:

1. se folosesc numai folduri reale, valide si metode existente;
2. toti candidatii se judeca pe acelasi set de ferestre; o metoda cu o fereastra
   lipsa (fold `failed`) iese din decizie si apare in `incomplete_methods`;
3. o metoda a carei taietura top-K cade intr-un grup de scoruri egale in cel
   putin 50% din blocuri (`tiebreak_kN`, bench v17) este exclusa ca dependenta
   de tie-break si apare in `tiebreak_dependent`; pe folds vechi fara coloana,
   poarta nu se aplica si `tiebreak_gate_applied` este `false`;
4. metoda trebuie sa bata referinta in cel putin 60% din ferestre pe aceeasi
   rata folosita la decizie; referinta este rata asteptata hipergeometric a
   unui pool aleator (`expected_random_rate`, 5% pentru Urna 2), nu o singura
   realizare `random`; randul `random` ramane in folds ca verificare de
   sanitate (`random_empirical_rate`) si este seedat determinist din istoric;
5. rata este pooled pe `n_eval`, cu fallback per rand pe `n_test`;
6. incertitudinea este evaluata prin limita Wilson cu n efectiv Kish;
7. metodele calificate sunt ordonate dupa Wilson, lift, consistenta si nume,
   deci decizia nu depinde de ordinea randurilor din `folds.csv`;
8. productia foloseste doar castigatorul unic (`ENSEMBLE_MAX_METHODS = 1`):
   ratele individuale din `folds.csv` nu dovedesc performanta unui blend
   nevalidat separat. Masurat pe Joker k11 (Re-Bench walk-forward real, 654
   extrageri): membri calificati separat, combinati, au dat 6.73% sub random
   8.53%, desi primul membru bătea random clar (11.16%). Schema `ensemble`
   din `best_methods.json` ramane cu un singur element, pentru compatibilitate
   engine/UI/cache — plafonul creste numai daca benchmarkul ajunge sa evalueze
   blendul direct (scoruri/pool per pas), nu doar ratele individuale;
9. lipsa metricei sau lipsa metodelor calificate produce `low_confidence` si
   fallback conservator, nu o afirmatie de avantaj statistic;
10. poarta de consistenta pe ferestre imbricate spune putin: un singur
   eveniment in ultimele 10% conteaza in 3 din 4 ferestre, iar dintre ~50 de
   candidati unul trece aproape sigur din noroc. Fiecare celula primeste deci
   `multiplicity`: test binomial unilateral pe fereastra completa fata de rata
   aleatoare (`excess_p_value`), cu corectia Holm peste candidatii celulei
   (`holm_adjusted`, `MULTIPLICITY_ALPHA = 0.05`). Scorerul ales si
   `low_confidence` nu se schimba; `proven = false` apare in rationale, in
   clasament, in panoul de rezultate, in mailul de rezultate si in notificarea
   Auto-Pilot („avantaj
   nedemonstrat”). Corectia nu se face si peste celulele unui joc: pe
   `folds.csv` versionat, 45 din 46 de celule sunt nedemonstrate, iar singura
   sub prag (6/49 k11, Holm 0,029) nu ar trece una.

### Coerenta outputului

- Textele din Control Executie urmeaza tinta selectata fara reincarcarea paginii.
  Mesajele de prospetime se recalculeaza dupa Re-Bench, inclusiv cu Auto-Pilot
  oprit, dupa schimbarea tintei si dupa reincarcarea manuala a istoricului.
  Se redeseneaza numai aceste mesaje; controalele si sectiunile deschise
  de rezultate raman intacte. O nepotrivire fara extrageri noi poate veni
  si din metode, deci nu este descrisa automat drept CSV schimbat.
- Schimbarea tintei recalculeaza decizia numai pe un `folds.csv` care acopera
  Re-Bench-ul deciziei (`_meta.methods_tested_per_game` × `_meta.percentiles`,
  `decision.missing_decision_folds`, `require_complete=True`). Un flush partial
  al runner-ului, un bench oprit sau `--quick` lasa decizia neatinsa, cu
  avertisment. Cat ruleaza un bench, recalcularea se amana pana la
  `_on_bench_finished`.
- Decizia salvata isi poarta tinta: fiecare celula are `hit_target`, iar
  `attach_auto_pilot_matrix` (folosit de `update_best_methods_with_auto_pilot`
  si de bench) stampileaza `_meta.bench_hit_target`.
  `decision.decision_target_mismatch` compara celulele (fara `hit_target`,
  stampila) cu tinta efectiva a jocului (5/40 ramane 4+, Urna 2 top-1). Un
  bench din consola pe alta tinta, o schimbare de tinta refuzata (folds
  incomplet) sau UI-ul oprit cat rula bench-ul lasau decizia pe 3+ cu 4+
  selectat, iar panoul spunea „Benchmark la zi”. La pornire, verificarea e
  imediata, iar recalcularea (`_reconcile_decision_target`, ~10 s) ruleaza
  dupa deschiderea portului (`_after_server_start`); cat ruleaza un bench, se
  amana la `_on_bench_finished`, care o face si fara marcajul din memorie. Pe
  un `folds.csv` incomplet decizia ramane, iar panoul de prospetime afiseaza
  „Decizia Auto-Pilot salvata nu e pe tinta selectata” in locul lui „Benchmark
  la zi”. `bench_all_methods.py` fara `LOTO_BENCH_TARGET` ia tinta din
  `.ui_state.json` (`bench_hit_target`), altfel 3, si o afiseaza.
- Nota Holm / low_confidence din panoul de rezultate si linia RATING din mail
  citesc intrarea deciziei la pool-ul cu care s-a ales metoda
  (`bench_winner[...].pool_hint`, nu pool-ul efectiv, pe care restrangerea
  bazei il poate micsora) si apar numai cand decizia de acum alege metoda din
  auditul rezultatului (`_decision_entry_method`, aceeasi curatare ca
  productia). Altfel panoul spune „Decizia de bench s-a schimbat dupa
  generare”, iar mailul „RATING: indisponibil”. La rezerva motorului
  (`fallback`) nota lipseste: motivul e afisat deja.
- Clasamentul preia `ranked_methods` din decizia recalculata pe snapshot-ul
  afisat. Metodele excluse pentru egalitati la limita top-K sau ferestre lipsa
  raman vizibile cu motiv, fara rang. Trofeul arata primul eligibil; tinta arata
  metoda din ultima generare (numai la acelasi pool) sau din decizia salvata.
- Analiza foloseste pool-ul rezultatului afisat, chiar daca setarea pentru
  generarea urmatoare s-a schimbat. Urna 2 arata doar top-1, fara coloana 4+.
- Penalizarea recenta/lookback-ul/limita de consecutive sunt explicate separat:
  bench-ul masoara scorerul brut, WF masoara configuratia ajustata. Scorurile nu
  sunt probabilitati de castig.
- WF afiseaza distinct hiturile pool-ului si extragerile cu cel putin un bilet
  care atinge 3+/4+. Metadatele indica geometria interna WF, care poate diferi
  de garantia/bugetul productiei; adaugarea nu invalideaza cache-ul.
- Istoricul WF (`📜 Istoric hits`) foloseste ACELASI `restrict_base_min/max` care
  a produs pool-ul afisat: `run_honest_walk_forward` primeste intervalul prin
  `_wf_generation_options(data)`, citit din audit-ul rezultatului, nu din
  setarea live din sidebar (care se poate schimba intre timp). Sectiunea de
  istoric afiseaza explicit intervalul aplicat (`_restrict_base_text` pe
  `data.get("audit")`), langa tabel, nu doar in nota de sub clasamentul bench —
  fara restrictie, sectiunea nu arata nicio mentiune. La fel limita de
  consecutive: `_wf_generation_options` o ia din ecoul worker-ului
  (`data["max_consecutive_run"]`), apoi din limita CERUTA din audit, apoi 0,
  niciodata din bifa din sidebar; istoricul o numeste (`_consecutive_limit_text`).
- Costurile folosesc tarife standard (sursa loto.ro/info-loto/preturi, verificata
  2026-09-04). Primele 10 variante nu mostenesc garantia intregului wheel;
  minimalitatea numarului de bilete nu este afirmata fara dovada.
- Raportul afiseaza acoperirea productiei si foloseste `ranking_scores_top25`
  pentru cheia istorica `timesfm_predictions`, fara a modifica payload-ul.

Audit reproductibil read-only, cu randare capturata din functiile NiceGUI:
`python scripts/analysis/audit_output.py` (92 clasamente la tintele 3/4, variante
si acoperire, hituri WF recalculate direct din CSV). `--report CALE` salveaza
explicit o copie randata a raportului. Ultima verificare: 103734 intrari WF,
zero discrepante de hituri, pool-uri k11 cu 34/66/66 variante si acoperire 100%.

### Doua filtre de redundanta

- In `decision.py`: Pearson semnat pe semnaturi de performanta, prag 0.99.
- La runtime: Spearman in modul pe vectorii de scor, prag 0.95.

Ele masoara lucruri diferite. Cu productia limitata la un singur castigator
(punctul 8 de mai sus), niciun filtru nu mai are ce elimina in practica; raman
in cod pentru cazul in care plafonul creste pe baza unei dovezi ca un blend
evaluat direct bate castigatorul unic.

### Re-Bench onest (per extragere)

Re-Bench-ul din UI ruleaza implicit cu `--block-size 1`: scorerul se
recalculeaza inaintea FIECAREI extrageri testate, la fel ca validarea
walk-forward afisata dupa generare. Varianta veche (`block_size=99999`, un
singur scor per fereastra) putea alege un castigator care trecea poarta din
bench dar pierdea fata de random in WF real — cazul masurat mai sus la punctul
8. Costul e un Re-Bench mult mai lent; ETA-ul afisat langa butonul RE-BENCH se
auto-calibreaza din `runtime_sec`-ul ultimei rulari (`_estimate_bench_eta`),
deci prima estimare dupa schimbarea de default e optimista. Tinta de folduri
(`_target_bench_folds`) reproduce exact poarta din `bench_all_methods.py`:
matricea restransa per joc (`resolve_methods_per_game`) se aplica DOAR cu
curarea activa; altfel Re-Bench-ul ruleaza toata lista pe fiecare din cele 4
jocuri, si estimarea trebuie sa reflecte asta, nu doar un numar plauzibil —
verificat explicit ca „fara curare" da o tinta mai mare, nu aceeasi.

Controlul pe istoric amestecat (`is_random=True`, ~50% din timpul de bench)
este sarit implicit in UI (`--no-shuffled-control`): alimenteaza doar
diagnosticul `lift_vs_shuffle` si tie-break-ul legacy `winners_per_pool`, nu
decizia de productie (`decision.py` filtreaza peste tot `is_random == False`).
Baseline-ul `random` (metoda, nu controlul amestecat) ramane obligatoriu si
prezent in folds. Cand controlul amestecat lipseste, campurile lui din raport
sunt `null` (indisponibile), nu zero; mediile agregate sunt ponderate cu
`n_eval`/`n_test`, identic cu decizia si clasamentul UI.

Lista `active` = toate cele 50 de metode + `frequency`, aceleasi pe fiecare joc
(fara preselectie pe istoric la 14.09.2026). Re-Bench aplica `per_game` inainte de
construirea task-urilor si adauga `random`. La configuratia curenta, cu patru
ferestre si fara controlul amestecat, matricea e 52 × 4 × 4 = 832 folduri.
Override-urile explicite `--methods` si `--quick` continua sa ruleze metodele
cerute pe toate jocurile.

Cheia de cache a foldurilor primeste sufixul `bs1` de indata ce `block_size`
difera de sentinel-ul istoric (99999) — care ramane in cod ca valoare implicita
a cheii, desi runner-ul si CLI-ul folosesc acum implicit 1. Niciun fold
cache-uit sub schema veche (score-once-per-fold) nu poate fi servit tacit sub
noua semantica.

### Joker Urna 2

Urna 2 are benchmark propriu, scorer/ensemble propriu si o singura bila jucata
(top-1, baseline aleator exact 5%). Lista informativa poate afisa pana la 20 de bile.
Metodele vechi selectate pentru Urna 2
(`ml_knn_5`, `649_decade_hot` etc.) au fost sterse odata cu intreg setul la
14.09.2026; decizia se reface la primul Re-Bench pe cele 50 de metode noi.
Poarta `tiebreak_k1` ramane: o metoda cu doar cateva niveluri de scor pe 1..20,
care alege mereu acelasi numar prin tie-break, este exclusa ca dependenta de
tie-break, nu transformata artificial in castigator. `markov_self_state` si
`vlmm_self_k3` nu intra în curarea Urnei 2 (per_game = 48 de metode): top-1 e
acolo bila precedenta (§4.2). **Din 2026-10-31 `EXCLUDED_FROM_SINGLE_PICK` e
goală**, deci cele două pot fi numite legal în producție pe Urna 2, dar
decizia automată tot nu le alege (lipsesc din `per_game`, deci nu au folduri).
Pana la un Re-Bench pe
extrageri viitoare, un rezultat de clasament NU e dovada de avantaj (vezi
limita de validitate din §5).

## 6. Pool unic

- Selectorul de tara (sidebar „1. Date”, `country_val`, implicit România) si
  jocurile tarii (`games_val`). „📂 Incarca istoricul <tara>” citeste CSV-urile
  din registru si leaga fisierul de joc (`STATE['dataset_game']`). La deschiderea
  paginii, `_autoload_histories` incarca singur CSV-urile tarii selectate care
  lipsesc sau s-au schimbat pe disc (mtime in `STATE['dataset_mtime']`);
  butonul ramane pentru reincarcare manuala. Se trimit
  numai seturile tarii selectate; cu România selectata, config_json e cel de
  dinainte (hash-ul include din 2026-10-22 si pool-ul pe joc). Rezultatele se identifica din ecoul
  worker-ului (`_game_spec_for`): titlu „Tara · Joc”, tarif in moneda tarii sau
  „tarif necunoscut”, scheme reduse LR numai la România, bilet fizic din
  registru sau „bilet nemodelat”, iar jocurile care nu se joaca online din
  România poarta „doar antrenament”, afara de cele cu `play_note` in registru
  (azi Bulgaria · Toto 2 6/49, „se joaca in agentie in Bulgaria”): acestea nu
  sunt `training_only`, iar nota lor ia locul celei de antrenament
  (`ui_runtime._training_only_note`); fara `play_note`, iesirea ramane identica. Re-Bench, clasamentul, ETA, curarea si
  prospetimea citesc caile tarii selectate. Ramase: alte taburi deschise se
  actualizeaza abia la reincarcare; cateva texte romanesti (nota de garantie,
  ordinea WF) apar si la alte tari; tariful strain nu include taxa pe bilet.

- Pool-ul se alege pe joc: un camp pentru Loto 6/49 (6..49, implicit 16), unul
  pentru Loto 5/40 (6..40, implicit 19) si unul pentru Joker (6..45, implicit
  15); `ui_runtime._pool_size_for` e sursa unica. La pornirea procesului,
  cele trei campuri revin la valorile implicite. Jocurile altor tari folosesc campul comun
  `pool_size_val` (6..16). Maximul vine din `Lottery.max_pool`, comun cu worker-ul.
- Sub 1024 px, Quasar scoate sertarul din ecran; butonul plutitor „☰”
  (`ui.page_sticky`, clasa `lt-md`) il deschide. Antetul paginii nu se modifica.
  Sub 600 px, marginile cardurilor si ale expansion-urilor din zona principala
  (`loto-main`) scad la 4 px, ca tabelele din „📜 Istoric hits” sa incapa.
- Butoanele „🚀 Genereaza (metoda din decizia bench)” si „⚡ Auto-Pilot (arata
  metoda pe joc + genereaza)” dau acelasi pool si aceleasi bilete: motorul
  citeste scorerul din `best_methods.json` la orice job. Auto-Pilot doar
  notifica metoda per joc si trimite `sim_depth_pct` de telemetrie. Nu exista
  generare care ocoleste decizia.
- Mailul de rezultate dateaza extragerea strict dupa ultima extragere din
  istoricul rezultatului (de la max(azi, ultima extragere + 1 zi)); la Romania
  conteaza cea mai noua dintre jocuri, un joc strain se dateaza dupa propriul
  istoric. Generat joi seara, cu extragerea de joi in CSV, subiectul spune
  duminica.
- Sub pool-ul fiecarui joc, mailul numeste metoda din decizia bench si
  ratingul ei: rata pe tinta, rata la intamplare, scorul Wilson (z=1),
  ferestrele batute si nota Holm (`_mail_method_lines`). La Joker urmeaza
  aceleasi linii pentru numarul Joker (`METODĂ JOKER`, `RATING JOKER`: Urna 2,
  top-1 fata de 5%), din 2026-10-08. Pe rezerva `frequency` sau dupa o
  decizie mutata, ratingul lipseste, cu motivul. Rata si Wilson vin din
  `rationale` (fractii cu 3 zecimale), deci in procente au o zecimala.
- Variantele simple separate au fost eliminate la 2026-11-05: nu mai exista
  campul de numar afisat, lista Top-N, butoanele de extindere, „Bilet complet”,
  dialogul lui sau reluarea lui in istoric. Modulele `full_ticket`,
  `ticket_replay` si `covering.spread` au fost eliminate. Cheile lor vechi din
  `.ui_state.json` sunt ignorate si dispar la urmatoarea salvare.
  Rezultatele si raportul pastreaza poolul, schemele LR, costul si acoperirea
  sistemului; numai schemele LR au desfasurarea vizibila pe numerele poolului.
- Organizare pe file (tab-uri), 2026-10-31, la cererea utilizatorului: in
  „📊 Analiză & Clasament” fiecare joc are propria fila (`ui_hits._render_game_analysis`
  intr-un `ui.tab_panel`; un singur joc ramane fara bara de file), iar in „📜 Istoric hits"
  sumarul +4/+5 ramane sus, nepliat, iar tabelele detaliate sunt pe cate o fila:
  „🗓️ Pool", „🎟️ Variante 4+ și 5+" (expansion-ul cu premii, nemodificat),
  „📋 Schemă LR" (numai Romania).
- „📜 Istoric hits”, tabelul „🗓️ POOL” (extragerile cu cel putin 3 in pool):
  langa data si hiturile fiecarei extrageri, „Extragerea” si „Pool-ul de
  atunci”, din `ticket_context` al pasului (§8): pool-ul jucat la acel pas,
  ales numai din extragerile de dinainte, cu setarile rezultatului afisat, nu
  pool-ul de azi. Numerele iesite sunt ingrosate. Tabelele „🎟️ VARIANTĂ 4+/5+”
  (expansion-ul „🎟️ Variante WF cu 4+ și 5+”) arata „Varianta” (prima varianta
  cu cele mai multe numere prinse, la Joker fara numarul Urnei 2,
  `scored_variant_numbers`) si extragerea (`ui_hits._wf_per_draw_stats`,
  `_wf_marked_numbers`, 2026-10-17). Un pas dintr-un cache fara context arata
  „—” la extragere, pool si varianta; nota spune ca se completeaza la
  urmatoarea validare (un pas cu context `{}` ramane „—”). Titlul spune cate
  extrageri are fiecare nivel (6/49 pool 16: 161 cu 3, 57 cu 4, 8 cu 5), iar
  selectorul „toate”, apoi „≥k” pentru fiecare nivel prezent (la 5/40 si ≥6),
  filtreaza randurile de la pagina 1 (`_wf_level_counts`): cu 15 randuri pe
  pagina, cele 8 extrageri cu 5 erau pe paginile 1, 2, 9, 10 si 14-16. Cand
  pool-ul vine din rezerva `frequency`, textele nu mai spun ca metoda a fost
  aleasa pe aceste extrageri (`ui_results._method_from_bench`). La Joker,
  panoul arata si numarul din Urna 2 (nimerit la N din M extrageri, fata de
  5%), care aparea pana atunci numai in raport.
- Schemele reduse LR (`covering/lr_schemes.py`, 2026-10-17): pentru pool-ul
  rezultatului, `_lr_schemes_for` alege codurile cu tot atatea numere (numai
  Romania). Panoul de cost (`_render_cost`) si raportul (`_lr_scheme_lines`) dau:
  - ce prinde schema dupa cate numere ies din cele jucate (`scheme_guarantees`,
    profil exact);
  - sansa exacta pe o extragere uniforma (`scheme_odds`);
  - diferenta fata de variantele generate, la fiecare prag si in lei.
  `_render_lr_layouts` arata variantele schemei pe pool, sortat crescator, ca la
  terminal; la Joker, numarul din campul 2 intra pe toate. Fara cod pentru
  marimea pool-ului, panoul spune marimile care au scheme cu variante intregi;
  un fisier necitibil e numit (`unloaded_schemes`), nu raportat ca lipsa.
  „📜 Istoric hits” (`ui_hits._render_lr_replay`) pune schema pe pool-ul
  fiecarui pas WF (`ticket_context`) si numara extragerile cu 4+ pe o varianta
  (4+/5+/6 la 6/49, 4+/5 la 5/40 si Joker, ca restul istoricului din
  2026-10-19); un fisier necitibil e numit si aici. Le compara cu variantele WF pe aceiasi pasi si cu sansa exacta;
  fara pool-ul pasilor in context, spune ca reluarea apare la urmatoarea
  validare. Mailul are linia
  `SCHEMĂ LR`. Profilul exact merge pana la 20 de numere; din 2026-10-22, la
  5/40 pe 17-19 numere, panoul, raportul, mailul si „Istoric hits” arata Cod
  45-48 (fara comparatia „la acelasi cost”: `app_same_size.json` merge pana la
  16 numere). Din 2026-10-20 panoul spune la ce praguri schema
  e dovedit optima (`optimal_thresholds`: marginea atinsa sau dovada offline din
  `optimal_offline.json`), unde se stie o asezare mai buna (wheel-ul aplicatiei
  sau martorul offline) si unde nu se stie (cu marginea, care nu e mereu atinsa);
  apoi ce da aplicatia la acelasi cost (`app_same_size`, garantii 2..bilet: cel
  putin la fel la fiecare prag si mai des la unul, sau la fel cu mai putine
  variante). Comparatia se afiseaza numai de la 1% castig relativ, iar
  garantia sigura pierduta se spune (`_lr_lost_guarantee`). Doua valori care ar
  iesi la fel primesc cifre in plus (`_lr_pct_pair`). Motorul adopta schema
  certificat la plafonul egal cu marimea ei (§7); cheia WF o semneaza (`lr`, §8).
- Selectia pentru joburile noi din UI este top-N pe intreaga urna, dupa
  scorul metodei. Fiecare joc genereaza un singur pool. Payload-urile vechi
  cu doua faze sunt citite compatibil folosind pool-ul normal din prima faza.
- Pentru joburile istorice, workerul si walk-forward citesc in continuare
  `recent_penalty_draws`, `recent_penalty_factor`, `max_consecutive_run`
  si `restrict_base_min/max` din payload. Panoul, raportul si istoricul
  descriu transformarile din audit prin `_consecutive_limit_text` si
  `_restrict_base_text`. Restrictiile active semneaza cheile WF, astfel
  incat o reluare masoara acelasi pool care a produs rezultatul.
- Studiile offline pentru intervalele de numere sunt reproductibile cu
  `scripts/analysis/bench_base_threshold.py` si
  `scripts/analysis/pattern_base_reduction.py`. Ratele istorice se compara
  cu ratele teoretice pentru poolul de aceeasi dimensiune.

## 7. Wheeling si covering design

`wheeling_methods.py` este sursa unica pentru metodele disponibile:

- `greedy`;
- `hitcover`;
- `maxcover`;
- `ilp`;
- `annealing`;
- `genetic`;
- `lajolla`;
- `union34`;
- `weighted` si `multihit` (numai experimente opt-in, fara avantaj demonstrat).

Metoda opt-in `maxcover` adauga greedy pe castig marginal exhaustiv si doua
treceri de schimburi locale, pe geometrie pozitionala memoizata. Este limitata
la pool <=16, pick <=6, 1..64 bilete si garantie < pick; in afara limitelor
revine la greedy. Compara acoperirea EXACTA dupa completarea numerelor lipsa
si pastreaza candidatul numai daca acopera mai multe tinte, cu cel mult
acelasi numar de bilete. Nu demonstreaza optimalitate sau avantaj predictiv.
Nu modifica default-urile. Activare explicita: `LOTO_WHEEL_METHOD=maxcover`.
Cheia WF distinge deja numele metodei; cheia de pipeline a worker-ului primeste
sufixul `:wheel=<metoda>` (implicit `auto`) pentru orice metoda.

Swap-uri de profil (2026-10-02, `covering/profile_swap.improve_hit_profile`):
dupa orice metoda in afara de `greedy` explicit — cover clasic fara plafon (orice
garantie), lotto design „t daca p", buget (inclusiv >64, unde hitcover ramane
greedy) —
se incearca schimbarea unui bilet cu oricare alt bloc din pool. Se accepta numai
daca profilul EXACT `wheel_hit_profile` nu scade la NICIUN prag si NICIO marime
a intersectiei si creste strict la 3+/4+/5+ posibile. Dominanta pastreaza singura
garantiile: counts[t][t] (cover clasic), counts[p][t] (t daca p), counts[1][1]
(numerele jucate). Acelasi numar de bilete distincte, acelasi pool. Limite:
pool 5..16, pick 3..6, cel mult 512 bilete, doua treceri, 25000 candidati;
memoizare limitata. Evenimentele unui candidat se construiesc dintr-o singura
trecere peste pozitiile biletului, cu prefixul comun al blocurilor consecutive
pastrat; dominanta se verifica numai pe straturile unde biletul scos pierde
ceva, iar randurile complete se calculeaza numai la castig egal. Rezultatul e
identic cu cautarea dinainte (`test_profile_swap.py` pastreaza cautarea de
referinta si o compara). Pool 16, plafon 10, Linux: garantia egala cu biletul
1,4 s la pick 6 si 1,3 s la pick 5 (inainte 9,4 s si 5,5 s), garantia 4 ~0,5 s,
generarea completa a wheel-ului. Castiguri masurate
in `scripts/analysis/hit_opt_report_2026-10-02.md` (raport arhivat);
cele mai mari la lotto designs, mici la coverele clasice. Fara afirmatie
predictiva: probabilitatea de hit a POOL-ului nu se schimba.

Metoda `hitcover` (audit 2026-10-01) optimizeaza sansele pe bilete
la acelasi buget. Accepta un candidat numai daca numarul de bilete este egal,
acoperirea exacta si numarul intersectiilor favorabile nu scad pentru NICIUN
prag de hituri si NICIO marime a intersectiei pool-extragere; cere un castig
strict la 3+/4+. `covering.probability.wheel_hit_profile` compara numaratori
intregi. Limite: pool <=16, pick <=6, garantie < pick, 1..64 variante,
acoperire initiala incompleta; in afara lor ramane greedy. La cererea
utilizatorului din 2026-10-01, este alegerea AUTOMATA la buget pozitiv.
Nu necesita o comanda PowerShell sau o setare noua. Fara plafon ramane La Jolla; conditia > garantie ramane lotto design.
`covering.dispatch.resolve_wheel_method` este comun motorului si semnaturii WF. `LOTO_WHEEL_METHOD` ramane override optional; `greedy` reface
constructia anterioara. Worker v8 invalideaza payload-urile vechi,
inclusiv cheile fara config. Nu afirma avantaj predictiv sau optimalitate.
Raport: `scripts/analysis/audit_application_report_2026-10-01.md`.

Bugetul automat in motor (2026-10-08). Pana atunci un buget egal cu designul
complet dadea sub 100% sau bilete in plus (6/49 pool 16, garantie 3: buget 45
-> 99,46%, buget 50 -> 47 de bilete), iar peste 64 de bilete hitcover cadea pe
greedy si un bilet in plus putea scadea sansele (5/40 pool 16, garantie 4: 64
bilete 4+ 4,46%, 65 bilete 3,67%). Cu `max_num`, doua ramuri pe alegerea automata:
- bugetul cel putin cat designul complet validat
  (`covering.designs.complete_design_size`) ia exact biletele fara plafon
  (`dispatch.budget_buys_complete_design`): garantie 100%, cel mult atatea
  bilete;
- altfel, peste 64 de bilete, `covering/budget_climb.py` muta cate un
  numar dintr-un bilet. Mutarea trece numai daca P exacta (extragere
  uniforma) de cel putin t hituri pe un bilet nu scade la NICIUN t, biletele
  raman distincte si fiecare numar din pool ramane pe un bilet; mutarile
  neutre trec si ele. Rezultatul se certifica la fel ca hitcover: profil exact
  nedescrescator la fiecare prag si marime, castig strict la 3+/4+/5+. Pornirea
  nu depinde de scoruri (wheel-ul pe pozitii, memorat o data pe proces); daca
  rezultatul ei nu domina wheel-ul pasului, se cauta din wheel-ul pasului.
  Limite: pool <=16, 65..512 bilete, 12000 de mutari, generator seedat din
  geometrie (determinist). Ramurile urmeaza metoda hitcover (aleasa automat
  la buget pozitiv sau ceruta prin `LOTO_WHEEL_METHOD=hitcover`); `greedy` si
  celelalte metode explicite nu trec prin ele. Cheile WF sunt in §8.
  Masurare: `scripts/analysis/bench_budget_climb.py`; raport
  `scripts/analysis/pool16_4plus_2026-10-08.md`.
- dupa `budget_climb`, designul cu buget precalculat
  (`covering/budget_designs.py`, 2026-10-12): `budget_climb` ramane intr-un
  optim local, iar o recoacere lunga pe aceeasi functie exacta
  (`scripts/analysis/budget_anneal.c`, 3M mutari, ~50 s pe buget in C; in
  numpy ~15 min pe geometrie) ridica P(4+ pe un bilet) la 6/49 pool 16 g4 cu
  pana la +15,6% relativ (100 de bilete: 6,03% -> 6,73%, impachetare perfecta
  a grupelor de 4). Designurile se genereaza offline
  (`scripts/analysis/gen_budget_designs.py`) si stau in
  `covering_designs/budget/H_<v>_<pick>_<g>.txt` (sectiuni `B n`, pozitii
  1..v); azi 6/49 g4, pool 13..16, toate cele 194 de bugete intre 65 si
  designul complet. La fiecare apel designul se pune pe pozitiile
  clasamentului si intra numai certificat cu regula recoacerii
  (`anneal_hits._certify`): acelasi numar de bilete distincte, numerele
  jucate pastrate, niciun prag 3..extrase in scadere, castig strict,
  acoperirea garantiei nu scade; altfel ramane wheel-ul din proces (~2 ms).
  O sectiune invalida (inclusiv o linie ne-ASCII) e sarita de loader, singura.
  Raport: `scripts/analysis/budget_designs_2026-10-12.md`.
  Biletul de 5 (5/40, Joker), pool 16 g4, din 2026-10-22: `H_16_5_4.txt`, 92
  de bugete (in principal 321..403, fara 348), din taierea greedy a coverului
  complet de 404 (`scripts/analysis/gen_budget_designs_pick5.py`). O sectiune
  intra numai certificata pe AMBELE jocuri fata de motor, cu cel putin +1% la
  4+ pe fiecare, si niciodata la marimea unei scheme LR de 16 numere (Cod 37 =
  348 ramane schema). Castig la 4+ 1,0..3,2% (5/40) si 1,0..4,0% (Joker); la
  403 de variante motorul pierdea 3,5% fata de 404. Bugetele mici si medii
  raman pe `budget_climb` (impachetare perfecta). Fara plafon fisierul nu se
  citeste. Cifrele pe fiecare buget: `budget_designs_pick5_2026-10-22.json`.

Recoacerea pe sansa exacta (2026-10-11, `covering/anneal_hits.py`): dupa
hitcover si schimburile de profil, la 1..64 de bilete pe calea motorului
(`max_num` dat),
cu alegerea automata (`greedy` explicit ramane referinta). Muta cate un numar
al unui bilet, accepta si pierderi mici cu temperatura in scadere, obiectiv
P exacta (extragere uniforma de `draw_n` din `max_num`) cu garantia intai si
penalizare de 100x pentru orice scadere sub biletele de plecare la pragurile
3..`draw_n` sau la acoperirea garantiei. Buget fix de mutari (20.000, mai
putine la bugete mari), seed din geometrie, `lru_cache` pe geometrie si
biletele de plecare in pozitii. Certificare exacta la iesire: acelasi numar
de bilete distincte, numerele jucate raman jucate, P(>= t) nu scade la niciun
t de la 3 la `draw_n`, creste strict la cel putin unul, `counts[g][g]` nu
scade; altfel biletele raman. Spre deosebire de etapele anterioare, certifica
pe probabilitatile geometriei jocului, nu pe numaratori la fiecare marime a
intersectiei: o numaratoare la 1-2 hituri poate scadea. Masurare:
`scripts/analysis/bench_anneal_hits.py`, raport `anneal_hits_2026-10-11.md`.
Etapele din 2026-10-16 (raport `scripts/analysis/audit_hits_2026-10-16.md`),
toate cu `max_num` si certificate
cu `anneal_hits._certify`:
- fara plafon, dupa La Jolla si schimburile de profil, coverul complet rafinat
  pentru pragul g+1 (`covering/refined_covers.py`,
  `covering_designs/refined/R_<v>_<pick>_<g>_<extrase>_<univers>.txt`, pozitii
  1..v, memorat pe data si marime); 12 geometrii, pool 9..14. La pool 15-16
  nicio rearanjare certificata. Generare: `gen_refined_covers.py`;
- peste 64 de bilete, garantia 5 sau 6 ia sectiunea H a garantiei 4
  (`budget_designs._stored` incearca g, apoi g-1..4), certificata pe garantia
  ceruta;
- garantia egala cu biletul, cu plafon (`covering/guarantee_portfolio.py`):
  candidatii garantiilor 3..g-1, construiti o data pe geometrie pe pozitii
  canonice; ramane cel mai bun certificat pe ordinea garantie, apoi pragurile
  mai mici;
- la final, biletele motorului ies in ordinea sumei scorurilor
  (`generate_wheel` in jurul lui `_generate_wheel`): etapele care inlocuiesc
  wheel-ul isi intorc candidatul in ordinea proprie; sortarea finala pastreaza
  contractul rezultatelor generate.
Schemele reduse LR ca variante ale motorului (2026-10-20,
`covering.lr_schemes.improve_with_lr_scheme`, ultima etapa hitcover cu `max_num`,
pool de cel mult 19 numere din 2026-10-22, `lr_schemes.MAX_POOL`; la 5/40 pe 17
numere adopta Cod 45 la plafonul 488, iar Cod 46-48 vin ca designuri complete
`C_17..19_5_4`): la plafonul egal cu marimea unei scheme cu tot
atatea numere si acelasi bilet, de la oricare joc (o schema 5/40 poate intra la
Joker si invers), schema se pune pe pozitiile clasamentului si intra numai
certificata (`anneal_hits._certify`). Pe toate garantiile 3..bilet o adopta, pe
pool-uri de cel mult 16, in 8 configuratii (tabelul din raport), iar din
2026-10-22 si la 5/40 pe 17 numere: Cod 45 la plafonul 488; Cod 59 e egal cu wheel-ul motorului (amandoua
optime la fiecare prag).
Garantia egala cu biletul (`covering/guarantee_portfolio.py`): candidatul unei
garantii mai mici care e coverul ei complet, cu mai putine bilete decat
plafonul, se completeaza pana la plafon cu biletele distincte ale wheel-ului
livrat, in ordinea lor, apoi se certifica (`_padded`).
Raport: `scripts/analysis/lr_optimality_2026-10-20.md`.

Loto 5/40 pe 17-19 numere (2026-10-22): fara plafon, garantia 4 ia designurile
`C_17..19_5_4` (LR Cod 46-48, covere complete) sau greedy-ul cu scoruri cand
acopera tot cu mai putine variante; ILP-ul nu se mai incearca peste 16 numere
(`covering.ilp._ILP_MAX_POOL`; la 17 dadea 909 variante in 15 s fata de 563 ale
greedy-ului). La garantia egala cu biletul, candidatii garantiilor mai mici merg
pana la 19 (`guarantee_portfolio.MAX_POOL`). Celelalte etape exacte raman pana
la 16.

Granita bugetului complet, 6/49 pool 16 g4: plafonul 151 ia sectiunea H
(98,74%, 4+ 7,873159%, 5+ 0,266029%), 152 sau fara plafon coverul complet
(100%, 4+ 7,960002%, 5+ 0,251434%). Garantia 100% are prioritate; 5+ scade cu
5,5% relativ. La pool 15: 5+ 0,202477% la 116, 0,197543% la 117. Pe biletul de
5 (5/40, Joker) fenomenul nu apare.

Experimentul reproductibil `scripts/analysis/bench_budget_cover.py` compara
greedy, La Jolla, bilete aleatoare si maxcover: pool identic dupa frequency
canonic, bugete 7/10, tinte 3/4, ultimele 30% din istoric. Exclude inclusiv
extragerile din aceeasi zi din scorare. Raportul din
`scripts/analysis/budget_cover_report_2026-09-12.md` include toate configurarile,
intervale Wilson, test pereche si corectie Holm pentru 24 de comparatii.
Acoperirea creste, dar avantajul istoric nu trece pragul ajustat de 5%;
metoda ramane experimentala. Joker masoara numai Urna 1, iar la 5/40 raportul
din 2026-09-12 a folosit n1..n5 (contractul de atunci); aplicatia numara acum
hiturile 5/40 pe toate cele 6 numere extrase.

Reguli:

- fara plafon de bilete, productia prefera La Jolla; greedy-ul cu scoruri il
  inlocuieste cand are mai putine bilete sau, la acelasi numar, profilul lui
  exact il domina (audit 2026-10-08; cheia WF `tg1`);
- cu `max_variants > 0`, implicit hitcover incearca dominanta exacta fata de
  greedy la acelasi numar de variante; se recalculeaza
  acoperirea dupa completarea numerelor lipsa; in motor, designul complet
  cand incape in buget, altfel peste 64 de bilete `budget_climb`;
- designurile locale sunt validate la 100% inainte de utilizare;
- fallback: La Jolla -> ILP -> greedy;
- `guarantee == pick` inseamna sistem complet, nu trebuie clampat;
- `union34` foloseste un singur cover g4: acoperirea 4-din-4 implica 3-din-3;
- lotto design „t daca p" (`wheel_condition` > garantie): orice p numere din pool
  au cel putin t pe un bilet; mult mai ieftin (Joker pool 11: 3-daca-4 in 10
  bilete fata de 20), dar garantia se declanseaza doar cand cad p numere din
  pool. Designuri locale `L_v_pick_p_t.txt` validate la 100% inainte de
  folosire, altfel greedy pozitional + ILP; regenerare offline cu
  `scripts/analysis/gen_lotto_designs.py`. Walk-forward-ul trece prin aceeasi
  ramura (`wheel_condition` intra in cheie); hiturile de pool nu depind de
  wheel. Din 2026-10-16 motorul da universul jocului si aici: fara plafon,
  designul rafinat `covering_designs/refined/RL_<v>_<pick>_<g>_<c>_<extrase>_<univers>.txt`,
  si wheel-ul clasic al motorului la acelasi numar de bilete (la plafonul care
  taie designul, pe scorurile pasului; altfel construit o data pe geometrie,
  pe pozitii canonice), fiecare certificat fata de designul livrat si cu
  acoperirea „g daca c” nedescrescatoare; ramane cel mai bun pe pragul
  garantiei (`dispatch._improve_lotto`). Fara plafon, cu plafon cat designul
  sau mai mare, biletele sunt aceleasi;
- nu compara algoritmi numai dupa numarul de bilete; ordinea este acoperire,
  apoi cost;
- orice filtru post-wheel trebuie sa foloseasca
  `filter_preserving_coverage` si sa recalculeze `compute_coverage_pct`.

Un wheel cu acoperire sub 100% trebuie raportat explicit. La acoperire 100% si
garantie suficienta, 3+ in pool implica 3+ pe cel putin un bilet; la acoperire
partiala, hitul de pool este doar plafon pentru hitul pe bilet.

Generatorul greedy pastreaza un cursor peste tintele deja acoperite si opreste
cautarea la primul bilet cu `C(pick, guarantee)` tinte noi: niciun candidat nu
poate depasi acest maxim, iar egalitatile pastreaza primul candidat. Sistemul
complet cu buget materializeaza numai variantele cerute. Completarea numerelor
lipsa actualizeaza incremental frecventele dupa fiecare schimbare de bilet.
Ordinea biletelor si acoperirea raman identice cu baseline-ul `67effec`,
verificate prin cele 54 de cazuri din `test_wheel_golden.json` (scoruri absente,
egale si variate, pool-uri mici/mari, buget liber/1/7). Nu necesita bump de
cache: rezultatul serializat si semantica raman aceleasi.

Masurare reproductibila, fara scrieri de stare:
`python scripts/analysis/bench_wheel_generation.py`.
Pe Linux/Python 3.14.7, mediana a 9 repetari: pool 16/pick 5/g4, 20.585 ->
8.241 ms; sistem complet pool 16/pick 6 plafonat la 7 bilete, 1.594 -> 0.019 ms,
cu varful alocarilor Python redus de la 895920 la 3309 octeti. Sunt timpi ai
generatorului pe scorurile fixe din script, nu accelerarea intregii aplicatii;
castigul depinde de geometrie, scoruri si hardware.

## 8. Walk-forward

- WF foloseste numai date anterioare extragerii validate.
- UI valideaza onest pool-ul unic.
- O decizie rescrisa in timpul rularii (Re-Bench terminat, tinta schimbata)
  inseamna pasi scorati de doi scoreri: WF nu mai salveaza cache-ul
  (`meta["decision_changed"]`), iar UI-ul si raportul o spun.
- Inaintea fiecarui joc, WF-ul compara decizia de acum cu metoda din auditul
  rezultatului (`_decision_moved_since_generation`): daca alta metoda ar scora
  pasii, jocul e sarit (`retro_meta[...]["decision_moved"]`), iar panoul si
  raportul spun ca decizia s-a schimbat dupa generare. Dupa rulare, aceeasi
  verificare marcheaza `decision_changed`. Un rezultat vechi fara metoda in
  audit ruleaza ca inainte.
- `hits` = maximul pe un singur bilet.
- `hits_union` = intersectia pool-ului cu extragerea (la 5/40, cu toate cele
  6 numere extrase; biletul ramane de 5).
- Joker: `joker_hit` = numarul din urna 2 de pe bilete a iesit la acea extragere
  (`None` = alt joc sau cache vechi). Sumarul WF il afiseaza fata de aleator 5%.
- `wheel_coverage=None` inseamna necunoscut, nu 100%.
- `ticket_context` (nume serializat pastrat pentru compatibilitate) = pool-ul
  pasului, auditul (`timesfm_predictions`, `consecutive_limit`,
  `restrict_base`), numarul Joker si extragerea tinta; acelasi obiect pe toate
  intrarile unei extrageri. None = intrare dintr-un cache scris inainte de
  camp; {} = context indisponibil la pas. Un cache, complet sau partial, cu
  pasi fara context nu mai e servit direct: pasii aceia se refac pe calea
  normala (`skip_indices` = pasii cu context), iar intrarile vechi raman prin
  reuniunea `_merge_partial_coverage` pana la refacere. Prima validare dupa
  actualizare reface deci pasii vechi, in bugetul WF.
- Adancimea UI este 30% din istoric.
- Bugetul implicit este 90 minute si permite rezultat partial; la urmatoarea
  rulare pasii deja validati din cache-ul partial sunt sariti (`skip_indices`),
  deci acoperirea creste in loc sa se refaca de la zero.
- O extragere noua schimba amprenta istoricului din cheie. Pasii fara stare
  vad numai extragerile dinaintea zilei tintei, deci cand istoricul nou doar
  adauga randuri la coada celui vechi, pasii cache-ului anterior al ACELEIASI
  chei (joc, pool, adancime, decizie, setari; difera numai amprenta) raman
  valabili: `_previous_history_steps` ii refoloseste, iar rularea calculeaza
  numai pasii lipsa (`meta["reused_previous_history"]`). Conditii: istoricul
  intern al backtester-ului (sortat, fara randurile invalide) incepe exact cu
  cel vechi (extrageri, date, cutoff-uri, amprenta), iar data tinta a fiecarui
  pas refolosit coincide. O corectura in trecut, ori o extragere veche adaugata
  la coada CSV-ului si mutata de sortare in interior, reface tot.
  Amprenta include lungimea, deci `meta["history_rows"]` e singura lungime
  incercata; un cache scris fara camp se cauta pe ultimele 60. Amprenta
  fisierului de decizie se ia inaintea semnaturii, ca o rescriere din timpul
  cautarii sa marcheze `decision_changed`. Rezultatul refolosit e identic cu
  o rulare completa (`test_wf_incremental.py`). Fara bump: cheia si structura
  raman.
- O validare partiala are de regula cele mai noi extrageri (pasii merg
  recent→vechi). Cand tocmai cea mai noua lipseste (pas refolosit fara pasul
  nou, pas recent crapat), `meta["newest_missing"]` o marcheaza, iar panoul si
  raportul spun „lipsesc cele mai noi”, nu „cele mai recente”.
- `cache_only=True` numai citeste cache-ul exact (complet sau partial), fara
  pas calculat si fara scriere; pasii refolosibili nu se arata acolo, fiindca
  le lipsesc tocmai extragerile cele mai noi. Rezultatul reafisat la pornire
  isi incarca astfel validarea (`_load_cached_walk_forward`), numai daca
  decizia de acum alege aceeasi metoda (si la Joker aceeasi Urna 2) ca auditul
  rezultatului (`_result_scorers_match_decision`): cheia WF citeste decizia
  curenta, iar dupa un Re-Bench sau o schimbare a tintei ar valida alta
  metoda. Altfel, „📜 Istoric hits” ramane gol pana la generarea urmatoare.
- Ordinea jocurilor este Joker, 5/40, 6/49.
- Paralelizarea foloseste aproximativ 75% din nuclee, cu BLAS single-thread per
  proces.

Cache-ul WF sta in `D:\_BUILD\_LOTO\.wf_cache`, in afara OneDrive; override-ul
este `LOTO_WF_CACHE_DIR`. `ACTUALIZARI.bat` migreaza idempotent fisierele legacy
`bench_results/walk_forward_*.pkl`, fara sa suprascrie o destinatie existenta.
Cheia include istoricul complet, lookback, scorer, ensemble, tinta, wheel,
hash-ul designului, limita de consecutive (numai activa) si, pentru Joker,
decizia Urnei 2. Semnatura wheel-ului cu buget poarta `bf1` cu hash-ul
designului cand bugetul ia coverul complet si `bc1` peste 64 de bilete
(cautarea exacta), urmat de `bd<amprenta>` cand exista un design cu buget
precalculat pentru acel buget (amprenta sectiunii din
`covering_designs/budget/H_v_pick_g.txt`, §7; fara design cheia se opreste la
`bc1`), si `sa1` la 1..64 de bilete (recoacerea pe sansa exacta, §7).
Din 2026-10-20, `lr<amprenta>` dupa `bc1`/`sa1`, numai cand plafonul e egal cu
marimea unei scheme LR pe acest pool de cel mult 19 numere
(`lr_scheme_signature`, §7; 17-19 numai la 5/40, din 2026-10-22); unde schema nu se certifica (Cod 59 la 112, Cod 49
la 15), cheia se schimba o data fara schimbare de bilete. `lg1` a devenit `lg2`:
coverul complet al garantiei mai mici e completat pana la plafon.
Din 2026-10-16: `rc<amprenta>` pe `lajolla` si `bf1` cand geometria are cover
rafinat; `lg1:<amprenta>` (din 2026-10-20 `lg2:`) la garantia egala cu biletul cu plafon (dupa
`bc1`/`sa1`), cu semnaturile wheel-urilor garantiilor 3..g-1 pe care le poate
livra; pe ramura lotto, `rl<amprenta>` cand exista designul rafinat (la orice
plafon) si `lc1:<amprenta>` cu semnatura wheel-ului clasic la acelasi numar de
bilete (plafonul care taie designul, altfel marimea designului,
`designs.lotto_design_size`). Asa, o schimbare intr-un fisier C, R sau H pe care o ramura il
poate adopta invalideaza exact cheile ei. La La Jolla si union34 (fara plafon) semnatura poarta `tg1`, regula la
egalitate de bilete.
Designul semnat e al pool-ului rotit efectiv (`_effective_pool_size`): un
interval restrans mai ingust decat pool-ul, dar cel putin cat un bilet, il
taie.

## 9. Cache si invalidare

| Strat | Versiune | Bump obligatoriu cand |
|---|---:|---|
| benchmark fold | `v23` | se schimba output-ul scorerului, `FoldResult`, validarea sau denominatoarele |
| walk-forward | `v31` | se schimba pool-ul, wheel-ul, structura flat sau semantica hiturilor |
| worker pipeline | `v23` | se schimba rezultatul serializat al pipeline-ului |

⚠️ Worker pipeline e INERT azi: UI-ul trimite `use_cache: False` la fiecare job
(`app_nicegui._build_config_json`), deci stratul nu se atinge in productie.
Randul ramane ca sa se stie ce s-ar bumpa daca se reactiveaza. v6: fiecare
rezultat de joc poarta `country`, `game_id`, `bench_key`, `geometry`; cheia
unui job cu jocuri din alte tari include si fisierul de decizie al tarii.
Wheel-ul din cheie e al pool-ului jucat (`_effective_pool_size`, ca la WF):
o baza restransa mai ingusta decat pool-ul schimba designul semnat.

Un bump WF schimba numele fisierului, dar nu sterge cache-urile vechi. Foloseste
API-urile de inventariere/curatare, nu stergeri recursive oarbe.

Un bump de bench NU mai poate trece neobservat pe langa decizie: semnatura din
`_meta.engine_signature` (versiunea cache-ului + hash-ul registry-ului de metode)
se stampileaza la fiecare bench, iar `freshness.check_freshness` o compara
INAINTE de datele CSV. Cu CSV-urile neatinse dar alt motor, raspunsul e
`stale` / `full_rebench`, nu `fresh` / `use_cache` ca inainte.

Pentru payload-urile vechi, semnaturile `_restrict_base_sig` si
`_consecutive_sig` din `walk_forward_adapter` separa rezultatele cu
restrictii active. Configuratia noua de UI foloseste o semnatura de job
care include telemetria bench si parametrii pastrati de generare.
Cache-urile walk-forward pastreaza optiunile jobului salvat.

## 10. Mediu si rulare

Interfata, workerul si Re-Bench accepta exclusiv Python 3.15.x stabil,
inclusiv la pornire directa. `runtime_version.py` verifica seria inainte de
importurile de dependinte, iar verificatoarele de mediu folosesc aceeasi regula.
`loto_enterprise/core/cache_io.py` pastreaza formatul cache-urilor Zstandard si
citirea fisierelor pickle necomprimate.

Instalarea canonica este:

1. `ACTUALIZARI.bat` - instaleaza/actualizeaza Git for Windows prin winget,
   sincronizeaza `main` din copia temporara, instaleaza/actualizeaza Python
   3.15 stabil, recreeaza venv-ul daca versiunea difera si instaleaza
   `requirements_base.txt`; dupa `update_csv.py` ruleaza `update_externe.py`
   (in acelasi log, inainte de auto-commit-ul `_ISTORIC`): cate o sursa per joc
   strain din registru (sursele in `_ISTORIC/externe/README.md`), timeout 15 s,
   verifica extragerile deja stocate din ultimele 60 de zile si, la orice
   nepotrivire sau rand invalid, nu scrie nimic pentru jocul acela; adauga numai
   extragerile mai noi, atomic, LF; iese mereu cu 0. START_8000 nu il ruleaza;
   dupa curatarea cache-ului WF ruleaza `cleanup_residual.py` (pasul [2d/4]):
   sterge numai o lista explicita de artefacte pe care codul nu le mai citeste
   (venv-uri/cache-uri vechi GPU/numba, `disabled_methods.json`, backup-uri
   `*.backup_overnight`/`*.pre_autopilot`/`best_methods.json.pre_*`, copii ramase
   ale modulelor sterse, `__pycache__`, loguri vechi din radacina cand runtime-ul
   e mutat, WF legacy deja migrat, foldurile bench de alte versiuni prin
   `purge_stale_fold_cache`); sare orice fisier urmarit de git, iar fara git
   sare si fisierele care ar putea fi urmarite; `--dry-run` doar listeaza; iese
   mereu cu 0;
2. `START_8000.bat` - sincronizeaza `main` din copia temporara daca e in urma, verifica mediul, curata procese vechi,
   porneste worker-ul si UI-ul.

`requirements_snapshot.txt` este arhiva si nu se instaleaza. Stack-ul este CPU;
nu adauga Torch, CUDA, TimesFM, NeuralForecast sau Streamlit.

Auditul din 2026-09-01 a eliminat dependenta de shim-ul Chocolatey ramas spre
`C:\Python314\python.exe`. Pentru tinta curenta, `ACTUALIZARI.bat` detecteaza
executabilul real Python 3.15 chiar daca launcherul `py` lipseste si alege cel
mai nou patch stabil dintre candidatii instalati. Verificarea canonica este:

```powershell
py -3.15 --version
D:\_BUILD\_LOTO\.venv\Scripts\python.exe --version
D:\_BUILD\_LOTO\.venv\Scripts\python.exe -m pip check
```

Stilul de cod e uniformizat cu `ruff format` (config in `pyproject.toml`,
`line-length = 88`); nu e instalat in venv-ul de productie, ruleaza separat,
doar la nevoie: `ruff format .`.

## 11. Verificare obligatorie

### Pentru orice schimbare

```powershell
D:\_BUILD\_LOTO\.venv\Scripts\python.exe -m py_compile <fisiere_modificate>
D:\_BUILD\_LOTO\.venv\Scripts\python.exe -m pytest -q
git diff --check
```

### Pentru UI

Porneste pe un port liber, asteapta importurile si verifica HTTP 200 plus fluxul
submit -> worker -> rezultat. Nu considera simplul import suficient.

### Pentru engine/scoring

- compara pool-ul si variantele cu un baseline inainte/dupa;
- verifica auditul pentru fallback, scorer activ si membri eliminati;
- testeaza scor gol, plat, NaN si inf;
- confirma aceeasi selectie in bench si productie.

### Pentru wheeling

- ruleaza `test_wheeling.py` si `test_covering_designs.py`;
- valideaza toate fisierele din `covering_designs/` la 100%;
- verifica geometria cu si fara `max_variants`;
- compara acoperirea inainte de numarul de bilete.

### Pentru benchmark

- confirma prezenta `random` si `frequency`;
- confirma cele patru jocuri, inclusiv `joker_urna2`;
- verifica `n_eval`, coloana tintei si metodele failed;
- nu actualiza `best_methods.json` dintr-un run partial;
- dupa un Re-Bench complet, inspecteaza `low_confidence`, mismatch-urile de
  coloana si ensemble-ul activ.

## 12. Roadmap

### P0 - restaurare operationala

- [x] Instaleaza Python 3.14.7 si recreeaza venv-ul CPU din requirements.
- [x] Ruleaza `pip check` si `verify_imports.py`: toate modulele sunt verzi.
- [x] Intareste `ACTUALIZARI.bat`: detector fara `py`, semnatura installer,
  erori fatale la pip/import si snapshot extern arhivei versionate.
- [x] Porneste UI + worker si executa un job E2E pe fiecare tip de joc (verificat 2026-11-01, runtime izolat, Python 3.14.10: UI HTTP 200 pe port liber; 3 joburi pipeline câte unul per joc RO, toate COMPLETED cu payload decodat via `decode_queue_result` — 6/49 pool 16 → 152 variante, 5/40 pool 19 → 930, Joker pool 15 → 294, toate acoperire 100.0%; raport salvat în scratchpad-ul sesiunii, `e2e_p0_2026-11-01.json`).

Criteriu de iesire: Python 3.15 si venv functionale, toate importurile obligatorii
verzi, pytest verde, UI HTTP 200 si payload worker decodat corect.

### P0 - recalibrare dupa Urna 2 top-1

- [x] Ruleaza Re-Bench pe toate cele 56 metode curate si cele patru jocuri.
- [x] Genereaza 448 folduri Urna 2 (real + shuffled), `rate_1plus_k1` si decizia
  `joker_urna2.k1`.
- [x] Verifica daca vreo metoda depaseste random 5% prin poarta de consistenta si
  Wilson; pastreaza `low_confidence` daca dovada nu exista.
- [x] Revizuieste `folds.csv`, `report.json` si `best_methods.json` impreuna,
  apoi comite numai output-urile complete care trebuie versionate.

Rezultat 2026-09-01: la acel Re-Bench, Urna 2 avea doua metode calificate în
decizia robustă, `649_decade_hot` si `ml_knn_5`, cu `low_confidence=false`.
Metodele plate pe geometria single-pick rămân `failed` si excluse, nu sunt
transformate artificial în ranking prin tie-break. De la introducerea
`ENSEMBLE_MAX_METHODS = 1` (vezi §5, „productia foloseste doar castigatorul
unic"), productia Urnei 2 foloseste — la fel ca toate jocurile — un singur
castigator validat direct, nu un blend cu doi membri.

Criteriu de iesire: toate cele patru jocuri au folduri curente, nicio metoda cu
scor inutilizabil nu intra in decizie, iar productia consuma exact decizia afisata.

### P1 - selectie Urna 2 si paritate bench/productie

- [x] Adauga `per_game.joker_urna2` dupa test extern si pre-screening oficial pe
  toate cele 111 metode; pastreaza numai semnale peste baseline si distincte.
- [x] Automatizeaza testul care ruleaza fiecare metoda activa pe toate geometriile
  si compara acceptarea benchmarkului cu acceptarea engine-ului
  (`test_bench_production_parity.py`, 2026-11-01: 53 metode active × 4 jocuri × 3 prefixe
  × toate pool-urile bench — aceleași scoruri, aceeași acceptare
  `has_usable_score_variance`, aceeași mulțime top-K ca `select_pool_from_scores` cu
  blacklist gol și max_consecutive_run=0; zero diferențe).
- [x] Raporteaza separat metodele incomplete (fereastra lipsa) si dependente de
  tie-break in decizie; raman de raportat unavailable, plate si corelate.
- [x] Adauga un test de regresie pentru fallback-ul top-1 fara coloana
  `rate_1plus_k1` (`test_bench_production_parity.py::test_urna2_top1_without_rate_1plus_k1_column_falls_back_to_frequency`,
  2026-11-01: fără coloana, Urna 2 k1 cade pe `frequency` cu low_confidence și
  rate_col_mismatch semnalizat).

Criteriu de iesire: zero diferente de acceptare bench/productie si curation
Urna 2 explicabila, reversibila si reproductibila. Comparatia top-K
bench/productie se face cu limita de consecutive oprita: pornita, pool-ul jucat
difera de top-K prin constructie (§6).

### P1 - acoperire si cost

- [x] Pastreaza manifest pentru designuri (2026-11-01: `covering_designs/MANIFEST.json`,
  277 fișiere — 55 C + 99 L + 6 H + 12 R + 66 RL + 6 X + 33 LR — cu geometrie, sha256,
  bilete și acoperire; 232 covere complete toate la 1.0. Generat de
  `scripts/analysis/gen_design_manifest.py`; `test_design_manifest.py` verifică
  că fiecare fișier e listat și hash-urile sunt proaspete, deci manifestul nu
  poate rămâne în urmă. Auditul exhaustiv 2026-11-01 a re-verificat toate cele
  670 de intrări (inclusiv RL, după repararea regexului) cu abatere 0 față de
  numărătoarea combinatorială).
- [x] Compara La Jolla, ILP si greedy pe aceeasi geometrie prin
  `(coverage, ticket_count, runtime)` (2026-11-01:
  `scripts/analysis/wheel_methods_comparison_2026-11-01.{json,md}` — 19 geometrii
  × cap 0/64: fără plafon La Jolla câștigă peste tot la 100% cu cele mai puține
  bilete (ex. pool 16 g4 pick 6: 152 vs 198 ILP/greedy; ILP ~15 s vs 0,04 s);
  cu plafon 64 greedy acoperă mai mult — de aceea producția cu buget folosește
  hitcover/buget, nu trunchierea designului).
- [x] Cauta designuri cu mai putine bilete numai offline; promoveaza un fisier
  doar dupa validare exhaustiva la 100% (regulă în vigoare: test_covering_designs.py
  + test_lotto_design_and_penalty.py validează C/L la 100% în fiecare rulare;
  auditul exhaustiv 2026-11-01 a enumerat toate extragerile pentru toate cele
  670 de intrări, abatere maximă 0; manifestul păstrează hash-urile).
- [x] Adauga teste explicite pentru bugete imposibile si raportarea acoperirii
  partiale (`test_budget_edge_cases.py`, 2026-11-01: 10 teste — clamp 99.99,
  wheel gol → 0.0, guarantee>pick ValueError, condition<guarantee ValueError,
  buget 1/10 pe pool 16 raportează acoperire parțială reală, cap negativ = fără
  plafon, pool==pick sistem complet).

Criteriu de iesire: nicio regresie de acoperire, costul scade numai cu dovada
reproductibila, iar UI nu confunda pool-hit cu ticket-hit.

### P2 - reproductibilitate si operare

- [ ] Adauga CI Windows pe Python 3.15 cu pytest si smoke test NiceGUI.
- [x] Muta cache-ul WF in `D:\_BUILD\_LOTO` si adauga override prin env,
  cu migrare si inventariere a cache-urilor vechi.
- [ ] Adauga o comanda unica de diagnostic pentru versiuni, metode, curare,
  cache-uri, designuri si dependinte.
- [ ] Masoara timpii pe etape inainte de orice optimizare de performanta.

Criteriu de iesire: un checkout curat se instaleaza si se verifica automat, iar
OneDrive nu mai este pe traseul cache-ului greu.

### P2 - modularizare

- [ ] Extrage din `app_nicegui.py` serviciile de benchmark, WF, raport si mail.
- [ ] Extrage din `loto_engine.py` orchestration, scoring si wheeling adapters.
- [ ] Pastreaza contractele publice si adauga teste de caracterizare inaintea
  fiecarei extrageri.

Criteriu de iesire: module cu responsabilitate clara, fara schimbarea output-ului
pipeline-ului sau a contractului UI-worker.

### P3 - cercetare statistica

- [ ] Evalueaza metode noi numai prin protocol predefinit, ferestre externe si
  baseline hipergeometric.
- [ ] Raporteaza intervale de incredere, stabilitate intre perioade si cost CPU.
- [ ] Respinge metodele care castiga doar prin tie-break, leakage, selectie dupa
  rezultat sau multiple testing necontrolat.
- [ ] Nu promova filtre de paritate, decade, sume ori `numere datorate` fara
  dovada externa repetabila.
- [ ] Test preinregistrat pe extrageri viitoare, pornit 2026-09-27:
  `dmd_forecast`, 6/49, pool 6 si 12, 3+, SPRT (`scripts/analysis/forward_test/`,
  protocolul in `PREREGISTRATION.md`). Regula e copia inghetata `frozen_dmd.py`,
  cu hash-ul in `preregistration_2026-09-27.json`; se evalueaza numai extragerile
  cu data dupa 2026-09-27. `test_forward_test.py` cade daca regula sau istoricul
  de dinaintea inregistrarii se schimba; parametrii deciziei sunt fixati si in
  test. Caracteristicile de operare sunt calculate exact, PE FIECARE POOL
  (`sprt_operating.py`): fara avantaj real, jumatate din rulari resping un pool
  in ~2 ani; cu avantajul afirmat real, jumatate confirma un pool abia in 6-7
  ani, iar plafonul de 1.000 de extrageri coboara puterea la 70-76%. Verdictul
  pe metoda (confirmata daca un pool confirma) are alte cifre. Testul nu atinge productia. Pana la
  decizie, metoda nu are avantaj demonstrat si nu se promoveaza. Amendamentele
  (numai inainte de prima extragere evaluata) sunt in `PREREGISTRATION.md`.
  Replicarea preinregistrata pe Germania, Canada, Polonia si Spania (21.821 de
  extrageri nevazute, `external_replication.md`): niciun avantaj, pool 6 1,96%
  fata de 1,86% aleator (p = 0,16), pool 12 14,49% fata de 14,80% (p = 0,90).
- [x] Experiment preinregistrat 2026-10-02 pentru mai multe hituri IN POOL
  (`scripts/analysis/pool_hit_experiment/`): selector meta pe ferestre
  anterioare, Borda pe toate cele 47 de metode de productie, metoda castigatoare
  pe dezvoltare (primele 70% romanesti), Borda pe top-5 recent. Test pe
  Austria/Belgia/Ungaria (6/45), Cehia/Slovacia/Bulgaria (6/49) si ultimele 30%
  romanesti; 32 de teste binomiale exacte, Holm alpha 0,05. Niciun candidat nu
  supravietuieste (cel mai mic p Holm 0,56). Nimic promovat.
  `test_pool_hit_experiment.py` fixeaza amprentele datelor si parametrii.
  Erata 2026-10-07: randul 5/40 din 24-10-2024, corectat in `_ISTORIC`, e
  refacut in memorie din `ERRATA`, deci amprentele raman valide; pe datele
  corectate verdictul ramane acelasi (`RESULTS_2026-10-02.md`).
- [x] Ecran predictiv 2026-10-05 (`scripts/analysis/prediction_screen_2026-10-05.py`):
  491 de scoreri, 6.355 de teste, nul sintetic iid cu reluarea cautarii,
  confirmare pe 30% romanesti si replicare externa. Nimic promovat (§2).
  Geometria biletelor (`ticket_geometry_2026-10-05.py`) a dat variantele
  dispersate, optiune in „Bilet complet” pana la 2026-10-10 (§6).
- [x] Ecran 2026-10-10 (`scripts/analysis/method_screen_2026-10-10.py`): 1.002
  metode noi fata de liderul fiecarei celule a clasamentului, McNemar si
  binomial cu Holm, replicare externa. Nimic promovat (§2).
- [ ] Test preinregistrat pe extrageri viitoare, pornit 2026-10-11:
  `ens_win100+winall+ewma0.01`, Joker Urna 1, pool 8, 3+, SPRT
  (`scripts/analysis/forward_test_joker/`, protocolul in `PREREGISTRATION.md`,
  regula inghetata `frozen_ens.py` cu hash in `preregistration_2026-10-11.json`;
  se evalueaza numai extragerile cu data dupa 2026-10-11). Nu atinge productia;
  pana la decizie metoda nu are avantaj demonstrat si nu se promoveaza (§2).
- [x] Ecran 2026-10-09 (`scripts/analysis/hit_screen_2026-10-09.py`): bateria
  de aleatorism pe 14 serii, puterea unui dezechilibru de bile, semnale intre
  jocuri, „urmareste liderul”, era curenta si plafonul retrospectiv. Nimic
  promovat (§2). Ramas deschis: Joker Urna 1, `frequency` la k16 4+, numai pe
  extrageri viitoare.

Criteriu de iesire: orice schimbare de metoda vine cu experiment reproductibil si
nu este descrisa drept garantie de castig.

## 13. Definitia de gata

O schimbare este gata numai cand:

1. contractele de date, ranking si queue raman coerente;
2. cache-urile relevante au fost invalidate;
3. testele specifice trec pe Python 3.15 si suita completa nu are regresii fata de baza;
4. UI si worker au fost verificate cand schimbarea le atinge;
5. acoperirea a fost recalculata cand se schimba biletele;
6. documentatia descrie starea curenta, nu istoricul incidentului;
7. commitul contine numai fisierele intentionate;
8. `main` si `origin/main` sunt sincronizate.
