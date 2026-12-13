# Mai multe extrageri cu 4+ pe o variantă LR la același cost

13 decembrie 2026 · Comparație cu versiunea `8a299f5` · Date până la 6 decembrie 2026

**În cele zece configurații schimbate, 4+ a trecut de la 670 la 777 de cazuri pe ultima parte a arhivei.** Opt configurații au avut mai multe reușite, două au avut mai puține. La 5+ totalul a coborât de la 15 la 14. Varianta cea mai bună se evaluează separat la fiecare extragere.

## Ce se schimbă în Auto

După alegerea obișnuită a recomandării pentru suma introdusă, generatorul verifică dacă poate folosi zonele libere de pe aceleași bilete. Repartizează același număr de variante în mai multe coduri oficiale întregi. Păstrează prețul inclusiv taxele și refuză dublurile. La Joker, fiecare zonă primește o bilă diferită din Urna 2, începând cu zonele cele mai mari.

**La 107,61 lei recomandările rămân aceleași** pentru toate cele trei jocuri. La 6/49 încape doar Codul 48. La 5/40, două zone cu Codul 15 ar mări șansa de 4+ față de Codul 16, dar ar reduce acoperirea la 5+. La Joker, codurile 34 și 35 ocupă deja ambele zone ale biletului. Modul manual păstrează codul selectat.

### Șansa de a avea cel puțin patru numere pe aceeași variantă

Probabilitățile sunt calculate pe extrageri uniforme, cu toate suprapunerile dintre zone. Prima sumă din fiecare interval este și prețul plătit în ambele versiuni. Intervalele se referă la obiectivul 4+ și la catalogul verificat. Sunt rezultate ale comparației, nu recomandări de cheltuieli.

| Joc | Suma introdusă (lei) | Coduri vechi → noi | Variante | Pool vechi → nou | Șansă 4+ veche → nouă |
|---|---:|---|---:|---:|---:|
| 6/49 | 528,50–624,49 | 56 → 57, 57, 57 | 66 | 11 → 24 | 1,78784% → 5,21198% |
| 6/49 | 1.952,50–4.650,50 | 58, 59 → 56, 56, 59 | 244 | 24 → 24 | 9,83786% → 10,45516% |
| 5/40 | 865,50–895,49 | 27 → 17, 17, 26 | 173 | 13 → 24 | 7,48832% → 8,67658% |
| 5/40 | 1.320,50–1.365,49 | 16, 35 → 25, 25, 25, 25 | 264 | 23 → 24 | 12,11240% → 14,42942% |
| 5/40 | 1.430,50–1.455,50 | 26, 27 → 17, 17, 26, 26 | 286 | 24 → 24 | 12,96484% → 13,68343% |
| 5/40 | 1.635,50–1.680,49 | 36 → 15, 15, 25, 35 | 327 | 15 → 24 | 12,75486% → 15,65535% |
| 5/40 | 1.680,50–1.688,00 | 15, 36 → 16, 16, 18, 35 | 336 | 22 → 24 | 13,25455% → 15,26146% |
| 5/40 | 2.260,50–2.305,49 | 15, 38 → 26, 26, 26, 26 | 452 | 23 → 24 | 16,52624% → 20,01438% |
| Joker | 407,00–420,49 | 14, 24, 35 → 15, 15, 34, 45 | 58 | 24 → 24 | 0,86187% → 0,89388% |
| Joker | 897,00–903,99 | 12, 45, 45 → 13, 14, 15, 24 | 128 | 24 → 24 | 1,72563% → 1,86845% |

**Garanția pentru un număr fix de potriviri în pool se poate schimba.** La 6/49, Codul 56 transferă toate cele 330 de combinații de patru numere din 11 pe o variantă. Cu trei zone de Cod 57, dacă exact patru numere din 24 sunt extrase, 990 din cele 10.626 de combinații se regăsesc pe o variantă. Pool-ul mai larg prinde mai des patru sau mai multe numere. În total, portofoliul nou acoperă 728.834 din 13.983.816 extrageri la 4+, față de 250.008. La 5+ numărătoarea crește de la 15.510 la 17.094. La 6/6 rămân exact 66.

## Verificarea istorică

Metodele sunt alese prin Re-Bench înainte de începutul ferestrei de test. Am păstrat selecția dinamică la antrenare, metoda fixă în test, baza completă, direcția normală și întregul trecut disponibil. Pentru fiecare zi am refăcut scorurile numai pe zilele anterioare. Ambele versiuni au evaluat aceleași extrageri, inclusiv tragerile multiple dintr-o zi, fără abandonuri sau folosirea rezervei. Comparația izolează regula de alcătuire a biletului de alegerea automată a bifelor. Metoda câștigătoare din Re-Bench poate diferi între portofolii.

- **Arhiva integrală** folosește ultimele 30% dintre extrageri ca test. La 6/49 sunt 786 începând cu 07.04.2019, la 5/40 sunt 750 începând cu 11.08.2019, iar la Joker sunt 664 începând cu 30.08.2020.
- **Fereastra recentă** reia antrenarea pe primele 420 dintre ultimele 600 de extrageri ale fiecărui joc și testează următoarele 180, din 27.03.2025 până la 06.12.2026. Perioadele se suprapun.

| Joc | Cost (lei) | 4+ în pool, arhivă | 3+ pe variantă, arhivă | 4+ pe variantă, arhivă | 5+ pe variantă, arhivă | 4+ pe variantă, recent |
|---|---:|---:|---:|---:|---:|---:|
| 6/49 | 528,50 | 11 → 244 | 97 → 269 | 11 → 44 | 1 → 1 | 4 → 4 |
| 6/49 | 1.952,50 | 233 → 244 | 306 → 326 | 70 → 84 | 1 → 2 | 18 → 19 |
| 5/40 | 865,50 | 59 → 426 | 241 → 301 | 59 → 64 | 1 → 0 | 13 → 14 |
| 5/40 | 1.320,50 | 375 → 426 | 367 → 430 | 83 → 96 | 2 → 3 | 24 → 21 |
| 5/40 | 1.430,50 | 426 → 406 | 393 → 404 | 93 → 100 | 4 → 1 | 24 → 30 |
| 5/40 | 1.635,50 | 87 → 426 | 306 → 442 | 87 → 102 | 3 → 1 | 24 → 31 |
| 5/40 | 1.680,50 | 343 → 426 | 342 → 451 | 117 → 110 | 2 → 2 | 26 → 23 |
| 5/40 | 2.260,50 | 375 → 406 | 393 → 477 | 128 → 152 | 1 → 4 | 35 → 35 |
| Joker | 407,00 | 150 → 150 | 116 → 147 | 7 → 5 | 0 → 0 | 0 → 0 |
| Joker | 897,00 | 177 → 177 | 177 → 248 | 15 → 20 | 0 → 0 | 3 → 5 |
| **Total** | | **2.236 → 3.331** | **2.738 → 3.495** | **670 → 777** | **15 → 14** | **171 → 182** |

Fiecare caz reprezintă o pereche configurație–extragere. Aceeași extragere poate apărea la mai multe prețuri. În cele 7.400 de evaluări pe arhivă, cazurile cu cel puțin un premiu au crescut de la 1.370 la 1.729, iar numărul total de variante premiate a scăzut de la 9.665 la 9.245. La 6/49 nu a existat niciun 6/6 în test. În cele 1.800 de evaluări recente, 5+ a trecut de la 3 la 5, iar variantele premiate de la 2.315 la 2.309. Rezultatele istorice sunt descriptive. Ele nu garantează un premiu viitor sau o creștere a câștigului în bani.

## Cum se verifică

Generatorul compară partițiile în coduri întregi care ocupă mai multe zone, la același preț și același număr de variante. O poziție poate aparține la cel mult două zone în această căutare. O permutare comună a pozițiilor, urmată de ordonarea crescătoare în fiecare zonă, schimbă suprapunerile dintre variante. Căutarea este deterministă și nu pretinde un optim global.

Motorul numără reuniunea rezultatelor pentru fiecare prag, de la 3 până la mărimea variantei. La 5/40 verifică toate cele șase numere extrase pe o variantă de cinci. Pentru Joker testează separat orice premiu și exact două numere cu Joker pe aceeași variantă. Doar o creștere strictă a obiectivului fără scăderea celorlalte probabilități totale permite înlocuirea. La selecție nu se folosesc rezultatele testelor istorice.

[Scriptul de verificare](lr_same_cost_hits_2026_12_13.py) desfășoară codurile și intersectează direct variantele cu fiecare submulțime posibilă din pool. În fișierul rezultat, `by_size[h][j]` numără submulțimile de mărime `h` pentru care cea mai bună variantă are exact `j` potriviri. Fiecare submulțime are `C(N − K, d − h)` completări prin numere din afara pool-ului de mărime `K`, pentru `d` bile extrase din `N` numere. Compararea verifică prețurile, variantele, amprentele istoricului, datele și limitele de antrenare.

Pentru reproducere, folosește două copii izolate ale proiectului cu aceleași CSV-uri, una din `8a299f5` în `before` și una actualizată în `after`. Din directorul lor comun, pe Python 3.15 cu dependențele proiectului, rulează în PowerShell

```powershell
$script = (Resolve-Path .\after\scripts\analysis\lr_same_cost_hits_2026_12_13.py).Path
foreach ($version in 'before', 'after') {
    Push-Location $version
    try {
        $env:LOTO_RUNTIME_DIR = Join-Path $PWD 'audit_runtime'
        $env:LOTO_WF_CACHE_DIR = Join-Path $env:LOTO_RUNTIME_DIR 'wf'
        python $script | Set-Content -Encoding utf8 archive.jsonl
        python $script --window 600 | Set-Content -Encoding utf8 recent.jsonl
    } finally {
        Pop-Location
    }
}
python $script --compare .\before\archive.jsonl .\after\archive.jsonl
python $script --compare .\before\recent.jsonl .\after\recent.jsonl
```
