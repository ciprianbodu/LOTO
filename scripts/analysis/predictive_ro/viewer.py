"""Write a self-contained Romanian viewer for the two predictive trial exports."""

import csv
import json
from pathlib import Path


def _read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        keys = ("joc model extrageri p_holm " + fields).split()
        if missing := set(keys).difference(reader.fieldnames or []):
            raise ValueError(f"{path.name} · câmpuri lipsă {sorted(missing)}")
        keys.extend(k for k in ("din", "pana", "test_din") if k in reader.fieldnames)
        rows = [{key: row[key].strip() for key in keys} for row in reader]
    if not rows:
        raise ValueError(f"{path.name} nu conține rezultate.")
    return rows


def build(folder):
    folder = Path(folder)
    data = {
        "ranks": _read(folder / "Clasamente.csv", "top10 asteptat blocuri_pozitive"),
        "tickets": _read(folder / "Bilete.csv", "tarif cod buget_lei cost_lei mod variante hits_4 hits_5 "
                         "prob_4_pct prob_5_pct auto_test_4 auto_test_5 test_4 test_5 n_test eligibil"),
    }
    # Keep CSV values inside the non-executable JSON element, even for HTML end tags.
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    destination = folder / "Rezultate.html"
    destination.write_text(_PAGE.replace("__DATA__", payload), encoding="utf-8", newline="\n")
    return destination


_PAGE = r'''<!doctype html>
<html lang="ro">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>LOTO · Test predictiv</title>
<style>
:root{color-scheme:dark;--panel:#152132;--line:#35475e;--muted:#b3c4db;--ink:#f3f7fc;--mint:#79e3c9;--blue:#97caff;--amber:#ffd29b}
*{box-sizing:border-box}
body{margin:0;background:#0c1421;color:var(--ink);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1180px,94%);margin:28px auto 44px}
h1,h2,p{margin:0}h1{font-size:clamp(1.7rem,4vw,2.4rem);line-height:1.28;letter-spacing:-.03em}
h2{font-size:1.12rem;margin:22px 0 6px}
.brand{font-size:.77rem;letter-spacing:.13em;color:var(--mint);font-weight:750}
p,small,summary{color:var(--muted)}
.status{background:#292720;border:1px solid #695540;border-radius:12px;padding:12px 16px;margin:16px 0;display:flex;gap:6px 16px;flex-wrap:wrap}
.status strong,.negative{color:var(--amber)}
.positive{color:var(--mint)}
.filters{display:grid;grid-template-columns:1.25fr 1fr .8fr 1.4fr auto;gap:10px;align-items:end}
label{display:grid;gap:5px;font-weight:600;color:var(--muted);font-size:.85rem;min-width:0}
button,select{font:inherit;font-weight:600;cursor:pointer;border-radius:8px;min-height:44px}
select{max-width:100%;width:100%;border:1px solid var(--line);padding:7px;color:var(--ink);background:var(--panel)}
.toggle{display:flex;align-items:center;min-height:44px;gap:8px;cursor:pointer}
input{width:20px;height:20px;margin:0;accent-color:var(--mint);cursor:pointer}
:focus-visible{outline:3px solid var(--blue);outline-offset:3px}
#ranks{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr));margin:12px 0 20px}
article,.panel,details{background:var(--panel);border:1px solid var(--line);border-radius:14px}
article{padding:14px 16px}
article header,.tabs,.head{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px 8px}
article strong{color:var(--blue)}article b{font-size:1.45rem}
article div{display:flex;align-items:baseline;gap:10px;margin:3px 0}
small{font-size:.84rem;display:block}
.tabs{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:4px;margin-top:12px}
button{color:var(--muted);background:transparent;border:0;padding:7px 12px;flex:1}
button:hover,summary:hover{color:var(--ink)}
button[aria-pressed=true]{color:#0a202b;background:var(--mint)}
#context{margin:12px 0}
.panel{padding:4px 14px 10px}
table{width:100%;border-spacing:0;border-collapse:separate;table-layout:fixed;text-align:left}
th{font-size:.84rem;font-weight:650;color:var(--muted);background:var(--panel);position:sticky;top:0;z-index:1}
td,th{padding:12px 8px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
th:nth-child(3){width:11%}th:nth-child(4),th:nth-child(5){width:20%}
tr:last-child td{border-bottom:none}tbody tr:hover{background:#1b2b40}
td b{display:block}
.mobile{display:none}
details{margin-top:14px;padding:12px 16px}summary{cursor:pointer;color:var(--blue)}
details p{margin:10px 0 0;max-width:100ch}
@media(max-width:1020px){
  .filters{grid-template-columns:repeat(2,minmax(0,1fr))}
  .toggle{grid-column:1/-1}
}
@media(max-width:870px){
  .panel{background:none;border:none;padding:0}
  table,tbody{display:block}
  thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  tbody{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
  tbody tr{background:var(--panel);display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-content:start;gap:10px;padding:14px;border:1px solid var(--line);border-radius:12px}
  td{display:block;padding:0;border:none;min-width:0}
  td:nth-child(2){text-align:right}
  td:nth-child(3),td:nth-child(6){grid-column:1/-1;display:flex;align-items:baseline;flex-wrap:wrap;gap:4px 8px}
  td:nth-child(4),td:nth-child(5){background:#101b2b;border-radius:8px;padding:9px}
  .mobile{display:block;color:var(--muted);font-size:.8rem}
  td:nth-child(4) .mobile,td:nth-child(5) .mobile{margin-bottom:5px}
}
@media(max-width:620px){
  main{margin-top:16px}tbody{grid-template-columns:1fr}
  .tabs{gap:2px}.tabs button{padding:6px 3px;font-size:.81rem}
  .filters{gap:6px}.filters select{padding-inline:3px;font-size:.82rem}
  #ranks{gap:6px}article{padding:10px 12px}article b{font-size:1.2rem}
  p{font-size:.9rem}
}
@media(max-width:450px){.filters{grid-template-columns:1fr 1fr}.filters label:first-child,.filters label:nth-child(4){grid-column:1/-1}}
@media(max-width:355px){.filters{grid-template-columns:1fr}.tabs button{font-size:.74rem}}
</style>
</head>
<body>
<main>
<div class="brand">LOTO · ROMÂNIA · 24.12.2026</div>
<h1>Test predictiv pe bilete</h1>
<div class="status"><strong id="verdict"></strong><span id="reason"></span></div>
<div class="filters">
<label>Model<select id="model">
<option value="online">Învățare online</option><option value="bayesian">Model bayesian</option>
<option value="ensemble">Ansamblu adaptiv</option><option value="conditional_set_lr">Model probabilistic</option>
<option value="frequency_100">Frecvență istorică</option><option value="random">Aleatoriu</option>
</select></label>
<label>Tarif<select id="tariff"><option value="standard">Standard</option><option value="2026-12-31">31.12.2026 · dublu</option></select></label>
<label>Joc<select id="game"><option value="">Toate jocurile</option><option>6/49</option><option>5/40</option><option>Joker</option></select></label>
<label>Tip de bilet<select id="mode">
<option value="orthogonal">Simple · suprapuneri reduse</option>
<option value="balanced">Simple · echilibrate</option><option value="fix">Schemă redusă</option>
</select></label>
<label class="toggle"><input id="maximum" type="checkbox">Maxim pe joc</label>
</div>
<h2>Primele 10 numere din clasament</h2>
<p>În ultimele 1.000 de zile de extragere, fiecare potrivire din primele zece se numără o dată pe extragere. Scorul este independent de tarif și buget. Nu se însumează pe variante.</p>
<div id="ranks" aria-live="polite"></div>
<div class="head"><h2>Rezultatele biletelor</h2><small id="selection" aria-live="polite"></small></div>
<div class="tabs" role="group" aria-label="Comparație">
<button type="button" data-view="history" aria-pressed="true">Istoric · 1.000 de zile</button>
<button type="button" data-view="test" aria-pressed="false">Test comun cu Auto</button>
<button type="button" data-view="coverage" aria-pressed="false">Acoperire</button>
</div>
<p id="context"></p>
<div class="panel">
<table aria-label="Rezultate la fiecare buget">
<thead><tr id="labels"></tr></thead><tbody id="results"></tbody>
</table>
</div>
<details open><summary>Cum se citesc rezultatele</summary>
<p>Un rezultat 5+ sau 4+ înseamnă că o singură variantă jucată a prins cel puțin cinci, respectiv patru numere principale. Fiecare extragere contează cel mult o dată la fiecare prag pentru același pachet. Un rezultat 5+ intră și la 4+. La Joker contează prima urnă, iar la 5/40 se verifică toate cele șase numere extrase.</p>
<p>Fereastra de 1.000 de zile se încheie la 24.12.2026. Pot exista mai multe extrageri în aceeași zi. Clasamentele pentru ziua respectivă folosesc numai zilele anterioare. O perioadă pozitivă înseamnă că modelul a depășit valoarea așteptată pentru primele zece numere într-un bloc de 200 de zile.</p>
<p>Valoarea p ajustată prin metoda Holm ține seama de numărul de teste. Pragul este 0,05 pentru familia celor 426 de teste. Istoricele fuseseră deja explorate. Modelele de referință nu au o valoare p ajustată. Pentru 5+ la variante simple, testul folosește o limită superioară conservatoare a probabilității. Acoperirea afișată separat descrie pachetul curent.</p>
<p>Codul stabilește bugetul de referință și la variantele simple. Aceleași extrageri se pot regăsi la mai multe bugete. Tarifele sunt analizate separat. La tariful dublu se joacă aceleași variante la ambele trageri. Testarea este retrospectivă. Rezultatele viitoare nu sunt garantate.</p>
</details>
</main>
<script type="application/json" id="dataset">__DATA__</script>
<script>
"use strict";
const id=k=>document.getElementById(k);
const data=JSON.parse(id("dataset").textContent);
const buttons=Array.from(document.querySelectorAll("button[data-view]"));
const order=["6/49","5/40","Joker"];
let view="history";
const num=v=>Number(v.replace(",","."));
const ft=digits=>new Intl.NumberFormat("ro-RO",{maximumFractionDigits:digits});
const whole=ft(0), decimal=ft(2), percent=ft(9);
const cash=new Intl.NumberFormat("ro-RO",{minimumFractionDigits:2,maximumFractionDigits:2});
const money=v=>cash.format(num(v))+" lei";
const prob=v=>v ? percent.format(num(v))+"%" : "—";
const pval=v=>v ? (num(v)<0.0001?"< 0,0001":percent.format(num(v))) : "Reper";
const date=v=>v.split("-").reverse().join(".");
const selected=k=>id(k).selectedOptions[0].textContent;
function el(tag,txt,cls){
 const node=document.createElement(tag);
 if(txt!==undefined) node.textContent=txt;
 if(cls) node.className=cls;
 return node;
}
const qualified=new Set(data.tickets.filter(r=>r.eligibil==="da").map(r=>r.model)).size;
id("verdict").textContent=qualified+(qualified===1?" model eligibil pentru Auto":" modele eligibile pentru Auto");
id("reason").textContent=qualified?"Urmează verificarea pe extrageri viitoare.":"Fără avans confirmat la 5+. Auto își păstrează selecția.";
function ranking(r){
 const box=el("article"), head=el("header"), metrics=el("div");
 head.append(el("strong",r.joc),el("small",whole.format(num(r.extrageri))+" extrageri"));
 metrics.append(el("b",decimal.format(num(r.top10))),el("span","potriviri · "+decimal.format(num(r.asteptat))+" așteptate"));
 box.append(head,metrics,el("small","Perioade pozitive "+r.blocuri_pozitive+"/5 · "+(r.p_holm?"p Holm "+pval(r.p_holm):"Model de referință")));
 if(r.din&&r.pana) box.append(el("small",date(r.din)+" – "+date(r.pana)));
 if(r.p_holm&&num(r.p_holm)<=0.05) box.append(el("small","Pragul Holm este trecut numai pentru clasament. Rezultatul la 5+ pe bilet rămâne neconfirmat.","positive"));
 return box;
}
function cell(label,value,detail,cls){
 const td=el("td");
 if(label) td.append(el("span",label,"mobile"));
 td.append(el("b",value));
 if(detail) td.append(el("small",detail,cls));
 return td;
}
function hit(r,k,title){
 if(view==="history") return cell(title,r["hits_"+k]);
 if(view==="coverage") return cell(title,prob(r["prob_"+k+"_pct"]));
 const a=r["auto_test_"+k],b=r["test_"+k];
 if(!a||!b) return cell(title,"—");
 const d=num(b)-num(a);
 return cell(title,a+" → "+b,d===0?"Egal":(d>0?"+":"")+d,d>0?"positive":"negative");
}
function record(r,titles){
 const tr=el("tr");
 const end=view==="history"?cell(titles[5],pval(r.p_holm)):
   view==="test"?cell(titles[5],r.n_test):cell(titles[5],r.eligibil==="da"?"Da":r.eligibil==="nu"?"Nu":"Reper");
 tr.append(cell("",r.joc,"Cod "+r.cod),cell("",money(r.buget_lei),"Cost "+money(r.cost_lei)),
   cell(titles[2],r.variante),hit(r,5,titles[3]),hit(r,4,titles[4]),end);
 return tr;
}
function render(){
 const game=id("game").value, model=id("model").value;
 const matches=r=>r.model===model && (!game||game===r.joc);
 const sortGame=(a,b)=>order.indexOf(a.joc)-order.indexOf(b.joc);
 const ranks=data.ranks.filter(matches).sort(sortGame);
 id("ranks").replaceChildren(...ranks.map(ranking));
 let rows=data.tickets.filter(r=>matches(r)&&r.tarif===id("tariff").value&&r.mod===id("mode").value);
 if(id("maximum").checked){
   const maxima=new Map();
   for(const r of rows) maxima.set(r.joc,Math.max(maxima.get(r.joc)||0,num(r.buget_lei)));
   rows=rows.filter(r=>num(r.buget_lei)===maxima.get(r.joc));
 }
 rows.sort((a,b)=>sortGame(a,b)||num(a.buget_lei)-num(b.buget_lei)||num(a.cod)-num(b.cod));
 for(const b of buttons)b.setAttribute("aria-pressed",String(view===b.dataset.view));
 const n=rows.length;
 id("selection").textContent=selected("model")+" · "+selected("tariff")+" · "+n+(n===1?" buget":n>=20?" de bugete":" bugete");
 const periods=[...new Map(rows.map(r=>[r.joc,r])).values()].map(r=>r.joc+" · "+r.n_test+(r.test_din?" din "+date(r.test_din):"")).join(" / ");
 const headings={
   history:["5+ pe variantă","4+ pe variantă","p Holm la 5+"],
   test:["5+ Auto → model","4+ Auto → model","Extrageri comune"],
   coverage:["Acoperire 5+","Acoperire 4+","Eligibil pentru Auto"]
 };
 id("context").textContent=!n?"Nu există rezultate pentru această selecție.":
 view==="history"?"Număr de extrageri cu cel puțin o variantă la pragul indicat, în toate cele 1.000 de zile. Comparația cu Auto folosește o fereastră mai scurtă.":
 view==="test"?"Numai ultimele extrageri comune, la același buget. În stânga apare Auto, în dreapta modelul selectat. Până la 24.12.2026 au fost evaluate "+periods+".":
 "Probabilitatea de a atinge pragul cu cel puțin o variantă din pachetul curent la o singură tragere uniformă. Eligibilitatea depinde și de testele statistice și de comparația cu Auto.";
 const titles=["Joc și cod","Buget și cost","Variante",...headings[view]];
 id("labels").replaceChildren(...titles.map(t=>el("th",t)));
 id("results").replaceChildren(...rows.map(r=>record(r,titles)));
}
for(const button of buttons)button.addEventListener("click",()=>{view=button.dataset.view;render()});
for(const k of ["model","tariff","game","mode","maximum"])id(k).addEventListener("change",render);
render();
</script>
</body>
</html>
'''
