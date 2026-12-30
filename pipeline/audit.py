"""Human audit of the automatic verification (no GPU needed).

  python pipeline/audit.py build --data amnesir-v1 --zip images.zip --zip images2.zip \\
         --distractors-zip work/distract/sub2k/distractors.zip --out audit [--n 100] [--seed 0]
  (open audit/index.html in a browser, answer, and press "Export answers")
  python pipeline/audit.py extend --data amnesir-v1 --zip images.zip --zip images2.zip \\
         --distractors-zip work/distract/sub2k/distractors.zip --out audit --n 300 --all-targets
  python pipeline/audit.py score --out audit --answers audit_answers.json

build samples six item types from the release and writes a self-contained annotation page:

  orig      a precise query                     Is everything the query states true of the photo?
  wrong     a false value (usable detail)        Is the claim false for the photo?
  vague     a vague value (usable detail)        Is the claim true of the photo?
  rewrite   omit / para / gist queries           Is everything the query states true of the photo?
                                                 omit: are the removed details gone from the query?
                                                 para: does it say the same as the precise query?
  target    a distractor (original | edited)     Is the claim true of the edited image?
                                                 Apart from that detail, is the scene unchanged and intact?
                                                 Does the precise query still describe the edited image?
  null      a null control (original | edited)   Do both images show the same content?
                                                 Does the precise query describe the edited image?

Every item was accepted by both judges, so the expected answer is fixed per question (key.json). The page shows
neither the judges' probabilities nor the expected answers. Answers are kept in the browser (localStorage) and
exported as JSON. score reports, per item type and question, the share of answers that agree with the judges, with
95% Wilson intervals, and lists the disagreements.
"""
import argparse
import html
import io
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

QUESTIONS = {
    "orig": [("true", "Is everything the query states true of the photo?", "yes")],
    "wrong": [("false", "Is the claim false for the photo (the photo contradicts it)?", "yes")],
    "vague": [("true", "Is the claim true of the photo?", "yes")],
    "omit": [("true", "Is everything the query states true of the photo?", "yes"),
             ("removed", "Are all the removed details gone from the query?", "yes")],
    "para": [("true", "Is everything the query states true of the photo?", "yes"),
             ("same", "Does it say the same as the precise query (no fact added or lost)?", "yes")],
    "gist": [("true", "Is everything the query states true of the photo?", "yes")],
    "target": [("claim", "Is the claim true of the edited image (right)?", "yes"),
               ("intact", "Apart from that detail, does the edited image show the same scene, unchanged and not broken?", "yes"),
               ("orig", "Does the precise query still describe the edited image correctly?", "no")],
    "null": [("same", "Do the two images show the same content (no change in meaning)?", "yes"),
             ("orig", "Does the precise query describe the edited image (right) correctly?", "yes")],
}
GROUPS = ["orig", "wrong", "vague", "rewrite", "target", "null"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


class Images:
    def __init__(self, zips, out, side):
        self.idx = {}
        for z in zips:
            zf = zipfile.ZipFile(z)
            for n in zf.namelist():
                self.idx[n] = zf
        self.out, self.side = Path(out), side

    def save(self, name):
        from PIL import Image
        rel = "img/" + name.replace("/", "_")
        p = self.out / rel
        if not p.exists():
            im = Image.open(io.BytesIO(self.idx[name].read(name))).convert("RGB")
            im.thumbnail((self.side, self.side))
            p.parent.mkdir(parents=True, exist_ok=True)
            im.save(p, quality=88)
        return rel


def mark(query, spans, cls):
    """Escape the query and wrap the given character spans."""
    out, last = [], 0
    for s, e in sorted(spans):
        out += [html.escape(query[last:s]), f"<mark class={cls}>", html.escape(query[s:e]), "</mark>"]
        last = e
    out.append(html.escape(query[last:]))
    return "".join(out)


LEVELS = ("1", "25p", "50p", "75p", "100p")


def detail_item(t, r, d):
    claim = d["wrong_claim" if t == "wrong" else "vague_claim"]
    return {"type": t, "file": r["file"], "query": r["query"], "claim": claim, "kind": d["kind"],
            "phrase": d["phrase"], "html": mark(r["query"], [d["span"]], "d")}


def rewrite_item(r, precise):
    p = precise[r["file"]]
    it = {"type": r["op"], "variant": r["variant"], "file": r["file"], "query": r["query"],
          "html": html.escape(r["query"]), "precise": p}
    if r["op"] == "omit":
        it["removed"] = [t["phrase"] for t in r["targets"]]
        it["precise_html"] = mark(p, [t["span"] for t in r["targets"]], "d")
    else:
        it["precise_html"] = html.escape(p)
    return it


def distractor_item(r, precise, details):
    q = precise[r["file"]]
    it = {"type": r["type"], "file": r["file"], "edited": r["name"], "query": q, "html": html.escape(q)}
    if r["type"] == "target":
        sp = next(d["span"] for d in details[r["file"]]["details"] if d["i"] == r["i"])
        it |= {"claim": r["wrong_claim"], "kind": r["kind"], "phrase": r["phrase"], "wrong": r["wrong"],
               "html": mark(q, [sp], "d")}
    return it


def rewrite_plan(n):
    """Items per rewrite variant: omit half (equal per level), para a quarter, gist the rest."""
    return [(f"omit-{lv}", n // 10) for lv in LEVELS] + [("para", n // 4), ("gist", n - n // 2 - n // 4)]


def load(data):
    precise = {r["file"]: r["query"] for r in jl(data / "precise.jsonl")}
    details = {r["file"]: r for r in jl(data / "details.jsonl")}
    by_v = defaultdict(list)
    for r in jl(data / "queries.jsonl"):
        if r["op"] in ("omit", "para", "gist"):
            by_v[r["variant"]].append(r)
    ds = list(jl(data / "distractors" / "distractors.jsonl"))
    return precise, details, by_v, ds


def finish(items, start, imgs):
    """Give new items their ids, images and questions."""
    for k, it in enumerate(items, start):
        it["id"] = f"{GROUPS.index('rewrite' if it['type'] in ('omit', 'para', 'gist') else it['type'])}-{k:04d}"
        it["img"] = imgs.save(it["file"])
        if "edited" in it:
            it["img2"] = imgs.save(it["edited"])
        it["questions"] = [[q, text] for q, text, _ in QUESTIONS[it["type"]]]
        if (k - start + 1) % 100 == 0:
            print(f"images for {k - start + 1}/{len(items)} new items", flush=True)


def key_entry(it):
    return {"type": it["type"], "variant": it.get("variant"), "kind": it.get("kind"), "file": it["file"],
            "expected": {q: e for q, _, e in QUESTIONS[it["type"]]}}


def write(out, items, key):
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=0))
    page = PAGE.replace("/*ITEMS*/", json.dumps(
        [{k: v for k, v in it.items() if k != "kind"} for it in items], ensure_ascii=False))
    (out / "index.html").write_text(page, encoding="utf-8")
    c = Counter(it.get("variant") or it["type"] for it in items)
    print(f"{len(items)} items: " + ", ".join(f"{t} {n}" for t, n in c.items()))
    print(f"open {out / 'index.html'}")


def build(a):
    data, out = Path(a.data), Path(a.out)
    if (out / "key.json").exists() and not a.overwrite:
        sys.exit(f"{out} already has an audit (use extend to add items; --overwrite rebuilds and changes the sample)")
    rng = random.Random(a.seed)
    imgs = Images(a.zip + [a.distractors_zip], out, a.side)
    precise, details, by_v, ds = load(data)
    n = a.n

    items = []
    for f in rng.sample(sorted(precise), n):
        items.append({"type": "orig", "file": f, "query": precise[f], "html": html.escape(precise[f])})
    # wrong and vague: one usable detail of a different image each
    for t in ("wrong", "vague"):
        for f in rng.sample(sorted(f for f, r in details.items() if r["order"]), n):
            r = details[f]
            items.append(detail_item(t, r, r["details"][rng.choice(r["order"])]))
    for v, k in rewrite_plan(n):
        items += [rewrite_item(r, precise) for r in rng.sample(by_v[v], k)]
    for t in ("target", "null"):
        items += [distractor_item(r, precise, details) for r in rng.sample([d for d in ds if d["type"] == t], n)]
    finish(items, 0, imgs)
    write(out, items, {it["id"]: key_entry(it) for it in items})


def extend(a):
    """Add items up to --n per type (and every target with --all-targets), keeping the existing items as they are."""
    data, out = Path(a.data), Path(a.out)
    page = (out / "index.html").read_text(encoding="utf-8")
    items = json.loads(page.split("const ITEMS=", 1)[1].split(";\nconst KEY=", 1)[0])
    key = json.loads((out / "key.json").read_text())
    if [it["id"] for it in items] != list(key):
        sys.exit("index.html and key.json do not match")
    rng = random.Random(f"{a.seed}:extend:{len(items)}")
    imgs = Images(a.zip + [a.distractors_zip], out, a.side)
    precise, details, by_v, ds = load(data)
    have = Counter(it.get("variant") or it["type"] for it in items)
    used = defaultdict(set)
    for it in items:
        used[it.get("variant") or it["type"]].add(it.get("edited") or it["file"])

    def need(slot, goal, pool):
        k = len(pool) if goal is None else goal - have[slot]
        if k > len(pool):
            sys.exit(f"{slot}: only {len(pool)} unused items left, {k} asked")
        return rng.sample(pool, max(k, 0))

    new = []
    for f in need("orig", a.n, sorted(set(precise) - used["orig"])):
        new.append({"type": "orig", "file": f, "query": precise[f], "html": html.escape(precise[f])})
    for t in ("wrong", "vague"):
        for f in need(t, a.n, sorted(f for f, r in details.items() if r["order"] and f not in used[t])):
            r = details[f]
            new.append(detail_item(t, r, r["details"][rng.choice(r["order"])]))
    for v, k in rewrite_plan(a.n):
        new += [rewrite_item(r, precise) for r in need(v, k, [r for r in by_v[v] if r["file"] not in used[v]])]
    for t in ("target", "null"):
        goal = None if (t == "target" and a.all_targets) else a.n
        pool = [d for d in ds if d["type"] == t and d["name"] not in used[t]]
        new += [distractor_item(r, precise, details) for r in need(t, goal, pool)]
    finish(new, len(items), imgs)
    key |= {it["id"]: key_entry(it) for it in new}
    write(out, items + new, key)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def score(a):
    key = json.loads((Path(a.out) / "key.json").read_text())
    ans = json.loads(Path(a.answers).read_text())["answers"]
    tally = defaultdict(Counter)
    by_kind = defaultdict(Counter)
    bad = []
    for i, k in key.items():
        got = ans.get(i, {})
        for q, e in k["expected"].items():
            v = got.get(q)
            t = (k["type"], q)
            if v not in ("yes", "no"):
                tally[t]["unsure" if v == "unsure" else "missing"] += 1
                continue
            ok = v == e
            tally[t]["agree" if ok else "disagree"] += 1
            if k.get("kind"):
                by_kind[(k["type"], q, k["kind"])]["agree" if ok else "disagree"] += 1
            if not ok:
                bad.append((i, k["type"], q, k["file"], got.get("note", "")))
    print(f"{'type':<8}{'question':<10}{'agree':>7}{'n':>5}{'share':>8}{'95% CI':>16}{'unsure':>8}{'missing':>8}")
    for t in sorted(tally, key=lambda x: (list(QUESTIONS).index(x[0]), x[1])):
        c = tally[t]
        n = c["agree"] + c["disagree"]
        p, lo, hi = wilson(c["agree"], n)
        print(f"{t[0]:<8}{t[1]:<10}{c['agree']:>7}{n:>5}{p:>8.3f}   [{lo:.3f}, {hi:.3f}]{c['unsure']:>8}{c['missing']:>8}")
    if by_kind:
        print("\nby detail kind (agree / n)")
        for t in sorted(by_kind):
            c = by_kind[t]
            print(f"  {t[0]:<7}{t[1]:<8}{t[2]:<10}{c['agree']:>4} / {c['agree'] + c['disagree']}")
    if bad:
        print(f"\ndisagreements ({len(bad)}):")
        for b in bad:
            print("  " + "  ".join(map(str, b)))
    if a.to:
        Path(a.to).write_text(json.dumps({"tally": {f"{t[0]}/{t[1]}": dict(c) for t, c in tally.items()},
                                          "disagreements": bad}, ensure_ascii=False, indent=1))


PAGE = r"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><title>AmnesIR audit</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
header .bar{flex:1;min-width:160px;height:8px;background:#eee;border-radius:4px;overflow:hidden}
header .bar i{display:block;height:100%;background:#4a7}
main{max-width:1280px;margin:0 auto;padding:16px}
.imgs{display:flex;gap:12px;flex-wrap:wrap}.imgs figure{margin:0}.imgs img{max-width:100%;max-height:62vh;display:block;border:1px solid #ccc;background:#fff}
.imgs figcaption{font-size:12px;color:#666}
.text{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 12px;margin:12px 0}
.label{font-size:12px;color:#777;text-transform:uppercase;letter-spacing:.04em}
mark.d{background:#ffe08a;padding:0 2px}
.q{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 12px;margin:8px 0}
.q.answered{border-color:#4a7}
.q button{font:inherit;margin:6px 6px 0 0;padding:4px 14px;border:1px solid #bbb;border-radius:4px;background:#fafafa;cursor:pointer}
.q button.on{background:#2d6a4f;color:#fff;border-color:#2d6a4f}
textarea{width:100%;box-sizing:border-box;font:inherit;min-height:2.4em;margin-top:6px}
nav{display:flex;gap:8px;margin:16px 0}nav button,header button{font:inherit;padding:5px 12px;cursor:pointer}
.help{font-size:13px;color:#555}
kbd{border:1px solid #bbb;border-bottom-width:2px;border-radius:3px;padding:0 4px;font-size:12px;background:#fff}
</style>
<header>
 <b>AmnesIR audit</b><span id=pos></span><div class=bar><i id=prog></i></div><span id=done></span>
 <button onclick=nextOpen()>Next unanswered</button>
 <button onclick=exportAns()>Export answers</button>
 <label><input type=file accept=.json onchange=importAns(this) hidden><span style="text-decoration:underline;cursor:pointer">Import</span></label>
</header>
<main id=main></main>
<script>
const ITEMS=/*ITEMS*/;
const KEY='amnesir-audit-v1';
let st=JSON.parse(localStorage.getItem(KEY)||'{"i":0,"answers":{}}');
const GUIDE={
 orig:'Judge only what the text claims. Minor wording does not matter; a single false or doubtful fact means No.',
 wrong:'The highlighted detail of the query was replaced by the claim. Answer Yes if the photo shows the claim is false.',
 vague:'The highlighted detail was blurred into the claim. Answer Yes if the claim is true of the photo.',
 omit:'Details highlighted in the precise query were to be removed. Check the rewritten query against the photo, and that the removed details are gone.',
 para:'A paraphrase of the precise query. It should be true of the photo and say the same thing.',
 gist:'Only the main subject and scene. Answer Yes if it is true of the photo.',
 target:'Left: original photo. Right: edited copy. The highlighted detail should have been changed as the claim says, and nothing else.',
 null:'Left: original photo. Right: a copy edited with no requested change. It should mean the same as the original.'};
function save(){localStorage.setItem(KEY,JSON.stringify(st))}
function nAnswered(){return ITEMS.filter(it=>it.questions.every(([q])=>(st.answers[it.id]||{})[q])).length}
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function render(){
 const it=ITEMS[st.i], a=st.answers[it.id]||{};
 let h='<div class=imgs>'+`<figure><img src="${it.img}"><figcaption>${it.img2?'original':''}</figcaption></figure>`;
 if(it.img2)h+=`<figure><img src="${it.img2}"><figcaption>edited</figcaption></figure>`;
 h+='</div><p class=help>'+GUIDE[it.type]+'</p>';
 if(it.type==='omit'||it.type==='para')h+=`<div class=text><div class=label>precise query</div>${it.precise_html}</div>`;
 const lab={orig:'precise query',wrong:'query',vague:'query',omit:'rewritten query',para:'paraphrase',gist:'gist query',target:'precise query',null:'precise query'}[it.type];
 h+=`<div class=text><div class=label>${lab}</div>${it.html}</div>`;
 if(it.removed)h+=`<div class=text><div class=label>removed details</div>${it.removed.map(esc).join(' · ')}</div>`;
 if(it.claim)h+=`<div class=text><div class=label>claim</div>${esc(it.claim)}</div>`;
 it.questions.forEach(([q,t],k)=>{
  h+=`<div class="q ${a[q]?'answered':''}"><div>${k+1}. ${t}</div>`+
   ['yes','no','unsure'].map(v=>`<button class="${a[q]===v?'on':''}" onclick="ans('${q}','${v}')">${v}</button>`).join('')+'</div>';});
 h+=`<textarea placeholder="Note (optional)" oninput="note(this.value)">${esc(a.note||'')}</textarea>`;
 h+=`<nav><button onclick=go(-1)>&larr; Prev</button><button onclick=go(1)>Next &rarr;</button></nav>`;
 h+='<p class=help>Keys: <kbd>y</kbd> <kbd>n</kbd> <kbd>u</kbd> answer the first open question, <kbd>&larr;</kbd> <kbd>&rarr;</kbd> move.</p>';
 document.getElementById('main').innerHTML=h;
 document.getElementById('pos').textContent=`${st.i+1} / ${ITEMS.length} · ${it.type}`;
 const d=nAnswered();document.getElementById('done').textContent=`${d} done`;
 document.getElementById('prog').style.width=(100*d/ITEMS.length)+'%';
 window.scrollTo(0,0);}
function ans(q,v){const id=ITEMS[st.i].id;(st.answers[id]=st.answers[id]||{})[q]=v;st.answers[id].t=Date.now();save();
 const it=ITEMS[st.i];if(it.questions.every(([q])=>st.answers[id][q])&&st.i<ITEMS.length-1){st.i++;save()}render()}
function note(v){const id=ITEMS[st.i].id;(st.answers[id]=st.answers[id]||{}).note=v;save()}
function go(d){st.i=Math.max(0,Math.min(ITEMS.length-1,st.i+d));save();render()}
function nextOpen(){const k=ITEMS.findIndex(it=>!it.questions.every(([q])=>(st.answers[it.id]||{})[q]));if(k>=0){st.i=k;save();render()}}
function exportAns(){const b=new Blob([JSON.stringify({version:KEY,exported:new Date().toISOString(),answers:st.answers},null,1)],{type:'application/json'});
 const u=URL.createObjectURL(b),l=document.createElement('a');l.href=u;l.download='audit_answers.json';l.click();URL.revokeObjectURL(u)}
function importAns(el){const r=new FileReader();r.onload=()=>{const d=JSON.parse(r.result);st.answers=Object.assign(st.answers,d.answers||{});save();render()};r.readAsText(el.files[0])}
document.addEventListener('keydown',e=>{if(e.target.tagName==='TEXTAREA')return;
 if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);
 else if('ynu'.includes(e.key)){const it=ITEMS[st.i],a=st.answers[it.id]||{},q=it.questions.find(([q])=>!a[q]);
  if(q)ans(q[0],{y:'yes',n:'no',u:'unsure'}[e.key])}});
render();
</script>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--data", required=True, help="the release folder (amnesir-v1)")
    b.add_argument("--zip", action="append", required=True, help="Visual Genome image zips")
    b.add_argument("--distractors-zip", required=True, help="distractors.zip of distract.py select")
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, default=100, help="items per type (rewrite: omit 50%%, para 25%%, gist 25%%)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--side", type=int, default=900, help="long side of the shown images")
    b.add_argument("--overwrite", action="store_true")
    e = sp.add_parser("extend", help="add items to an existing audit; answers given so far stay valid")
    for x in ("--data", "--distractors-zip", "--out"):
        e.add_argument(x, required=True)
    e.add_argument("--zip", action="append", required=True)
    e.add_argument("--n", type=int, required=True, help="items per type after extending")
    e.add_argument("--all-targets", action="store_true", help="include every target distractor")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--side", type=int, default=900)
    s = sp.add_parser("score")
    s.add_argument("--out", required=True, help="the folder written by build (key.json)")
    s.add_argument("--answers", required=True, help="exported audit_answers.json")
    s.add_argument("--to", default=None, help="also write the result as JSON")
    a = ap.parse_args()
    {"build": build, "extend": extend, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
