"""Degrade the precise queries (output of query.py) step by step into "forgetful" queries, and measure how retrieval
drops. Run from the repository root.

Operations (op) and strengths:
  para    paraphrase only (same meaning). The precise query was selected among several rewrites, so a paraphrase alone
          can lower the rank; this control measures that part.
  omit-*  remove details (loss). Gemma rewrites the query as a natural sentence with only the remaining facts.
  swap-*  replace details with a value the photo contradicts (misremembering), e.g. red -> blue, two -> three, left -> right.
  abst-*  replace details with a vaguer phrase ("Labrador" -> "dog", "three" -> "a few").
  gist    keep only the main subject and scene, blurred (every detail forgotten).
The strength is one detail (-1) or 25%, 50%, 75% or 100% of the usable details (-25p ..., rounded up).

For swap and abst, Gemma writes in one pass a substitution table per detail (a false value with a one-sentence claim, and
a vague phrase with its claim), and the phrases are replaced in the query by the program, so nothing else changes. Both
judges check each claim with the image; a detail is usable only if both answer No to the false claim and Yes to the
vague claim. The usable details of an image get one order (fixed by the seed), and every operation forgets a prefix of
it. omit, swap and abst of the same strength therefore change the same details, and a stronger level contains the
details of the weaker ones.

  python pipeline/amnesia.py write  --queries Q/precise_final.jsonl --out Q/amnesia --model google/gemma-4-12B-it
  python pipeline/amnesia.py check  --out Q/amnesia --zip A.zip --zip B.zip --model google/gemma-4-12B-it --name gemma4-12b
  python pipeline/amnesia.py check  ... --model google/gemma-4-E4B-it --name gemma4-e4b
  python pipeline/amnesia.py build  --out Q/amnesia --model google/gemma-4-12B-it
  python pipeline/amnesia.py check  ... (12B and E4B again, to check the omit, para and gist queries)
  python pipeline/amnesia.py select --out Q/amnesia
  python pipeline/retrieval_eval.py score --emb emb/qwen3vl-2b --encoder qwen3vl-2b --captions Q/amnesia/variants.jsonl \\
         --field query --topk 5 --dups datasets/vg_dups.json --to Q/amnesia/rank_qwen3vl-2b.jsonl
  (likewise for jina-clip-v2 in its own environment; any encoder written as rank_<name>.jsonl enters the report)
  python pipeline/amnesia.py report --out Q/amnesia

write  Gemma (without the image) splits each query into the main subject and scene and typed details (parse.jsonl),
       writes the substitution table (table.jsonl), and writes para and gist (edits.jsonl).
check  Show the VLM the image and a text and get p_yes, asked as in verify.py (check_<name>.jsonl). Every text not asked
       yet is asked (the precise query, each claim of the table, the queries in edits). Run again after build.
build  Decide the usable details from the checks of both judges, have Gemma write omit, and make swap and abst by
       substitution (appended to edits.jsonl).
select Write to variants.jsonl only the variants for which both judges answered as expected, plus the precise query as
       variant=orig. para, gist and omit are kept when both judges say Yes to the query. swap and abst are kept as they
       are, because they substitute verified claims.
report Read rank_*.jsonl and print, per encoder and variant, hit@1/5/10/20/50/100/200/500, MRR, the median rank and the
       rank loss (mean of log2(rank / rank_orig)), also saved to summary.tsv; then by detail kind (-1) and matched
       comparisons on the same details.
Every step resumes after an interruption with the same command (finished items are skipped).
"""

import argparse
import difflib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

KINDS = ["object", "color", "count", "text", "position", "attribute", "action", "setting"]
LEVELS = "1,25%,50%,75%,100%"  # strengths: an integer is a number of details, % a share of the usable details (rounded up)
HITS = [1, 5, 10, 20, 50, 100, 200, 500]  # k of hit@k
MAX_EXTRA = 2  # in omit, how many content words that were not asked for may change (allows rewording)

PARSE = (
    "Below is an image search query that describes one photo.\n\n"
    "Query: {q}\n\n"
    "Split it into the main subject with its setting, and the separate details that a person could forget one by one. "
    "Each detail is one short phrase copied from the query (one to five words, exact wording) that carries one fact, "
    "and has one kind. Do not list function words alone (such as \"in\", \"with\", \"and\"). Kinds:\n"
    "object (a distinct object or person), color, count (a number or quantity), text (readable words or letters), "
    "position (where something is, left/right, on/under), attribute (size, material, pattern, shape, clothing, other "
    "property), action (what someone or something is doing), setting (time, weather, place details).\n"
    "Do not list the main subject itself as a detail. List details in the order they appear.\n\n"
    'Answer with compact JSON on one line, nothing else: {{"main": "<main subject and setting, copied>", '
    '"details": [{{"phrase": "<copied phrase>", "kind": "<kind>"}}, ...]}}'
)

TABLE = (
    "Below is an image search query that describes one photo, and numbered details copied from it.\n\n"
    "Query: {q}\n\nDetails:\n{details}\n\n"
    "For each detail, write four things:\n"
    "- wrong: a replacement phrase with a different, plausible value of the same kind that is clearly false for "
    "the photo: another color, another number, the other side, a different but similar object, different words of "
    "text, a different action. It must contradict the original, not just be less specific or another true fact "
    "(\"shoulder-length\" -> \"long\" is not wrong; \"shoulder-length\" -> \"very short\" is).\n"
    "- wrong_claim: one short standalone sentence that states only the wrong fact, naming the thing clearly enough "
    "to identify it in the photo (\"The house on the far left is red.\").\n"
    "- vague: a replacement phrase that is more general but still true: a broader word (\"Labrador\" -> \"dog\"), "
    "a vague amount (\"three\" -> \"a few\"), a vague place (\"on the left\" -> \"nearby\"), or a general mention of "
    "text (\"reading STOP\" -> \"with writing\").\n"
    "- vague_claim: one short standalone sentence that states only the vague fact (\"There is a dog.\").\n"
    "Both replacement phrases must fit in place of the original phrase in the query, so that the query still reads "
    "correctly: do not add an article or a word that is already next to the phrase, and always give a real word "
    "(for a color or material, a vague word such as \"colored\" or \"solid\", never just \"a\").\n\n"
    'Answer with compact JSON on one line, nothing else: {{"details": [{{"i": 1, "wrong": "...", '
    '"wrong_claim": "...", "vague": "...", "vague_claim": "..."}}, ...]}}'
)

EDIT = {
    "para": (
        "Below is an image search query.\n\nQuery: {q}\n\n"
        "Rewrite it with different wording and sentence structure but exactly the same facts: "
        "do not drop, add, or change any fact.\n\n"
        'Answer with JSON only: {{"query": "<rewritten query>"}}'
    ),
    "omit": (
        "Below is an image search query, written by someone remembering a photo they saw.\n\nQuery: {q}\n\n"
        "The person has now forgotten these details completely:\n{targets}\n\n"
        "Rewrite the query without these details, as if they were never noticed. Also drop words that only made "
        "sense together with them, so that the result is a natural, grammatical search query of one or two "
        "sentences with no fragments. Keep every other fact, with the wording of the rest as close to the original "
        "as possible. Do not add anything, and do not hint that something is missing.\n\n"
        'Answer with JSON only: {{"query": "<rewritten query>"}}'
    ),
    "gist": (
        "Below is an image search query, written by someone remembering a photo they saw.\n\nQuery: {q}\n\n"
        "Much later, the person remembers only the main subject and the kind of setting, in general terms: "
        "{main}\n\n"
        "Write the short search query they would type now: one sentence about the main subject and the setting, "
        "with general words and no specific details (no colors, numbers, text, or positions). It must stay true "
        "for the photo.\n\n"
        'Answer with JSON only: {{"query": "<query>"}}'
    ),
}

SUBST = {"swap", "abst"}  # ops made by substitution and checked through the one-sentence claims (the whole query is not checked)
STOP = set("a an the and or of in on at to with by for from near next behind under over above below beside "
           "its his her their is are while has have one some".split())


def load_jsonl(p):
    if not Path(p).exists():
        return []
    with open(p, "rb+") as f:  # if a write was interrupted and the last line is cut, drop that line
        b = f.read()
        if b and not b.endswith(b"\n"):
            cut = b.rfind(b"\n") + 1
            print(f"{p}: dropped a cut-off last line ({len(b) - cut} bytes)", flush=True)
            f.truncate(cut)
            b = b[:cut]
    rows, bad = [], 0
    for l in b.decode("utf-8", errors="replace").splitlines():
        if l.strip():
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                bad += 1
    if bad:  # lines lost while appending to a synced drive; rerunning check re-asks only those texts
        print(f"{p}: skipped {bad} broken lines", flush=True)
    return rows


def append(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_json(t):
    t = (t or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return None
    t = m.group(0)
    for fix in (lambda x: x, lambda x: re.sub(r'(:\s*"[^"{}\[\],]*)(\s*[}\]])', r'\1"\2', x)):
        try:  # repair a common slip (the closing quote of the last value is missing) and parse again
            return json.loads(fix(t))
        except json.JSONDecodeError:
            pass
    return None


def words(t):
    return re.findall(r"[a-z0-9']+", t.lower())


def find_span(q, phrase):
    """First position of a phrase in the query (aligned to word boundaries, case-insensitive)."""
    m = re.search(r"(?<![\w'])" + re.escape(phrase) + r"(?![\w'])", q, flags=re.I)
    return (m.start(), m.end()) if m else None


def clean_details(q, d):
    """Drop phrases not in the query (copy errors), wrong kinds, phrases of function words only, and overlapping phrases. Add the span of each detail."""
    out = []
    for x in (d or {}).get("details") or []:
        if not isinstance(x, dict):
            continue
        ph, kind = str(x.get("phrase", "")).strip(), str(x.get("kind", "")).strip().lower()
        sp = find_span(q, ph) if ph else None
        if not sp or kind not in KINDS or not set(words(ph)) - STOP:
            continue
        if any(sp[0] < y["span"][1] and y["span"][0] < sp[1] for y in out):
            continue  # overlaps the previous detail (the substitutions would collide)
        out.append({"phrase": ph, "kind": kind, "span": list(sp)})
    return out


def levels(spec, n):
    """[(strength name, number of details to change)]. Strengths that give the same number are kept separately (so every strength has the same count)."""
    out = []
    for x in spec.split(","):
        x = x.strip()
        if x.endswith("%"):
            out.append((x[:-1] + "p", max(1, math.ceil(n * float(x[:-1]) / 100))))
        elif int(x) <= n:
            out.append((x, int(x)))
    return out if n else []


def omit_flags(orig, nq, tg):
    """Check an omit: whether a requested detail remains, or words that were not requested were removed."""
    if not nq:
        return ["empty"]
    if nq.lower() == orig.lower():
        return ["same"]
    fl = []
    if any(find_span(nq, x["phrase"]) for x in tg):
        fl.append("unchanged")
    # count only the groups of removed or changed words that contain no word of a requested detail
    # (removing an object also removes its color or number words)
    ow, tw = words(orig), {w for x in tg for w in words(x["phrase"])}
    extra = [w for tag, i1, i2, _, _ in difflib.SequenceMatcher(a=ow, b=words(nq), autojunk=False).get_opcodes()
             if tag in ("replace", "delete") and not set(ow[i1:i2]) & tw for w in ow[i1:i2] if w not in STOP]
    if len(extra) > MAX_EXTRA:
        fl.append("extra")
    return fl


def substitute(q, reps):
    """reps = [(span, new phrase)]. Replace from the end, fix a preceding a / an, and capitalize at the sentence start."""
    for (s, e), new in sorted(reps, key=lambda x: -x[0][0]):
        old = q[s:e]
        # drop an article that starts the replacement when the original phrase has none ("on a" + "a surface", "striped" + "a barrier")
        art0 = r"(a|an|the)\s+(?=\S)"
        m0 = re.match(art0, new, re.I)
        # but keep quantifiers such as "a few" or "a pair of" with their article at the head of a noun phrase (sentence start, after punctuation or a preposition)
        prev = re.search(r"(\w+)\s*$", q[:s])
        head = (not q[:s].strip() or q[:s].rstrip().endswith((",", ".", ";", ":", "!", "?"))
                or (prev and prev.group(1).lower() in STOP - {"a", "an", "the"}))
        quant = re.match(r"an?\s+(few|couple|pair|group|lot|number|bunch|variety|set|row|pile|stack|herd|flock|crowd)\b",
                         new, re.I)
        if m0 and not re.match(art0, old, re.I) and not (quant and head):
            new = new[m0.end():]
        # collapse a repeated word inside the replacement ("straight straight")
        new = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", new, flags=re.I)
        # drop the last word of the replacement if it equals the next word ("a pile of" + "of binders")
        nxt = re.match(r"\s*(\w+)", q[e:])
        last = re.search(r"(^|\s+)(\w+)$", new)
        if nxt and last and nxt.group(1).lower() == last.group(2).lower():
            new = new[:last.start()]
        # drop the first word of the replacement if it equals the previous word ("at" + "at dawn")
        first = re.match(r"(\w+)(\s+|$)", new)
        if prev and first and prev.group(1).lower() == first.group(1).lower():
            new = new[first.end():]
        # inside a sentence, lowercase a capitalized function word at the start of the replacement ("A few") if the original was lowercase
        if old[:1].islower() and new[:1].isupper() and new.split()[0].lower() in STOP | {"few", "some", "several", "many"}:
            new = new[:1].lower() + new[1:]
        if old[:1].isupper() and (s == 0 or q[:s].rstrip().endswith((".", "!", "?"))):
            new = new[:1].upper() + new[1:]
        q = q[:s] + new + q[e:]
        m = re.search(r"\b([Aa])(n?)\s+$", q[:s])
        if m and new:
            art = m.group(1) + ("n" if new[0].lower() in "aeiou" else "")
            q = q[:m.start()] + art + " " + q[s:]
    return " ".join(q.split())


def make_llm(a, images):
    from vllm import LLM, SamplingParams
    kw = dict(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              max_num_seqs=a.max_seqs, limit_mm_per_prompt={"image": 1 if images else 0}, seed=0)
    if a.quantization:
        kw["quantization"] = a.quantization
    return LLM(**kw), SamplingParams


def dummy_answer(p, seed):
    """Answers for checking the flow without a GPU."""
    q = p.split("Query: ", 1)[1].split("\n", 1)[0]
    if p.startswith("Below is an image search query that describes one photo.\n"):
        ws = q.split()
        return json.dumps({"main": " ".join(ws[:4]), "details": [
            {"phrase": " ".join(ws[i:i + 2]), "kind": KINDS[i % len(KINDS)]} for i in range(4, len(ws) - 1, 3)]})
    if "numbered details" in p:
        n = len(re.findall(r"\n\d+\. ", p))
        return json.dumps({"details": [{"i": i + 1, "wrong": f"wrong{i}", "wrong_claim": f"Claim wrong {i}.",
                                        "vague": f"vague{i}", "vague_claim": f"Claim vague {i}."}
                                       for i in range(n) if seed or i % 4]})  # the first attempt deliberately leaves some out
    if "forgotten these details" in p:
        for t in re.findall(r'\n- "(.*?)" \(', p):
            q = q.replace(t, "", 1)
        return json.dumps({"query": " ".join(q.split())})
    return json.dumps({"query": " ".join(q.split()[:-2])})


def chat_fn(a):
    if a.backend == "dummy":
        return lambda ps, n=1, temp=0.0, seed=0: [[dummy_answer(p, seed)] * n for p in ps]
    llm, SP = make_llm(a, images=False)

    def gen(ps, n=1, temp=0.0, seed=0):
        sp = SP(temperature=temp, n=n, max_tokens=a.max_tokens, seed=seed)
        outs = llm.chat([[{"role": "user", "content": p}] for p in ps], sp, use_tqdm=False)
        return [[c.text for c in o.outputs] for o in outs]
    return gen


def run_with_retries(a, gen, prompts, score):
    """Generate for the prompts and keep the answer with the best score(i, text); 0 is perfect. Imperfect ones are regenerated at a higher temperature."""
    best = {}

    def take(idx, outs):
        for i, ts in zip(idx, outs):
            for t in ts:
                s = score(i, t)
                if i not in best or s < best[i][0]:
                    best[i] = (s, t)
    take(range(len(prompts)), gen(prompts))
    for attempt in range(1, a.retries + 1):
        idx = [i for i in range(len(prompts)) if best[i][0] > 0]
        if not idx:
            break
        take(idx, gen([prompts[i] for i in idx], n=a.retry_n, temp=0.8, seed=attempt))
    return [best[i][1] for i in range(len(prompts))]


def table_rows(t, n):
    """From a substitution table answer: {wrong, wrong_claim, vague, vague_claim} per detail index."""
    out = {}
    for x in (parse_json(t) or {}).get("details") or []:
        if not isinstance(x, dict):
            continue
        try:
            i = int(x.get("i")) - 1
        except (TypeError, ValueError):
            continue
        r = {k: " ".join(str(x.get(k, "")).split()) for k in ("wrong", "wrong_claim", "vague", "vague_claim")}
        if 0 <= i < n and all(r.values()):
            out[i] = r
    return out


def batches(a, items):
    for i in range(0, len(items), a.batch):
        yield items[i:i + a.batch], min(i + a.batch, len(items)), len(items)


def write(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = {r["file"]: r for r in load_jsonl(a.queries)}
    if a.sample:
        keep = set(random.Random(a.seed).sample(sorted(qs), min(a.sample, len(qs))))
        qs = {f: r for f, r in qs.items() if f in keep}
    gen = None
    # 1. split into details
    pp = out / "parse.jsonl"
    parsed = {r["file"]: r for r in load_jsonl(pp)}
    todo = [f for f in qs if f not in parsed or parsed[f]["raw"]]  # redo the ones that could not be parsed
    print(f"split into details: {len(qs)} images, left {len(todo)}", flush=True)
    for chunk, done_n, tot in batches(a, todo):
        gen = gen or chat_fn(a)
        ts = run_with_retries(a, gen, [PARSE.format(q=qs[f]["query"]) for f in chunk],
                              lambda i, t: 0 if clean_details(qs[chunk[i]]["query"], parse_json(t)) else 1)
        rows = []
        for f, t in zip(chunk, ts):
            d = parse_json(t)
            det = clean_details(qs[f]["query"], d)
            rows.append({"file": f, "query": qs[f]["query"], "main": str((d or {}).get("main", "")).strip(),
                         "details": det, "raw": None if det else t})
            parsed[f] = rows[-1]
        append(pp, rows)
        print(f"[{done_n}/{tot}]", flush=True)
    nd = Counter(min(len(parsed[f]["details"]), 12) for f in qs)
    print("details per image: " + ", ".join(f"{k}{'+' if k == 12 else ''} {v}" for k, v in sorted(nd.items())))
    print("detail kinds: " + ", ".join(f"{k} {v}" for k, v in Counter(
        x["kind"] for f in qs for x in parsed[f]["details"]).most_common()))
    # 2. substitution table per detail
    tp = out / "table.jsonl"
    tables = {r["file"]: r for r in load_jsonl(tp)}
    todo = [f for f in qs if parsed[f]["details"] and f not in tables]
    print(f"substitution table: {len(todo)} images left", flush=True)

    def tprompt(f):
        det = "\n".join(f"{i + 1}. \"{x['phrase']}\" ({x['kind']})" for i, x in enumerate(parsed[f]["details"]))
        return TABLE.format(q=qs[f]["query"], details=det)
    for chunk, done_n, tot in batches(a, todo):
        gen = gen or chat_fn(a)
        ns = [len(parsed[f]["details"]) for f in chunk]
        ts = run_with_retries(a, gen, [tprompt(f) for f in chunk], lambda i, t: ns[i] - len(table_rows(t, ns[i])))
        rows = []
        for f, n, t in zip(chunk, ns, ts):
            tb = table_rows(t, n)
            rows.append({"file": f, "entries": [tb.get(i) for i in range(n)], "raw": None if tb else t})
            tables[f] = rows[-1]
        append(tp, rows)
        print(f"[{done_n}/{tot}]", flush=True)
    filled = [e is not None for f in qs if f in tables for e in tables[f]["entries"]]
    print(f"substitution table: details {len(filled)}, filled {sum(filled)} ({sum(filled) / max(len(filled), 1):.1%})")
    # 3. para and gist
    ep = out / "edits.jsonl"
    done = {(r["file"], r["variant"]) for r in load_jsonl(ep)}
    jobs = [(f, v) for f in qs for v in ("para", "gist") if (f, v) not in done]
    print(f"para and gist: {len(jobs)} left", flush=True)
    for chunk, done_n, tot in batches(a, jobs):
        gen = gen or chat_fn(a)
        ps = [EDIT[v].format(q=qs[f]["query"], main=parsed[f]["main"] or "(see the query)") for f, v in chunk]
        rows = []
        for (f, v), (t,) in zip(chunk, gen(ps)):
            nq = " ".join(str((parse_json(t) or {}).get("query", "")).split())
            rows.append({"file": f, "variant": v, "op": v, "k": 0, "targets": [], "query": nq, "words": len(nq.split()),
                         "claims": [], "flags": [] if nq else ["empty"]})
        append(ep, rows)
        print(f"[{done_n}/{tot}]", flush=True)
    print(f"saved {pp}, {tp}, {ep}")


def judges(out):
    """Combined verdict of the two judges' checks: verdict(file, key) -> yes / no / split / None."""
    cps = sorted(Path(out).glob("check_*.jsonl"))
    if len(cps) != 2:
        sys.exit(f"two check_*.jsonl files are needed (found {len(cps)})")
    P = [{(r["file"], r["key"]): r["p_yes"] for r in load_jsonl(c)} for c in cps]
    for c, d, e in [(cps[0], P[0], P[1]), (cps[1], P[1], P[0])]:
        miss = len(e.keys() - d.keys())
        if miss:  # e.g. lines lost while appending to a synced drive; do not silently mark the details unusable
            sys.exit(f"{c.name} lacks {miss} verdicts that the other judge has. Rerun check.")

    def verdict(f, key):
        ps = [d.get((f, key)) for d in P]
        if any(p is None for p in ps):
            return None
        return "yes" if all(p >= 0.5 for p in ps) else ("no" if all(p < 0.5 for p in ps) else "split")
    return verdict, [c.stem[6:] for c in cps]


def usable(f, p, tb, verdict):
    """Indices of the usable details (false claim No for both, vague claim Yes for both, substitutions differ from the original)."""
    out, why = [], Counter()
    for i, (x, e) in enumerate(zip(p["details"], tb["entries"])):
        if e is None:
            why["no table entry"] += 1
            continue
        if e["wrong"].lower() == x["phrase"].lower() or e["vague"].lower() == x["phrase"].lower():
            why["same as original"] += 1
            continue
        if not all(any(w not in STOP for w in words(e[k])) for k in ("wrong", "vague")):
            why["empty substitution"] += 1    # no content word, e.g. "wooden" -> "a"
            continue
        w, v = verdict(f, f"t{i}#wrong"), verdict(f, f"t{i}#vague")
        if w is None or v is None:
            why["not checked"] += 1
        elif w != "no":
            why[f"false claim {w}"] += 1
        elif v != "yes":
            why[f"vague claim {v}"] += 1
        else:
            out.append(i)
    return out, why


def build(a):
    out = Path(a.out)
    verdict, _ = judges(out)
    parsed = {r["file"]: r for r in load_jsonl(out / "parse.jsonl")}
    tables = {r["file"]: r for r in load_jsonl(out / "table.jsonl")}
    ep = out / "edits.jsonl"
    done = {(r["file"], r["variant"]) for r in load_jsonl(ep)}
    why, nu, kinds = Counter(), Counter(), defaultdict(Counter)
    omit_jobs, rows = [], []
    for f, p in parsed.items():
        if f not in tables:
            continue
        idx, w = usable(f, p, tables[f], verdict)
        why += w
        nu[min(len(idx), 12)] += 1
        for i, x in enumerate(p["details"]):
            kinds[x["kind"]]["ok" if i in idx else "ng"] += 1
        random.Random(f"{a.seed}:{f}").shuffle(idx)
        for name, k in levels(a.levels, len(idx)):
            sel = idx[:k]
            tg = [p["details"][i] | {"i": i} for i in sel]
            ent = [tables[f]["entries"][i] for i in sel]
            if (f, f"omit-{name}") not in done:
                omit_jobs.append((f, f"omit-{name}", tg))
            for op, key, ck in (("swap", "wrong", "wrong_claim"), ("abst", "vague", "vague_claim")):
                v = f"{op}-{name}"
                if (f, v) in done:
                    continue
                nq = substitute(p["query"], [(x["span"], e[key]) for x, e in zip(tg, ent)])
                rows.append({"file": f, "variant": v, "op": op, "k": k, "targets": tg, "query": nq,
                             "words": len(nq.split()), "claims": [e[ck] for e in ent], "flags": []})
    append(ep, rows)
    n_all = sum(len(p["details"]) for f, p in parsed.items() if f in tables)
    print(f"details {n_all}, usable {n_all - sum(why.values())}. reasons for unusable: "
          + ", ".join(f"{k} {v}" for k, v in why.most_common()))
    print("usable details per image: " + ", ".join(f"{k}{'+' if k == 12 else ''} {v}" for k, v in sorted(nu.items())))
    print("usable share by kind: " + ", ".join(f"{k} {c['ok'] / (c['ok'] + c['ng']):.0%} ({c['ok'] + c['ng']})"
                                      for k, c in sorted(kinds.items(), key=lambda x: -sum(x[1].values()))))
    print(f"swap and abst: made {len(rows)} by substitution. omit: {len(omit_jobs)} left", flush=True)
    gen = None
    for chunk, done_n, tot in batches(a, omit_jobs):
        gen = gen or chat_fn(a)
        ps = [EDIT["omit"].format(q=parsed[f]["query"], targets="\n".join(
            f"- \"{x['phrase']}\" ({x['kind']})" for x in tg)) for f, _, tg in chunk]

        def q_of(t):
            return " ".join(str((parse_json(t) or {}).get("query", "")).split())
        ts = run_with_retries(a, gen, ps, lambda i, t: len(omit_flags(parsed[chunk[i][0]]["query"], q_of(t), chunk[i][2])))
        rows = []
        for (f, v, tg), t in zip(chunk, ts):
            nq = q_of(t)
            rows.append({"file": f, "variant": v, "op": "omit", "k": len(tg), "targets": tg, "query": nq,
                         "words": len(nq.split()), "claims": [], "flags": omit_flags(parsed[f]["query"], nq, tg)})
        append(ep, rows)
        print(f"[{done_n}/{tot}]", flush=True)
    fl = Counter("+".join(r["flags"]) for r in load_jsonl(ep) if r["op"] == "omit" and r["flags"])
    print("omit problems: " + (", ".join(f"{k} {v}" for k, v in fl.items()) or "none"))


def check(a):
    """Show the image and a text and get p_yes: the precise query, each claim of the table, the queries in edits (not swap and abst, already checked through the table)."""
    import verify as V
    out = Path(a.out)
    items = defaultdict(list)  # file -> [(key, text)]
    for p in load_jsonl(out / "parse.jsonl"):
        items[p["file"]].append(("orig", p["query"]))
    for t in load_jsonl(out / "table.jsonl"):
        for i, e in enumerate(t["entries"]):
            if e:
                items[t["file"]] += [(f"t{i}#wrong", e["wrong_claim"]), (f"t{i}#vague", e["vague_claim"])]
    for r in load_jsonl(out / "edits.jsonl"):
        if not r["flags"] and r["op"] not in SUBST:
            items[r["file"]].append((r["variant"], r["query"]))
    cp = out / f"check_{a.name}.jsonl"
    done = {(r["file"], r["key"]) for r in load_jsonl(cp)}
    todo = [(f, [(k, t) for k, t in its if (f, k) not in done]) for f, its in items.items()]
    todo = [(f, its) for f, its in todo if its]
    print(f"images {len(items)}, left {len(todo)} ({sum(len(x) for _, x in todo)} texts)", flush=True)
    if not todo:
        return
    import queue
    import threading
    q = queue.Queue(maxsize=64)
    threading.Thread(target=V.image_loader, args=(todo, a.zip, a.max_side, q), daemon=True).start()
    if a.backend == "dummy":
        def gen(buf):
            return [("No", 0.2) if k.endswith("#wrong") and int(k[1:k.index("#")]) % 3 else ("Yes", 0.9)
                    for _, _, k, _ in buf]
    else:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(a.model)
        llm, SP = make_llm(a, images=True)
        sp = SP(temperature=0.0, max_tokens=1, logprobs=a.logprobs)

        def gen(buf):
            reqs = []
            for _, im, _, t in buf:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": V.PROMPT.format(s=t)}]}]
                reqs.append({"prompt": proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                             "multi_modal_data": {"image": im}})
            outs = llm.generate(reqs, sp, use_tqdm=False)
            return [(o.outputs[0].text, V.yes_prob(o.outputs[0].logprobs[0])) for o in outs]
    buf, n = [], 0

    def flush():
        nonlocal n
        if not buf:
            return
        res = gen(buf)
        append(cp, [{"file": f, "key": k, "text": t, "answer": ans, "p_yes": None if p is None else round(p, 4)}
                    for (f, _, k, t), (ans, p) in zip(buf, res)])
        n += len({b[0] for b in buf})
        print(f"[{n}/{len(todo)}]", flush=True)
        buf.clear()
    while True:
        x = q.get()
        if x is None:
            break
        if isinstance(x, BaseException):
            raise x
        f, its, im = x
        buf += [(f, im, k, t) for k, t in its]
        if len(buf) >= a.batch:
            flush()
    flush()
    print(f"saved {cp}")


def select(a):
    out = Path(a.out)
    verdict, names = judges(out)
    parsed = {r["file"]: r for r in load_jsonl(out / "parse.jsonl")}
    edits = load_jsonl(out / "edits.jsonl")
    cnt = defaultdict(Counter)
    rows = []
    for f, p in parsed.items():
        v = verdict(f, "orig")
        cnt["orig"][v] += 1
        rows.append({"file": f, "variant": "orig", "op": "orig", "k": 0, "query": p["query"], "check": v})
    for r in edits:
        f, var = r["file"], r["variant"]
        if r["flags"]:
            cnt[var]["flag:" + "+".join(r["flags"])] += 1
            continue
        qv = "yes" if r["op"] in SUBST else verdict(f, var)  # swap and abst were checked through the one-sentence claims
        cnt[var]["ok" if qv == "yes" else (qv or "missing")] += 1
        if qv == "yes":
            rows.append({"file": f, "variant": var, "op": r["op"], "k": r["k"], "query": r["query"],
                         "targets": r["targets"], "claims": r["claims"]})
    with open(out / "variants.jsonl", "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"judges: {names[0]}, {names[1]} (keep only variants both answered as expected)")
    print(f"{'variant':<10}{'kept':>6}  breakdown")
    for v in ["orig"] + sorted({r["variant"] for r in edits}, key=vkey):
        c = cnt[v]
        print(f"{v:<10}{c['ok'] if v != 'orig' else sum(c.values()):>6}  " + ", ".join(f"{k} {n}" for k, n in c.most_common()))
    print(f"saved {len(rows)} rows to {out / 'variants.jsonl'} (orig is always included)")


def vkey(v):
    ops = ["orig", "para", "omit", "abst", "swap", "gist"]
    op, k = (v.split("-") + ["0"])[:2]
    return (ops.index(op) if op in ops else 99, k.endswith("p"), int(k.rstrip("p")))


def report(a):
    import statistics as S
    out = Path(a.out)
    var = {(r["file"], r["variant"]): r for r in load_jsonl(out / "variants.jsonl")}
    encs = {}
    for p in sorted(out.glob("rank_*.jsonl")):
        encs[p.stem[5:]] = {(x["file"], x["variant"]): x["rank"] for x in load_jsonl(p) if x.get("field") == "query"}
    if not encs:
        sys.exit("no rank_*.jsonl")
    variants = sorted({v for _, v in var}, key=vkey)
    rows_out = []
    for e, R in encs.items():
        print(f"\n== {e} (@k is hit@k; loss = mean log2(rank / rank_orig); lost = within 10 before, below 10 after)")
        print(f"{'variant':<10}{'n':>6}" + "".join(f"{'@' + str(k):>7}" for k in HITS)
              + f"{'MRR':>7}{'med rank':>9}{'loss':>7}{'lost':>6}")
        for v in variants:
            rk = [(R[(f, vv)], R.get((f, "orig"))) for (f, vv) in var if vv == v and (f, vv) in R]
            if not rk:
                continue
            r = [x for x, _ in rk]
            drop = [math.log2(x / o) for x, o in rk if o]
            lost = sum(1 for x, o in rk if o and o <= 10 < x) / max(sum(1 for _, o in rk if o and o <= 10), 1)
            hits = [sum(x <= k for x in r) / len(r) for k in HITS]
            mrr, med, dmean = sum(1 / x for x in r) / len(r), S.median(r), sum(drop) / max(len(drop), 1)
            rows_out.append([e, v, len(r)] + [round(h, 4) for h in hits] + [round(mrr, 4), med, round(dmean, 3), round(lost, 4)])
            print(f"{v:<10}{len(r):>6}" + "".join(f"{h:>7.3f}" for h in hits)
                  + f"{mrr:>7.3f}{med:>8.0f}{dmean:>8.2f}{lost:>6.2f}")
    with open(out / "summary.tsv", "w", encoding="utf-8") as fo:
        fo.write("\t".join(["encoder", "variant", "n"] + [f"hit@{k}" for k in HITS]
                           + ["mrr", "median_rank", "mean_log2_drop", "lost@10"]) + "\n")
        fo.writelines("\t".join(map(str, x)) + "\n" for x in rows_out)
    print(f"\nsaved the table to {out / 'summary.tsv'}")
    print("\n== by detail kind (one detail; mean log2(rank / rank_orig), count)")
    kinds = sorted({r["targets"][0]["kind"] for (_, v), r in var.items() if v.endswith("-1")})
    for e, R in encs.items():
        print(f"-- {e}")
        print(f"{'kind':<11}" + "".join(f"{op + '-1':>14}" for op in ("omit", "abst", "swap")))
        for kd in kinds:
            cells = []
            for op in ("omit", "abst", "swap"):
                d = [math.log2(R[(f, v)] / R[(f, "orig")]) for (f, v), r in var.items()
                     if v == f"{op}-1" and r["targets"][0]["kind"] == kd and (f, v) in R and (f, "orig") in R]
                cells.append(f"{sum(d) / len(d):>8.2f}({len(d):>3})" if d else f"{'-':>14}")
            print(f"{kd:<11}" + "".join(f"{c:>14}" for c in cells))
    print("\n== matched on the same details (images where both survive; share with the worse rank)")
    lvs = sorted({v.split("-")[1] for _, v in var if "-" in v}, key=lambda k: vkey("x-" + k))
    for e, R in encs.items():
        print(f"-- {e}")
        for k in lvs:
            for x, y in (("swap", "omit"), ("abst", "omit"), ("swap", "abst")):
                pairs = [(R[(f, f"{x}-{k}")], R[(f, f"{y}-{k}")]) for (f, v) in var if v == f"{x}-{k}"
                         and (f, f"{y}-{k}") in var and (f, f"{x}-{k}") in R and (f, f"{y}-{k}") in R]
                if pairs:
                    w = sum(p > q for p, q in pairs) / len(pairs)
                    b = sum(p < q for p, q in pairs) / len(pairs)
                    md = sum(math.log2(p / q) for p, q in pairs) / len(pairs)
                    print(f"{k:<4} {x} vs {y}: {len(pairs):>4} pairs, {x} worse {w:.2f}, {y} worse {b:.2f}, "
                          f"mean log2(rank of {x} / rank of {y}) {md:+.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--queries", required=True, help="output of query.py export")
    w.add_argument("--sample", type=int, default=0)
    b = sub.add_parser("build")
    b.add_argument("--levels", default=LEVELS, help="strengths, e.g. 1,2,3 or 1,25%%,50%%,75%%,100%%")
    c = sub.add_parser("check")
    c.add_argument("--zip", action="append", required=True)
    c.add_argument("--name", required=True, help="short judge name (check_<name>.jsonl)")
    c.add_argument("--max-side", type=int, default=896)
    c.add_argument("--logprobs", type=int, default=20)
    for x in (w, b):
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--retries", type=int, default=2, help="how many times to regenerate a problematic answer")
        x.add_argument("--retry-n", type=int, default=4)
        x.add_argument("--max-tokens", type=int, default=3000)
    for x in (w, b, c):
        x.add_argument("--model", default="google/gemma-4-12B-it")
        x.add_argument("--quantization", default=None)
        x.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
        x.add_argument("--batch", type=int, default=512)
        x.add_argument("--max-model-len", type=int, default=6144)
        x.add_argument("--max-seqs", type=int, default=128)
        x.add_argument("--gpu-util", type=float, default=0.90)
    s = sub.add_parser("select")
    r = sub.add_parser("report")
    for x in (w, b, c, s, r):
        x.add_argument("--out", required=True, help="working folder (parse / table / edits / check / variants / rank)")
    a = ap.parse_args()
    {"write": write, "build": build, "check": check, "select": select, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
