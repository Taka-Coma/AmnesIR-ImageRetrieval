"""Write the precise queries of AmnesIR: queries that retrieve their target image as precisely as possible.
Run from the repository root.

Conditions:
- Input is the eligible images of captions_ok.jsonl (verify.py okset). Only statements that both judges accepted are used,
  and the writer LLM does not see the image, so that it cannot add unverified facts. The writer is Gemma 4, a model family
  different from the Qwen captioner.
- A query has one or two sentences and at most 40 words.
- It passes when both Qwen3-VL-Embedding-2B and jina-clip-v2 rank the target (or a near-duplicate of it) within the top 10.
- Otherwise it is rewritten after showing the descriptions of the images ranked above it. Images that never pass are dropped.

Flow (the state is one file, --state, with one line per image):

  python pipeline/query.py write  --ok RUN/captions_ok.jsonl --state RUN/queries/precise.jsonl --round 0 [--sample 200]
  python pipeline/retrieval_eval.py score --emb emb/qwen3vl-2b --encoder qwen3vl-2b --captions RUN/queries/precise.jsonl \\
         --field query --files RUN/queries/todo.txt --topk 5 --dups datasets/vg_dups.json --to RUN/queries/rank_qwen.jsonl
  (the same for jina-clip-v2, in its own environment, with --to RUN/queries/rank_jina.jsonl)
  python pipeline/query.py update --state RUN/queries/precise.jsonl --ranks RUN/queries/rank_qwen.jsonl \\
         --ranks RUN/queries/rank_jina.jsonl
  python pipeline/query.py write  ... --round 1   (rewrites only the images that missed; likewise for 2, 3, ...)
  ...
  python pipeline/query.py todo   --state ... --all   (rescore every passing query together at the end)
  python pipeline/query.py export --state ... --to RUN/queries/precise_final.jsonl

write  Round 0 writes a new query for every eligible image (--sample N picks N at random). Later rounds rewrite only the
       images whose status is miss, showing the previous queries and the accepted descriptions of the images ranked above
       the target (from the top lists of both encoders, without the target and its duplicates, at most --confusers).
       The written images are listed in --todo (default: todo.txt next to the state). Output is appended to
       precise_rK.jsonl next to the state, so the same command resumes after an interruption.
update Read the rank files (output of retrieval_eval.py score --field query --topk) and mark an image hit if both ranks are
       <= --k and the query has at most --max-words words, otherwise miss. --final turns miss into dropped (last round).
todo   --all lists every hit image in todo.txt (the final check: jina's ranks vary slightly with the batch of texts
       encoded together, so passing is decided on the ranks from one final scoring run).
export Write only the hit images and recompute hit@k.
"""

import argparse
import json
import random
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

RULES = (
    "Rules:\n"
    "- Use only the facts listed below. Do not add, guess, or embellish anything.\n"
    "- Write one or two sentences, at most {w} words in total.\n"
    "- Start with the main subject and the setting, then add the details that make this photo different from "
    "other photos of similar scenes: readable text, distinctive objects, colors, counts, and arrangement.\n"
    "- Describe only what is in the photo. Do not mention the camera, the photo itself, or anything absent.\n"
    "- Write it the way a person would type it into an image search box, as a plain description.\n"
    "- Output only the query, with no quotes or labels."
)

FIRST = (
    "Write a search query that would find one specific photo among about 100,000 everyday photos.\n\n"
    + RULES + "\n\nFacts about the photo:\n{facts}"
)

RETRY = (
    "Write a search query that would find one specific photo among about 100,000 everyday photos.\n\n"
    + RULES + "\n\nFacts about the photo:\n{facts}\n\n"
    "Earlier queries, none of which worked:\n{prev}\n\n"
    "The last one matched the other photos described below better than the target photo. "
    "Write a new query that fits the target photo and not these. Choose facts of the target photo that "
    "these other photos do not share, and make it clearly different from every earlier query in which facts it uses. "
    "The other photos are only for contrast: do not mention them.\n\n"
    "Other photos:\n{others}"
)


def end(s):
    """Add a final period to a sentence that lacks one (e.g. the second half after a semicolon)."""
    s = s.strip()
    return s if s[-1:] in ".!?\"”" else s + "."


def facts_of(r):
    return "\n".join("- " + end(s) for s in [r["summary"]] + r["details"] if s)


def short_desc(r, n=2):
    ss = [end(s) for s in [r.get("summary")] + r.get("details", [])[:n] if s]
    return " ".join(ss) if ss else None


def clean_query(t):
    t = (t or "").strip().splitlines()[0].strip() if (t or "").strip() else ""
    t = re.sub(r"^(search )?query\s*:\s*", "", t, flags=re.I).strip()
    if len(t) >= 2 and t[0] in "\"'“" and t[-1] in "\"'”":
        t = t[1:-1].strip()
    return t


def n_words(t):
    return len(t.split())


def word_set(t):
    return set(re.findall(r"[a-z0-9]+", t.lower()))


def pick(cands, olds, max_words):
    """Pick, among the candidates within the word limit, the one with the least word overlap (Jaccard) with every previous query."""
    cands = [c for c in cands if c] or [""]

    def key(c):
        w = word_set(c)
        sim = max((len(w & word_set(o)) / max(len(w | word_set(o)), 1) for o in olds), default=0.0)
        return (n_words(c) > max_words, sim)
    return min(cands, key=key)


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []


def save_state(path, st):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in st.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_state(path):
    return {r["file"]: r for r in load_jsonl(path)}


def todo_path(a):
    return Path(a.todo) if a.todo else Path(a.state).parent / "todo.txt"


def write(a):
    ok = {r["file"]: r for r in load_jsonl(a.ok)}
    st = load_state(a.state)
    if a.round == 0:
        files = [f for f, r in ok.items() if r["eligible"] and f not in st]
        if a.sample:
            files = random.Random(a.seed).sample(sorted(files), min(a.sample, len(files)))
        jobs = [(f, FIRST.format(w=a.max_words, facts=facts_of(ok[f]))) for f in files]
    else:
        jobs = []
        prevs = {}
        for f, s in st.items():
            if s["status"] != "miss" or s["round"] >= a.round:
                continue
            others, seen = [], set(ok[f].get("dups", [])) | {f}
            tops = []
            for k in sorted(k for k in s if k.startswith("top_")):
                tp = s[k] or []
                # only the images ranked above the target (up to the target if it is in the top list)
                tops.append(tp[:tp.index(f)] if f in tp else tp)
            for t in (x for grp in zip_longest(*tops) for x in grp if x):
                if t not in seen and t in ok and short_desc(ok[t]):
                    seen.add(t)
                    others.append(short_desc(ok[t]))
                if len(others) >= a.confusers:
                    break
            olds = list(dict.fromkeys([h["query"] for h in s.get("history", [])] + [s["query"]]))
            prev = "\n".join(f"- {q}" for q in olds)
            if s.get("words", 0) > a.max_words:
                prev += f"\n(The last one was too long: {s['words']} words.)"
            body = "\n".join(f"{i}. {o}" for i, o in enumerate(others, 1)) or "(none recorded)"
            jobs.append((f, RETRY.format(w=a.max_words, facts=facts_of(ok[f]), prev=prev, others=body)))
            prevs[f] = olds
    rpath = Path(a.state).parent / f"{Path(a.state).stem}_r{a.round}.jsonl"
    done = {r["file"]: r for r in load_jsonl(rpath)}
    todo = [(f, p) for f, p in jobs if f not in done]
    prevs = prevs if a.round else {}
    print(f"round {a.round}: images to write {len(jobs)}, done {len(jobs) - len(todo)}, left {len(todo)}", flush=True)
    n = 1 if a.round == 0 else a.retry_n
    if todo:
        if a.backend == "dummy":
            def gen(ps):
                return [[" ".join(p.split("Facts about the photo:\n- ")[1].split()[:30 + a.round + k])
                         for k in range(n)] for p in ps]
        else:
            from vllm import LLM, SamplingParams
            kw = dict(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
                      max_num_seqs=a.max_seqs, limit_mm_per_prompt={"image": 0}, seed=0)
            if a.quantization:
                kw["quantization"] = a.quantization
            llm = LLM(**kw)
            # rewrites tend to return to the same sentence (74 times in a pilot), so sample n at a higher temperature and pick the one farthest from all previous ones
            sp = SamplingParams(temperature=a.temperature if a.round == 0 else a.retry_temperature, n=n,
                                max_tokens=120, seed=a.round)

            def gen(ps):
                outs = llm.chat([[{"role": "user", "content": p}] for p in ps], sp, use_tqdm=False)
                return [[c.text for c in o.outputs] for o in outs]
        with open(rpath, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                for (file, _), ts in zip(chunk, gen([p for _, p in chunk])):
                    q = pick([clean_query(t) for t in ts], prevs.get(file, []), a.max_words)
                    r = {"file": file, "round": a.round, "query": q, "words": n_words(q)}
                    done[file] = r
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{min(i + a.batch, len(todo))}/{len(todo)}]", flush=True)
    for f, _ in jobs:
        r = done[f]
        old = st.get(f, {})
        hist = old.get("history", []) + ([{k: old.get(k) for k in ("round", "query", "rank_qwen", "rank_jina")}]
                                         if old else [])
        st[f] = {"file": f, "round": a.round, "query": r["query"], "words": r["words"], "status": "new",
                 "dups": ok[f].get("dups", []), "history": hist}
    save_state(a.state, st)
    tp = todo_path(a)
    tp.write_text("\n".join(f for f, _ in jobs) + "\n")
    w = [done[f]["words"] for f, _ in jobs]
    if w:
        w.sort()
        print(f"words: median {w[len(w) // 2]}, max {w[-1]}, over {a.max_words} words {sum(x > a.max_words for x in w)}")
    print(f"saved the state to {a.state} and the images to score to {tp}")


def enc_name(path):
    n = Path(path).stem.lower()
    return "jina" if "jina" in n else ("qwen" if "qwen" in n else Path(path).stem)


def update(a):
    st = load_state(a.state)
    ranks = {}
    for p in a.ranks:
        name = enc_name(p)
        for x in load_jsonl(p):
            if x.get("field") == "query":
                ranks.setdefault(x["file"], {})[name] = x
    names = sorted({enc_name(p) for p in a.ranks})
    cnt = Counter()
    for f, d in ranks.items():
        if f not in st:
            continue
        s = st[f]
        for n in names:
            if n in d:
                s["rank_" + n] = d[n]["rank"]
                s["top_" + n] = d[n].get("top")
        hit = all((s.get("rank_" + n) or 10 ** 9) <= a.k for n in names) and s["words"] <= a.max_words
        s["status"] = "hit" if hit else "miss"
        cnt[s["status"]] += 1
        for n in names:
            cnt[f"{n}≤{a.k}"] += (s.get("rank_" + n) or 10 ** 9) <= a.k
    if a.final:
        for s in st.values():
            if s["status"] in ("miss", "new"):
                s["status"] = "dropped"
    save_state(a.state, st)
    n = sum(cnt[k] for k in ("hit", "miss"))
    print(f"scored images {n}: " + ", ".join(f"{k} {cnt[k]} ({cnt[k] / max(n, 1):.1%})"
                                       for k in [f"{x}≤{a.k}" for x in names] + ["hit", "miss"]))
    tot = Counter(s["status"] for s in st.values())
    print("whole state: " + ", ".join(f"{k} {v}" for k, v in sorted(tot.items())))
    by_round = Counter(s["round"] for s in st.values() if s["status"] == "hit")
    print("round of passing: " + ", ".join(f"round {k} {v}" for k, v in sorted(by_round.items())))


def todo(a):
    st = load_state(a.state)
    fs = [f for f, s in st.items() if s["status"] == "hit"] if a.all else [f for f, s in st.items() if s["status"] == "new"]
    todo_path(a).write_text("\n".join(fs) + "\n")
    print(f"saved {len(fs)} images to {todo_path(a)}")


def export(a):
    st = load_state(a.state)
    rows = [s for s in st.values() if s["status"] == "hit"]
    names = sorted(k[5:] for k in (rows[0] if rows else {}) if k.startswith("rank_"))
    with open(a.to, "w", encoding="utf-8") as f:
        for s in rows:
            f.write(json.dumps({k: s[k] for k in ["file", "query", "words", "round", "dups"] + ["rank_" + n for n in names]},
                               ensure_ascii=False) + "\n")
    tot = Counter(s["status"] for s in st.values())
    print(f"hit {len(rows)}, dropped {tot['dropped']}, miss {tot['miss']}, new {tot['new']}")
    for n in names:
        h = sum(s["rank_" + n] <= a.k for s in rows)
        print(f"{n}: hit@{a.k} {h / max(len(rows), 1):.4f}, R@1 {sum(s['rank_' + n] == 1 for s in rows) / max(len(rows), 1):.3f}")
    print(f"saved to {a.to}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--ok", required=True, help="output of verify.py okset")
    w.add_argument("--round", type=int, required=True)
    w.add_argument("--sample", type=int, default=0)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--confusers", type=int, default=3)
    w.add_argument("--model", default="google/gemma-4-12b-it")
    w.add_argument("--quantization", default=None)
    w.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
    w.add_argument("--temperature", type=float, default=0.0, help="temperature of round 0")
    w.add_argument("--retry-temperature", type=float, default=0.8, help="temperature from round 1 on")
    w.add_argument("--retry-n", type=int, default=4, help="candidates per image from round 1 on")
    w.add_argument("--batch", type=int, default=2048)
    w.add_argument("--max-model-len", type=int, default=4096)
    w.add_argument("--max-seqs", type=int, default=256)
    w.add_argument("--gpu-util", type=float, default=0.90)
    u = sub.add_parser("update")
    u.add_argument("--ranks", action="append", required=True, help="output of retrieval_eval.py score (one per encoder)")
    u.add_argument("--final", action="store_true", help="last round: turn miss into dropped")
    t = sub.add_parser("todo")
    t.add_argument("--all", action="store_true", help="every hit image (rescored together at the end)")
    e = sub.add_parser("export")
    e.add_argument("--to", required=True)
    for x in (w, u, t, e):
        x.add_argument("--state", required=True)
        x.add_argument("--todo", default=None)
        x.add_argument("--max-words", type=int, default=40)
        x.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    {"write": write, "update": update, "todo": todo, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
