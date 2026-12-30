"""Build the AmnesIR release files (no GPU needed).

  python pipeline/release.py build --run <work folder> --out <release folder> [--dev-share 0.1]

The inputs are the working outputs (captions, verdicts, precise queries, degraded queries, distractors, ranks); they are
only read. The release folder receives (formats are documented in its README.md):

  splits/dev.txt, splits/test.txt   official split of the target images (near-duplicates stay on the same side)
  precise.jsonl                     precise queries (68,360)
  details.jsonl                     details, false and vague values, their judge probabilities, forgetting order
  queries.jsonl                     degraded queries (every variant, including orig)
  descriptions.jsonl                descriptions of all images with per-statement verdicts (108,079)
  duplicates.json                   near-duplicate groups
  distractors/distractors.jsonl     the distractor subset (images are copied only with --distractor-images)
  baselines/ranks.jsonl             ranks under six encoders (full set)
  baselines/ranks_distract.jsonl    the same for the distractor subset
  baselines/summary_full.tsv, baselines/summary_distract.tsv
  split_stats.json                  balance of dev and test
  README.md, evaluate.py            dataset card (release/card.md) and scorer (evaluate.py)
  LICENSE                           data under CC BY-NC 4.0, code under PolyForm Noncommercial 1.0.0
  SHA256SUMS

The split is decided by the SHA-256 of a representative of each near-duplicate group (its smallest file name). It does
not depend on any random state or input order, and adding photos does not move existing ones.
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import amnesia as AM

VERSION = "amnesir-v1"
JUDGES = ["gemma4-12b", "gemma4-e4b"]
ENCODERS = ["qwen3vl-2b", "jina-clip-v2", "qwen3vl-8b", "fg-clip2-so400m", "pe-core-g14", "siglip2-so400m"]
SELECTION = {"qwen3vl-2b", "jina-clip-v2"}  # encoders used to select the precise queries


# non-commercial research use; redistribution and adaptation allowed
LICENSE = """AmnesIR v1 is released for non-commercial research use.

Data (all .jsonl, .json, .txt and .tsv files)
  Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
  https://creativecommons.org/licenses/by-nc/4.0/legalcode
  Attribution: AmnesIR (citation in README.md) and Visual Genome
  (Krishna et al., IJCV 2017; annotations under CC BY 4.0).

Code (evaluate.py)
  PolyForm Noncommercial License 1.0.0
  https://polyformproject.org/licenses/noncommercial/1.0.0/

Images are not included. The Visual Genome photos are Flickr photos under
their own licenses; obtain them from Visual Genome under its terms.

The texts were generated with Qwen3-VL-8B-Instruct and Gemma 4 (Apache 2.0).
"""


def jl(path):
    """Read, skipping broken lines (left at append boundaries on a synced drive; same as amnesia.load_jsonl)."""
    return AM.load_jsonl(path)


def last_by_file(path):
    """If a file has several rows, use the last one (rows appended by reruns; same as amnesia.py)."""
    return {r["file"]: r for r in jl(path)}


def split_of(key, dev_share):
    h = int(hashlib.sha256(f"{VERSION}|{key}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return "dev" if h < dev_share else "test"


def r4(p):
    return None if p is None else round(p, 4)


class Writer:
    def __init__(self, root):
        self.root, self.files = Path(root), []

    def jsonl(self, rel, rows):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(p, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        self.files.append(rel)
        print(f"{rel}: {n} rows", flush=True)
        return n

    def text(self, rel, s):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(s, encoding="utf-8")
        self.files.append(rel)

    def copy(self, rel, src):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, p)
        self.files.append(rel)

    def checksums(self):
        lines = []
        for rel in sorted(set(self.files)):
            h = hashlib.sha256()
            with open(self.root / rel, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            lines.append(f"{h.hexdigest()}  {rel}\n")
        (self.root / "SHA256SUMS").write_text("".join(lines))


def judge_probs(d):
    """Merge check_<judge>.jsonl into {(file, key): {judge: p_yes}}."""
    P = defaultdict(dict)
    for j in JUDGES:
        for r in jl(Path(d) / f"check_{j}.jsonl"):
            P[(r["file"], r["key"])][j] = r4(r["p_yes"])
    return P


def verdict_of(P):
    def verdict(f, key):
        ps = P.get((f, key), {})
        if len(ps) < len(JUDGES) or any(p is None for p in ps.values()):
            return None
        return "yes" if all(p >= 0.5 for p in ps.values()) else ("no" if all(p < 0.5 for p in ps.values()) else "split")
    return verdict


def level_of(variant):
    return variant.split("-", 1)[1] if "-" in variant else None


def build(a):
    run = Path(a.run)
    full, sub = run / "queries" / "amnesia_full", run / "distract" / "sub2k"
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        sys.exit(f"{out} is not empty (use --overwrite)")
    W = Writer(out)

    # --- precise queries and split ---
    precise = last_by_file(run / "queries" / "precise_final.jsonl")
    dup_groups = json.loads(Path(a.dups).read_text())["groups"]
    rep = {}
    for g in dup_groups:
        for f in g:
            rep[f] = min(g)
    split = {f: split_of(rep.get(f, f), a.dev_share) for f in precise}
    for s in ("dev", "test"):
        W.text(f"splits/{s}.txt", "".join(f + "\n" for f in sorted(precise) if split[f] == s))
    W.jsonl("precise.jsonl", ({"file": f, "split": split[f], "query": r["query"], "words": r["words"],
                               "round": r["round"], "dups": r["dups"],
                               "selection_rank": {"qwen3vl-2b": r["rank_qwen"], "jina-clip-v2": r["rank_jina"]}}
                              for f, r in sorted(precise.items())))
    W.text("duplicates.json", json.dumps({"groups": dup_groups}, ensure_ascii=False, indent=0))

    # --- details and substitution table ---
    print("reading verdicts...", flush=True)
    P = judge_probs(full)
    verdict = verdict_of(P)
    parsed, tables = last_by_file(full / "parse.jsonl"), last_by_file(full / "table.jsonl")
    order_of = {}

    def detail_rows():
        for f in sorted(parsed):
            p = parsed[f]
            if f not in precise or f not in tables:
                continue
            idx, _ = AM.usable(f, p, tables[f], verdict)
            random.Random(f"{a.seed}:{f}").shuffle(idx)  # the same forgetting order as amnesia.py build
            order_of[f] = idx
            ds = []
            for i, (x, e) in enumerate(zip(p["details"], tables[f]["entries"])):
                d = {"i": i, "phrase": x["phrase"], "kind": x["kind"], "span": x["span"], "usable": i in idx}
                if e is not None:
                    d |= {k: e[k] for k in ("wrong", "wrong_claim", "vague", "vague_claim")}
                    d |= {"p_wrong": P.get((f, f"t{i}#wrong")), "p_vague": P.get((f, f"t{i}#vague"))}
                ds.append(d)
            yield {"file": f, "split": split[f], "query": p["query"], "main": p["main"], "order": idx, "details": ds}
    W.jsonl("details.jsonl", detail_rows())

    # --- degraded queries ---
    mism = Counter()

    def query_rows():
        for r in jl(full / "variants.jsonl"):
            f, v = r["file"], r["variant"]
            tg = r.get("targets", [])
            if tg and [t["i"] for t in tg] != order_of.get(f, [])[:len(tg)]:
                mism["targets differ from the forgetting order"] += 1
            y = {"file": f, "split": split[f], "variant": v, "op": r["op"], "level": level_of(v), "k": r["k"],
                 "query": r["query"], "words": len(r["query"].split()),
                 "targets": [{"i": t["i"], "phrase": t["phrase"], "kind": t["kind"], "span": t["span"]} for t in tg],
                 "claims": r.get("claims", [])}
            # orig, para, gist and omit were checked as whole queries against the photo; swap and abst through the one-sentence claims
            y["p_query"] = None if r["op"] in AM.SUBST else P.get((f, v))
            yield y
    W.jsonl("queries.jsonl", query_rows())
    if mism:
        print("warning: " + ", ".join(f"{k} {n}" for k, n in mism.items()))
    del P

    # --- descriptions of all images ---
    caps = last_by_file(run / "captions_final.jsonl")
    ok = last_by_file(run / "captions_ok.jsonl")
    sents = defaultdict(list)
    for r in jl(run / "verify_combined.jsonl"):
        sents[r["file"]].append({"i": r["i"], "part": r["part"], "text": r["text"],
                                 "p": {j: r4(r.get(f"p_{j}")) for j in JUDGES}, "verdict": r["verdict"]})

    def desc_rows():
        for f in sorted(ok):
            c = caps[f]
            yield {"file": f, "image_id": c["image_id"], "width": c["width"], "height": c["height"],
                   "summary": c["summary"], "description": c["caption_clean"],
                   "sentences": sorted(sents.get(f, []), key=lambda s: s["i"]),
                   "eligible": ok[f]["eligible"], "dups": ok[f]["dups"]}
    W.jsonl("descriptions.jsonl", desc_rows())
    del sents, caps

    # --- distractors ---
    PD = judge_probs(sub)
    keep = jl(sub / "distractors.jsonl")
    area = {r["name"]: r for r in jl(sub / "paste_log.jsonl")}
    W.jsonl("distractors/distractors.jsonl", (
        {"name": r["name"], "file": r["file"], "split": split[r["file"]],
         "type": "null" if r["i"] is None else "target", "i": r["i"], "pair": r.get("pair"),
         "kind": r["kind"], "phrase": r.get("phrase"), "wrong": r.get("wrong"), "wrong_claim": r.get("wrong_claim"),
         "instruction": r.get("instruction"),
         "pasted_area": area.get(r["name"], {}).get("area", r.get("area")),
         "p": {k: PD.get((r["name"], k)) for k in (("orig",) if r["i"] is None else ("wrong", "query", "orig"))}}
        for r in keep))
    W.text("distractors/gold.txt", "".join(f + "\n" for f in sorted({r["file"] for r in keep})))
    if a.distractor_images:
        W.copy("distractors/images.zip", sub / "distractors.zip")

    # --- baseline ranks ---
    def ranks(d, extra):
        R = {}
        for e in ENCODERS:
            p = Path(d) / f"rank_{e}.jsonl"
            if not p.exists():
                print(f"warning: {p} is missing")
                continue
            for r in jl(p):
                y = R.setdefault((r["file"], r["variant"]), {"file": r["file"], "split": split[r["file"]],
                                                              "variant": r["variant"], "rank": {}} | (
                    {"rivals_above": {}} if extra else {}))
                y["rank"][e] = r["rank"]
                if extra:
                    y["rivals_above"][e] = sorted(n for n, up in r.get("rivals", {}).items() if up)
        return [R[k] for k in sorted(R)]
    W.jsonl("baselines/ranks.jsonl", ranks(full, False))
    W.jsonl("baselines/ranks_distract.jsonl", ranks(sub, True))
    W.copy("baselines/summary_full.tsv", full / "summary.tsv")
    W.copy("baselines/summary_distract.tsv", sub / "summary.tsv")

    # --- balance of the split ---
    stats = split_stats(out, split, order_of, keep)
    W.text("split_stats.json", json.dumps(stats, ensure_ascii=False, indent=1))
    here = Path(__file__).parent
    W.copy("README.md", here.parent / "release" / "card.md")  # dataset card
    W.text("LICENSE", LICENSE)
    W.copy("evaluate.py", here.parent / "evaluate.py")      # scorer (standard library only)
    W.checksums()
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def split_stats(out, split, order_of, keep):
    S = defaultdict(lambda: defaultdict(Counter))
    for f, s in split.items():
        S[s]["n"]["images"] += 1
        S[s]["usable_details"][min(len(order_of.get(f, [])), 12)] += 1
    for r in jl(out / "details.jsonl"):
        for d in r["details"]:
            if d["usable"]:
                S[r["split"]]["kinds"][d["kind"]] += 1
    for r in jl(out / "queries.jsonl"):
        S[r["split"]]["variants"][r["variant"]] += 1
    hit = defaultdict(lambda: defaultdict(Counter))
    for r in jl(out / "baselines" / "ranks.jsonl"):
        if r["variant"] in ("orig", "swap-100p", "omit-100p", "abst-100p", "gist"):
            for e, k in r["rank"].items():
                h = hit[r["split"]][f"{e}/{r['variant']}"]
                h["n"] += 1
                h["hit1"] += k <= 1
                h["hit10"] += k <= 10
    for r in keep:
        S[split[r["file"]]]["distractors"]["null" if r["i"] is None else "target"] += 1
    res = {}
    for s in ("dev", "test"):
        res[s] = {k: dict(v) for k, v in S[s].items()}
        tot = sum(res[s]["kinds"].values())
        res[s]["kind_share"] = {k: round(n / tot, 4) for k, n in sorted(res[s]["kinds"].items())}
        res[s]["hit"] = {k: {"hit@1": round(h["hit1"] / h["n"], 4), "hit@10": round(h["hit10"] / h["n"], 4), "n": h["n"]}
                         for k, h in sorted(hit[s].items())}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--run", required=True, help="working output folder, e.g. captions/vg-qwen3vl8b-v3")
    b.add_argument("--dups", default="datasets/vg_dups.json")
    b.add_argument("--out", required=True)
    b.add_argument("--dev-share", type=float, default=0.1)
    b.add_argument("--seed", type=int, default=0, help="--seed of amnesia.py build (forgetting order)")
    b.add_argument("--distractor-images", action="store_true", help="also copy the distractor zip (derived from the photos)")
    b.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    build(a)


if __name__ == "__main__":
    main()
