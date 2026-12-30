"""Score a retrieval run on AmnesIR (standard library only; also included in the data release).

  python evaluate.py --data amnesir-v1 --run my_run.jsonl [--split test] [--track full|distract]
  python evaluate.py --data amnesir-v1 --baseline qwen3vl-2b [--split test] [--track distract]

A run file has one JSON object per line, for each (file, variant) query of the chosen split:
  {"file": "VG_100K/2.jpg", "variant": "swap-50p", "ranking": ["VG_100K/2.jpg", ...]}   # best first
or, if the system already computed it,
  {"file": "VG_100K/2.jpg", "variant": "swap-50p", "rank": 3}

Rank of the target = 1 + the number of images ranked above it, not counting near-duplicates of the target
(duplicates.json) and, in the distract track, not counting the null controls of the target (images that were
edited without a change). A target missing from a truncated ranking counts as not found within its length.
Queries without a line in the run count as not found.

Tracks:
  full      pool = the 108,079 Visual Genome images; all queries of the split.
  distract  pool = the 108,079 images + distractors/images.zip; queries of the gold images in
            distractors/gold.txt, and hit@k over the gold images that have at least one target distractor.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

HITS = [1, 5, 10, 20, 50, 100, 200, 500]
ORDER = ["orig", "para", "omit", "abst", "swap", "gist"]


def jsonl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def vkey(v):
    op, _, lv = v.partition("-")
    return (ORDER.index(op) if op in ORDER else 99, lv.endswith("p"), int(lv.rstrip("p") or 0))


def load(data, split, track):
    data = Path(data)
    split_files = None if split == "all" else set((data / "splits" / f"{split}.txt").read_text().split())
    dup = defaultdict(set)
    for g in json.loads((data / "duplicates.json").read_text())["groups"]:
        for f in g:
            dup[f] |= set(g) - {f}
    nulls, has_target = defaultdict(set), set()
    if track == "distract":
        for r in jsonl(data / "distractors" / "distractors.jsonl"):
            if r["type"] == "null":
                nulls[r["file"]].add(r["name"])
            else:
                has_target.add(r["file"])
        gold = set((data / "distractors" / "gold.txt").read_text().split())
    queries = []
    for r in jsonl(data / "queries.jsonl"):
        f = r["file"]
        if split_files is not None and f not in split_files:
            continue
        if track == "distract" and f not in gold:
            continue
        queries.append((f, r["variant"]))
    return queries, dup, nulls, has_target


def rank_from_row(r, dup, nulls):
    if "rank" in r:
        return r["rank"]
    f, skip, above = r["file"], dup[r["file"]] | nulls[r["file"]], 0
    for x in r["ranking"]:
        if x == f:
            return above + 1
        if x not in skip:
            above += 1
    return math.inf  # not in the (truncated) ranking


def baseline_rows(data, enc, track, nulls):
    name = "ranks.jsonl" if track == "full" else "ranks_distract.jsonl"
    for r in jsonl(Path(data) / "baselines" / name):
        if enc not in r["rank"]:
            continue
        k = r["rank"][enc]
        if track == "distract":  # the stored rank counts the null controls; remove them
            k -= sum(1 for n in r["rivals_above"][enc] if n in nulls[r["file"]])
        yield {"file": r["file"], "variant": r["variant"], "rank": k}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the release folder (amnesir-v1)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="run file (JSON Lines)")
    src.add_argument("--baseline", help="score a stored baseline instead, e.g. qwen3vl-2b")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--track", default="full", choices=["full", "distract"])
    ap.add_argument("--out", help="also write the table as TSV")
    a = ap.parse_args()

    queries, dup, nulls, has_target = load(a.data, a.split, a.track)
    rows = jsonl(a.run) if a.run else baseline_rows(a.data, a.baseline, a.track, nulls)
    got = {}
    for r in rows:
        got[(r["file"], r["variant"])] = rank_from_row(r, dup, nulls)
    by = defaultdict(list)
    missing = 0
    for f, v in queries:
        if a.track == "distract" and f not in has_target:
            continue
        k = got.get((f, v), math.inf)
        missing += k == math.inf and (f, v) not in got
        by[v].append(k)
    head = ["variant", "n"] + [f"hit@{k}" for k in HITS] + ["mrr"]
    lines = ["\t".join(head)]
    print(f"split={a.split} track={a.track} queries={sum(map(len, by.values()))} missing={missing}")
    print(f"{'variant':<11}{'n':>7}" + "".join(f"{'@' + str(k):>7}" for k in HITS) + f"{'mrr':>7}")
    for v in sorted(by, key=vkey):
        ks = by[v]
        hits = [sum(x <= k for x in ks) / len(ks) for k in HITS]
        mrr = sum(1 / x for x in ks) / len(ks)
        print(f"{v:<11}{len(ks):>7}" + "".join(f"{h:>7.3f}" for h in hits) + f"{mrr:>7.3f}")
        lines.append("\t".join([v, str(len(ks))] + [f"{h:.4f}" for h in hits] + [f"{mrr:.4f}"]))
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
