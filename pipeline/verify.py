"""Check each sentence of a caption against the photo with a VLM of a different family than the captioner (Qwen).
Run from the repository root.

  python pipeline/verify.py run --zip A.zip --zip B.zip --captions RUN/captions_final.jsonl \\
         --model google/gemma-4-12b-it --to RUN/verify_gemma4-12b.jsonl [--sample 300 --controls 2 --ranks ...]
  python pipeline/verify.py okset --combined RUN/verify_combined.jsonl --dups datasets/vg_dups.json \\
         --to RUN/captions_ok.jsonl
  python pipeline/verify.py report --zip A.zip --zip B.zip --captions RUN/captions_final.jsonl \\
         --verify RUN/verify_gemma4-12b.jsonl --out RUN/view_verify_gemma4-12b

run    Split caption_final into sentences (long sentences at semicolons), show the photo with one sentence at a time and
       ask "Is this statement about the photo correct? Answer Yes or No." p_yes = Yes / (Yes + No) is taken from the
       probabilities of the first answer token. Each sentence records its source part (summary, details, or
       addition = an addition by refine.py contrast).
       --controls K mixes in K sentences from the caption of a similar other image (top of --ranks, not a duplicate;
       part="control"). How well they are told apart from correct sentences measures the judge (used in pilots).
       One line per sentence. The same command resumes after an interruption, skipping finished images.
combine Merge the run outputs of two judges. Each sentence gets both p_yes values and p, the mean of the logits, and a
       verdict: ok (both >= 0.5), wrong (both < 0.5) or uncertain (they disagree).
       In a 300-image pilot, sentences that both judges rejected were mostly real errors on inspection, while a
       rejection by only one judge was unreliable.
okset  From the combine output, collect per image only the sentences both judges accepted, as material for the queries.
       One line per image (every captioned image). eligible=true if the summary is ok and at least --min-details
       detail sentences are ok. --dups lists near-duplicates of the photo in dups (treated as the same target).
report Print the p_yes distribution per part, the separation from controls (AUC) and the share of doubtful sentences,
       and write index.html with images and sentences to --out (sentences with low p_yes are colored).
"""

import argparse
import html
import io
import json
import math
import queue
import random
import re
import sys
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import caption as C  # noqa: E402
import refine as R  # noqa: E402

PROMPT = ("Here is one statement from a description of this photo.\n"
          "Statement: {s}\n"
          "Is this statement correct for this photo? Judge only what the statement claims. "
          "Answer with Yes or No.")


def statements(r):
    """A list of (part, sentence). Long sentences are split at semicolons."""
    s = r.get("summary_final") or ""
    d = r.get("details_final") or ""
    add = (r.get("addition_final") or "").strip()
    if add and d.endswith(add):
        d = d[:len(d) - len(add)].strip()
    out = []
    for part, text in (("summary", s), ("details", d), ("addition", add)):
        for sent in R.split_sents(text):
            for t in re.split(r";\s*", sent):
                t = t.strip()
                if len(t.split()) >= 3:
                    out.append((part, t[:1].upper() + t[1:]))
    return out


def read_rows(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("caption_final"):
            rows.append(r)
    return rows


def plan(a, rows):
    """The sentences to ask per image: [(file, [(part, text, src), ...]), ...]."""
    by = {r["file"]: r for r in rows}
    files = [r["file"] for r in rows]
    if a.sample:
        files = random.Random(a.seed).sample(files, min(a.sample, len(files)))
    elif a.limit:
        files = files[:a.limit]
    conf = {}
    if a.controls:
        if not a.ranks:
            sys.exit("--controls needs --ranks (output of retrieval_eval.py score --topk)")
        dup = R.load_dups(a.dups)
        want = set(files)
        for line in open(a.ranks, encoding="utf-8"):
            x = json.loads(line)
            if x["file"] in want and x.get("top") and x["file"] not in conf:
                c = next((t for t in x["top"] if t != x["file"] and t not in dup.get(x["file"], ()) and t in by), None)
                if c:
                    conf[x["file"]] = c
    rng = random.Random(a.seed + 1)
    out = []
    for f in files:
        items = [(p, t, f) for p, t in statements(by[f])]
        if f in conf:
            cs = [t for p, t in statements(by[conf[f]]) if p != "summary"]
            items += [("control", t, conf[f]) for t in rng.sample(cs, min(a.controls, len(cs)))]
        out.append((f, items))
    return out


def image_loader(todo, zips, max_side, q):
    try:
        where = {n: z for z in zips for n in C.list_images(z)}
        zfs = {z: zipfile.ZipFile(z) for z in zips}
        for f, items in todo:
            try:
                im = C.load(zfs[where[f]], f, max_side)[0]
            except Exception as e:
                print(f"unreadable: {f}: {e}", flush=True)
                continue
            q.put((f, items, im))
    except BaseException as e:
        q.put(e)
        return
    q.put(None)


def yes_prob(lp):
    """Yes / (Yes + No) from the top candidates of the first token."""
    y = n = 0.0
    for cand in lp.values():
        t = (cand.decoded_token or "").strip().lower()
        if t == "yes":
            y += math.exp(cand.logprob)
        elif t == "no":
            n += math.exp(cand.logprob)
    return y / (y + n) if y + n > 0 else None


def run(a):
    rows = read_rows(a.captions)
    done = {json.loads(l)["file"] for l in open(a.to, encoding="utf-8") if l.strip()} if Path(a.to).exists() else set()
    todo = [(f, it) for f, it in plan(a, rows) if f not in done]
    n_st = sum(len(it) for _, it in todo)
    print(f"images {len(todo) + len(done)}, done {len(done)}, left {len(todo)} ({n_st} sentences)", flush=True)
    if not todo:
        return
    if a.backend == "dummy":
        gen = None
    else:
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        proc = AutoProcessor.from_pretrained(a.model)
        kw = dict(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
                  max_num_seqs=a.max_seqs, limit_mm_per_prompt={"image": 1}, seed=0)
        if a.quantization:
            kw["quantization"] = a.quantization
        if a.kv_cache_dtype:
            kw["kv_cache_dtype"] = a.kv_cache_dtype
        llm = LLM(**kw)
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=a.logprobs)
        prompts = {}

        def gen(reqs):
            outs = llm.generate(reqs, sp, use_tqdm=False)
            return [(o.outputs[0].text, yes_prob(o.outputs[0].logprobs[0])) for o in outs]

        def make(t):
            if t not in prompts:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(s=t)}]}]
                prompts[t] = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return prompts.pop(t)

    q = queue.Queue(maxsize=64)
    threading.Thread(target=image_loader, args=(todo, a.zip, a.max_side, q), daemon=True).start()
    t0, n_img, n_s, buf = time.time(), 0, 0, []

    def flush(f):
        nonlocal n_img, n_s
        if not buf:
            return
        if gen is None:  # check the flow without a GPU
            res = [("Yes" if p != "control" else "No", 0.9 if p != "control" else 0.2) for _, _, p, _, _ in buf]
        else:
            res = gen([{"prompt": make(t), "multi_modal_data": {"image": im}} for _, im, _, t, _ in buf])
        for (file, _, part, text, src), (ans, p) in zip(buf, res):
            f.write(json.dumps(dict(file=file, part=part, text=text, src=src, answer=ans,
                                    p_yes=None if p is None else round(p, 4)), ensure_ascii=False) + "\n")
        f.flush()
        n_img += len({b[0] for b in buf})
        n_s += len(buf)
        buf.clear()
        rate = n_s / (time.time() - t0)
        print(f"[{n_img}/{len(todo)}] {rate:.1f} sentences/s, about {(n_st - n_s) / rate / 60:.0f} min left", flush=True)

    with open(a.to, "a", encoding="utf-8") as f:
        while True:
            x = q.get()
            if x is None:
                break
            if isinstance(x, BaseException):
                raise x
            file, items, im = x
            buf += [(file, im, part, text, src) for part, text, src in items]
            if len(buf) >= a.batch:
                flush(f)
        flush(f)


def auc(pos, neg):
    """The probability that a correct sentence (pos) gets a higher p_yes than a control (neg)."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def report(a):
    rows = [json.loads(l) for l in open(a.verify, encoding="utf-8") if l.strip()]
    by_part = defaultdict(list)
    for r in rows:
        if r["p_yes"] is not None:
            by_part[r["part"]].append(r["p_yes"])
    none = sum(r["p_yes"] is None for r in rows)
    print(f"sentences {len(rows)} (images {len({r['file'] for r in rows})}), without Yes/No among the top tokens {none}")
    print(f"\n{'part':<10}{'sentences':>10}{'mean p_yes':>11}{'<0.5':>8}{'<0.1':>8}")
    for p in ("summary", "details", "addition", "control"):
        v = by_part.get(p)
        if v:
            print(f"{p:<10}{len(v):>8}{sum(v) / len(v):>11.3f}{sum(x < 0.5 for x in v) / len(v):>8.3f}"
                  f"{sum(x < 0.1 for x in v) / len(v):>8.3f}")
    if by_part.get("control"):
        for p in ("summary", "details", "addition"):
            v = auc(by_part.get(p, []), by_part["control"])
            if v is not None:
                print(f"AUC ({p} vs control): {v:.3f}")
    per_img = defaultdict(list)
    for r in rows:
        if r["part"] != "control" and r["p_yes"] is not None:
            per_img[r["file"]].append(r["p_yes"])
    bad = [f for f, v in per_img.items() if min(v) < 0.5]
    print(f"images with a sentence of p_yes < 0.5: {len(bad)} / {len(per_img)}")
    if not a.out:
        return
    caps = {}
    want = set(per_img)
    for line in open(a.captions, encoding="utf-8"):
        r = json.loads(line)
        if r["file"] in want:
            caps[r["file"]] = r
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zs = [zipfile.ZipFile(z) for z in a.zip]
    where = {n: z for z in zs for n in z.namelist()}
    order = sorted(per_img, key=lambda f: min(per_img[f]))[:a.show]
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["file"]].append(r)
    secs = []
    for k, f in enumerate(order, 1):
        im = C.load(where[f], f, 640)[0]
        name = f"{k:04d}_{f.replace('/', '-')}"
        im.save(out / name, quality=85)
        lis = []
        for r in grouped[f]:
            p = r["p_yes"]
            color = "#c00" if p is not None and p < 0.5 else ("#c80" if p is not None and p < 0.9 else "#333")
            tag = f"[{r['part']}]" + (f" ← {r['src']}" if r["part"] == "control" else "")
            lis.append(f"<li style='color:{color}'><b>{'-' if p is None else f'{p:.2f}'}</b> "
                       f"<span class=t>{html.escape(tag)}</span> {html.escape(r['text'])}</li>")
        secs.append(f"<section><h2>#{k} {html.escape(f)} (min p_yes {min(per_img[f]):.2f})</h2>"
                    f"<img loading=lazy src='{html.escape(name)}'><ol>{''.join(lis)}</ol></section>")
    (out / "index.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Sentence verification</title>"
        "<style>body{font:14px sans-serif;margin:16px;max-width:1100px}section{margin:0 0 32px;"
        "border-bottom:1px solid #ccc;padding-bottom:12px}img{max-width:640px}li{margin:3px 0;line-height:1.4}"
        ".t{color:#888;font-size:12px}h2{font-size:15px}</style>"
        f"<h1>{html.escape(Path(a.verify).name)}: images by their lowest p_yes (red &lt;0.5, orange &lt;0.9)</h1>\n"
        + "\n".join(secs) + "\n", encoding="utf-8")
    print(f"saved {len(secs)} images to {out}/index.html")


def combine(a):
    import math

    def load(path):
        g = defaultdict(list)
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["part"] != "control":
                    g[r["file"]].append(r)
        return g

    A, B = load(a.verify[0]), load(a.verify[1])
    names = a.names or [Path(v).stem.replace("verify_", "") for v in a.verify]
    files = [f for f in A if f in B]
    lg = lambda p: math.log(max(p, 1e-6) / max(1 - p, 1e-6))
    cnt, skipped = defaultdict(int), 0
    per_img = defaultdict(int)
    with open(a.to, "w", encoding="utf-8") as out:
        for f in files:
            if [r["text"] for r in A[f]] != [r["text"] for r in B[f]]:
                skipped += 1  # checked against a different version of the caption
                continue
            for i, (x, y) in enumerate(zip(A[f], B[f])):
                px, py = x["p_yes"], y["p_yes"]
                if px is None or py is None:
                    v, p = "uncertain", None
                else:
                    p = 1 / (1 + math.exp(-(lg(px) + lg(py)) / 2))
                    v = "ok" if px >= 0.5 and py >= 0.5 else ("wrong" if px < 0.5 and py < 0.5 else "uncertain")
                cnt[(x["part"], v)] += 1
                per_img[(f, v)] += 1
                out.write(json.dumps({"file": f, "i": i, "part": x["part"], "text": x["text"],
                                      f"p_{names[0]}": px, f"p_{names[1]}": py,
                                      "p": None if p is None else round(p, 4), "verdict": v}, ensure_ascii=False) + "\n")
    print(f"images {len(files) - skipped} (skipped for a different caption version {skipped}, in only one judge {len(set(A) ^ set(B))})")
    print(f"\n{'part':<10}{'ok':>9}{'uncertain':>11}{'wrong':>9}")
    for part in ("summary", "details", "addition"):
        n = sum(cnt[(part, v)] for v in ("ok", "uncertain", "wrong"))
        if n:
            print(f"{part:<10}" + "".join(f"{cnt[(part, v)] / n:>{w}.3f}" for v, w in (("ok", 9), ("uncertain", 11), ("wrong", 9))))
    imgs = {f for f, _ in per_img}
    print(f"images with a wrong sentence {sum(1 for f in imgs if per_img[(f, 'wrong')])} / {len(imgs)}")
    print(f"saved to {a.to}")


def okset(a):
    img = defaultdict(list)
    for line in open(a.combined, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            img[r["file"]].append(r)
    dups = {}
    if a.dups:
        import dups as D
        dups = D.load_groups(a.dups)
    n = elig = edup = 0
    hist = defaultdict(int)
    with open(a.to, "w", encoding="utf-8") as out:
        for f, rows in img.items():
            rows.sort(key=lambda r: r["i"])
            summ = [r["text"] for r in rows if r["part"] == "summary" and r["verdict"] == "ok"]
            det = [r["text"] for r in rows if r["part"] == "details" and r["verdict"] == "ok"]
            nd = sum(r["part"] == "details" for r in rows)
            e = bool(summ) and len(det) >= a.min_details
            n += 1
            elig += e
            if e:
                hist[min(len(det), 8)] += 1
                edup += bool(dups.get(f))
            out.write(json.dumps({
                "file": f, "eligible": e, "summary": summ[0] if summ else None, "details": det,
                "n_details": nd, "n_ok_details": len(det),
                "n_wrong": sum(r["verdict"] == "wrong" for r in rows),
                "n_uncertain": sum(r["verdict"] == "uncertain" for r in rows),
                "dups": sorted(dups.get(f, ())),
            }, ensure_ascii=False) + "\n")
    print(f"images {n}, eligible {elig} ({elig / max(n, 1):.1%})")
    print("ok detail sentences of eligible images: " + ", ".join(
        f"{k}{'+' if k == 8 else ''} sentences {v}" for k, v in sorted(hist.items())))
    if a.dups:
        print(f"eligible images with duplicates: {edup}")
    print(f"saved to {a.to}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--zip", action="append", required=True)
    r.add_argument("--captions", required=True, help="output of refine.py final")
    r.add_argument("--to", required=True)
    r.add_argument("--model", default="google/gemma-4-12b-it")
    r.add_argument("--quantization", default=None, help="e.g. fp8 (to fit 12B on an L4)")
    r.add_argument("--kv-cache-dtype", default=None)
    r.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
    r.add_argument("--sample", type=int, default=0, help="only N random images (pilot)")
    r.add_argument("--limit", type=int, default=0, help="only the first N images")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--controls", type=int, default=0, help="mix in K sentences from a similar other image (judge pilot)")
    r.add_argument("--ranks", default=None, help="output of retrieval_eval.py score --topk (to pick similar images)")
    r.add_argument("--dups", default=None)
    r.add_argument("--batch", type=int, default=512, help="sentences per request batch")
    r.add_argument("--max-side", type=int, default=896)
    r.add_argument("--max-model-len", type=int, default=4096)
    r.add_argument("--max-seqs", type=int, default=128)
    r.add_argument("--gpu-util", type=float, default=0.90)
    r.add_argument("--logprobs", type=int, default=20)
    p = sub.add_parser("report")
    p.add_argument("--verify", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--zip", action="append", default=[])
    p.add_argument("--out", default=None, help="folder for index.html with images and sentences")
    p.add_argument("--show", type=int, default=200, help="number of images in index.html")
    c = sub.add_parser("combine")
    c.add_argument("--verify", action="append", required=True, help="two run outputs")
    c.add_argument("--names", action="append", default=None, help="two short judge names (default: from the file names)")
    c.add_argument("--to", required=True)
    o = sub.add_parser("okset")
    o.add_argument("--combined", required=True, help="output of combine")
    o.add_argument("--dups", default=None, help="output of dups.py (datasets/vg_dups.json)")
    o.add_argument("--min-details", type=int, default=3)
    o.add_argument("--to", required=True)
    a = ap.parse_args()
    if a.cmd == "combine" and len(a.verify) != 2:
        sys.exit("--verify takes exactly two")
    {"run": run, "report": report, "combine": combine, "okset": okset}[a.cmd](a)


if __name__ == "__main__":
    main()
