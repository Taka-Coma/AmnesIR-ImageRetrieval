"""Clean up the captions of the full run. Run from the repository root.

  python pipeline/refine.py rewrite  --captions RUN/captions.jsonl --to RUN/rewrite.jsonl
  python pipeline/refine.py contrast --zip A.zip --zip B.zip --captions RUN/captions.jsonl \\
                                     --ranks RUN/rank_qwen3vl-2b.jsonl --to RUN/contrast.jsonl
  python pipeline/refine.py final    --captions RUN/captions.jsonl --rewrite RUN/rewrite.jsonl \\
                                     --contrast RUN/contrast.jsonl --to RUN/captions_final.jsonl

rewrite  Rewrite, text only, the rows that still mention what is not visible ("with no clouds visible",
         "The sky is not directly visible, but ..."). Statements that something is absent are removed, and visible
         properties stated as negations ("no clouds") become positive ("cloudless"); other words are kept. Negation
         words are banned (logit_bias). If the word count changes a lot or quoted text disappears, the rewrite is not
         used and only the sentences with negations are dropped (method="drop").
contrast For rows that missed rank 1, show the VLM the target and the confusing image ranked above it and have it add two
         or three sentences on details only the target has. The rank file comes from retrieval_eval.py score --topk.
         Sentences that refer to the other photo ("compared to the second photograph") and cut-off sentences are
         removed. --dups (output of dups.py) skips rows whose confusing image is a near-duplicate (they cannot be told
         apart). Not used in the released dataset: the additions contained too many fabrications.
final    Merge the captions, rewrite and contrast, adding summary_final, details_final, caption_final and
         addition_final. New paraphrases of absence introduced by the rewrite ("zero people", "entirely obscured"),
         and sky sentences added although the caption said the sky is not visible, are removed here (no GPU).
         --dups ignores additions for rows whose confusing image was a duplicate.

rewrite and contrast append one row at a time, so the same command resumes after an interruption.
"""

import argparse
import json
import queue
import re
import sys
import threading
import time
import zipfile
from pathlib import Path

import caption as C

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM = ("You write exhaustive, factual alt text for photos. "
          "You state only what the photo contains, in direct declarative sentences.")

# Negation detection. Quoted text (signs such as "NO PARKING") and words like "no-parking sign" do not count.
NEG = (r"\b(no(?!-|\.\s?\d)|not|without|nor|none|neither|nothing|nobody|cannot|absent|lacks?|lacking|devoid|unseen|invisible)\b"
       r"|n't\b|\bout of (view|frame|sight)\b")
QUOTED = r"\"[^\"]*\"|“[^”]*”"
# Parts ignored when looking for negations: quoted text and a translation right after it ("DÉFENSE DE FUMER" (No Smoking))
UNQUOTE = r"(?:" + QUOTED + r")(?:\s*\([^)]*\))?"
# Ways of saying "not there" without a negation word. Only sentences newly introduced by a rewrite or addition are removed
# (existing ones such as "a missing tooth" stay).
ABSENT2 = (r"\b(zero|absence|missing|empty of|bare of|free of|hidden from view|implied|implies|imply)\b"
           r"|\b(entirely|completely|fully|largely|mostly) (obscured|hidden|blocked)\b|\bobscured from view\b"
           r"|\b(beyond|outside) the (frame|view|photo|image)\b")
# The original caption says the sky is not visible; a rewrite that adds the sky is a fabrication
SKY_UNSEEN = r"\bsky\b[^.]*\b(not|isn't)\b[^.]*\bvisible\b|\bno (visible )?sky\b|\bsky[^.]*\b(obscured|hidden|out of (view|frame))"
# Phrases in an addition that refer to the other photo
REF = (r"\b(first|second|other|previous|another) (photo|photograph|image|picture|shot)\b"
       r"|\bcompared (to|with)\b|\bunlike\b|\bwhereas\b|\bin contrast\b|\bthan (in )?the (second|other|first)\b")
# Words banned in rewrites and additions (only the forms with a leading space, so that "no" in "Reno" is not broken)
NEG_BAN = ["no", "not", "without", "none", "nor", "neither", "nothing", "nobody", "absent", "lacking",
           "devoid", "unseen", "invisible"]
HEDGE_BAN = ["appears", "appear", "appearing", "seems", "seem", "seemingly", "possibly", "likely", "probably",
             "perhaps", "suggesting", "suggests", "suggest", "might", "apparently", "presumably", "seemed"]
PHRASE_BAN = ["could be", "may be", "looks like", "sense of", "out of view", "out of frame", "not visible"]
CONTRAST_BAN = ["second photo", "second image", "first photo", "first image", "other photo", "other image",
                "second photograph", "first photograph", "compared to", "compared with",
                "Unlike", "unlike", "whereas", "In contrast", "in contrast", "compared", "differs", "distinguish",
                "sets it apart", "set it apart"]

REWRITE_PROMPT = """Edit the photo description below so that every statement is about something the photo shows.
- Delete statements about things that are absent, missing, unseen, or unreadable.
- When a negative phrase expresses a visible quality, state that quality directly: "a blue sky with no clouds" becomes "a cloudless blue sky", "no harsh shadows" becomes "soft, even light", "a tree with no leaves" becomes "a leafless tree", "without color" becomes "in black and white".
- Keep every other word, fact, and quoted text exactly as it is. Add nothing new.
Reply in exactly this format:
Summary: <the edited summary sentence>
Details: <the edited details paragraph>

Summary: {summary}
Details: {details}"""

CONTRAST_PROMPT = """The first image is the photo being described. The second image is a different photo that looks similar.
Current description of the first photo:
{caption}

Write two or three more sentences about the first photo only. Choose visible details of the first photo that the current description leaves out and that tell it apart from the second photo: distinctive objects, colors, patterns, clothing, readable text, counts, poses, positions, background elements, or lighting. Write plain statements about what the first photo contains, without referring to any other photo."""


def split_sents(text):
    """Split into sentences, without splitting at "!" or "." inside quotes."""
    text = text or ""
    quotes = []
    def mask(m):
        quotes.append(m.group(0))
        # a sentence that ends inside quotes and is followed by a capital letter is split there
        nxt = re.match(r"\s+[A-Z“\"]", text[m.end():])
        end = "." if re.search(r"[.!?][\"”]$", m.group(0)) and nxt else "\x00"
        return f"\x00{len(quotes) - 1}{end}"
    masked = re.sub(QUOTED, mask, text)
    unmask = lambda t: re.sub(r"\x00(\d+)[.\x00]", lambda m: quotes[int(m.group(1))], t)
    return [unmask(t) for t in re.split(C.SENT, masked)]


def neg_sentences(text):
    """Sentences that contain a negation (quoted text is ignored)."""
    return [s for s in split_sents(text) if re.search(NEG, re.sub(UNQUOTE, "", s), re.I)]


def has_neg(t):
    return bool(re.search(NEG, re.sub(UNQUOTE, "", t), re.I))


def cut_neg_commas(t):
    """Remove only the comma-separated parts that contain a negation (None if the head of the sentence has one).
    "A man, wearing dark shorts and no shirt, crouches ..." -> "A man, crouches ..."."""
    masked, quotes = t, []
    masked = re.sub(QUOTED, lambda m: quotes.append(m.group(0)) or f"\x00{len(quotes) - 1}\x00", t)
    segs = masked.split(",")
    unmask = lambda x: re.sub(r"\x00(\d+)\x00", lambda m: quotes[int(m.group(1))], x)
    if len(segs) < 2 or has_neg(unmask(segs[0])):
        return None
    keep = [x for x in segs if not has_neg(unmask(x))]
    out = unmask(",".join(keep)).strip()
    out = re.sub(r",\s*(and|or)?\s*([.!?][\"”']?)$", r"\2", out)  # a trailing ", and."
    return out if out and not has_neg(out) else None


def drop_neg(text):
    """Remove the parts with a negation (fallback when the rewrite fails). For each semicolon-separated part, first
    remove only the comma-separated negated pieces, and if that is not possible remove the whole part."""
    out = []
    for sent in split_sents((text or "").strip()):
        parts = [t for t in re.split(r";\s*", sent) if t.strip()]
        keep = []
        for t in parts:
            t = t.strip()
            if not has_neg(t):
                keep.append(t)
            else:
                c = cut_neg_commas(t)
                if c:
                    keep.append(c)
        if keep:
            j = "; ".join(keep)
            j = j[:1].upper() + j[1:]
            out.append(j if re.search(r"[.!?][\"”']?$", j) else j.rstrip(" ,;:") + ".")
    return " ".join(out)


def keep_new(old, new, extra=None):
    """Remove from new (per semicolon-separated part) the parts not in old that match ABSENT2 (and extra)."""
    old = old or ""
    out = []
    for sent in split_sents((new or "").strip()):
        parts = [t.strip() for t in re.split(r";\s*", sent) if t.strip()]
        keep = []
        for t in parts:
            u = re.sub(UNQUOTE, "", t)
            bad = re.search(ABSENT2, u, re.I) or (extra and re.search(extra, u, re.I))
            if not bad or t.rstrip(".!?") in old:
                keep.append(t)
        if keep:
            j = "; ".join(keep)
            j = j[:1].upper() + j[1:]
            out.append(j if re.search(r"[.!?][\"”']?$", j) else j.rstrip(" ,;:") + ".")
    return " ".join(out)


def cut_neg_clause(s):
    """Remove negated phrases from the summary, such as ", with no one present"."""
    return re.sub(r",?\s*\b(with|and|showing|featuring)\s+(no|nothing|nobody)\b[^,.;]*", "", s or "").strip()


# Words a rewrite may newly introduce. Sentences with any other new word are not used (a rewrite once turned
# "overcast ... no clouds" into "cloudless blue sky", changing the content)
SAFE_NEW = set("""a an the and with of in on at to by as is are was its their it they which that this these both all
 only entirely completely fully uniformly uniform plain solid smooth blank unmarked unadorned featureless empty clean
 bare barefoot soft even evenly light lit diffuse diffused gentle black white monochrome grayscale lone single alone
 solitary""".split())
CLOUDLESS_BAD = r"\b(gr[ae]y|overcast|white|hazy|cloudy|dim|dark|stormy|foggy|misty)\b"


def words(t):
    return re.findall(r"[a-z]+", (t or "").lower())


def safe_rephrase(old, new):
    """Whether old (an original sentence with a negation) may be replaced with new."""
    if neg_sentences(new) or re.search(ABSENT2, re.sub(UNQUOTE, "", new), re.I):
        return False
    for q in re.findall(QUOTED, old):
        if q not in new:
            return False
    for w in set(words(new)) - set(words(old)):
        if w == "cloudless":
            if not re.search(r"\bblue\b", old, re.I) or re.search(CLOUDLESS_BAD, old, re.I):
                return False
        elif w not in SAFE_NEW and not (re.fullmatch(r"[a-z]{3,}less", w) and w not in ("unless", "regardless")):
            return False
    return True


def merge_text(old, cands):
    """Use the original sentences as the skeleton. Only a sentence with a negation is replaced with its counterpart in the
    rewrite (the largest word overlap, at least half) if that is a safe paraphrase; otherwise its negated phrase or the sentence is removed."""
    cands = [c for c in split_sents(cands or "") if c.strip()]
    olds = set(split_sents(old))
    cands = [c for c in cands if c not in olds]
    out = []
    for t in split_sents(old):
        if not t.strip():
            continue
        if not neg_sentences(t):
            out.append(t)
            continue
        wt = set(words(t))
        best, score = None, 0.5
        for c in cands:
            wc = set(words(c))
            j = len(wt & wc) / max(1, len(wt | wc))
            if j >= score:
                best, score = c, j
        if best is not None and safe_rephrase(t, best):
            out.append(best)
        else:
            d = drop_neg(t)
            if d:
                out.append(d)
    return " ".join(out)


def polish_rewrite(old_s, old_d, rec):
    """Use only the safe parts of the rewrite, on the skeleton of the original sentences (merge_text). The summary is handled the same way after removing negated phrases."""
    ns, nd = rec.get("summary"), rec.get("details")
    if rec["method"] == "drop":  # the rewrite was not used for this row; use the raw output as a candidate if there is one
        ns, nd = C.split_caption(rec.get("raw") or "")
    d = merge_text(old_d, nd)
    s0 = cut_neg_clause(old_s) if neg_sentences(old_s) else old_s
    s = merge_text(s0, ns) if neg_sentences(s0) else s0
    return (s or s0 or old_s), d


def clean_addition(text, fin):
    """Clean up an addition: remove a cut-off last sentence, sentences referring to the other photo, negations or hedges, and statements of absence."""
    text = C.unhedge(text or "").strip()
    sents = [t for t in split_sents(text) if t.strip()]
    if fin != "stop" and sents and not re.search(r"[.!?][\"”']?$", sents[-1]):
        sents = sents[:-1]
    sents = [t for t in sents if not re.search(REF, re.sub(UNQUOTE, "", t), re.I)]
    sents = list(dict.fromkeys(sents))  # some rows repeat the same sentence because generation looped
    return keep_new("", drop_neg(" ".join(sents)))


def base_parts(r):
    """(summary, details without the statements of absence) from one row of the merge output."""
    summary = r.get("summary")
    details = r.get("caption_clean")
    if details is None:
        s, d = C.split_caption(r.get("caption") or "")
        summary, details = s, C.clean(d)
    return C.unhedge(summary or ""), details or ""


def read_jsonl(path):
    rows = []
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a half-written row from an interruption
                pass
    return rows


def ban_bias(tok, words, phrases):
    """Words that are one token with a leading space (capitalized at the sentence start) go to logit_bias, the rest to bad_words."""
    bias, bad = {}, []
    for w in words:
        for f in (" " + w, " " + w[:1].upper() + w[1:]):
            ids = tok.encode(f, add_special_tokens=False)
            if len(ids) == 1:
                bias[ids[0]] = -100.0
            else:
                bad.append(f.strip())
    return bias, list(dict.fromkeys(bad + phrases))


class Engine:
    def __init__(self, a, images):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        self.proc = AutoProcessor.from_pretrained(a.model)
        mm = {"image": {"count": images, "width": a.max_side, "height": a.max_side}, "video": 0} if images else \
            {"image": 0, "video": 0}
        self.llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
                       max_num_seqs=a.max_seqs, limit_mm_per_prompt=mm, kv_cache_dtype=a.kv_cache_dtype, seed=0)
        self.SP = SamplingParams

    def params(self, max_tokens, words, phrases):
        bias, bad = ban_bias(self.proc.tokenizer, words, phrases)
        return self.SP(temperature=0.0, max_tokens=max_tokens, logit_bias=bias, bad_words=bad, seed=0)

    def prompt(self, text, n_images):
        content = [{"type": "image"}] * n_images + [{"type": "text", "text": text}]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, reqs, sp):
        outs = self.llm.generate(reqs, sp, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs]


class Dummy:
    """Stand-in for checking the flow without a GPU."""

    def params(self, *args):
        return None

    def prompt(self, text, n_images):
        return text

    def generate(self, reqs, sp):
        res = []
        for r in reqs:
            p = r["prompt"] if isinstance(r, dict) else r
            if p.startswith("Edit the photo"):
                s = re.search(r".*\nSummary: (.*)\nDetails: (.*)$", p, re.S)  # the last body, not the format example in the instruction
                fix = lambda t: re.sub(r"\s*with no clouds( visible)?", "", t).replace("is not visible", "is bright")
                res.append((f"Summary: {fix(s.group(1))}\nDetails: {fix(s.group(2))}", "stop"))
            else:
                res.append(("A small red sign hangs on the left wall.", "stop"))
        return res


def make_engine(a, images):
    return Dummy() if a.backend == "dummy" else Engine(a, images)


def check_rewrite(old_s, old_d, text):
    """Whether a rewrite may be used; returns the reason if not."""
    s, d = C.split_caption(text)
    if s is None:
        return None, None, "format"
    old_n, new_n = len((old_s + " " + old_d).split()), len((s + " " + d).split())
    if not 0.6 <= new_n / max(old_n, 1) <= 1.1:
        return s, d, f"length {old_n}->{new_n}"
    for q in re.findall(QUOTED, old_s + " " + old_d):
        if q.strip("\"“”") not in s + " " + d:
            return s, d, f"quote {q}"
    return s, d, None


def rewrite(a):
    rows = read_jsonl(a.captions)
    done = {r["file"] for r in read_jsonl(a.to)}
    todo = []
    for r in rows:
        if r["file"] in done or not r.get("caption"):
            continue
        s, d = base_parts(r)
        if neg_sentences(s) or neg_sentences(d):
            todo.append((r["file"], s, d))
    print(f"rows with negations {len(todo) + len(done)} / {len(rows)}, done {len(done)}, left {len(todo)}", flush=True)
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        return
    eng = make_engine(a, images=0)
    sp = eng.params(a.max_tokens, NEG_BAN + HEDGE_BAN, PHRASE_BAN)
    t0, n, stats = time.time(), 0, {"llm": 0, "drop": 0}
    with open(a.to, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            reqs = [{"prompt": eng.prompt(REWRITE_PROMPT.format(summary=s, details=d), 0)} for _, s, d in chunk]
            for (name, s, d), (text, fin) in zip(chunk, eng.generate(reqs, sp)):
                ns, nd, why = check_rewrite(s, d, text) if fin == "stop" else (None, None, f"finish {fin}")
                if why is None and not (neg_sentences(ns) or neg_sentences(nd)):
                    rec = dict(file=name, summary=ns, details=nd, method="llm")
                else:  # do not use the rewrite; only drop the sentences with negations
                    why = why or "negation left"
                    rec = dict(file=name, summary=drop_neg(ns if why == "negation left" else s) or s,
                               details=drop_neg(nd if why == "negation left" else d), method="drop", why=why,
                               raw=text)
                stats[rec["method"]] += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += len(chunk)
            rate = n / (time.time() - t0)
            print(f"[{n}/{len(todo)}] {rate:.1f} rows/s, about {(len(todo) - n) / rate / 60:.0f} min left, "
                  f"rewritten {stats['llm']}, sentences dropped {stats['drop']}", flush=True)


def load_dups(path):
    """image -> the set of its near-duplicates (output of dups.py)."""
    if not path:
        return {}
    import dups as D
    return D.load_groups(path)


def contrast_targets(a, rows):
    """A list of (row, confusing image). For a row that missed rank 1, the highest image above the target is chosen."""
    ranks = [r for r in read_jsonl(a.ranks) if r.get("field") == a.field]
    if ranks and "top" not in ranks[0]:
        sys.exit(f"{a.ranks} has no top list. Rerun retrieval_eval.py score with --topk 5.")
    by_file = {r["file"]: r for r in rows}
    dup = load_dups(a.dups)
    out = []
    for r in ranks:
        if r["rank"] > a.min_rank and r["file"] in by_file:
            conf = next((t for t in r["top"] if t != r["file"] and t not in dup.get(r["file"], ())), None)
            if conf:
                out.append((by_file[r["file"]], conf, r["rank"]))
    return out


def pair_loader(todo, zips, max_side, batch, q):
    try:
        where = {n: z for z in zips for n in C.list_images(z)}
        zfs = {z: zipfile.ZipFile(z) for z in zips}
        for i in range(0, len(todo), batch):
            items = []
            for r, conf, rk in todo[i:i + batch]:
                try:
                    im = C.load(zfs[where[r["file"]]], r["file"], max_side)[0]
                    ic = C.load(zfs[where[conf]], conf, max_side)[0]
                    items.append((r, conf, rk, im, ic))
                except Exception as e:  # skip unreadable images
                    print(f"unreadable: {r['file']} / {conf}: {e}", flush=True)
            q.put(items)
    except BaseException as e:
        q.put(e)
        return
    q.put(None)


def contrast(a):
    rows = read_jsonl(a.captions)
    done = {r["file"] for r in read_jsonl(a.to)}
    todo = [t for t in contrast_targets(a, rows) if t[0]["file"] not in done]
    print(f"rows to add to {len(todo) + len(done)} (rank of {a.field} below {a.min_rank}), done {len(done)}, left {len(todo)}",
          flush=True)
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        return
    eng = make_engine(a, images=2)
    sp = eng.params(a.max_tokens, NEG_BAN + HEDGE_BAN, PHRASE_BAN + CONTRAST_BAN)
    q = queue.Queue(maxsize=2)
    threading.Thread(target=pair_loader, args=(todo, a.zip, a.max_side, a.batch, q), daemon=True).start()
    t0, n = time.time(), 0
    with open(a.to, "a", encoding="utf-8") as f:
        while True:
            items = q.get()
            if items is None:
                break
            if isinstance(items, BaseException):
                raise items
            if not items:  # none of this pair could be read
                continue
            reqs = []
            for r, conf, rk, im, ic in items:
                s, d = base_parts(r)
                text = CONTRAST_PROMPT.format(caption=(s + " " + d).strip())
                reqs.append({"prompt": eng.prompt(text, 2), "multi_modal_data": {"image": [im, ic]}})
            for (r, conf, rk, _, _), (text, fin) in zip(items, eng.generate(reqs, sp)):
                add = clean_addition(text, fin)
                f.write(json.dumps(dict(file=r["file"], confuser=conf, rank=rk, addition=add, raw=text, finish=fin),
                                   ensure_ascii=False) + "\n")
            f.flush()
            n += len(items)
            rate = n / (time.time() - t0)
            print(f"[{n}/{len(todo)}] {rate:.2f} rows/s, about {(len(todo) - n) / rate / 60:.0f} min left", flush=True)


def final(a):
    rows = read_jsonl(a.captions)
    rw = {r["file"]: r for r in read_jsonl(a.rewrite)} if a.rewrite else {}
    ct = {r["file"]: r for r in read_jsonl(a.contrast)} if a.contrast else {}
    dup = load_dups(a.dups)
    n_dup = sum(1 for f, c in ct.items() if c.get("confuser") in dup.get(f, ()))
    ct = {f: c for f, c in ct.items() if c.get("confuser") not in dup.get(f, ())}
    n_neg_before = n_neg_after = n_rw = n_add = 0
    with open(a.to, "w", encoding="utf-8") as f:
        for r in rows:
            if r.get("caption"):
                s, d = base_parts(r)
                n_neg_before += bool(neg_sentences(s) or neg_sentences(d))
                if r["file"] in rw:
                    s, d = polish_rewrite(s, d, rw[r["file"]])
                    n_rw += 1
                c = ct.get(r["file"])
                add = clean_addition(c.get("raw", c.get("addition")), c.get("finish", "stop")) if c else ""
                if add:
                    d = (d + " " + add).strip()
                    n_add += 1
                n_neg_after += bool(neg_sentences(s) or neg_sentences(d))
                r.update(summary_final=s, details_final=d, caption_final=(s + " " + d).strip(),
                         addition_final=add or "")  # the part appended to details_final (kept apart in verification)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {a.to}. rewritten {n_rw}, with additions {n_add}. "
          f"rows with negations {n_neg_before} -> {n_neg_after}"
          + (f". additions not used for {n_dup} rows whose confusing image was a duplicate" if a.dups else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("rewrite")
    c = sub.add_parser("contrast")
    c.add_argument("--zip", action="append", required=True)
    c.add_argument("--ranks", required=True, help="output of retrieval_eval.py score --topk")
    c.add_argument("--field", default="clean", help="which part's rank to use")
    c.add_argument("--min-rank", type=int, default=1, help="add to rows ranked below this")
    c.add_argument("--dups", default=None, help="output of dups.py; duplicates are never chosen as confusing images")
    for x, mt, bs in ((w, 768, 256), (c, 256, 64)):
        x.add_argument("--captions", required=True, help="output of caption.py merge")
        x.add_argument("--to", required=True)
        x.add_argument("--limit", type=int, default=None, help="only the first N rows, for a trial")
        x.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
        x.add_argument("--model", default=MODEL)
        x.add_argument("--max-tokens", type=int, default=mt)
        x.add_argument("--batch", type=int, default=bs)
        x.add_argument("--max-side", type=int, default=768)
        x.add_argument("--gpu-util", type=float, default=0.90)
        x.add_argument("--max-seqs", type=int, default=64)
        x.add_argument("--max-model-len", type=int, default=4096)
        x.add_argument("--kv-cache-dtype", default="fp8")
    m = sub.add_parser("final")
    m.add_argument("--captions", required=True)
    m.add_argument("--rewrite", default=None)
    m.add_argument("--contrast", default=None)
    m.add_argument("--to", required=True)
    m.add_argument("--dups", default=None, help="output of dups.py; ignore additions whose confusing image was a duplicate")
    a = ap.parse_args()
    {"rewrite": rewrite, "contrast": contrast, "final": final}[a.cmd](a)


if __name__ == "__main__":
    main()
