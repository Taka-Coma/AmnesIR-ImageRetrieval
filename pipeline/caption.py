"""Write English captions for the Visual Genome images (reading the zips without extracting them).

  python pipeline/caption.py run --zip A.zip [--zip B.zip] --out DIR [--limit N] [--shard i/n] [--backend vllm|hf|dummy]
  python pipeline/caption.py status --zip A.zip [--zip B.zip] --out DIR
  python pipeline/caption.py merge --out DIR --to captions.jsonl

Results are written to DIR/parts/<zip name>/<index>.jsonl, 1,000 images per part. Parts are formed by sorting the
images of a zip by image ID. A part with the full number of lines counts as done and is skipped, so the same command
resumes after an interruption. Parts tried with --limit have too few lines and are redone in the full run.
"""

import argparse
import io
import json
import os
import queue
import sys
import threading
import time
import zipfile
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
# v1 (the first 1,000 images) asked for two or three sentences but produced a median of 87 words.
# 15% said that no people or animals were visible and 13% hedged with words such as "appears", hence v2.
PROMPT = (
    "Describe this photo in English as one detailed paragraph. "
    "Be comprehensive: cover the setting and every clearly visible person, animal, and object, "
    "including appearance, clothing, colors, materials, counts, poses, actions, any readable text, "
    "and where things are relative to each other. "
    "State everything plainly and definitely. Do not use hedging words such as "
    "appears, seems, possibly, likely, probably, or suggesting; if you are unsure about something, leave it out. "
    "Mention only what is present in the photo, never what is absent or not visible. "
    "Do not start with phrases such as \"This photo shows\" or \"This image\"."
)
HEDGE = r"\b(appears?|appearing|seems?|seemingly|possibly|possible|likely|probably|perhaps|suggest(s|ing)?|might|may be)\b"
ABSENT = (r"\b(no (visible |readable |legible |discernible )?(text|writing|signage|people|person|humans?|animals?|one|other)\b"
          r"|no (movement|motion)\b"
          r"|not (visible|legible|readable|discernible)|(is|are) absent|nobody|nothing else)")
LOOKS = r"\bwhat (?:looks|may look|may resemble|resembles)(?: like)?\s+"  # hedge that rephrases a banned word: "what looks like a classroom"
BOILER = r"^(this (photo|image|picture)|the (photo|image|picture) (shows|depicts|captures))"


def image_id(name):
    stem = Path(name).stem
    return int(stem) if stem.isdigit() else stem


def list_images(zpath):
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")) and not n.startswith("__MACOSX")]
    return sorted(names, key=lambda n: (isinstance(image_id(n), str), image_id(n), n))


def chunks_of(zpath, size):
    names = list_images(zpath)
    return [names[i:i + size] for i in range(0, len(names), size)]


def part_path(out, zpath, k):
    return Path(out) / "parts" / Path(zpath).stem / f"{k:05d}.jsonl"


def count_lines(p):
    try:
        with open(p, encoding="utf-8") as f:
            return sum(1 for l in f if l.strip())
    except FileNotFoundError:
        return 0


def plan(a):
    """The (zip, index, image names) parts that are not done yet."""
    todo, total, done = [], 0, 0
    for z in a.zip:
        for k, names in enumerate(chunks_of(z, a.chunk)):
            total += len(names)
            if a.shard and k % a.shard[1] != a.shard[0]:
                continue
            if count_lines(part_path(a.out, z, k)) == len(names):
                done += len(names)
            else:
                todo.append((z, k, names))
    return todo, total, done


def load(zf, name, max_side):
    from PIL import Image
    im = Image.open(io.BytesIO(zf.read(name)))
    im.load()
    w, h = im.size
    im = im.convert("RGB")
    if max(w, h) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    return im, w, h


def loader(todo, limit, max_side, q):
    """Load images in parallel with inference (each thread has its own zip handle)."""
    left = limit
    try:
        open_zip, zf = None, None
        for z, k, names in todo:
            if left is not None and left <= 0:
                break
            if open_zip != z:
                if zf:
                    zf.close()
                zf, open_zip = zipfile.ZipFile(z), z
            if left is not None:
                names = names[:left]
                left -= len(names)
            items = []
            for n in names:
                try:
                    im, w, h = load(zf, n, max_side)
                    items.append((n, im, w, h, None))
                except Exception as e:  # record broken images and continue
                    items.append((n, None, None, None, f"{type(e).__name__}: {e}"))
            q.put((z, k, items))
        if zf:
            zf.close()
    except BaseException as e:
        q.put(e)
        return
    q.put(None)


class Dummy:
    """Stand-in for checking the flow without a GPU."""
    name = "dummy"

    def caption(self, images, prompts=None, samplings=None):
        return [(f"dummy caption {im.size[0]}x{im.size[1]} {(prompts or [''] * len(images))[i][:12]}", "stop", 4)
                for i, im in enumerate(images)]


class VLLM:
    def __init__(self, a):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        self.name, self.SamplingParams = a.model, SamplingParams
        self.proc = AutoProcessor.from_pretrained(a.model)
        self.default = (a.prompt, getattr(a, "system", None), sampling_of(a))
        # By default vLLM estimates memory at startup for an image of the maximum size (about 16,000 tokens), which does not fit on an L4.
        # The images passed in are resized to max_side, so let it estimate with that size.
        mm = {"image": {"count": 1, "width": a.max_side, "height": a.max_side}, "video": 0}
        self.llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
                       max_num_seqs=a.max_seqs, limit_mm_per_prompt=mm, enforce_eager=a.enforce_eager,
                       kv_cache_dtype=a.kv_cache_dtype, seed=0)
        self.cache = {}

    def chat(self, prompt, system):
        key = (prompt, system)
        if key not in self.cache:
            msgs = [{"role": "system", "content": system}] if system else []
            msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]})
            self.cache[key] = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.cache[key]

    def expand(self, sp):
        if not sp.get("bad_words"):
            return sp
        key = tuple(sp["bad_words"])
        if key not in self.cache:
            enc = lambda t: self.proc.tokenizer.encode(t, add_special_tokens=False)
            self.cache[key] = ban_lists(sp["bad_words"], enc)
        forms, bias = self.cache[key]
        return dict(sp, bad_words=forms, logit_bias=bias)

    def caption(self, images, prompts=None, samplings=None):
        """prompts: a list of (instruction, system); samplings: a list of dicts as in sampling_of (both optional)."""
        n = len(images)
        prompts = prompts or [self.default[:2]] * n
        samplings = samplings or [self.default[2]] * n
        reqs = [{"prompt": self.chat(*pr), "multi_modal_data": {"image": im}} for im, pr in zip(images, prompts)]
        sps = [self.SamplingParams(seed=0, **self.expand(sp)) for sp in samplings]
        outs = self.llm.generate(reqs, sps, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason, len(o.outputs[0].token_ids)) for o in outs]


class HF:
    def __init__(self, a):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.name, self.a = torch, a.model, a
        self.model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0",
                                                                 attn_implementation="sdpa").eval()
        self.proc = AutoProcessor.from_pretrained(a.model)
        self.proc.tokenizer.padding_side = "left"
        self.eos = set(filter(None, [self.proc.tokenizer.eos_token_id, self.proc.tokenizer.pad_token_id]))

    def caption(self, images):
        res = []
        for i in range(0, len(images), self.a.batch):
            msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": self.a.prompt}]}]
                    for im in images[i:i + self.a.batch]]
            inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                   return_tensors="pt", padding=True).to("cuda:0")
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=self.a.max_tokens, do_sample=False)
            gen = out[:, inputs["input_ids"].shape[1]:]
            for row in gen.tolist():
                ended = any(t in self.eos for t in row)
                text = self.proc.tokenizer.decode(row, skip_special_tokens=True).strip()
                res.append((text, "stop" if ended or len(row) < self.a.max_tokens else "length", len(row)))
        return res


SAMPLING_DEFAULTS = dict(temperature=0.0, top_p=1.0, top_k=0, presence_penalty=0.0, repetition_penalty=1.0)


def sampling_of(a, v=None):
    """Generation settings; values in v (a compare candidate) take precedence."""
    v = v or {}
    d = {k: v.get(k, getattr(a, k, dflt)) for k, dflt in SAMPLING_DEFAULTS.items()}
    d["max_tokens"] = v.get("max_tokens", a.max_tokens)
    bad = v.get("bad_words", getattr(a, "bad_words", None))
    if bad:
        d["bad_words"] = [w.strip() for w in bad.split(",")] if isinstance(bad, str) else list(bad)
    return d


def ban_lists(words, encode):
    """Turn the banned words into the form vLLM takes.

    vLLM's bad_words also blocks the form with a leading space only when it has the same number of tokens as the form
    without. In Qwen3-VL "appears" is two tokens and " appears" one, so "appears" inside a sentence was not blocked.
    All single-token forms are therefore banned through logit_bias, and multi-token forms are left to bad_words.
    encode maps a string to a list of token ids.
    """
    forms, bias = [], {}
    for w in words:
        for base in dict.fromkeys([w, w[:1].upper() + w[1:]]):
            forms.append(base)
            for f in (base, " " + base):
                ids = encode(f)
                if len(ids) == 1:
                    bias[ids[0]] = -100.0
    return list(dict.fromkeys(forms)), bias


SENT = r"(?<=[.!?])\s+|(?<=[.!?][\"”'’])\s+"  # also split after a sentence that ends in a quote (reads "STOP.")


def unhedge(text):
    """Turn "what looks like a classroom" into "a classroom" (a hedge that avoids the banned words)."""
    import re
    return re.sub(LOOKS, "", text, flags=re.I)


def clean(text):
    """Remove sentences that state that something is not visible.

    A whole paragraph is sometimes written as one sentence joined by semicolons, so sentences are also split at semicolons.
    """
    import re
    out = []
    for sent in re.split(SENT, unhedge(text).strip()):
        parts = [t for t in re.split(r";\s*", sent) if t.strip()]
        keep = [t for t in parts if not re.search(ABSENT, t, re.I)]
        if not keep:
            continue
        joined = "; ".join(t.strip() for t in keep)
        if not re.search(r"[.!?][\"”']?$", joined):
            joined = joined.rstrip(" ,;:") + "."
        out.append(joined)
    return " ".join(out)


def split_caption(text):
    """Split a caption written in two parts, "Summary: ..." and "Details: ...". Returns (None, text) otherwise."""
    import re
    m = re.match(r"\s*\**\s*summary\s*:?\s*\**\s*:?\s*(.+?)\s*\n+\s*\**\s*details\s*:?\s*\**\s*:?\s*(.+?)\s*$", text, re.I | re.S)
    return (m.group(1).strip(), m.group(2).strip()) if m else (None, text.strip())


def repeats(text):
    """The largest number of repetitions of the same clause (4+ words). 3 or more means the output fell into a loop."""
    import re
    parts = [t.strip().lower() for t in re.split(r"[.;,]", text) if len(t.split()) > 3]
    return max((parts.count(t) for t in set(parts)), default=0)


def measure(caps, finishes):
    import re
    import statistics
    words = sorted(len(c.split()) for c in caps)
    pct = lambda n: f"{100 * n / max(len(caps), 1):.0f}%"
    return dict(n=len(caps), words=f"{statistics.median(words):.0f} ({words[len(words) // 10]}-{words[len(words) * 9 // 10]})",
                cut=pct(sum(f == "length" for f in finishes)), loop=pct(sum(repeats(c) >= 3 for c in caps)),
                hedge=pct(sum(bool(re.search(HEDGE, c, re.I)) for c in caps)),
                absent=pct(sum(bool(re.search(ABSENT, c, re.I)) for c in caps)),
                absent_after=pct(sum(bool(re.search(ABSENT, clean(c), re.I)) for c in caps)),
                boiler=pct(sum(bool(re.search(BOILER, c, re.I)) for c in caps)))


def compare(a):
    """Compare prompt candidates on the same images, loading the model once."""
    import random
    variants = json.load(open(a.variants, encoding="utf-8"))
    pool = [(z, n) for z in a.zip for n in list_images(z)]
    pick = sorted(random.Random(a.seed).sample(pool, a.n))
    items = []
    for z in a.zip:
        with zipfile.ZipFile(z) as zf:
            for zz, n in pick:
                if zz == z:
                    try:
                        items.append((n, load(zf, n, a.max_side)[0]))
                    except Exception as e:  # unreadable images are excluded from the comparison
                        print(f"excluded, unreadable: {n} ({type(e).__name__})")
    t0 = time.time()
    model = {"vllm": VLLM, "dummy": lambda a: Dummy()}[a.backend](a)
    print(f"model loaded {time.time() - t0:.0f}s, {len(variants)} candidates x {len(items)} images", flush=True)
    imgs, prompts, sps, tags = [], [], [], []
    for v in variants:
        for n, im in items:
            imgs.append(im)
            prompts.append((v.get("prompt", a.prompt), v.get("system")))
            sps.append(sampling_of(a, v))
            tags.append((v["name"], n))
    t = time.time()
    outs = model.caption(imgs, prompts, sps)
    print(f"generated {time.time() - t:.0f}s", flush=True)
    rows = [dict(variant=vn, file=n, caption=c, finish=f, tokens=k) for (vn, n), (c, f, k) in zip(tags, outs)]
    Path(a.to).parent.mkdir(parents=True, exist_ok=True)
    Path(a.to).with_suffix(".variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.to, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"{'variant':<14}{'words med (10-90%)':<20}{'out tokens':>10}{'cut':>6}{'loop':>6}{'hedge':>7}{'absent':>6}{'after':>6}{'boiler':>6}")
    for v in variants:
        rs = [r for r in rows if r["variant"] == v["name"]]
        m = measure([r["caption"] for r in rs], [r["finish"] for r in rs])
        tok = sum(r["tokens"] for r in rs) / len(rs)
        two = sum(split_caption(r["caption"])[0] is not None for r in rs)
        if two:
            print(f"  ({v['name']}: {two}/{len(rs)} split into summary and details)")
        print(f"{v['name']:<14}{m['words']:<20}{tok:>10.0f}{m['cut']:>6}{m['loop']:>6}{m['hedge']:>7}{m['absent']:>6}"
              f"{m['absent_after']:>6}{m['boiler']:>6}")
    print("More output tokens means slower (v2: about 300 tokens and 0.7 images/s).")
    for n, _ in items[:a.examples]:
        print(f"\n=== {n}")
        for r in rows:
            if r["file"] == n:
                print(f"[{r['variant']}] {r['caption']}\n")


def apply_variant(a, spec):
    """--variant: read a candidate in the compare format and move it into the run settings."""
    path, _, name = spec.partition(":")
    v = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(v, list):
        hit = [x for x in v if x.get("name") == name]
        if len(hit) != 1:
            sys.exit(f"{path} has no candidate {name!r} ({', '.join(x.get('name', '?') for x in v)})")
        v = hit[0]
    unknown = set(v) - {"name", "prompt", "system", "max_tokens", "bad_words"} - set(SAMPLING_DEFAULTS)
    if unknown:
            sys.exit(f"unknown fields in {path}: {', '.join(sorted(unknown))}")
    a.prompt = v.get("prompt", a.prompt)
    a.system = v.get("system", a.system)
    a.max_tokens = v.get("max_tokens", a.max_tokens)
    a.bad_words = v.get("bad_words", a.bad_words)
    for k in SAMPLING_DEFAULTS:
        if k in v:
            setattr(a, k, v[k])


def check_config(a):
    """Record the model and prompt per output folder, so that a run never appends with different settings."""
    cfg = dict(model=a.model, prompt=a.prompt, max_tokens=a.max_tokens, max_side=a.max_side)
    if a.kv_cache_dtype != "auto":  # recorded because it can change the output slightly
        cfg["kv_cache_dtype"] = a.kv_cache_dtype
    if a.system:
        cfg["system"] = a.system
    cfg.update({k: v for k, v in sampling_of(a).items() if k != "max_tokens" and v != SAMPLING_DEFAULTS.get(k)})
    p = Path(a.out) / "config.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old != cfg:
            diff = [k for k in sorted(set(cfg) | set(old)) if cfg.get(k) != old.get(k)]
            sys.exit(f"{p} has different settings ({', '.join(diff)}). Use another --out.")
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


def run(a):
    check_config(a)
    todo, total, done = plan(a)
    print(f"total {total} images, done {done}, left {sum(len(n) for _, _, n in todo)} ({len(todo)} parts)", flush=True)
    if not todo:
        return
    t0 = time.time()
    model = {"vllm": VLLM, "hf": HF, "dummy": lambda a: Dummy()}[a.backend](a)
    print(f"model loaded {time.time() - t0:.0f}s", flush=True)

    q = queue.Queue(maxsize=2)
    threading.Thread(target=loader, args=(todo, a.limit, a.max_side, q), daemon=True).start()
    n_done, t_start = 0, time.time()
    n_left = sum(len(n) for _, _, n in todo) if a.limit is None else min(a.limit, sum(len(n) for _, _, n in todo))
    while True:
        got = q.get()
        if got is None:
            break
        if isinstance(got, BaseException):
            raise got
        z, k, items = got
        t = time.time()
        ok = [(n, im, w, h) for n, im, w, h, err in items if err is None]
        caps = dict(zip([n for n, *_ in ok], model.caption([im for _, im, _, _ in ok]))) if ok else {}
        lines = []
        for n, im, w, h, err in items:
            rec = dict(image_id=image_id(n), file=n, zip=Path(z).name, width=w, height=h)
            if err is None:
                rec.update(caption=caps[n][0], finish=caps[n][1])
            else:
                rec.update(caption=None, finish="error", error=err)
            lines.append(json.dumps(rec, ensure_ascii=False))
        p = part_path(a.out, z, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, p)  # renamed only after writing, so no partial part is left behind

        n_done += len(items)
        rate = n_done / (time.time() - t_start)
        eta = (n_left - n_done) / rate if rate else 0
        bad = sum(1 for *_, e in items if e) + sum(1 for c in caps.values() if c[1] != "stop")
        print(f"[{n_done}/{n_left}] {p.parent.name}/{p.name} {len(items)} images {time.time() - t:.0f}s "
              f"{rate:.2f} images/s, about {eta / 3600:.1f}h left, to check {bad}", flush=True)
        if a.show:
            for line in lines[:a.show]:
                r = json.loads(line)
                print(f"  {r['file']}: {r['caption']}", flush=True)
    print(f"finished: {n_done} images, {(time.time() - t_start) / 60:.1f} min", flush=True)


def status(a):
    todo, total, done = plan(a)
    print(f"total {total} images, done {done} ({100 * done / max(total, 1):.1f}%), left {len(todo)} parts")


def stats(a):
    import re
    import statistics
    rows = [json.loads(l) for p in sorted((Path(a.out) / "parts").glob("*/*.jsonl"))
            for l in open(p, encoding="utf-8") if l.strip()]
    caps = [r["caption"] for r in rows if r["caption"]]
    if not caps:
        sys.exit("no results yet")
    words = sorted(len(c.split()) for c in caps)
    fin = {}
    for r in rows:
        fin[r["finish"]] = fin.get(r["finish"], 0) + 1
    print(f"{len(rows)} captions {fin}")
    print(f"words: median {statistics.median(words):.0f}, 10% {words[len(words) // 10]}, 90% {words[len(words) * 9 // 10]}, max {words[-1]}")
    for name, pat in (("hedge", HEDGE), ("not visible", ABSENT), ("boilerplate opening", BOILER)):
        hit = [c for c in caps if re.search(pat, c, re.I)]
        print(f"{name}: {len(hit)} ({100 * len(hit) / len(caps):.1f}%)")
        for c in hit[:a.examples]:
            m = re.search(pat, c, re.I)
            print(f"    …{c[max(0, m.start() - 60):m.end() + 40]}…")


def merge(a):
    files = sorted((Path(a.out) / "parts").glob("*/*.jsonl"))
    n = bad = 0
    seen = set()
    with open(a.to, "w", encoding="utf-8") as f:
        for p in files:
            for line in open(p, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["file"] in seen:
                    continue
                seen.add(r["file"])
                n += 1
                bad += r["finish"] != "stop"
                if r.get("caption"):
                    summary, details = split_caption(r["caption"])
                    if summary is not None:
                        r["summary"] = unhedge(summary)
                    r["caption_clean"] = clean(details)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {n} captions from {len(files)} parts to {a.to} (to check: {bad}, cut off or unreadable image)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "status"):
        s = sub.add_parser(name)
        s.add_argument("--zip", action="append", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--chunk", type=int, default=1000)
        s.add_argument("--shard", default=None, help="i/n: only the parts whose index modulo n is i")
    r = sub.choices["run"]
    c = sub.add_parser("compare")
    c.add_argument("--zip", action="append", required=True)
    c.add_argument("--variants", required=True, help="JSON of candidates (a list of dicts with name, prompt, system, temperature, ...)")
    c.add_argument("--to", required=True)
    c.add_argument("--n", type=int, default=48)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--examples", type=int, default=2)
    for x in (r, c):
        x.add_argument("--backend", choices=["vllm", "hf", "dummy"], default="vllm")
        x.add_argument("--model", default=DEFAULT_MODEL)
        x.add_argument("--prompt", default=PROMPT)
        x.add_argument("--system", default=None)
        x.add_argument("--max-side", type=int, default=768, help="images with a longer side are resized")
        x.add_argument("--max-tokens", type=int, default=384)
        x.add_argument("--temperature", type=float, default=0.0)
        x.add_argument("--top-p", type=float, default=1.0)
        x.add_argument("--top-k", type=int, default=0)
        x.add_argument("--presence-penalty", type=float, default=0.0)
        x.add_argument("--repetition-penalty", type=float, default=1.0)
        x.add_argument("--bad-words", default=None, help="words not to generate (comma-separated)")
        x.add_argument("--gpu-util", type=float, default=0.90)
        x.add_argument("--max-seqs", type=int, default=64)
        x.add_argument("--max-model-len", type=int, default=4096)
        x.add_argument("--kv-cache-dtype", default="auto", help="fp8 roughly doubles the number of concurrent requests (supported on L4)")
        x.add_argument("--enforce-eager", action="store_true", help="do not use vLLM CUDA graphs (slower, less memory)")
    r.add_argument("--variant", default=None,
                   help="read the prompt from JSON (one compare candidate, or FILE:NAME); overrides prompt, system and generation settings")
    r.add_argument("--limit", type=int, default=None, help="only the first N images, for a trial")
    r.add_argument("--batch", type=int, default=16, help="concurrent images with the hf backend")
    r.add_argument("--show", type=int, default=0, help="print the first N captions of each part")
    t = sub.add_parser("stats")
    t.add_argument("--out", required=True)
    t.add_argument("--examples", type=int, default=2)
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("--to", required=True)
    a = ap.parse_args()
    if getattr(a, "shard", None):
        i, n = map(int, a.shard.split("/"))
        assert 0 <= i < n, a.shard
        a.shard = (i, n)
    if getattr(a, "variant", None):
        apply_variant(a, a.variant)
    for z in getattr(a, "zip", None) or []:
        if not Path(z).exists():
            sys.exit(f"zip not found: {z}")
    {"run": run, "status": status, "stats": stats, "merge": merge, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
