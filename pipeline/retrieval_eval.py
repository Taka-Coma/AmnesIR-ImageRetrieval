"""Measure how well a text retrieves its own image (embeddings and ranks over the whole pool).

  python pipeline/retrieval_eval.py embed --zip A.zip [--zip B.zip] --encoder qwen3vl-2b --out emb/qwen3vl-2b
  python pipeline/retrieval_eval.py score --emb emb/qwen3vl-2b --encoder qwen3vl-2b --captions QUERIES.jsonl --field query

embed turns every image into a normalized vector and saves them to emb/<name>/parts/<zip name>/<index>.npy, with the
image paths in a .json of the same name, 1,000 images per part (the same parts as caption.py). Finished parts are
skipped, so the same command resumes after an interruption.

score encodes the texts with the same encoder and counts the rank of the target image among all stored images.
--captions may be a compare output (with a variant column) or a run output (a parts folder).
--field picks the text to score: caption (as is), clean (without sentences stating absence), summary / details
(captions written as "Summary:" and "Details:"), final (caption_final of refine.py final), query (search queries of
query.py and amnesia.py).
--topk K also stores the names of the top K images in the rank file. --files restricts scoring to the listed images.
--dups FILE (output of dups.py) treats near-duplicates of the target as the target: a duplicate ranked above it does
not push it down. The rank counting duplicates is kept as rank_raw.
--extra-emb DIR (repeatable) adds separately embedded images (e.g. the distractors of distract.py) to the pool.
--rivals FILE (JSON {"target": ["rival", ...]}) stores per row, for each rival, whether it scored above the target
(rivals: {name: true/false}). The rivals must be in the pool.

margin measures, for each row of refine.py contrast, similarity(text, target) - similarity(text, confusing image)
per --field.
tokens counts, per variant, the share of queries truncated by the text limit of a CLIP-style encoder
(siglip2-so400m, pe-core-*, fg-clip2-*; no GPU needed).
"""

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import caption as C

ENCODERS = {
    "qwen3vl-2b": "Qwen/Qwen3-VL-Embedding-2B",
    "qwen3vl-8b": "Qwen/Qwen3-VL-Embedding-8B",
    "jina-clip-v2": "jinaai/jina-clip-v2",
    # Encoders not used in the selection. CLIP-style encoders have a text length limit; check the truncated share with tokens first
    "siglip2-so400m": "google/siglip2-so400m-patch14-384",  # 64 tokens (Gemma tokenizer, trained on lowercased text)
    "pe-core-l14": "hf-hub:timm/PE-Core-L-14-336",          # open_clip; check the text limit with tokens
    "pe-core-g14": "hf-hub:timm/PE-Core-bigG-14-448",
    "fg-clip2-so400m": "qihoo360/fg-clip2-so400m",          # fine-grained CLIP-style encoder (SigLIP 2 based); 196 tokens in long-text mode
}
QUERY_INSTRUCTION = "Retrieve images that match the user's description."  # query-side instruction of Qwen3-VL-Embedding
DOC_INSTRUCTION = "Represent the user's input."  # image side (the official default)


def normalize(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class QwenEmb:
    def __init__(self, a):
        from transformers import AutoProcessor
        from vllm import LLM
        name = ENCODERS[a.encoder]
        self.proc = AutoProcessor.from_pretrained(name)
        mm = {"image": {"count": 1, "width": a.max_side, "height": a.max_side}, "video": 0}
        self.llm = LLM(model=name, runner="pooling", dtype="bfloat16", max_model_len=8192,
                       gpu_memory_utilization=a.gpu_util, limit_mm_per_prompt=mm, seed=0)

    def _prompt(self, instruction, content):
        msgs = [{"role": "system", "content": [{"type": "text", "text": instruction}]},
                {"role": "user", "content": content}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def images(self, ims):
        p = self._prompt(DOC_INSTRUCTION, [{"type": "image"}])
        outs = self.llm.embed([{"prompt": p, "multi_modal_data": {"image": im}} for im in ims], use_tqdm=False)
        return normalize([o.outputs.embedding for o in outs])

    def texts(self, ts):
        reqs = [{"prompt": self._prompt(QUERY_INSTRUCTION, [{"type": "text", "text": t}])} for t in ts]
        outs = self.llm.embed(reqs, use_tqdm=False)
        return normalize([o.outputs.embedding for o in outs])


class JinaClip:
    def __init__(self, a):
        import torch
        from transformers import AutoModel
        self.torch = torch
        # loaded as in the official example (passing dtype breaks the jina code); run in a separate environment with transformers 4
        self.m = AutoModel.from_pretrained(ENCODERS[a.encoder], trust_remote_code=True).to("cuda").eval()
        self.bs = a.batch

    def images(self, ims):
        with self.torch.inference_mode():
            return normalize(self.m.encode_image(ims, batch_size=self.bs))

    def texts(self, ts):
        with self.torch.inference_mode():
            return normalize(self.m.encode_text(ts, batch_size=self.bs))


def _feat(x):
    """get_*_features returns a tensor or an output object depending on the transformers version; return the tensor."""
    import torch
    return x if torch.is_tensor(x) else x.pooler_output


class Siglip2:
    """SigLIP 2 (transformers). Texts are lowercased and truncated to 64 tokens (the official usage)."""
    max_len = 64

    def __init__(self, a, load=True):
        import torch
        from transformers import AutoProcessor
        self.torch, self.bs = torch, a.batch
        name = ENCODERS[a.encoder]
        self.proc = AutoProcessor.from_pretrained(name)
        if load:
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda").eval()

    def images(self, ims):
        import numpy as np
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(ims), self.bs):
                x = self.proc(images=ims[i:i + self.bs], return_tensors="pt")
                f = _feat(self.m.get_image_features(pixel_values=x["pixel_values"].to("cuda", self.torch.bfloat16)))
                out.append(f.float().cpu().numpy())
        return normalize(np.concatenate(out))

    def texts(self, ts):
        import numpy as np
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(ts), self.bs):
                x = self.proc(text=[t.lower() for t in ts[i:i + self.bs]], padding="max_length",
                              max_length=self.max_len, truncation=True, return_tensors="pt")
                out.append(_feat(self.m.get_text_features(input_ids=x["input_ids"].to("cuda"))).float().cpu().numpy())
        return normalize(np.concatenate(out))

    def n_tokens(self, ts):
        return [len(self.proc.tokenizer(t.lower())["input_ids"]) for t in ts], self.max_len


class OpenClip:
    """CLIP-style encoders loaded with open_clip (PE-Core). Texts beyond the tokenizer's context_length are truncated."""

    def __init__(self, a, load=True):
        import open_clip
        import torch
        self.torch, self.bs = torch, a.batch
        name = ENCODERS[a.encoder]
        self.tok = open_clip.get_tokenizer(name)
        if load:
            self.m, _, self.pre = open_clip.create_model_and_transforms(name)
            self.m = self.m.to("cuda").eval()

    def _run(self, f, xs):
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            return f(xs.to("cuda")).float().cpu().numpy()

    def images(self, ims):
        import numpy as np
        return normalize(np.concatenate([self._run(self.m.encode_image, self.torch.stack([self.pre(im) for im in ims[i:i + self.bs]]))
                                         for i in range(0, len(ims), self.bs)]))

    def texts(self, ts):
        import numpy as np
        return normalize(np.concatenate([self._run(self.m.encode_text, self.tok(ts[i:i + self.bs]))
                                         for i in range(0, len(ts), self.bs)]))

    def n_tokens(self, ts):
        ids = self.tok(ts, context_length=512)
        return (ids != 0).sum(1).tolist(), self.tok.context_length


class FgClip2:
    """FG-CLIP 2 (trust_remote_code). As in the official usage, the patch limit of an image is set by its size, and texts
    are lowercased and encoded in long-text mode (196 tokens, walk_type="long")."""
    max_len, walk = 196, "long"

    def __init__(self, a, load=True):
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer
        self.torch, self.bs = torch, a.batch
        name = ENCODERS[a.encoder]
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if load:
            from transformers import AutoModelForCausalLM
            self.proc = AutoImageProcessor.from_pretrained(name, trust_remote_code=True)
            self.m = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True)
            self._fix_text_tables()
            self.m = self.m.to("cuda").eval()

    def _fix_text_tables(self):
        """With transformers 5, the non-persistent tables of the text side (position_ids and the long-text mask1/mask2)
        are not initialized and hold garbage or stay empty (verified locally). Rebuild them as the original __init__ does."""
        t, e = self.torch, self.m.text_model.embeddings
        c = self.m.config.text_config
        e.position_ids = t.arange(c.longtext_len).expand((1, -1)).clone()
        e.mask1 = t.zeros([c.longtext_len, 1])
        e.mask1[:c.keep_len, :] = 1
        e.mask2 = 1 - e.mask1

    @staticmethod
    def max_patches(im):  # the official determine_max_value
        v = (im.width // 16) * (im.height // 16)
        return 1024 if v > 784 else 784 if v > 576 else 576 if v > 256 else 256 if v > 128 else 128

    def _run(self, f, x):
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            return _feat(f(x)).float().cpu().numpy()

    def images(self, ims):
        import numpy as np
        from collections import defaultdict
        groups = defaultdict(list)  # batch images with the same patch limit together
        for j, im in enumerate(ims):
            groups[self.max_patches(im)].append(j)
        out = np.zeros((len(ims), 0), dtype=np.float32)
        for mp, js in groups.items():
            for i in range(0, len(js), self.bs):
                part = js[i:i + self.bs]
                x = self.proc(images=[ims[j] for j in part], max_num_patches=mp, return_tensors="pt").to("cuda")
                f = self._run(lambda x: self.m.get_image_features(**x), x)
                if out.shape[1] == 0:
                    out = np.zeros((len(ims), f.shape[1]), dtype=np.float32)
                out[part] = f
        return normalize(out)

    def texts(self, ts):
        import numpy as np
        out = []
        for i in range(0, len(ts), self.bs):
            x = self.tok([t.lower() for t in ts[i:i + self.bs]], padding="max_length", max_length=self.max_len,
                         truncation=True, return_tensors="pt").to("cuda")
            out.append(self._run(lambda x: self.m.get_text_features(**x, walk_type=self.walk), x))
        return normalize(np.concatenate(out))

    def n_tokens(self, ts):
        return [len(self.tok(t.lower())["input_ids"]) for t in ts], self.max_len


class Dummy:
    """Stand-in for checking the flow without a GPU: vectors derived from the file name (images) or the text."""
    dim = 16

    def __init__(self, a=None):
        self.names = None

    @staticmethod
    def vec(key):
        import numpy as np
        seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).standard_normal(Dummy.dim)

    def images(self, ims):
        return normalize([self.vec(im.info["name"]) for im in ims])

    def texts(self, ts):
        return normalize([self.vec(t) for t in ts])


def make_encoder(a):
    if a.encoder == "dummy":
        return Dummy(a)
    if a.encoder.startswith("jina"):
        return JinaClip(a)
    if a.encoder.startswith("siglip2"):
        return Siglip2(a)
    if a.encoder.startswith("pe-core"):
        return OpenClip(a)
    if a.encoder.startswith("fg-clip2"):
        return FgClip2(a)
    return QwenEmb(a)


def tokens(a):
    """Share of queries truncated by the text limit of a CLIP-style encoder, per variant (loads only the tokenizer; no GPU)."""
    import numpy as np
    from collections import defaultdict
    cls = next(c for k, c in [("siglip2", Siglip2), ("pe-core", OpenClip), ("fg-clip2", FgClip2)] if a.encoder.startswith(k))
    enc = cls(a, load=False)
    rows = [r for r in read_captions(a.captions) if field_of(r, a.field[0])]
    n, lim = enc.n_tokens([field_of(r, a.field[0]) for r in rows])
    by = defaultdict(list)
    for r, k in zip(rows, n):
        by[r.get("variant", "-")].append(k)
    print(f"{a.encoder}: limit {lim} tokens (whether start and end markers count depends on the tokenizer)")
    print(f"{'variant':<11}{'n':>7}{'median':>7}{'p90':>6}{'max':>6}{'truncated':>10}")
    for v, ks in sorted(by.items()):
        k = np.array(ks)
        print(f"{v:<11}{len(k):>7}{np.median(k):>6.0f}{np.quantile(k, .9):>7.0f}{k.max():>6}{(k > lim).mean():>8.1%}")


def emb_paths(out, z, k):
    p = Path(out) / "parts" / Path(z).stem / f"{k:05d}"
    return p.with_suffix(".npy"), p.with_suffix(".json")


def embed(a):
    import numpy as np
    todo, total = [], 0
    for z in a.zip:
        for k, names in enumerate(C.chunks_of(z, a.chunk)):
            total += len(names)
            npy, js = emb_paths(a.out, z, k)
            if not (npy.exists() and js.exists() and len(json.loads(js.read_text())) == len(names)):
                todo.append((z, k, names))
    left = sum(len(n) for *_, n in todo)
    print(f"total {total} images, left {left} ({len(todo)} parts)", flush=True)
    if not todo:
        return
    cfg = Path(a.out) / "config.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    want = dict(encoder=a.encoder, model=ENCODERS.get(a.encoder, a.encoder), max_side=a.max_side,
                doc_instruction=DOC_INSTRUCTION)
    if cfg.exists() and json.loads(cfg.read_text()) != want:
        sys.exit(f"{cfg} has different settings. Use another --out.")
    cfg.write_text(json.dumps(want, ensure_ascii=False, indent=1))
    t0 = time.time()
    enc = make_encoder(a)
    print(f"encoder loaded {time.time() - t0:.0f}s", flush=True)

    import queue
    import threading
    q = queue.Queue(maxsize=2)
    threading.Thread(target=C.loader, args=(todo, None, a.max_side, q), daemon=True).start()
    done, t_start = 0, time.time()
    while True:
        got = q.get()
        if got is None:
            break
        if isinstance(got, BaseException):
            raise got
        z, k, items = got
        ok = [(n, im) for n, im, w, h, err in items if err is None]
        for n, im in ok:
            im.info["name"] = n
        vecs = enc.images([im for _, im in ok]) if ok else np.zeros((0, 1), dtype=np.float32)
        npy, js = emb_paths(a.out, z, k)
        npy.parent.mkdir(parents=True, exist_ok=True)
        with open(npy.with_suffix(".tmp"), "wb") as f:
            np.save(f, vecs.astype(np.float16))
        npy.with_suffix(".tmp").replace(npy)
        js.write_text(json.dumps([n for n, _ in ok] + [None] * (len(items) - len(ok))))  # None for unreadable images
        done += len(items)
        rate = done / (time.time() - t_start)
        print(f"[{done}/{left}] {npy.parent.name}/{npy.name} {rate:.1f} images/s, about {(left - done) / rate / 60:.0f} min left", flush=True)


def load_pool(emb_dir):
    import numpy as np
    names, mats = [], []
    for npy in sorted((Path(emb_dir) / "parts").glob("*/*.npy")):
        ns = [n for n in json.loads(npy.with_suffix(".json").read_text()) if n is not None]
        m = np.load(npy)
        assert len(ns) == len(m), npy
        names += ns
        mats.append(m)
    if not mats:
        sys.exit(f"no image vectors in {emb_dir}. Run embed first.")
    return names, np.concatenate(mats).astype(np.float32)


def read_captions(path):
    p = Path(path)
    files = sorted((p / "parts").glob("*/*.jsonl")) if p.is_dir() else [p]
    rows = [json.loads(l) for f in files for l in open(f, encoding="utf-8") if l.strip()]
    return [r for r in rows if r.get("caption") or r.get("query")]


def field_of(r, field):
    if field == "query":  # search queries written by query.py
        return r.get("query")
    summary, details = C.split_caption(r["caption"])
    if field == "caption":
        return r["caption"]
    if field == "final":  # output of refine.py final
        return r.get("caption_final")
    if field == "clean":
        return C.clean(details) if summary is None else C.unhedge(summary) + " " + C.clean(details)
    if field == "summary":
        return summary and C.unhedge(summary)
    if field == "details":
        return C.clean(details)
    raise ValueError(field)


def encode_cached(a, enc, texts, field):
    """Encode the queries. On Colab they are cached on the runtime disk (/content/qcache), so an interrupted scoring run does not redo them."""
    import hashlib
    import numpy as np
    cache = None
    if Path("/content").is_dir():
        h = hashlib.sha1("\n".join([a.encoder, field] + texts).encode("utf-8")).hexdigest()[:16]
        cache = Path("/content/qcache") / f"{a.encoder}_{h}.npy"
        if cache.exists():
            q = np.load(cache)
            if len(q) == len(texts):
                print(f"reading query vectors from {cache}", flush=True)
                return q
    q = np.concatenate([enc.texts(texts[i:i + a.batch]) for i in range(0, len(texts), a.batch)])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, q)
    return q


def score(a):
    import numpy as np
    names, pool = load_pool(a.emb)
    n_base = len(names)
    for d in a.extra_emb or []:
        cfg = json.loads((Path(d) / "config.json").read_text())
        if cfg["encoder"] != a.encoder:
            sys.exit(f"{d} was embedded with {cfg['encoder']}.")
        ns, m = load_pool(d)
        names, pool = names + ns, np.concatenate([pool, m])
    if len(names) > n_base:
        print(f"adding {len(names) - n_base} more images to the pool", flush=True)
    index = {n: i for i, n in enumerate(names)}
    assert len(index) == len(names), "duplicate image names"
    rivals = {}
    if a.rivals:
        for g, rs in json.loads(Path(a.rivals).read_text()).items():
            miss = [r for r in rs if r not in index]
            if miss:
                sys.exit(f"rivals missing from the pool: {miss[:3]}")
            rivals[g] = rs
    rows = [r for r in read_captions(a.captions) if r["file"] in index]
    if a.files:  # score only the listed rows (e.g. to inspect the top images)
        want = set(Path(a.files).read_text().split())
        rows = [r for r in rows if r["file"] in want]
    print(f"searching {len(names)} images, {len(rows)} texts", flush=True)
    enc = make_encoder(a)
    dup = {}
    if a.dups:
        sys.path.insert(0, str(Path(__file__).parent))
        import dups as D
        dup = {index[n]: [index[x] for x in xs if x in index] for n, xs in D.load_groups(a.dups).items() if n in index}
        print(f"{len(dup)} images are in duplicate groups; images of the same group count as the target", flush=True)
    groups = {}
    for field in a.field:
        texts = [(r, field_of(r, field)) for r in rows]
        texts = [(r, t) for r, t in texts if t]
        if not texts:  # summary / details exist only for candidates written in two parts
            continue
        q = encode_cached(a, enc, [t for _, t in texts], field)
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            P = torch.from_numpy(pool).to(dev)  # queries stay on the CPU and go to the GPU 256 at a time (the whole set does not fit)
            own = torch.tensor([index[r["file"]] for r, _ in texts], device=dev)
            ranks, tops, raws, rivs = [], [], [], []
            for i in range(0, len(q), 256):
                s = torch.from_numpy(q[i:i + 256]).to(dev) @ P.T
                o = s.gather(1, own[i:i + 256, None])
                rk = ((s > o).sum(1) + 1).tolist()
                raws += rk
                for r in range(len(rk)):
                    m = dup.get(int(own[i + r]))
                    if m:
                        rk[r] -= int((s[r, m] > o[r, 0]).sum())
                ranks += rk
                for r in range(len(rk)):
                    rv = rivals.get(texts[i + r][0]["file"])
                    rivs.append({x: bool(s[r, index[x]] > o[r, 0]) for x in rv} if rv else None)
                if a.topk:
                    tops += s.topk(a.topk, dim=1).indices.tolist()
        except ImportError:
            s = q @ pool.T
            o = s[np.arange(len(q)), [index[r["file"]] for r, _ in texts]][:, None]
            ranks = ((s > o).sum(1) + 1).tolist()
            raws = list(ranks)
            for r, (row, _) in enumerate(texts):
                m = dup.get(index[row["file"]])
                if m:
                    ranks[r] -= int((s[r, m] > o[r, 0]).sum())
            tops = np.argsort(-s, axis=1)[:, :a.topk].tolist() if a.topk else []
            rivs = [{x: bool(s[r, index[x]] > o[r, 0]) for x in rivals[row["file"]]} if row["file"] in rivals else None
                    for r, (row, _) in enumerate(texts)]
        tops = tops or [None] * len(ranks)
        for (r, _), rk, raw, tp, rv in zip(texts, ranks, raws, tops, rivs):
            top = [names[j] for j in tp] if tp else None
            groups.setdefault((r.get("variant", "-"), field), []).append((r["file"], rk, top, raw, rv))
    print(f"\n{'variant':<16}{'field':<9}{'n':>5}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'med rank':>9}")
    out = []
    for (v, field), lst in groups.items():
        rk = np.array([x[1] for x in lst])
        print(f"{v:<16}{field:<9}{len(rk):>5}{(rk <= 1).mean():>7.3f}{(rk <= 5).mean():>7.3f}{(rk <= 10).mean():>7.3f}"
              f"{(1 / rk).mean():>7.3f}{np.median(rk):>8.0f}")
        out += [dict(variant=v, field=field, file=f, rank=int(x), **({"rank_raw": int(w)} if a.dups else {}),
                     **({"top": t} if t else {}), **({"rivals": rv} if rv else {})) for f, x, t, w, rv in lst]
    if a.to:
        Path(a.to).parent.mkdir(parents=True, exist_ok=True)
        Path(a.to).write_text("\n".join(json.dumps(o) for o in out) + "\n")
        print(f"saved ranks to {a.to}")


def margin(a):
    import numpy as np
    names, pool = load_pool(a.emb)
    index = {n: i for i, n in enumerate(names)}
    sys.path.insert(0, str(Path(__file__).parent))
    pairs = [json.loads(l) for l in open(a.contrast, encoding="utf-8") if l.strip()]
    if a.dups:
        import dups as D
        g = D.load_groups(a.dups)
        pairs = [p for p in pairs if p["confuser"] not in g.get(p["file"], ())]
    caps = {r["file"]: r for r in read_captions(a.captions)}
    pairs = [p for p in pairs if p["file"] in caps and p["file"] in index and p["confuser"] in index]
    print(f"pairs {len(pairs)} ({a.contrast})", flush=True)
    enc = make_encoder(a)
    own = pool[[index[p["file"]] for p in pairs]]
    conf = pool[[index[p["confuser"]] for p in pairs]]
    res = {}
    for field in a.field:
        texts = [field_of(caps[p["file"]], field) or "" for p in pairs]
        q = np.concatenate([enc.texts(texts[i:i + a.batch]) for i in range(0, len(texts), a.batch)])
        res[field] = (q * own).sum(1) - (q * conf).sum(1)
    print(f"\n{'field':<9}{'mean diff':>10}{'med diff':>9}{'target up':>10}")
    for field, m in res.items():
        print(f"{field:<9}{m.mean():>9.4f}{np.median(m):>9.4f}{(m > 0).mean():>9.3f}")
    if len(res) >= 2:
        f0, f1 = list(res)[:2]
        d = res[f1] - res[f0]
        print(f"{f1} - {f0}: margin widened {(d > 0).mean():.3f}, mean {d.mean():+.4f}")
    if a.to:
        Path(a.to).write_text("".join(json.dumps(dict(file=p["file"], confuser=p["confuser"],
                                                      **{f: float(res[f][i]) for f in res})) + "\n"
                                      for i, p in enumerate(pairs)))
        print(f"saved to {a.to}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--zip", action="append", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--chunk", type=int, default=1000)
    s = sub.add_parser("score")
    s.add_argument("--emb", required=True)
    s.add_argument("--captions", required=True)
    s.add_argument("--field", action="append", default=None, choices=["caption", "clean", "summary", "details", "final", "query"])
    s.add_argument("--topk", type=int, default=0, help="also record the names of the top K images")
    s.add_argument("--to", default=None, help="jsonl to write the ranks to")
    s.add_argument("--files", default=None, help="file with one image name per line (score only those rows)")
    s.add_argument("--dups", default=None, help="output of dups.py; near-duplicates of the target count as the target")
    s.add_argument("--extra-emb", action="append", default=None, help="vectors of additional pool images (--out of embed)")
    s.add_argument("--rivals", default=None, help='JSON {"target": ["rival", ...]}; records for each rival whether it scored above the target')
    t = sub.add_parser("tokens", help="share of queries truncated by a CLIP-style encoder (no GPU)")
    t.add_argument("--captions", required=True)
    t.add_argument("--field", action="append", default=None, choices=["caption", "clean", "query"])
    g = sub.add_parser("margin")
    g.add_argument("--emb", required=True)
    g.add_argument("--captions", required=True, help="output of refine.py final")
    g.add_argument("--contrast", required=True, help="output of refine.py contrast (file and confuser)")
    g.add_argument("--field", action="append", default=None, choices=["caption", "clean", "summary", "details", "final"])
    g.add_argument("--dups", default=None, help="drop pairs whose confusing image is a duplicate")
    g.add_argument("--to", default=None)
    for x in (e, s, g, t):
        x.add_argument("--encoder", choices=list(ENCODERS) + ["dummy"], required=True)
        x.add_argument("--max-side", type=int, default=768)
        x.add_argument("--gpu-util", type=float, default=0.85)
        x.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    if a.cmd in ("score", "margin"):
        a.field = a.field or (["caption", "clean"] if a.cmd == "score" else ["clean", "final"])
        cfg = json.loads((Path(a.emb) / "config.json").read_text())
        if cfg["encoder"] != a.encoder:
            sys.exit(f"{a.emb} was embedded with {cfg['encoder']}. Match --encoder.")
    if a.cmd == "tokens":
        a.field = a.field or ["query"]
    {"embed": embed, "score": score, "margin": margin, "tokens": tokens}[a.cmd](a)


if __name__ == "__main__":
    main()
