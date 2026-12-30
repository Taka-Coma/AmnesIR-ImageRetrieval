"""Make "distractors" by editing one detail of the target photo, and measure which images the degraded queries confuse
with the target. Run from the repository root.

It uses the substitution table of amnesia.py (the false value of each detail, wrong, and its claim, wrong_claim, both
verified by two judges to contradict the photo) and edits one detail of the target photo to wrong with
Qwen-Image-Edit-2511. The edited details are taken from the start of the same order as amnesia.py build (the usable
details shuffled with f"{seed}:{file}"), so the detail changed by the one-detail variants (omit-1 / abst-1 / swap-1)
always has a distractor.

  python pipeline/distract.py plan   --amnesia <amnesia output> --out D [--per-image 3]
  python pipeline/distract.py edit   --out D --zip images.zip --zip images2.zip      (GPU, diffusers; saved to raw/)
  python pipeline/distract.py paste  --out D --zip images.zip --zip images2.zip      (CPU; pastes back only the changed region)
  python pipeline/distract.py pack   --out D                                          (makes edited.zip)
  python pipeline/distract.py check  --out D --model google/gemma-4-12B-it --name gemma4-12b   (GPU, vLLM)
  python pipeline/distract.py check  --out D --model google/gemma-4-E4B-it --name gemma4-e4b
  python pipeline/distract.py select --out D        (writes the accepted images to distractors.zip and rivals.json)
  python pipeline/retrieval_eval.py embed --zip D/distractors.zip --encoder qwen3vl-2b --out D/emb/qwen3vl-2b
  python pipeline/retrieval_eval.py score --emb emb/qwen3vl-2b --extra-emb D/emb/qwen3vl-2b --rivals D/rivals.json \\
      --captions <amnesia>/variants.jsonl --field query --encoder qwen3vl-2b --dups datasets/vg_dups.json \\
      --to D/rank_qwen3vl-2b.jsonl
  python pipeline/distract.py report --out D

plan    Write the edit instructions to plan.jsonl. Names are edit/<original name>_t<detail index>.jpg.
edit    Read the original photo, edit it as instructed (on an L4: --quant 4bit --offload), resize it back to the original
        size and save it as JPEG (quality --quality) to raw/. Finished edits are skipped. edit_log.jsonl records the
        seconds and the mean difference from the original (0-255).
paste   The edit model redraws the whole photo even when not asked to (dark, noisy photos get a painted texture; it
        happens even for edits that change nothing). So only the regions that differ strongly from the original are
        pasted back. Both images are slightly blurred, the per-pixel maximum difference over channels is taken, and
        pixels above max(--floor, --k x the median difference of the photo) are the changed region. Speckles are
        removed, the region is grown by --grow pixels and blended with a --feather blur. Edits whose changed pixels are
        below --min-core (nothing changed) or whose blended region exceeds --max-area (e.g. the whole photo shifted) are
        not used. Pasted images go to edited/, the list of used edits to pasted.jsonl, the areas to paste_log.jsonl.
        A null control is the no-change edit of the same photo pasted over the same region as an edit
        (edit/<original name>_n<index>.jpg). Its meaning is unchanged and it carries only the redrawing traces, so it
        measures whether the pasting seams or the redrawing help or hurt the target.
check   Ask two texts about each edited image: wrong (wrong_claim: did it change?) and query (the precise query with only
        that detail replaced by wrong: is everything else intact?). Also ask orig (the precise query; should be No).
select  Keep only the images for which both judges answer Yes to wrong and query, and do not both answer Yes to orig
        (an image that still matches the precise query is not a retrieval error even if it ranks above the target).
As a control, one no-change edit per target (raw/<original name>_null.jpg) is also made (not with --no-null). paste turns
        it into null images pasted over the same regions as the edits. They should match the precise query, so if they
        rank above the target less than half the time, the redrawing traces favor the target. check asks only orig, and
        a null is kept when both judges say Yes.
report  hit@k with the distractors in the pool (null controls removed from the pool; counted over the targets that have
        an edited-detail distractor), and per variant the share of distractors ranked above the target, split into
        distractors of a forgotten detail (target) and of another detail (other). With orig both should be low; removing
        the detail should bring target towards one half; with swap, target should rank above.
"""
import argparse
import json
import math
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import amnesia as AM  # noqa: E402
from amnesia import append, load_jsonl  # noqa: E402

HITS = AM.HITS
EDIT_MODEL = "Qwen/Qwen-Image-Edit-2511"
LORA = ("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-{steps}steps-V1.0-bf16.safetensors")
# the same scheduler settings as the official Lightning LoRA code
LIGHTNING_SCHEDULER = dict(
    base_image_seq_len=256, max_image_seq_len=8192,
    base_shift=math.log(3), max_shift=math.log(3),
    num_train_timesteps=1000, shift=1.0, shift_terminal=None,
    time_shift_type="exponential", use_dynamic_shifting=True,
)
INSTRUCTION = (
    "Edit this photo with one small change: {what}. After the edit this must be true: {claim} "
    "Keep everything else exactly the same: the other objects, their colors, sizes and positions, the background, "
    "the lighting, the framing, and the photographic style. Do not add any new objects or text."
)

NULL_INSTRUCTION = (
    "Keep this photo exactly as it is. Do not change anything: the same objects, colors, sizes and positions, "
    "the same background, lighting, framing, and photographic style."
)


def what_of(x, wrong):
    if x["kind"] == "count":
        return f'make it "{wrong}" instead of "{x["phrase"]}"'
    if x["kind"] == "text":
        return f'change the text "{x["phrase"]}" to "{wrong}"'
    return f'change "{x["phrase"]}" to "{wrong}"'


def name_of(file, i):
    """i = None means an edit that changes nothing (null)."""
    return f"edit/{Path(file).with_suffix('')}_" + ("null.jpg" if i is None else f"t{i}.jpg")


def plan(a):
    src, out = Path(a.amnesia), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    verdict, _ = AM.judges(src)
    parsed = {r["file"]: r for r in load_jsonl(src / "parse.jsonl")}
    tables = {r["file"]: r for r in load_jsonl(src / "table.jsonl")}
    files = sorted(f for f in parsed if f in tables)
    skip = set(a.skip_kinds.split(",")) if a.skip_kinds else set()
    if a.sample:  # never pick a photo without an editable detail
        ok = [f for f in files if any(parsed[f]["details"][i]["kind"] not in skip
                                      for i in AM.usable(f, parsed[f], tables[f], verdict)[0])]
        print(f"picking {a.sample} of the {len(ok)} / {len(files)} photos with an editable detail")
        files = sorted(random.Random(a.seed).sample(ok, min(a.sample, len(ok))))
    rows, kinds = [], Counter()
    for f in files:
        p, tb = parsed[f], tables[f]
        idx, _ = AM.usable(f, p, tb, verdict)
        random.Random(f"{a.seed}:{f}").shuffle(idx)  # the same order as amnesia.py build
        for i in [i for i in idx if p["details"][i]["kind"] not in skip][:a.per_image]:
            x, e = p["details"][i], tb["entries"][i]
            q = AM.substitute(p["query"], [(x["span"], e["wrong"])])
            rows.append({"name": name_of(f, i), "file": f, "i": i, "kind": x["kind"], "phrase": x["phrase"],
                         "wrong": e["wrong"], "wrong_claim": e["wrong_claim"], "query": p["query"], "swapped": q,
                         "instruction": INSTRUCTION.format(what=what_of(x, e["wrong"]), claim=e["wrong_claim"])})
            kinds[x["kind"]] += 1
        if a.null:  # control: an edit that changes nothing, to measure whether editing traces or a familiar photo favor the target
            rows.append({"name": name_of(f, None), "file": f, "i": None, "kind": "null", "query": p["query"],
                         "instruction": NULL_INSTRUCTION})
            kinds["null"] += 1
    with open(out / "plan.jsonl", "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} edits from {len(files)} images ({dict(kinds.most_common())}) -> {out / 'plan.jsonl'}")
    (out / "source.json").write_text(json.dumps({"amnesia": str(src), "seed": a.seed}, ensure_ascii=False))


def edit(a):
    from PIL import Image, ImageOps
    import caption as C
    import numpy as np
    out = Path(a.out)
    rows = load_jsonl(out / "plan.jsonl")
    todo = [r for r in rows if not (out / "raw" / r["name"][len("edit/"):]).exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"edits {len(rows)}, left {len(todo)}", flush=True)
    if not todo:
        return
    where = {n: z for z in a.zip for n in C.list_images(z)}
    zfs = {z: zipfile.ZipFile(z) for z in a.zip}
    if a.backend == "dummy":
        def run(im, prompt, seed):  # check the flow without a GPU: change the whole image slightly (like redrawing) and paint a patch if instructed
            from PIL import ImageDraw
            new = ImageOps.posterize(im, 6)
            if prompt != NULL_INSTRUCTION:
                w, h = new.size
                x, y = seed % (w // 2), (seed // 7) % (h // 2)
                ImageDraw.Draw(new).rectangle([x, y, x + w // 6, y + h // 6], fill=(200, 30, 30))
            return new
    else:
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
        kw = dict(torch_dtype=torch.bfloat16)
        if a.steps:
            kw["scheduler"] = FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING_SCHEDULER)
        if a.quant == "4bit":  # quantize to nf4 while loading the official weights (for an L4); the text encoder stays bf16 by default
            from diffusers.quantizers import PipelineQuantizationConfig
            kw["quantization_config"] = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                              "bnb_4bit_compute_dtype": torch.bfloat16},
                components_to_quantize=["transformer"] + (["text_encoder"] if a.quantize_text else []))
        t0 = time.time()
        pipe = QwenImageEditPlusPipeline.from_pretrained(a.model, **kw)
        if a.steps:
            pipe.load_lora_weights(LORA[0], weight_name=LORA[1].format(steps=a.steps))
            if a.quant == "none":  # a LoRA cannot be fused into 4-bit layers, so keep it as an adapter
                pipe.fuse_lora()
        if a.offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        print(f"loaded {time.time() - t0:.0f}s", flush=True)
        call = (dict(num_inference_steps=a.steps, true_cfg_scale=1.0) if a.steps
                else dict(num_inference_steps=40, true_cfg_scale=4.0, negative_prompt=" "))

        def run(im, prompt, seed):
            with torch.inference_mode():
                return pipe(image=[im], prompt=prompt, generator=torch.manual_seed(seed), guidance_scale=1.0,
                            num_images_per_prompt=1, **call).images[0]
    t_start, logs = time.time(), []
    for n, r in enumerate(todo, 1):
        im, w, h = C.load(zfs[where[r["file"]]], r["file"], 10 ** 6)
        t = time.time()
        seed = int.from_bytes(r["name"].encode()[-8:], "little") % 2 ** 31
        new = run(im, r["instruction"], seed).convert("RGB").resize((w, h), Image.LANCZOS)
        dst = out / "raw" / r["name"][len("edit/"):]
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        new.save(tmp, format="JPEG", quality=a.quality)
        tmp.replace(dst)
        diff = float(np.abs(np.asarray(new, dtype=np.int16) - np.asarray(im, dtype=np.int16)).mean())
        logs.append({"name": r["name"], "seconds": round(time.time() - t, 2), "diff": round(diff, 2),
                     "size": [w, h], "model": a.model if a.backend != "dummy" else "dummy", "steps": a.steps,
                     "quant": a.quant + ("+text" if a.quantize_text else "")})
        if len(logs) >= 16 or n == len(todo):
            append(out / "edit_log.jsonl", logs)
            logs = []
            rate = n / (time.time() - t_start)
            print(f"[{n}/{len(todo)}] {rate * 60:.1f} images/min, about {(len(todo) - n) / rate / 60:.0f} min left", flush=True)


def change_mask(orig, new, a):
    """Mask of the regions that differ strongly between the original and the edit (0-1, HxWx1), the share of changed pixels, and the threshold."""
    import numpy as np
    from PIL import Image, ImageFilter
    x = np.asarray(orig.filter(ImageFilter.GaussianBlur(a.blur)), np.float32)
    y = np.asarray(new.filter(ImageFilter.GaussianBlur(a.blur)), np.float32)
    d = np.abs(x - y).max(2)
    thr = max(a.floor, a.k * float(np.median(d)))
    m = Image.fromarray(((d > thr) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    core = float((np.asarray(m) > 0).mean())
    m = m.filter(ImageFilter.MaxFilter(a.grow)).filter(ImageFilter.GaussianBlur(a.feather))
    return np.asarray(m, np.float32)[..., None] / 255, core, thr


def paste(a):
    """Paste back only the changed region of each edit into the original. A null control pastes the same region from the no-change edit."""
    import numpy as np
    from PIL import Image
    import caption as C
    out = Path(a.out)
    rows = load_jsonl(out / "plan.jsonl")
    raw = lambda r: out / "raw" / r["name"][5:]
    nulls = {r["file"]: r for r in rows if r["i"] is None and raw(r).exists()}
    targets = [r for r in rows if r["i"] is not None and raw(r).exists()]
    where = {n: z for z in a.zip for n in C.list_images(z)}
    zfs = {z: zipfile.ZipFile(z) for z in a.zip}
    keep, logs, cnt = [], [], Counter()

    def save(img, name):
        dst = out / "edited" / name[5:]
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        img.save(tmp, format="JPEG", quality=a.quality)
        tmp.replace(dst)
    for n, r in enumerate(targets, 1):
        orig = C.load(zfs[where[r["file"]]], r["file"], 10 ** 9)[0].convert("RGB")
        new = Image.open(raw(r)).convert("RGB")
        if new.size != orig.size:
            new = new.resize(orig.size, Image.LANCZOS)
        m, core, thr = change_mask(orig, new, a)
        area = float(m.mean())
        why = "ok" if a.min_core <= core and area <= a.max_area else ("unchanged" if core < a.min_core else "too wide")
        cnt[why] += 1
        logs.append({"name": r["name"], "core": round(core, 4), "area": round(area, 4), "thr": round(thr, 1), "why": why})
        if why != "ok":
            continue
        o = np.asarray(orig, np.float32)
        save(Image.fromarray((o * (1 - m) + np.asarray(new, np.float32) * m).clip(0, 255).astype(np.uint8)), r["name"])
        keep.append(r)
        nr = nulls.get(r["file"])
        if nr:  # paste the same region from the no-change edit
            nul = Image.open(raw(nr)).convert("RGB")
            if nul.size != orig.size:
                nul = nul.resize(orig.size, Image.LANCZOS)
            name = r["name"].replace(f"_t{r['i']}.jpg", f"_n{r['i']}.jpg")
            save(Image.fromarray((o * (1 - m) + np.asarray(nul, np.float32) * m).clip(0, 255).astype(np.uint8)), name)
            keep.append({"name": name, "file": r["file"], "i": None, "pair": r["i"], "kind": "null", "query": r["query"],
                         "area": round(area, 4)})
        if n % 50 == 0:
            print(f"[{n}/{len(targets)}]", flush=True)
    with open(out / "pasted.jsonl", "w", encoding="utf-8") as fo:
        for r in keep:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "paste_log.jsonl", "w", encoding="utf-8") as fo:
        for g in logs:
            fo.write(json.dumps(g, ensure_ascii=False) + "\n")
    areas = sorted(g["area"] for g in logs if g["why"] == "ok")
    print(f"edits {len(targets)}: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common())
          + (f". median blended area {areas[len(areas) // 2]:.1%}" if areas else "")
          + f". null controls {sum(r['i'] is None for r in keep)}. -> {out / 'pasted.jsonl'}")


def pack(a):
    """Pack edited/ (pasted edits and null controls) into edited.zip (check reads from the zip)."""
    out = Path(a.out)
    names = [r["name"] for r in load_jsonl(out / "pasted.jsonl") if (out / "edited" / r["name"][5:]).exists()]
    write_zip(out / "edited.zip", [(n, out / "edited" / n[5:]) for n in names])
    print(f"packed {len(names)} images into {out / 'edited.zip'}")


def write_zip(path, items):
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
        for n, p in items:
            zf.write(p, n)
    tmp.replace(path)


def check(a):
    """Ask wrong / query / orig about each edited image (asked as in amnesia.py check)."""
    import verify as V
    out = Path(a.out)
    have = set(zipfile.ZipFile(out / "edited.zip").namelist())
    items = defaultdict(list)
    for r in load_jsonl(out / "pasted.jsonl"):
        if r["name"] in have and r["i"] is None:
            items[r["name"]].append(("orig", r["query"]))
        elif r["name"] in have:
            items[r["name"]] += [("wrong", r["wrong_claim"]), ("query", r["swapped"]), ("orig", r["query"])]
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
    threading.Thread(target=V.image_loader, args=(todo, [str(out / "edited.zip")], a.max_side, q), daemon=True).start()
    if a.backend == "dummy":
        def gen(buf):
            import re
            return [("No", 0.2) if (k == "orig" and not re.search(r"_n\d+\.jpg$", f)) or (k == "query" and sum(map(ord, f)) % 4 == 0)
                    else ("Yes", 0.9) for f, _, k, _ in buf]
    else:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(a.model)
        llm, SP = AM.make_llm(a, images=True)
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
    verdict, names = AM.judges(out)
    plan_rows = load_jsonl(out / "pasted.jsonl")
    have = set(zipfile.ZipFile(out / "edited.zip").namelist())
    keep, cnt, by_kind = [], Counter(), defaultdict(Counter)
    for r in plan_rows:
        if r["name"] not in have:
            cnt["not edited"] += 1
            continue
        if r["i"] is None:  # a null control is kept if both judges say Yes to the precise query
            o = verdict(r["name"], "orig")
            why = "ok" if o == "yes" else "broken"
            cnt["null " + why] += 1
            by_kind["null"][why == "ok"] += 1
            if why == "ok":
                keep.append(r)
            continue
        w, q, o = (verdict(r["name"], k) for k in ("wrong", "query", "orig"))
        why = ("unchanged" if w != "yes" else "other details broken" if q != "yes"
               else "still matches the precise query" if o == "yes" else "ok")  # an image that still matches the precise query is not an error even if it ranks above
        cnt[why] += 1
        cnt[f"orig {o}"] += 1
        by_kind[r["kind"]][why == "ok"] += 1
        if why == "ok":
            keep.append(r)
    print(f"judges: {', '.join(names)}. " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
    print("kept share by kind: " + ", ".join(
        f"{k} {c[True] / (c[True] + c[False]):.0%} ({c[True] + c[False]})" for k, c in sorted(by_kind.items())))
    with open(out / "distractors.jsonl", "w", encoding="utf-8") as fo:
        for r in keep:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    rivals = defaultdict(list)
    for r in keep:
        rivals[r["file"]].append(r["name"])
    (out / "rivals.json").write_text(json.dumps(rivals, ensure_ascii=False))
    write_zip(out / "distractors.zip", [(r["name"], out / "edited" / r["name"][5:]) for r in keep])
    diffs = defaultdict(list)
    for g in load_jsonl(out / "edit_log.jsonl"):
        diffs["null" if g["name"].endswith("_null.jpg") else "edit"].append(g["diff"])
    print("mean difference from the original before pasting (0-255): " + ", ".join(
        f"{k} {sum(v) / len(v):.1f} ({len(v)})" for k, v in sorted(diffs.items())))
    print(f"saved {len(keep)} images (for {len(rivals)} targets) to distractors.zip, rivals.json and distractors.jsonl")


def report(a):
    import numpy as np
    out = Path(a.out)
    src = Path(json.loads((out / "source.json").read_text())["amnesia"])
    keep = load_jsonl(out / "distractors.jsonl")
    dname = {(r["file"], r["i"]): r["name"] for r in keep if r["i"] is not None}
    nulls = {r["name"] for r in keep if r["i"] is None}
    variants = {(r["file"], r["variant"]): r for r in load_jsonl(src / "variants.jsonl")}
    files = {r["file"] for r in keep}
    # a null has the same meaning as the target, so hit@k removes nulls from the pool and counts only the targets that have an edited-detail distractor
    hfiles = {r["file"] for r in keep if r["i"] is not None}
    lines = []
    for rp in sorted(out.glob("rank_*.jsonl")):
        enc = rp.stem[5:]
        base = {(r["file"], r["variant"]): r["rank"] for r in load_jsonl(src / f"rank_{enc}.jsonl")}
        rows = [r for r in load_jsonl(rp) if r["file"] in files]
        by_v = defaultdict(list)
        for r in rows:
            by_v[r["variant"]].append(r)
        print(f"\n== {enc} (@k is hit@k with the edited-detail distractors in the pool, over the {len(hfiles)} targets that have one; nulls removed. "
              f"base@k is before adding them. target / other / null is the share ranked above the target of distractors of a forgotten detail / "
              f"of another detail / no-change edits; null is counted over the {len(files)} targets with nulls)")
        print(f"{'variant':<11}{'n':>5}" + "".join(f"{'@' + str(k):>7}" for k in HITS[:4]) + f"{'base@1':>7}{'base@10':>8}"
              + f"{'target':>14}{'other':>14}{'null':>14}")
        order = sorted(by_v, key=lambda v: (["orig", "para", "omit", "abst", "swap", "gist"].index(v.split("-")[0]),
                                            AM_level_key(v)))
        for v in order:
            rk, b, tg, ot, nl = [], [], [], [], []
            for r in by_v[v]:
                vr = variants.get((r["file"], v), {})
                tset = {dname.get((r["file"], t["i"])) for t in vr.get("targets", [])} - {None}
                rv = r.get("rivals") or {}
                for n, above in rv.items():
                    (nl if n in nulls else tg if n in tset else ot).append(above)
                if r["file"] in hfiles:
                    rk.append(r["rank"] - sum(above for n, above in rv.items() if n in nulls))
                    b.append(base.get((r["file"], v), np.nan))
            rk, b = np.array(rk), np.array(b, dtype=float)
            bb = b[~np.isnan(b)]
            b1, b10 = (f"{(bb <= k).mean():.3f}" if len(bb) else "-" for k in (1, 10))
            hit = [f"{(rk <= k).mean():.4f}" if len(rk) else "" for k in HITS]
            cell = lambda xs: f"{np.mean(xs):.3f} ({len(xs):>4})" if xs else f"{'-':>11}"
            print(f"{v:<11}{len(rk):>5}" + "".join(f"{float(h):>7.3f}" if h else f"{'-':>7}" for h in hit[:4])
                  + f"{b1:>7}{b10:>7}" + f"{cell(tg):>14}{cell(ot):>14}{cell(nl):>14}")
            lines.append("\t".join([enc, v, str(len(rk))] + hit
                                   + [b1, b10, f"{np.mean(tg):.4f}" if tg else "",
                                      str(len(tg)), f"{np.mean(ot):.4f}" if ot else "", str(len(ot)),
                                      f"{np.mean(nl):.4f}" if nl else "", str(len(nl))]))
    head = "\t".join(["encoder", "variant", "n"] + [f"hit@{k}" for k in HITS]
                     + ["base_hit@1", "base_hit@10", "target_above", "n_target", "other_above", "n_other",
                        "null_above", "n_null"])
    (out / "summary.tsv").write_text(head + "\n" + "\n".join(lines) + "\n")
    print(f"\nsaved the table to {out / 'summary.tsv'}")


def AM_level_key(v):
    lv = v.split("-", 1)[1] if "-" in v else ""
    return {"": 0, "1": 1, "25p": 2, "50p": 3, "75p": 4, "100p": 5}.get(lv, 9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--amnesia", required=True, help="--out of amnesia.py (parse / table / check_* / variants)")
    p.add_argument("--per-image", type=int, default=3, help="edits per target (from the start of the usable details)")
    p.add_argument("--sample", type=int, default=0, help="pick this many targets (0 = all); photos without an editable detail are never picked")
    p.add_argument("--skip-kinds", default="", help="detail kinds not to edit (comma-separated, e.g. position)")
    p.add_argument("--seed", type=int, default=0, help="the same value as amnesia.py build")
    p.add_argument("--no-null", dest="null", action="store_false", help="do not make the no-change edits (controls)")
    e = sub.add_parser("edit")
    e.add_argument("--zip", action="append", required=True)
    e.add_argument("--model", default=EDIT_MODEL)
    e.add_argument("--steps", type=int, default=4, help="steps of the Lightning LoRA (4 / 8); 0 for no LoRA (40 steps)")
    e.add_argument("--offload", action="store_true", help="when GPU memory is short (offload components to the CPU)")
    e.add_argument("--quant", choices=["none", "4bit"], default="none",
                   help="4bit: quantize the edit transformer to nf4 while loading; use with --offload on an L4")
    e.add_argument("--quantize-text", action="store_true", help="with --quant 4bit, also quantize the text encoder (Qwen2.5-VL) to nf4")
    e.add_argument("--quality", type=int, default=90)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--backend", choices=["diffusers", "dummy"], default="diffusers")
    s = sub.add_parser("paste")
    s.add_argument("--zip", action="append", required=True)
    s.add_argument("--blur", type=float, default=3, help="blur radius applied to both images before the difference (suppresses shifts and noise)")
    s.add_argument("--k", type=float, default=3.0, help="threshold = max(--floor, k x the median difference of the photo)")
    s.add_argument("--floor", type=float, default=40, help="lower bound of the threshold (0-255)")
    s.add_argument("--grow", type=int, default=21, help="how far to grow the changed region (odd, pixels)")
    s.add_argument("--feather", type=float, default=6, help="blur radius of the border")
    s.add_argument("--min-core", type=float, default=0.0005, help="not used if the share of changed pixels is below this")
    s.add_argument("--max-area", type=float, default=0.5, help="not used if the blended region exceeds this share")
    s.add_argument("--quality", type=int, default=90)
    sub.add_parser("pack")
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--quantization", default=None)
    c.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
    c.add_argument("--batch", type=int, default=512)
    c.add_argument("--max-model-len", type=int, default=6144)
    c.add_argument("--max-seqs", type=int, default=128)
    c.add_argument("--gpu-util", type=float, default=0.9)
    c.add_argument("--max-side", type=int, default=896)
    c.add_argument("--logprobs", type=int, default=20)
    sub.add_parser("select")
    sub.add_parser("report")
    for x in sub.choices.values():
        x.add_argument("--out", required=True)
    a = ap.parse_args()
    {"plan": plan, "edit": edit, "paste": paste, "pack": pack, "check": check, "select": select, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
