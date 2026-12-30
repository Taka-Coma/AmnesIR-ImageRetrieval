"""Find near-duplicate photos in Visual Genome. Run from the repository root; no GPU needed.

  python pipeline/dups.py --zip datasets/images.zip --zip datasets/images2.zip \\
                            --emb emb/qwen3vl-2b --to datasets/vg_dups.json

Visual Genome contains copies of the same photo that were only resized or recompressed, and burst shots of the same
scene that are practically indistinguishable. No caption can tell them apart, so scoring treats images of the same group
as the target (retrieval_eval.py score --dups).

1. Compute a dHash (16x16, 256 bits) and a 32x32 color thumbnail of every image.
2. Collect candidate pairs: nearest neighbors of the image embeddings (--emb, top --knn) and pairs that share any of the
   16 16-bit bands of the dHash. Some duplicates have an embedding similarity of only 0.74, so both sources are used.
3. A pair is a duplicate if the mean absolute pixel difference of the thumbnails (0-255) is below --mae and the dHash distance is at most --max-dhash; connected pairs form groups.
   Grayscale versions, recolored versions and versions with overlaid text differ more and are not duplicates (a description can tell them apart).

Output: {"mae": threshold, "groups": [[image, ...], ...], "pairs": [{a, b, sim, dhash, mae}, ...]}.
"""

import argparse
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path


def thumbs(args):
    import numpy as np
    zp, names = args
    from PIL import Image
    z = zipfile.ZipFile(zp)
    out = []
    for n in names:
        try:
            im = Image.open(io.BytesIO(z.read(n)))
            im.draft("RGB", (128, 128))  # decode the JPEG at a reduced size
            im = im.convert("RGB")
            g = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), np.int16)
            h = np.packbits(g[:, 1:] > g[:, :-1])
            t = np.asarray(im.resize((32, 32), Image.BILINEAR), np.uint8)
            out.append((n, h, t))
        except Exception:  # e.g. zero-byte files
            pass
    return out


def knn_pairs(emb, k):
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import retrieval_eval as E
    names, X = E.load_pool(emb)
    pairs = {}
    for i in range(0, len(X), 4096):
        s = X[i:i + 4096] @ X.T
        s[np.arange(len(s)), np.arange(i, i + len(s))] = -1
        idx = np.argpartition(-s, k, axis=1)[:, :k]
        for r, (js, vs) in enumerate(zip(idx, np.take_along_axis(s, idx, 1))):
            for j, v in zip(js, vs):
                a, b = sorted((names[i + r], names[j]))
                pairs[(a, b)] = max(pairs.get((a, b), -1.0), float(v))
        print(f"  nearest neighbors {min(i + 4096, len(X))}/{len(X)}", flush=True)
    return pairs


def band_pairs(names, H, max_bucket):
    import numpy as np
    bits = np.unpackbits(H, axis=1)
    pairs = set()
    for b in range(16):
        key = np.packbits(bits[:, b * 16:(b + 1) * 16], axis=1).view(">u2")[:, 0]
        buckets = defaultdict(list)
        for i, k in enumerate(key):
            buckets[k].append(i)
        for lst in buckets.values():
            if 1 < len(lst) <= max_bucket:  # skip buckets that grew large, e.g. from plain white images
                for x in range(len(lst)):
                    for y in range(x + 1, len(lst)):
                        pairs.add((lst[x], lst[y]))
    return {tuple(sorted((names[i], names[j]))) for i, j in pairs}


def main():
    import numpy as np
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", required=True)
    ap.add_argument("--emb", default=None, help="output of retrieval_eval.py embed (adds candidates)")
    ap.add_argument("--to", required=True)
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--mae", type=float, default=8.0, help="pairs below this are duplicates (chosen by visual inspection)")
    ap.add_argument("--max-dhash", type=int, default=32, help="pairs with a larger dHash distance are not duplicates (excludes e.g. blue sky with a different small subject)")
    ap.add_argument("--max-bucket", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    t0 = time.time()
    jobs = []
    for zp in a.zip:
        ns = [i.filename for i in zipfile.ZipFile(zp).infolist()
              if i.filename.lower().endswith((".jpg", ".jpeg", ".png")) and i.file_size > 0]
        jobs += [(zp, ns[i:i + 500]) for i in range(0, len(ns), 500)]
    names, H, T = [], [], []
    with Pool(a.workers) as p:
        for k, out in enumerate(p.imap_unordered(thumbs, jobs)):
            for n, h, t in out:
                names.append(n), H.append(h), T.append(t)
            if k % 20 == 0:
                print(f"  thumbnails {len(names)} images {time.time() - t0:.0f}s", flush=True)
    H, T = np.stack(H), np.stack(T).astype(np.int16)
    pos = {n: i for i, n in enumerate(names)}
    print(f"thumbnails: {len(names)} images", flush=True)

    sims = knn_pairs(a.emb, a.knn) if a.emb else {}
    cand = set(sims) | band_pairs(names, H, a.max_bucket)
    cand = {c for c in cand if c[0] in pos and c[1] in pos}
    print(f"candidate pairs {len(cand)} (nearest neighbors {len(sims)})", flush=True)

    bits = np.unpackbits(H, axis=1)
    pairs = []
    for x, y in cand:
        i, j = pos[x], pos[y]
        d = int((bits[i] != bits[j]).sum())
        if d > a.max_dhash:
            continue
        m = float(np.abs(T[i] - T[j]).mean())
        if m < a.mae:
            pairs.append(dict(a=x, b=y, sim=round(sims[(x, y)], 4) if (x, y) in sims else None,
                              dhash=d, mae=round(m, 2)))

    par = {}

    def find(v):
        par.setdefault(v, v)
        while par[v] != v:
            par[v] = par[par[v]]
            v = par[v]
        return v

    for p in pairs:
        par[find(p["a"])] = find(p["b"])
    groups = defaultdict(list)
    for v in list(par):
        groups[find(v)].append(v)
    groups = sorted(sorted(g) for g in groups.values())
    Path(a.to).parent.mkdir(parents=True, exist_ok=True)
    Path(a.to).write_text(json.dumps(dict(mae=a.mae, groups=groups, pairs=sorted(pairs, key=lambda p: p["mae"])),
                                     ensure_ascii=False, indent=0))
    sizes = defaultdict(int)
    for g in groups:
        sizes[len(g)] += 1
    print(f"duplicate pairs {len(pairs)}, groups {len(groups)} ({sum(map(len, groups))} images, sizes {dict(sorted(sizes.items()))}) "
          f"saved to {a.to}. {time.time() - t0:.0f}s")


def load_groups(path):
    """image -> the other images of its group (a set)."""
    g = json.loads(Path(path).read_text())["groups"]
    return {n: frozenset(x for x in grp if x != n) for grp in g for n in grp}


if __name__ == "__main__":
    main()
