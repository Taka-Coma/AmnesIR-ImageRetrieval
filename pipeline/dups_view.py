"""Save each duplicate pair found by dups.py as one side-by-side image, for visual inspection.

  python pipeline/dups_view.py --zip datasets/images.zip --zip datasets/images2.zip \\
                                 --dups datasets/vg_dups.json --out datasets/vg_dups_view

File names are "index_maeDiff_dDistance_group.jpg". Pairs are sorted by color difference (mae), so the later ones are
the less certain duplicates. Open index.html in the same folder to browse them all.
"""

import argparse
import html
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", required=True)
    ap.add_argument("--dups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=480, help="long side of each image")
    a = ap.parse_args()

    d = json.loads(Path(a.dups).read_text())
    gid = {n: i for i, g in enumerate(d["groups"]) for n in g}
    zs = [zipfile.ZipFile(z) for z in a.zip]
    where = {n: z for z in zs for n in z.namelist()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(n):
        im = Image.open(io.BytesIO(where[n].read(n))).convert("RGB")
        size = im.size
        im.thumbnail((a.size, a.size))
        return im, size

    rows = []
    for k, p in enumerate(d["pairs"], 1):
        (ia, sa), (ib, sb) = load(p["a"]), load(p["b"])
        top = 44
        canvas = Image.new("RGB", (ia.width + ib.width + 12, max(ia.height, ib.height) + top), "white")
        canvas.paste(ia, (0, top))
        canvas.paste(ib, (ia.width + 12, top))
        dr = ImageDraw.Draw(canvas)
        sim = f"{p['sim']:.3f}" if p["sim"] is not None else "-"
        dr.text((4, 2), f"#{k}  mae={p['mae']}  dhash={p['dhash']}  sim={sim}  group={gid[p['a']]}", fill="red")
        dr.text((4, 22), f"{p['a']} {sa[0]}x{sa[1]}", fill="black")
        dr.text((ia.width + 16, 22), f"{p['b']} {sb[0]}x{sb[1]}", fill="black")
        name = f"{k:04d}_mae{p['mae']:.2f}_d{p['dhash']:02d}_g{gid[p['a']]:03d}.jpg"
        canvas.save(out / name, quality=85)
        rows.append((name, p))
        if k % 100 == 0:
            print(f"{k}/{len(d['pairs'])}", flush=True)

    items = "\n".join(
        f'<figure><img loading="lazy" src="{html.escape(n)}"><figcaption>{html.escape(n)} — '
        f'{html.escape(p["a"])} / {html.escape(p["b"])}</figcaption></figure>' for n, p in rows)
    (out / "index.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>VG duplicates</title>"
        "<style>body{font:13px sans-serif;margin:16px}figure{margin:0 0 24px}img{max-width:100%}</style>"
        f"<h1>{len(rows)} duplicate pairs (by increasing mae)</h1>\n{items}\n", encoding="utf-8")
    print(f"saved {len(rows)} pairs to {out} (browse with index.html)")


if __name__ == "__main__":
    main()
