"""Show the queries (captions) that missed, with the target image and the top-ranked images.

  python pipeline/rank_view.py --zip datasets/images.zip --zip datasets/images2.zip \\
      --captions captions/vg-qwen3vl8b-v3/captions_final.jsonl \\
      --ranks captions/vg-qwen3vl8b-v3/rank_qwen3vl-2b_hard.jsonl --field final \\
      --out captions/vg-qwen3vl8b-v3/view_hard_qwen

--ranks is the output of retrieval_eval.py score --topk K. For each row it saves one image "target | 1st | 2nd | 3rd"
(index_rank_name.jpg) and lists them in index.html with the query text, worst rank first.
Images in the same duplicate group as the target (dups.py) are marked (--dups).
"""

import argparse
import html
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


def query_text(r, field):
    if field == "final":
        return r.get("caption_final") or ""
    if field == "clean":
        return ((r.get("summary") or "") + " " + (r.get("caption_clean") or "")).strip()
    if field == "summary":
        return r.get("summary") or ""
    return r.get("caption") or ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", required=True)
    ap.add_argument("--captions", required=True)
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--field", default="final")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--dups", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=360)
    a = ap.parse_args()

    ranks = [json.loads(l) for l in open(a.ranks, encoding="utf-8") if l.strip()]
    ranks = [r for r in ranks if r.get("field") == a.field]
    if not ranks or "top" not in ranks[0]:
        raise SystemExit(f"{a.ranks} has no top list for {a.field}. Run score with --topk.")
    want = {r["file"] for r in ranks}
    caps = {}
    for line in open(a.captions, encoding="utf-8"):
        r = json.loads(line)
        if r["file"] in want:
            caps[r["file"]] = r
    dup = {}
    if a.dups:
        g = json.loads(Path(a.dups).read_text())["groups"]
        dup = {n: set(x for x in grp if x != n) for grp in g for n in grp}
    zs = [zipfile.ZipFile(z) for z in a.zip]
    where = {n: z for z in zs for n in z.namelist()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def tile(n, label, color):
        im = Image.open(io.BytesIO(where[n].read(n))).convert("RGB")
        im.thumbnail((a.size, a.size))
        t = Image.new("RGB", (a.size, a.size + 40), "white")
        t.paste(im, ((a.size - im.width) // 2, 40))
        dr = ImageDraw.Draw(t)
        dr.text((4, 2), label, fill=color)
        dr.text((4, 20), n, fill="black")
        return t

    items = []
    ranks.sort(key=lambda r: -r["rank"])
    for k, r in enumerate(ranks, 1):
        f = r["file"]
        tops = [t for t in r["top"] if t != f][:a.top]
        tiles = [tile(f, f"GROUND TRUTH  rank {r['rank']}", "green")]
        for i, t in enumerate(tops, 1):
            mark = "  (duplicate of GT)" if t in dup.get(f, ()) else ""
            tiles.append(tile(t, f"#{i}{mark}", "red"))
        canvas = Image.new("RGB", (len(tiles) * (a.size + 8), a.size + 40), "white")
        for i, t in enumerate(tiles):
            canvas.paste(t, (i * (a.size + 8), 0))
        name = f"{k:04d}_rank{r['rank']:04d}_{f.replace('/', '-')}"
        canvas.save(out / name, quality=85)
        q = query_text(caps.get(f, {}), a.field)
        items.append(f"<section><h2>#{k} {html.escape(f)} — rank {r['rank']}</h2>"
                     f"<p class=q>{html.escape(q)}</p><img loading=lazy src='{html.escape(name)}'>"
                     f"<p class=t>ranks 1-{len(tops)}: {html.escape(', '.join(tops))}</p></section>")
    (out / "index.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Missed queries</title>"
        "<style>body{font:14px sans-serif;margin:16px;max-width:1500px}section{margin:0 0 36px;"
        "border-bottom:1px solid #ccc;padding-bottom:16px}.q{line-height:1.5}.t{color:#666;font-size:12px}"
        "img{max-width:100%}h2{font-size:15px}</style>"
        f"<h1>{len(items)} queries that missed with {a.field} (worst rank first): target | 1st | 2nd | 3rd</h1>\n"
        + "\n".join(items) + "\n", encoding="utf-8")
    print(f"saved {len(items)} rows to {out} (browse with index.html)")


if __name__ == "__main__":
    main()
