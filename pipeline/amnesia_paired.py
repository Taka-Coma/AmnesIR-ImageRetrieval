"""Compare the full results of the degraded queries on the images where every variant survives: matched pairs on the same details, one detail by kind, and by number of usable details.

Usage: python pipeline/amnesia_paired.py <amnesia output folder>
Runs locally (no GPU, about a minute). Prints the results and writes no file.
"""
import json,collections,math,sys
D=sys.argv[1]
R={}
for enc in ["qwen3vl-2b","jina-clip-v2"]:
    d={}
    for l in open(f"{D}/rank_{enc}.jsonl"):
        r=json.loads(l); d[(r["file"],r["variant"])]=r["rank"]
    R[enc]=d
V={}; kinds={}; nk={}
for l in open(f"{D}/variants.jsonl"):
    r=json.loads(l); V[(r["file"],r["variant"])]=r
    if r["variant"]=="swap-1": kinds[r["file"]]=r["targets"][0]["kind"]
    if r["variant"]=="swap-100p": nk[r["file"]]=len(r["targets"])
files=sorted({f for f,_ in V})
L=["1","25p","50p","75p","100p"]
allv=["orig","para","gist"]+[f"{o}-{x}" for o in ["omit","abst","swap"] for x in L]
common=[f for f in files if all((f,v) in V for v in allv)]
print("images with every variant", len(common), "/", len(files))
for enc,d in R.items():
    print(f"\n[{enc}] hit@10 / hit@1 / log2 drop on the {len(common)} common images")
    for v in allv:
        rk=[d[(f,v)] for f in common]; o=[d[(f,"orig")] for f in common]
        print(f"  {v:10s} {sum(x<=10 for x in rk)/len(rk):.3f} {sum(x<=1 for x in rk)/len(rk):.3f} {sum(math.log2(x/y) for x,y in zip(rk,o))/len(rk):.3f}")
    print("  matched comparison (share with a worse rank): swap>omit, omit>swap, omit>abst, abst>omit, swap>abst, abst>swap")
    for x in L:
        fs=[f for f in common]
        g=lambda a,b: sum(d[(f,f"{a}-{x}")]>d[(f,f"{b}-{x}")] for f in fs)/len(fs)
        print(f"  {x:5s} {g('swap','omit'):.3f} {g('omit','swap'):.3f} {g('omit','abst'):.3f} {g('abst','omit'):.3f} {g('swap','abst'):.3f} {g('abst','swap'):.3f}")
    print("  one detail: log2 drop by kind (omit / abst / swap) and counts")
    byk=collections.defaultdict(list)
    for f in common: byk[kinds.get(f)].append(f)
    for k,fs in sorted(byk.items(),key=lambda t:-len(t[1])):
        s=lambda op: sum(math.log2(d[(f,f"{op}-1")]/d[(f,"orig")]) for f in fs)/len(fs)
        print(f"  {str(k):10s} n={len(fs):6d} {s('omit'):.3f} {s('abst'):.3f} {s('swap'):.3f}")
    # by number of usable details
    print("  hit@10 of swap-100p / omit-100p / gist by number of usable details")
    bn=collections.defaultdict(list)
    for f in common: bn[min(nk.get(f,0),10)].append(f)
    for n,fs in sorted(bn.items()):
        h=lambda v: sum(d[(f,v)]<=10 for f in fs)/len(fs)
        print(f"  {n:3d} n={len(fs):6d} {h('swap-100p'):.3f} {h('omit-100p'):.3f} {h('gist'):.3f}")
# encoder agreement
q,j=R["qwen3vl-2b"],R["jina-clip-v2"]
print("\norig rank>10:", sum(q[(f,'orig')]>10 for f in files), sum(j[(f,'orig')]>10 for f in files))
