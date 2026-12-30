# AmnesIR: A Dataset for Image Retrieval from Forgotten and Misremembered Details

AmnesIR is a benchmark for text-to-image retrieval when the searcher remembers the target image imperfectly.
Each of 68,360 Visual Genome photos has a **precise query** that already retrieves it within the top 10. The precise
query is degraded in controlled ways: details are lost (`omit`), blurred (`abst`) or misremembered (`swap`) at five
strengths. Two controls are included: a paraphrase (`para`) and the main subject and scene only (`gist`).
The target stays fixed, so any drop in rank comes from the forgetting.

An extension subset adds **distractors**, copies of the target photo with one detail edited to the false value a
misremembered query states, and **null controls** edited without any change.

This repository holds the code and documentation. The data (1.5 GB, a 167 MB zip) is distributed separately:

- **Data:** TODO (Google Drive link). Verify the download with `release/SHA256SUMS`.
- **Dataset card** (files, fields, split, baselines, construction, licenses, limitations): [`release/card.md`](release/card.md).
  The same card is the `README.md` of the data package.
- **Images:** the 108,079 Visual Genome images (v1.2, `images.zip` and `images2.zip`) are not redistributed. Obtain them from Visual Genome.

## Quick start

```bash
# 1. download and unzip the data into amnesir-v1/, then check it
cd amnesir-v1 && shasum -a 256 -c SHA256SUMS && cd ..

# 2. reproduce a stored baseline
python evaluate.py --data amnesir-v1 --baseline qwen3vl-2b --split test

# 3. score your own system
python evaluate.py --data amnesir-v1 --run my_run.jsonl --split test
python evaluate.py --data amnesir-v1 --run my_run.jsonl --split test --track distract
```

`evaluate.py` needs only the Python standard library. A run file has one JSON object per query, identified by
(`file`, `variant`):

```json
{"file": "VG_100K/2.jpg", "variant": "swap-50p", "ranking": ["VG_100K/2.jpg", "VG_100K_2/1498.jpg", "..."]}
```

The rank of the target is 1 + the number of images above it. Near-duplicates of the target do not count, and in the
distractor track neither do its null controls. hit@k is reported for k = 1, 5, 10, 20, 50, 100, 200, 500, together with MRR.
Use `dev` (6,917 targets) for tuning and report `test` (61,443 targets).

## Baselines (test split, hit@1)

| variant | Qwen3-VL-Emb-2B* | jina-clip-v2* | Qwen3-VL-Emb-8B | FG-CLIP 2 | PE-Core bigG | SigLIP 2 |
|---|---|---|---|---|---|---|
| orig | .924 | .633 | .956 | .917 | .843 | .739 |
| omit-100p | .449 | .283 | .536 | .539 | .449 | .443 |
| abst-100p | .688 | .417 | .788 | .735 | .624 | .521 |
| swap-100p | .378 | .241 | .425 | .379 | .331 | .288 |
| gist | .251 | .216 | .300 | .355 | .323 | .321 |
| distract: swap-50p | .166 | .190 | .261 | .132 | .111 | .158 |

\* Used to select the precise queries, so their `orig` scores are near the ceiling by construction.
Full tables are in the dataset card and in `baselines/` of the data package.

## Repository layout

| Path | Content |
|---|---|
| `evaluate.py` | scorer for the full and distractor tracks |
| `pipeline/caption.py` | captions with Qwen3-VL-8B-Instruct (`caption_v3.json` holds the prompt and sampling settings) |
| `pipeline/refine.py` | removal or rewriting of negated statements (`rewrite`, `final`); `contrast` was tried and not used |
| `pipeline/verify.py` | per-statement verification by two judges (Gemma 4 12B and E4B) and the accepted set |
| `pipeline/query.py` | precise queries written from accepted statements, rewritten until both selection encoders rank the target within 10 |
| `pipeline/amnesia.py` | details, substitution tables, degraded queries, their verification, selection and report |
| `pipeline/distract.py` | distractors and null controls with Qwen-Image-Edit-2511, their verification and report |
| `pipeline/retrieval_eval.py` | image and text embeddings and ranks for the six encoders |
| `pipeline/dups.py` | near-duplicate groups in Visual Genome |
| `pipeline/release.py` | builds the data package, including the dev/test split |
| `pipeline/audit.py` | human audit of the judges' decisions: samples items, writes an offline annotation page, scores agreement |
| `pipeline/amnesia_paired.py`, `dups_view.py`, `rank_view.py` | analysis and inspection helpers |
| `release/card.md`, `release/SHA256SUMS` | dataset card and checksums of the data package |

## Reproducing the construction

Run everything from the repository root. GPU steps used vLLM on an NVIDIA L4 (24 GB) or A100 (40/80 GB);
`--quantization fp8` fits Gemma 4 12B on an L4. Main packages: `vllm` (>= 0.14), `transformers`, `pillow`, `numpy`;
`diffusers` (from source), `peft` and `bitsandbytes` for the edits; `open_clip_torch`, `timm`, `sentencepiece` and
`protobuf` for PE-Core and SigLIP 2. jina-clip-v2 runs in a separate environment with `transformers>=4.46,<4.50`.
Every step resumes after an interruption when the same command is run again.

```bash
ZIPS="--zip images.zip --zip images2.zip"           # Visual Genome v1.2
RUN=work                                             # working folder
G12=google/gemma-4-12B-it; GE4=google/gemma-4-E4B-it

# near-duplicates
python pipeline/retrieval_eval.py embed $ZIPS --encoder qwen3vl-2b --out emb/qwen3vl-2b
python pipeline/dups.py $ZIPS --emb emb/qwen3vl-2b --to datasets/vg_dups.json

# 1-2. captions and negation cleanup
python pipeline/caption.py run $ZIPS --out $RUN --variant pipeline/caption_v3.json --kv-cache-dtype fp8
python pipeline/caption.py merge --out $RUN --to $RUN/captions.jsonl
python pipeline/refine.py rewrite --captions $RUN/captions.jsonl --to $RUN/rewrite.jsonl
python pipeline/refine.py final --captions $RUN/captions.jsonl --rewrite $RUN/rewrite.jsonl \
       --dups datasets/vg_dups.json --to $RUN/captions_final.jsonl

# 3. per-statement verification by two judges
python pipeline/verify.py run $ZIPS --captions $RUN/captions_final.jsonl --model $G12 --to $RUN/verify_gemma4-12b.jsonl
python pipeline/verify.py run $ZIPS --captions $RUN/captions_final.jsonl --model $GE4 --to $RUN/verify_gemma4-e4b.jsonl
python pipeline/verify.py combine --verify $RUN/verify_gemma4-12b.jsonl --verify $RUN/verify_gemma4-e4b.jsonl \
       --names gemma4-12b --names gemma4-e4b --to $RUN/verify_combined.jsonl
python pipeline/verify.py okset --combined $RUN/verify_combined.jsonl --dups datasets/vg_dups.json --to $RUN/captions_ok.jsonl

# 4. precise queries: for round k = 0..5, write, score with both encoders, update (--final in the last round)
python pipeline/retrieval_eval.py embed $ZIPS --encoder jina-clip-v2 --out emb/jina-clip-v2      # jina environment
python pipeline/query.py write --ok $RUN/captions_ok.jsonl --state $RUN/queries/precise.jsonl --round $k --model $G12
python pipeline/retrieval_eval.py score --emb emb/qwen3vl-2b --encoder qwen3vl-2b --captions $RUN/queries/precise.jsonl \
       --field query --files $RUN/queries/todo.txt --topk 5 --dups datasets/vg_dups.json --to $RUN/queries/rank_qwen3vl-2b.jsonl
#   (the same with --encoder jina-clip-v2 in the jina environment, --to $RUN/queries/rank_jina-clip-v2.jsonl)
python pipeline/query.py update --state $RUN/queries/precise.jsonl \
       --ranks $RUN/queries/rank_qwen3vl-2b.jsonl --ranks $RUN/queries/rank_jina-clip-v2.jsonl
#   finally: query.py todo --all, score once more, update --final, then
python pipeline/query.py export --state $RUN/queries/precise.jsonl --to $RUN/queries/precise_final.jsonl

# 5-6. degraded queries
A=$RUN/queries/amnesia_full
python pipeline/amnesia.py write --queries $RUN/queries/precise_final.jsonl --out $A --model $G12
python pipeline/amnesia.py check --out $A $ZIPS --model $G12 --name gemma4-12b
python pipeline/amnesia.py check --out $A $ZIPS --model $GE4 --name gemma4-e4b
python pipeline/amnesia.py build --out $A --model $G12
python pipeline/amnesia.py check --out $A $ZIPS --model $G12 --name gemma4-12b   # checks omit, para and gist
python pipeline/amnesia.py check --out $A $ZIPS --model $GE4 --name gemma4-e4b
python pipeline/amnesia.py select --out $A

# 7. distractor subset (2,000 targets)
D=$RUN/distract/sub2k
python pipeline/distract.py plan --amnesia $A --out $D --per-image 3 --sample 2000 --seed 0 --skip-kinds action,count,position
python pipeline/distract.py edit --out $D $ZIPS            # add --quant 4bit --offload below 80 GB
python pipeline/distract.py paste --out $D $ZIPS
python pipeline/distract.py pack --out $D
python pipeline/distract.py check --out $D --model $G12 --name gemma4-12b
python pipeline/distract.py check --out $D --model $GE4 --name gemma4-e4b
python pipeline/distract.py select --out $D

# ranks for each encoder E (qwen3vl-2b, jina-clip-v2, qwen3vl-8b, fg-clip2-so400m, pe-core-g14, siglip2-so400m)
python pipeline/retrieval_eval.py embed $ZIPS --encoder $E --out emb/$E
python pipeline/retrieval_eval.py embed --zip $D/distractors.zip --encoder $E --out $D/emb/$E
python pipeline/retrieval_eval.py score --emb emb/$E --encoder $E --captions $A/variants.jsonl --field query --topk 5 \
       --dups datasets/vg_dups.json --to $A/rank_$E.jsonl
python -c "import json; g={json.loads(l)['file'] for l in open('$D/plan.jsonl')}; \
  print(''.join(l for l in open('$A/variants.jsonl') if json.loads(l)['file'] in g), end='')" > $D/variants.jsonl  # subset queries
python pipeline/retrieval_eval.py score --emb emb/$E --extra-emb $D/emb/$E --encoder $E --captions $D/variants.jsonl \
       --field query --topk 5 --dups datasets/vg_dups.json --rivals $D/rivals.json --to $D/rank_$E.jsonl
python pipeline/amnesia.py report --out $A
python pipeline/distract.py report --out $D

# data package
python pipeline/release.py build --run $RUN --dups datasets/vg_dups.json --out amnesir-v1
```

The language models make the outputs non-deterministic in places (sampling in captioning and rewriting), so a rerun
gives a dataset of the same kind rather than identical files. The released files are the reference.

## Licenses

- Code in this repository: [PolyForm Noncommercial License 1.0.0](LICENSE).
- Data: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). It builds on the Visual Genome annotations (CC BY 4.0).
  The texts were generated with Qwen3-VL-8B-Instruct and Gemma 4 (both Apache 2.0).
- Visual Genome photos are not included; they are Flickr photos under their own licenses.

## Citation

TODO
