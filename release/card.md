# AmnesIR v1: A Dataset for Image Retrieval from Forgotten and Misremembered Details

AmnesIR measures how text-to-image retrieval degrades when the searcher remembers the target image imperfectly.
Each target is a Visual Genome photo with a **precise query**: one that two encoders already retrieve within the top 10.
Each precise query is turned into **degraded queries** that model forgetting. Details are lost (`omit`),
blurred (`abst`) or misremembered (`swap`) at five strengths, and there are two controls: a paraphrase (`para`) and the
main subject and scene alone (`gist`). The target never changes, so any drop in rank comes from the forgetting.

An extension subset adds **distractors**: copies of the target photo with one detail edited to the false value that
a misremembered query states, plus **null controls** that were edited without any change.

- Code and documentation: https://github.com/Taka-Coma/AmnesIR-ImageRetrieval
- Data: TODO (Google Drive link)

> TODO before release: data link, DOI, citation.

## At a glance

| | |
|---|---|
| Image pool | 108,079 Visual Genome images (not redistributed; obtain them from Visual Genome) |
| Target images (precise queries) | 68,360 (dev 6,917 / test 61,443) |
| Degraded queries, including `orig` | 1,141,070 |
| Details per query | 11.08 on average; 501,853 usable details (7.3 per image) |
| Verified descriptions | 108,079 images, 777,845 statements with verdicts from two judges |
| Distractor subset | 1,051 targets with 1,392 distractors, plus 4,855 null controls (test 952 targets, dev 99) |
| Language | English |

## Variants

| `variant` | Operation | What changes |
|---|---|---|
| `orig` | none | the precise query |
| `para` | paraphrase (control) | wording only |
| `omit-L` | omission | the selected details are removed and the sentence is rewritten |
| `abst-L` | blurring | each selected detail is replaced with a vaguer phrase that is still true of the image |
| `swap-L` | misremembering | each selected detail is replaced with a false value that the image contradicts |
| `gist` | gist only | the main subject and scene only |

The strength `L` is `1` (one detail), `25p`, `50p`, `75p` or `100p` (share of the usable details, rounded up).
Every image has one fixed order of its usable details (`details.jsonl`, field `order`), and each strength forgets a
prefix of it. Each operation therefore changes the same details at the same strength, and a stronger level contains
the details of the weaker ones.

## Files

| File | Rows | Content |
|---|---|---|
| `splits/dev.txt`, `splits/test.txt` | 6,917 / 61,443 | official split of the target images |
| `precise.jsonl` | 68,360 | precise query, word count, rewrite round, duplicates, ranks under the two selection encoders |
| `details.jsonl` | 68,348 | main subject, details (kind, span), false and vague values with their claims, judge probabilities, usability, forgetting order |
| `queries.jsonl` | 1,141,070 | every variant: text, operation, level, affected details (`targets`), verified false claims (`claims`), judge probabilities |
| `descriptions.jsonl` | 108,079 | the model-written description of every image, split into statements with both judges' probabilities and the verdict |
| `duplicates.json` | 599 groups | near-duplicate photos in Visual Genome; a duplicate of the target counts as the target |
| `distractors/distractors.jsonl` | 6,247 | distractors (`type: target`) and null controls (`type: null`): edited detail, false value, edit instruction, pasted area, judge probabilities |
| `distractors/gold.txt` | 2,000 | target images of the distractor subset |
| `baselines/ranks.jsonl` | 1,141,070 | rank of the target under six encoders, per query |
| `baselines/ranks_distract.jsonl` | 33,341 | the same with distractors in the pool, with the distractors ranked above the target |
| `baselines/summary_*.tsv` | | aggregate scores over all images (dev and test together) |
| `evaluate.py` | | scorer (Python standard library only) |
| `split_stats.json` | | balance of dev and test |
| `SHA256SUMS` | | checksums |

A query is identified by (`file`, `variant`). `file` is the Visual Genome path, e.g. `VG_100K/2.jpg`.
Spans are character offsets into the precise query.

Example (`queries.jsonl`, abridged):

```json
{"file": "VG_100K/2.jpg", "split": "test", "variant": "swap-50p", "op": "swap", "level": "50p", "k": 5,
 "query": "Man in bright yellow jacket, dark pants, black shoes, and orange backpack standing on ...",
 "targets": [{"i": 3, "phrase": "light gray backpack", "kind": "attribute", "span": [49, 68]}, ...],
 "claims": ["The man is carrying an orange backpack.", ...],
 "p_query": null}
```

`p_query` is set for `orig`, `para`, `omit` and `gist`, which were checked against the image as a whole.
For `swap` and `abst` it is `null`, because each substitution was checked through its one-sentence claim
(`details.jsonl`, `p_wrong` and `p_vague`).

## Split

The split is by target image. Near-duplicate photos are always on the same side, because the split is decided by
the SHA-256 of the group's first file name (10% dev). It does not depend on any random state, and adding images
later does not move existing ones. dev and test match closely: the share of each detail kind differs by at most
0.4 points, and baseline hit@1 differs by at most 0.009 on every variant reported in `split_stats.json`.
Use dev for tuning and report test. The distractor subset has only 99 dev targets, so use it for test reporting only.

The search pool is always all 108,079 images. In the distractor track it also contains the distractor images
of all 2,000 subset targets, from both splits.

## Evaluation

The rank of a query is 1 + the number of pool images ranked above its target. Near-duplicates of the target do not
count, and in the distractor track neither do the target's null controls. Report hit@k for
k = 1, 5, 10, 20, 50, 100, 200, 500 and MRR, per variant.

```
python evaluate.py --data . --run my_run.jsonl --split test               # full track
python evaluate.py --data . --run my_run.jsonl --split test --track distract
python evaluate.py --data . --baseline qwen3vl-2b --split test             # reproduce a baseline
```

A run file has one line per query, either `{"file", "variant", "ranking": [best first, ...]}` or `{"file", "variant", "rank"}`.

### Baselines (test split, hit@1; cosine similarity over the whole pool)

The first two encoders were used to select the precise queries. Their `orig` scores are therefore near the
ceiling by construction (hit@10 1.000 and 0.999). The other four took no part in the construction.

| variant | Qwen3-VL-Emb-2B | jina-clip-v2 | Qwen3-VL-Emb-8B | FG-CLIP 2 | PE-Core bigG | SigLIP 2 |
|---|---|---|---|---|---|---|
| orig | .924 | .633 | .956 | .917 | .843 | .739 |
| para | .901 | .568 | .947 | .869 | .805 | .637 |
| omit-100p | .449 | .283 | .536 | .539 | .449 | .443 |
| abst-100p | .688 | .417 | .788 | .735 | .624 | .521 |
| swap-1 | .875 | .569 | .924 | .867 | .788 | .682 |
| swap-50p | .658 | .392 | .733 | .646 | .576 | .487 |
| swap-100p | .378 | .241 | .425 | .379 | .331 | .288 |
| gist | .251 | .216 | .300 | .355 | .323 | .321 |
| distract: orig | .742 | .485 | .788 | .797 | .605 | .562 |
| distract: swap-50p | .166 | .190 | .261 | .132 | .111 | .158 |

Model identifiers: `Qwen/Qwen3-VL-Embedding-2B`, `jinaai/jina-clip-v2`, `Qwen/Qwen3-VL-Embedding-8B`,
`qihoo360/fg-clip2-so400m` (long-text mode, 196 tokens), `timm/PE-Core-bigG-14-448` (open_clip),
`google/siglip2-so400m-patch14-384` (64 tokens). Images are resized to at most 768 px on the long side.

## How it was built

1. **Descriptions.** Qwen3-VL-8B-Instruct describes every image (a summary and a paragraph). Negated statements are rewritten or removed.
2. **Statement verification.** Gemma 4 12B and Gemma 4 E4B each see the image and one statement and answer Yes or No. A statement is accepted only when both say Yes.
3. **Precise queries.** Gemma 4 12B writes a query of at most 40 words from accepted statements only, without seeing the image. It is rewritten up to five times until both Qwen3-VL-Embedding-2B and jina-clip-v2 rank the target within the top 10. Targets that never pass are dropped (68,360 of 78,726 eligible images remain).
4. **Details and alternatives.** Gemma 4 12B splits each query into a main subject and details (object, color, count, text, position, attribute, action, setting). For each detail it writes a false value and a vague value, each with a one-sentence claim.
5. **Alternative verification.** A detail is usable when both judges answer No to the false claim and Yes to the vague claim.
6. **Degraded queries.** `swap` and `abst` substitute the values in the text. Gemma 4 12B writes `omit`, `para` and `gist`, and those are kept only when both judges answer Yes for the whole query against the image.
7. **Distractors.** Qwen-Image-Edit-2511 edits one detail of the target photo to its false value, and only the changed region is pasted back into the original. A distractor is kept when both judges say the false claim holds, the swapped query matches, and the original query no longer matches. A null control is the same procedure with no change requested. It is kept when the original query still matches.

The judges were not audited by people. Verdicts are model outputs and contain errors. The judge probabilities are
released so that thresholds can be changed.

## Licenses

AmnesIR is for **non-commercial research use**. You may share and adapt it under the terms below. See `LICENSE`.

- **Data** (all `.jsonl`, `.json`, `.txt` and `.tsv` files): [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
  You may copy, redistribute and adapt the data for non-commercial purposes. You must give credit to AmnesIR and to Visual Genome, and indicate any changes.
- **Code** (`evaluate.py` here, and the construction pipeline in the GitHub repository): [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/).
- **Images are not included.** The Visual Genome photos come from Flickr (YFCC100M) under their own licenses. Obtain them from Visual Genome under its terms.
- **Upstream terms.** The data builds on the Visual Genome annotations (CC BY 4.0). The texts were generated with Qwen3-VL-8B-Instruct and Gemma 4, both released under Apache 2.0. jina-clip-v2 (CC BY-NC 4.0) and the other encoders were used only to select queries and compute the baseline ranks.
- The distractor images are edits of the Flickr photos and are not part of this release. Some photos carry NoDerivatives licenses.

## Intended use and limitations

- For evaluating retrieval systems and interactive search, not for training identification of people.
- The texts describe visible properties of people (clothing, apparent gender, age), and the models may misjudge them. They may quote names or signs that are legible in a photo. TODO: screening of personal names and a removal procedure.
- Queries are English. The scenes carry the geographic and cultural bias of Visual Genome and of the captioning model.
- Forgetting is simulated: which details are forgotten and how they are replaced follows fixed operations, not measured human memory.
- Selection by two encoders favors them on `orig`; compare drops, or use the four encoders that were not involved.
- The distractor subset is biased toward images with color and attribute details, because those edits survived verification most often.

## Citation

TODO
