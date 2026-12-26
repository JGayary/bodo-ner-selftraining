# Iterative self-training for Bodo NER — reproducibility materials

Code, configuration and per-run predictions for *Iterative Self-training for Low-Resource
Named Entity Recognition in the Bodo Language*.

Everything here is openly available and needs no subscription. The annotated corpus itself is
deposited separately at IEEE DataPort under DOI
[10.21227/gf1t-z647](https://doi.org/10.21227/gf1t-z647).

**No Bodo text is released in this repository.** The prediction files contain label sequences
only — `["B-LOCATION", "I-LOCATION", "O", ...]` — with the sentence text removed, so no part of
the corpus can be reconstructed from them.

---

## What is here

```
code/score.py               entity-level scoring, strict IOB2
code/bootstrap.py           paired bootstrap for any pair of conditions
code/confirmatory.py        the six confirmatory comparisons, with Holm correction
code/strip_predictions.py   removes sentence text from raw prediction files
config/experiment_config.json   hyperparameters, conditions, seeds, software versions
predictions/                24 files: 8 conditions x 3 seeds, 730 test sentences each
requirements.txt
```

The eight conditions are the four-stage self-training trajectory (M0, M1, M2, M3) and four
controls (B1 extended epochs, B2 single-pass labeling, B2t13 single-pass with an alternative
teacher, B3 gold-only oversampled to M3's per-epoch optimization). Seeds are 13, 21 and 42.

---

## Reproducing the reported results

```bash
pip install -r requirements.txt
```

**Per-seed scores — reproduces Supplementary Table S1:**

```bash
python code/score.py predictions
```

**Any reported difference and its confidence interval** — paired bootstrap, B = 5,000,
seed 20260911, resampling test sentences:

```bash
python code/bootstrap.py predictions M0 M3
```

The decomposition of the total gain reported in the article:

| command | expected output |
|---|---|
| `bootstrap.py predictions M0 M3` | `+1.40  [+0.53, +2.36]` |
| `bootstrap.py predictions M0 B3` | `+0.73  [-0.15, +1.65]` |
| `bootstrap.py predictions B3 B2` | `+0.53  [-0.17, +1.21]` |
| `bootstrap.py predictions B2 M3` | `+0.14  [-0.43, +0.72]` |
| `bootstrap.py predictions B1 M3` | `+1.07  [+0.30, +1.83]` |
| `bootstrap.py predictions B1 B2` | `+0.93  [+0.30, +1.58]` |

The three components sum to the total: only the total excludes zero.

**The confirmatory comparisons table, with Holm–Bonferroni correction** — three on micro-F1
and three on macro-F1, corrected across the family of six:

```bash
python code/confirmatory.py predictions
```

```
comparison  endpoint     delta              95% CI        p   Holm p
M0 -> M3    micro        +1.40      [+0.53, +2.36]   0.0016   0.0096
B1 -> M3    micro        +1.07      [+0.30, +1.83]   0.0044   0.0220
B2 -> M3    micro        +0.14      [-0.43, +0.72]   0.6491   1.0000
M0 -> M3    macro        +0.26      [-1.82, +2.03]   0.7303   1.0000
B1 -> M3    macro        -0.09      [-2.18, +1.85]   0.9402   1.0000
B2 -> M3    macro        -0.76      [-2.73, +0.88]   0.3939   1.0000
```

Two notes on reading these. The reported difference is the **bootstrap mean**, not the
point estimate on the observed sample; the two can differ in the second decimal (the M0 → M3
micro point estimate is +1.41 against a bootstrap mean of +1.40). And the *p*-value uses the
continuity-corrected form (c+1)/(B+1). Five of the six reproduce the article exactly; B2 -> M3 on
micro-F1 gives 0.6491 here against 0.6487 in the article, a tie-handling difference on a
comparison whose Holm-corrected value is 1.0000 either way.

---

## Prediction file format

One JSON object per line, one line per test sentence:

```json
{"idx": 0, "pred": ["O", "B-PERSON", "I-PERSON", "O"], "gold": ["O", "B-PERSON", "I-PERSON", "O"]}
```

`idx` is the sentence index in the fixed test partition, so files can be aligned across runs.
Every file holds the same 730 sentences in the same order.

---

## Training environment

All 24 runs were trained on a single NVIDIA A100-SXM4-40GB under transformers 5.16.1,
datasets 4.0.0 and torch 2.11.0+cu128, in bfloat16. Encoder:
`ai4bharat/IndicBERTv2-MLM-only`. Full settings are in `config/experiment_config.json`.

---

## Corpus and partitions

The gold corpus — 7,297 sentences, 129,220 tokens, 13,422 entity spans over ten entity types,
in fixed train / development / test partitions of 5,837 / 730 / 730 — is at IEEE DataPort,
DOI [10.21227/gf1t-z647](https://doi.org/10.21227/gf1t-z647), under a Creative Commons
Attribution licence. Access there requires an IEEE DataPort subscription or IEEE Society
membership. The SHA-256 checksums of the three partition files are printed in the article and
recorded in every run manifest, so a replication can confirm it holds the same data.

The 15,000-sentence unlabeled pool, its pseudo-labeled versions and the batch assignments are
not released here. They are available from the corresponding author on request and will
accompany a forthcoming dataset publication.

---

## Licence

MIT, see `LICENSE`. The corpus is licensed separately at IEEE DataPort.

## Citation

Please cite the article and the dataset DOI above.
