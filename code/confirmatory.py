#!/usr/bin/env python3
"""Reproduce the confirmatory comparisons table of the article.

Six comparisons -- three on micro-F1, three on macro-F1 -- each with a paired
bootstrap interval and a p-value, then Holm-Bonferroni correction across the
family of six.

    python confirmatory.py ../predictions

B = 5,000 resamples, seed 20260911, resampling the 730 test sentences.
"""
import json, sys
from pathlib import Path
import numpy as np

B, SEED = 5000, 20260911
TYPES = ["LOCATION", "PERSON", "ORGANIZATION", "COUNT", "DATE",
         "PERIOD", "ARTIFACT", "FACILITY", "MONEY", "DAY"]

FAMILY = [("M0", "M3", "micro"), ("B1", "M3", "micro"), ("B2", "M3", "micro"),
          ("M0", "M3", "macro"), ("B1", "M3", "macro"), ("B2", "M3", "macro")]


def spans(tags):
    out, i = [], 0
    while i < len(tags):
        if tags[i].startswith("B-"):
            t = tags[i][2:]; j = i + 1
            while j < len(tags) and tags[j] == "I-" + t: j += 1
            out.append((t, i, j)); i = j
        else:
            i += 1
    return out


def load(d, cond):
    runs = []
    for f in sorted(Path(d).glob("*.jsonl")):
        if f.stem.rsplit("_seed", 1)[0] != cond: continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        runs.append([(spans(r["gold"]), spans(r["pred"]))
                     for r in sorted(rows, key=lambda r: r["idx"])])
    if len(runs) != 3: sys.exit(f"expected 3 seeds for '{cond}', found {len(runs)}")
    return runs


def f1(tp, pr, gd):
    P = tp / pr if pr else 0.0
    R = tp / gd if gd else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


def counts(runs):
    """Per-sentence, per-type (tp, pred, gold) counts, pooled over the three seeds.

    Returns three arrays of shape (n_types, n_sentences). Pooling first makes each
    bootstrap replicate a single array sum rather than a re-scan of the predictions.
    """
    n = len(runs[0]); T = len(TYPES); ti = {t: k for k, t in enumerate(TYPES)}
    tp = np.zeros((T, n)); pr = np.zeros((T, n)); gd = np.zeros((T, n))
    for run in runs:
        for i in range(n):
            g, p = set(run[i][0]), set(run[i][1])
            for sp in g & p: tp[ti[sp[0]], i] += 1
            for sp in p:     pr[ti[sp[0]], i] += 1
            for sp in g:     gd[ti[sp[0]], i] += 1
    return tp, pr, gd


def score_from(c, idx, average):
    tp, pr, gd = c
    TP = tp[:, idx].sum(axis=1); PR = pr[:, idx].sum(axis=1); GD = gd[:, idx].sum(axis=1)
    if average == "micro":
        return f1(TP.sum(), PR.sum(), GD.sum())
    return sum(f1(TP[k], PR[k], GD[k]) for k in range(len(TYPES))) / len(TYPES)


def holm(ps):
    """Holm-Bonferroni step-down, returning adjusted p-values in input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        v = (m - rank) * ps[i]
        running = max(running, v)
        adj[i] = min(1.0, running)
    return adj


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "../predictions"
    cache = {}
    def get(c):
        if c not in cache: cache[c] = load(d, c)
        return cache[c]

    ccache = {}
    def cnt(c):
        if c not in ccache: ccache[c] = counts(get(c))
        return ccache[c]

    rows = []
    for a, b, avg in FAMILY:
        cA, cB = cnt(a), cnt(b)
        n = cA[0].shape[1]; base = np.arange(n)
        rng = np.random.default_rng(SEED)
        deltas = np.empty(B)
        for k in range(B):
            sidx = rng.integers(0, n, n)
            deltas[k] = 100 * (score_from(cB, sidx, avg) - score_from(cA, sidx, avg))
        pt = 100 * (score_from(cB, base, avg) - score_from(cA, base, avg))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        # continuity-corrected two-sided bootstrap p-value, (c+1)/(B+1)
        c = min((deltas <= 0).sum(), (deltas >= 0).sum())
        p = 2 * (c + 1) / (B + 1)
        rows.append([f"{a} -> {b}", avg, deltas.mean(), lo, hi, min(1.0, p)])

    for row, hp in zip(rows, holm([r[5] for r in rows])):
        row.append(hp)

    print(f"{'comparison':<12}{'endpoint':<9}{'delta':>9}{'95% CI':>20}{'p':>9}{'Holm p':>9}")
    for c, avg, pt, lo, hi, p, hp in rows:
        print(f"{c:<12}{avg:<9}{pt:>+9.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>20}{p:>9.4f}{hp:>9.4f}")
