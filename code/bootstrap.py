#!/usr/bin/env python3
"""Paired bootstrap over test sentences, as used for every interval in the article.

B = 5,000 resamples, seed 20260911. Within each replicate the per-type true-positive,
predicted and gold counts are averaged across seeds and micro-F1 is formed from those
averages; the reported difference is the mean over replicates.

    python bootstrap.py ../predictions M0 M3
"""
import json, sys, collections
import numpy as np
from pathlib import Path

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

B, SEED = 5000, 20260911

def load(d, cond):
    runs = []
    for f in sorted(Path(d).glob("*.jsonl")):
        # exact condition match: the file stem is "<CONDITION>_seed<N>".
        # A substring test would make "B2" also match "B2t13".
        if f.stem.rsplit("_seed", 1)[0] != cond: continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        runs.append([(spans(r["gold"]), spans(r["pred"])) for r in sorted(rows, key=lambda r: r["idx"])])
    if not runs: sys.exit(f"no runs matched '{cond}' in {d}")
    if len(runs) != 3: sys.exit(f"expected 3 seeds for '{cond}', found {len(runs)}")
    return runs

def micro(runs, idx):
    tp = pr = gd = 0
    for run in runs:
        for i in idx:
            g, p = set(run[i][0]), set(run[i][1])
            tp += len(g & p); pr += len(p); gd += len(g)
    P = tp / pr if pr else 0.0; R = tp / gd if gd else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0

if __name__ == "__main__":
    d, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
    A, Bc = load(d, a), load(d, b)
    n = len(A[0])
    rng = np.random.default_rng(SEED)
    base = list(range(n))
    deltas = np.empty(B)
    for k in range(B):
        s = rng.integers(0, n, n)
        deltas[k] = 100 * (micro(Bc, s) - micro(A, s))
    pt = 100 * (micro(Bc, base) - micro(A, base))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"{a} -> {b}:  point {pt:+.2f}   bootstrap mean {deltas.mean():+.2f}"
          f"   95% CI [{lo:+.2f}, {hi:+.2f}]   B={B}, seed={SEED}")
