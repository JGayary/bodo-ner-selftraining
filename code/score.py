#!/usr/bin/env python3
"""Recompute entity-level scores from the stripped prediction files.

Strict IOB2 matching, identical to the evaluation used in the article.

    python score.py ../predictions
"""
import json, sys, collections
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

def score(path):
    tp = fp = fn = 0
    per = collections.defaultdict(lambda: [0, 0, 0])   # tp, pred, gold
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        g, p = spans(r["gold"]), spans(r["pred"])
        gs, ps = set(g), set(p)
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
        for s in g: per[s[0]][2] += 1
        for s in p:
            per[s[0]][1] += 1
            if s in gs: per[s[0]][0] += 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    f1s = []
    for t, (a, b, c) in per.items():
        p_ = a / b if b else 0.0; r_ = a / c if c else 0.0
        f1s.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
    return 100 * P, 100 * R, 100 * F, 100 * sum(f1s) / len(f1s) if f1s else 0.0

if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "../predictions")
    print(f"{'run':<52}{'P':>7}{'R':>7}{'micro':>8}{'macro':>8}")
    for f in sorted(d.glob("*.jsonl")):
        P, R, F, M = score(f)
        print(f"{f.stem:<52}{P:>7.2f}{R:>7.2f}{F:>8.2f}{M:>8.2f}")
