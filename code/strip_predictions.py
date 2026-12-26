#!/usr/bin/env python3
"""Strip Bodo sentence text from the per-run prediction files.

Each run directory written by the training notebooks contains test_predictions.jsonl
with the fields: idx, tokens, pred, gold. This script removes `tokens` and keeps the
rest, producing files that permit every entity-level statistic in the paper to be
recomputed while releasing no corpus text.

Run it in Colab with Drive mounted, pointed at the PHD_Chapter7 folder.

    python strip_predictions.py /content/drive/MyDrive/.../PHD_Chapter7 ./predictions
"""
import json, sys, hashlib
from pathlib import Path

def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    found = 0
    for p in sorted(src.rglob("test_predictions.jsonl")):
        run = p.parent.name
        out = dst / f"{run}.jsonl"
        n = ntok = 0
        with open(p, encoding="utf-8") as fh, open(out, "w", encoding="utf-8") as g:
            for line in fh:
                r = json.loads(line)
                assert len(r["pred"]) == len(r["gold"]), f"length mismatch in {p} idx {r['idx']}"
                ntok += len(r["gold"])
                g.write(json.dumps({"idx": r["idx"], "pred": r["pred"], "gold": r["gold"]}) + "\n")
                n += 1
        h = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
        print(f"{run:<52} {n:>4} sentences  {ntok:>6} tokens  sha256:{h}")
        found += 1
    print(f"\n{found} run(s) written to {dst}")
    if found == 0:
        print("No test_predictions.jsonl found — check the source path.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
