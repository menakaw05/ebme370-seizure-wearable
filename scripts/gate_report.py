"""Sanity report on the gate tables: how much did each gate flag, per subject?

Run after apply_gate, before any seizure predictions exist. On the 4 dev
subjects (gate-v1, 108.5 h) the pooled rates were: gate_tuar 17.2%,
gate_amp 58.9%, gate_motion 9.4%, gate_combined 22.8%. Rates far from those
on many subjects mean something is off (wrong units, wrong channels).

    .venv/bin/python -m scripts.gate_report [--gate-dir outputs/seizeit2_gate]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from noise_gate.apply_gate import GATE_DIR

GATES = ("gate_tuar", "gate_amp", "gate_motion", "gate_combined")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-dir", default=GATE_DIR)
    args = ap.parse_args()
    gate_dir = Path(args.gate_dir)
    per_sub = defaultdict(lambda: {"n": 0, **{g: 0 for g in GATES}, "recordings": 0})
    for f in sorted(gate_dir.glob("sub-*.csv")):
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        s = per_sub[f.name.split("_")[0]]
        s["recordings"] += 1
        s["n"] += len(rows)
        for g in GATES:
            s[g] += sum(int(r[g]) for r in rows)
    if not per_sub:
        raise SystemExit(f"no gate tables in {gate_dir}")
    out = gate_dir.parent / "seizeit2_gate_report.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "recordings", "hours"] + list(GATES))
        print(f"{'subject':<9}{'recs':>5}{'hours':>7}" + "".join(f"{g:>15}" for g in GATES))
        for sub, s in sorted(per_sub.items()):
            rates = [s[g] / s["n"] for g in GATES]
            w.writerow([sub, s["recordings"], round(s["n"] / 3600, 2)] + [round(r, 4) for r in rates])
            print(f"{sub:<9}{s['recordings']:>5}{s['n'] / 3600:>7.1f}"
                  + "".join(f"{r:>15.1%}" for r in rates))
    n = sum(s["n"] for s in per_sub.values())
    print(f"{'ALL':<9}{sum(s['recordings'] for s in per_sub.values()):>5}{n / 3600:>7.1f}"
          + "".join(f"{sum(s[g] for s in per_sub.values()) / n:>15.1%}" for g in GATES))
    fail = gate_dir / "failures.tsv"
    if fail.exists():
        lines = fail.read_text().splitlines()
        print(f"\n{len(lines)} recordings FAILED (see {fail}):")
        print("\n".join("  " + l for l in lines[:20]))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
