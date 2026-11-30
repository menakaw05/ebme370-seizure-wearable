"""Plumbing test for noise_gate.evaluate before real predictions exist.

1. Correctness checks with predictions whose answer is known:
   - oracle (p = 1 exactly in seizure windows): no false alarms allowed;
     its sensitivity is the CEILING the k-of-n alarm rule allows (seizures
     shorter than ~k windows can never raise an alarm)
   - everything gated: no alarms at all, sensitivity 0
2. Writes TOY predictions in the exact format the seizure model must hand
   over (outputs/smoke_predictions/<recording_id>.csv): the within-recording
   percentile of line length, a classic but crude seizure feature.
   THE TOY DETECTOR IS NOT THE BASELINE. Its numbers only show the table
   being produced end to end; do not report them.

    .venv/bin/python -m scripts.smoke_eval --subjects sub-013 sub-016 sub-036 sub-037
    .venv/bin/python -m noise_gate.evaluate --pred outputs/smoke_predictions \
        --scorer outputs/smoke_predictions/scorer_smoke.json --name smoke_toy
"""

import argparse
import csv
import json

import numpy as np

from noise_gate.apply_gate import GATE_DIR
from noise_gate.config import OUTPUTS
from noise_gate.downstream import DEFAULTS, compare_gates
from noise_gate.evaluate import load_eval_set, seizure_window_mask
from noise_gate.io_seizeit2 import SEIZEIT2_ROOT, find_recordings

PRED_DIR = OUTPUTS / "smoke_predictions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    args = ap.parse_args()
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    toy = {}
    for rec in find_recordings(SEIZEIT2_ROOT, args.subjects):
        rid = rec["recording_id"]
        d = np.load(GATE_DIR / f"{rid}_diag.npz")
        ll = np.maximum(d["features_ch1"][:, 7], d["features_ch2"][:, 7])
        p = np.argsort(np.argsort(ll)) / (len(ll) - 1)          # percentile rank 0..1
        starts = np.round(d["window_start_s"]).astype(int)
        toy[rid] = (starts, p)
        with open(PRED_DIR / f"{rid}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["recording_id", "window_start_s", "p_seizure"])
            w.writerows([rid, s, f"{v:.4f}"] for s, v in zip(starts, p))
    (PRED_DIR / "scorer_smoke.json").write_text(json.dumps({"threshold": 0.98}))
    print(f"toy predictions for {len(toy)} recordings -> {PRED_DIR}")

    recs = load_eval_set(toy)
    assert all(r["unmatched"] == 0 for r in recs), "prediction/gate grids differ"
    for r in recs:
        r["p_seizure"] = seizure_window_mask(r).astype(float)    # oracle
        r["gate_all"] = np.ones(len(r["starts"]), dtype=int)
    res = compare_gates(recs, ("none", "gate_all"), **DEFAULTS)
    o, a = res["none"], res["gate_all"]
    print(f"oracle, no gate: {o['detected']}/{o['seizures']} seizures detected "
          f"(ceiling under the {DEFAULTS['k']}-of-{DEFAULTS['n']} rule), "
          f"{o['false_alarms']} false alarms in {o['hours']:.1f} h, "
          f"median delay {o['median_delay_s']:.1f} s")
    print(f"oracle, everything gated: {a['detected']} detected, {a['false_alarms']} false alarms")
    assert o["false_alarms"] == 0 and a["detected"] == 0 and a["false_alarms"] == 0
    short = [off - on for r in recs for on, off in r["seizures"]]
    print(f"seizure durations (s): {sorted(round(x) for x in short)}")
    print("checks passed")


if __name__ == "__main__":
    main()
