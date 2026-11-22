"""Step 9 follow-up: can the gate transfer to SeizeIT2 better?

Compares three versions of the gate on the same checks:
  A. current model, threshold 0.5
  B. current model, threshold 0.9 (stricter)
  C. recording-relative features (log feature minus the recording+channel
     median), retrained on TUAR, threshold 0.5

TUAR: patient-wise CV on the same folds as step 5.
SeizeIT2 dev subjects: flag rate, impedance-check capture, obvious-noise
capture, EMG agreement, seizure windows flagged.

Needs: outputs/gate_oof.npz (train_gate) and gate diagnostics with features
(apply_gate, run after the features were added to the diagnostics file).

    .venv/bin/python -m scripts.experiment_relative --subjects sub-013 ...
"""

import argparse
import json

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from noise_gate.apply_gate import GATE_DIR
from noise_gate.config import GATE_CHANNELS, OUTPUTS
from noise_gate.features import relative_features
from noise_gate.io_seizeit2 import (SEIZEIT2_ROOT, find_recordings, intervals,
                                    read_events, window_overlap)
from noise_gate.train_gate import OOF_PATH, cross_validate, make_model
from noise_gate.tuar_table import load_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    args = ap.parse_args()

    # ---- TUAR
    t = load_table()
    oof = np.load(OOF_PATH)
    fold, p_abs = oof["fold"], oof["p"]
    groups = np.char.add(np.char.add(t["recording"], "|"), t["channel"])
    t_rel = dict(t, features=relative_features(t["features"], groups))
    p_rel, _ = cross_validate(t_rel, fold)
    y = t["noisy"]
    res = {"tuar": {}}
    print("TUAR patient-wise CV (same folds):")
    for name, p in (("absolute (current)", p_abs), ("relative", p_rel)):
        r = {"auroc": roc_auc_score(y, p), "f1@0.5": f1_score(y, p >= 0.5)}
        for ch in GATE_CHANNELS:
            m = t["channel"] == ch
            r[f"auroc {ch}"] = roc_auc_score(y[m], p[m])
        res["tuar"][name] = r
        print(f"  {name:<20} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
    model_rel = make_model().fit(t_rel["features"], y)

    # ---- SeizeIT2
    import joblib
    model_abs = joblib.load(OUTPUTS / "gate_model.joblib")["model"]
    rows = {k: [] for k in ("A", "B", "C", "impd", "sz", "onset", "emg_top", "emg_low", "obvious")}
    for rec in find_recordings(SEIZEIT2_ROOT, args.subjects):
        d = dict(np.load(GATE_DIR / f"{rec['recording_id']}_diag.npz"))
        starts = d["window_start_s"]
        pa = np.maximum(d["p_noisy_ch1"], d["p_noisy_ch2"])
        pr = np.maximum(*[model_rel.predict_proba(
            relative_features(d[f"features_ch{k}"], np.zeros(len(starts))))[:, 1] for k in (1, 2)])
        rows["A"].append(pa >= 0.5); rows["B"].append(pa >= 0.9); rows["C"].append(pr >= 0.5)
        ev = read_events(rec)
        rows["impd"].append(window_overlap(intervals(ev, "impd"), starts, 2.0))
        sz = intervals(ev, "sz")
        rows["sz"].append(window_overlap(sz, starts, 2.0))
        rows["onset"].append(window_overlap([(a, a + 10) for a, _ in sz], starts, 2.0))
        emg = d["emg_rms"]
        rows["emg_top"].append(emg >= np.nanpercentile(emg, 90))
        rows["emg_low"].append(emg <= np.nanpercentile(emg, 50))
        rows["obvious"].append((d["maxabs_ch1"] > 500) | (d["maxabs_ch2"] > 500))
    R = {k: np.concatenate(v) for k, v in rows.items()}
    res["seizeit2"] = {}
    print("\nSeizeIT2 dev subjects (share of windows flagged):")
    print(f"  {'version':<34}{'all':>7}{'impd':>7}{'>500µV':>8}{'EMG top10':>10}"
          f"{'EMG low50':>10}{'seizure':>9}{'onset':>7}")
    names = {"A": "A current, threshold 0.5", "B": "B current, threshold 0.9",
             "C": "C relative features, threshold 0.5"}
    for k, name in names.items():
        g = R[k]
        r = {"all": g.mean(), "impd": g[R["impd"]].mean(), "huge": g[R["obvious"]].mean(),
             "emg_top10": g[R["emg_top"]].mean(), "emg_low50": g[R["emg_low"]].mean(),
             "seizure": g[R["sz"]].mean(), "onset": g[R["onset"]].mean()}
        res["seizeit2"][name] = {a: float(b) for a, b in r.items()}
        print(f"  {name:<34}" + "".join(f"{v:>7.1%} " for v in r.values()))
    (OUTPUTS / "step9_relative_experiment.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
