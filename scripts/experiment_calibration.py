"""Refinement 1: calibrate the gate's features to the SeizeIT2 device.

Intuition. The gate learned what a typical 2 s window looks like on TUAR's
scalp electrodes. The behind-the-ear device sees the brain through different
electrodes (closer spacing, different skin contact, different amplifier), so
on SeizeIT2 most windows' band energies are off by roughly the same factor,
and the gate reads that offset as artifact. We measure the offset on a few
SeizeIT2 subjects, per feature and per channel type, as the gap between the
median SeizeIT2 window and the median TUAR window (log scale), and remove it.
No labels are used and the TUAR model is not retrained, so its TUAR results
do not change.

Channel types: "ear"   = BTEleft SD / BTEright SD (same-side, mirror images)
               "cross" = CROSStop SD (across the top of the head)
They see different signals, so each type gets its own offset.

Honest test: leave-one-subject-out. The offsets applied to a subject are
measured on the other subjects only.

    .venv/bin/python -m scripts.experiment_calibration \
        --subjects sub-013 sub-016 sub-036 sub-037
"""

import argparse
import json

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from noise_gate.apply_gate import GATE_DIR
from noise_gate.config import OUTPUTS
from noise_gate.features import FEATURE_NAMES
from noise_gate.io_seizeit2 import (SEIZEIT2_ROOT, find_recordings, intervals,
                                    read_events, window_overlap)
from noise_gate.train_gate import MODEL_PATH
from noise_gate.tuar_table import load_table

EPS = 1e-12
OUT_PATH = OUTPUTS / "refine_calibration.json"
RNG = np.random.default_rng(0)


def channel_type(name):
    return "cross" if "cross" in name.lower() else "ear"


def log_median(F):
    return np.median(np.log10(F + EPS), axis=0)


def calibrate(F, offset):
    """Multiply each feature by 10**offset (a shift on the log scale)."""
    return F * 10.0 ** offset


def load_recordings(subjects):
    """Per recording: features and channel type per channel, plus check masks."""
    recs = []
    for rec in find_recordings(SEIZEIT2_ROOT, subjects):
        rid = rec["recording_id"]
        d = dict(np.load(GATE_DIR / f"{rid}_diag.npz"))
        meta = json.loads((GATE_DIR / f"{rid}.json").read_text())
        starts = d["window_start_s"]
        ev = read_events(rec)
        sz = intervals(ev, "sz")
        emg = d["emg_rms"]
        recs.append({
            "subject": rec["subject"],
            "F": [d["features_ch1"], d["features_ch2"]],
            "type": [channel_type(meta["ch1"]), channel_type(meta["ch2"])],
            "p_current": np.maximum(d["p_noisy_ch1"], d["p_noisy_ch2"]),
            "impd": window_overlap(intervals(ev, "impd"), starts, 2.0),
            "sz": window_overlap(sz, starts, 2.0),
            "onset": window_overlap([(a, a + 10) for a, _ in sz], starts, 2.0),
            "huge": (d["maxabs_ch1"] > 500) | (d["maxabs_ch2"] > 500),
            "emg_top": emg >= np.nanpercentile(emg, 90),
            "emg_low": emg <= np.nanpercentile(emg, 50),
        })
    return recs


def offsets_from(recs, tuar_med):
    """Per channel type: TUAR log-median minus SeizeIT2 log-median."""
    out = {}
    for t in ("ear", "cross"):
        F = [r["F"][k] for r in recs for k in (0, 1) if r["type"][k] == t]
        if F:
            out[t] = tuar_med - log_median(np.concatenate(F))
    return out


def summarize(flag, R):
    return {"all": flag.mean(), "impd": flag[R["impd"]].mean(),
            "huge": flag[R["huge"]].mean(), "emg_top10": flag[R["emg_top"]].mean(),
            "emg_low50": flag[R["emg_low"]].mean(), "seizure": flag[R["sz"]].mean(),
            "onset": flag[R["onset"]].mean()}


def domain_accuracy(Xt, gt, Xs, gs, n_max=20000):
    """How well can a classifier tell TUAR from SeizeIT2 windows? 50% = can't."""
    m = min(len(Xt), len(Xs), n_max)
    it = RNG.choice(len(Xt), m, replace=False)
    is_ = RNG.choice(len(Xs), m, replace=False)
    X = np.log10(np.concatenate([Xt[it], Xs[is_]]) + EPS)
    y = np.r_[np.zeros(m), np.ones(m)]
    g = np.concatenate([gt[it], gs[is_]])
    acc = []
    for tr, te in GroupKFold(n_splits=len(np.unique(gs))).split(X, y, g):
        clf = HistGradientBoostingClassifier(random_state=0).fit(X[tr], y[tr])
        acc.append((clf.predict(X[te]) == y[te]).mean())
    return float(np.mean(acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    args = ap.parse_args()

    t = load_table()
    tuar_med = log_median(t["features"])
    model = joblib.load(MODEL_PATH)["model"]
    recs = load_recordings(args.subjects)
    subjects = sorted({r["subject"] for r in recs})

    # 1. how far off is the device? (offsets from all subjects, for reading only)
    full = offsets_from(recs, tuar_med)
    print("SeizeIT2 median window / TUAR median window, per feature:")
    print(f"  {'feature':<12}" + "".join(f"{t_:>9}" for t_ in full))
    for j, name in enumerate(FEATURE_NAMES):
        print(f"  {name:<12}" + "".join(f"{10 ** -full[t_][j]:>8.2f}x" for t_ in full))

    # 2. leave-one-subject-out calibration
    for s in subjects:
        off = offsets_from([r for r in recs if r["subject"] != s], tuar_med)
        for r in recs:
            if r["subject"] == s:
                r["F_cal"] = [calibrate(r["F"][k], off[r["type"][k]]) for k in (0, 1)]
                r["p_cal"] = np.maximum(*[model.predict_proba(f)[:, 1] for f in r["F_cal"]])

    R = {k: np.concatenate([r[k] for r in recs])
         for k in ("p_current", "p_cal", "impd", "sz", "onset", "huge", "emg_top", "emg_low")}
    sub = np.concatenate([[r["subject"]] * len(r["p_current"]) for r in recs])
    versions = {"A current, threshold 0.5": R["p_current"] >= 0.5,
                "B current, threshold 0.9": R["p_current"] >= 0.9,
                "D calibrated, threshold 0.5": R["p_cal"] >= 0.5,
                "E calibrated, threshold 0.9": R["p_cal"] >= 0.9}
    res = {"offsets_x": {t_: dict(zip(FEATURE_NAMES, (10 ** -v).round(3).tolist()))
                         for t_, v in full.items()},
           "pooled": {}, "per_subject": {}}
    print(f"\nShare of windows flagged ({len(sub):,} windows, {len(subjects)} subjects, "
          "offsets leave-one-subject-out):")
    print(f"  {'version':<30}{'all':>7}{'impd':>7}{'>500µV':>8}{'EMG top10':>10}"
          f"{'EMG low50':>10}{'seizure':>9}{'onset':>7}")
    for name, flag in versions.items():
        r = summarize(flag, R)
        res["pooled"][name] = {k: float(v) for k, v in r.items()}
        print(f"  {name:<30}" + "".join(f"{v:>7.1%} " for v in r.values()))

    print("\nFlag rate per subject:")
    print(f"  {'version':<30}" + "".join(f"{s:>9}" for s in subjects))
    for name, flag in versions.items():
        rates = {s: float(flag[sub == s].mean()) for s in subjects}
        res["per_subject"][name] = rates
        print(f"  {name:<30}" + "".join(f"{v:>8.1%} " for v in rates.values()))

    # 3. did the calibration shrink the gap between the datasets?
    clean_t = t["noisy"] == 0
    Xt, gt = t["features"][clean_t], t["patient"][clean_t]
    ok = [~(r["impd"] | r["sz"] | r["huge"]) for r in recs]
    gs = np.concatenate([np.repeat(r["subject"], 2 * m.sum()) for r, m in zip(recs, ok)])
    before = np.concatenate([r["F"][k][m] for r, m in zip(recs, ok) for k in (0, 1)])
    after = np.concatenate([r["F_cal"][k][m] for r, m in zip(recs, ok) for k in (0, 1)])
    res["domain_accuracy"] = {"before": domain_accuracy(Xt, gt, before, gs),
                              "after": domain_accuracy(Xt, gt, after, gs)}
    print("\nTUAR-vs-SeizeIT2 classifier accuracy on clean-looking windows "
          "(50% = indistinguishable):")
    print(f"  before {res['domain_accuracy']['before']:.1%}   "
          f"after {res['domain_accuracy']['after']:.1%}")
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n-> {OUT_PATH}")


if __name__ == "__main__":
    main()
