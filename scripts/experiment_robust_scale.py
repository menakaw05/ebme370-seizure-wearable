"""Refinement 2: scale each recording by its TYPICAL window, not its average.

Intuition. Every recording is z-scored before features are computed, i.e.
divided by its overall standard deviation. In a long recording with a few
huge artifacts, those artifacts inflate the standard deviation, so every
ordinary window ends up looking small and oddly shaped to the gate.
Refinement 1 showed exactly that: the median SeizeIT2 window has 5-30% of the
TUAR median window's z-scored energy. A fixed dataset-wide correction did not
help because the inflation differs from recording to recording.

Fix: divide each recording (and channel) by the RMS of its median window
instead. Artifacts cannot move a median much, so a typical window gets the
same size in every recording, and an artifact stays big relative to it.

This can be done on the stored features, no EDF re-reading: the features of
a z-scored window scale exactly with 1/s for max_abs and line_length and with
1/s^2 for the energies (dwt_*, fft_80_100), where s is the typical window's
RMS in z units. Window energy is taken as the sum of the 5 DWT energies.

Same TUAR folds as step 5 (patient-wise), then the refitted model on the
SeizeIT2 subjects. The scale of a SeizeIT2 recording comes from that
recording alone (no labels, nothing from other subjects).

    .venv/bin/python -m scripts.experiment_robust_scale \
        --subjects sub-013 sub-016 sub-036 sub-037
"""

import argparse
import json

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from noise_gate.config import GATE_CHANNELS, OUTPUTS, WIN_N
from noise_gate.train_gate import OOF_PATH, cross_validate, make_model
from noise_gate.tuar_table import load_table
from scripts.experiment_calibration import (domain_accuracy, load_recordings,
                                            summarize)

ENERGY = slice(0, 6)     # dwt_A4..dwt_D1, fft_80_100
AMPLITUDE = slice(6, 8)  # max_abs, line_length
OUT_PATH = OUTPUTS / "refine_robust_scale.json"


def window_energy(F):
    return F[:, :5].sum(axis=1)


def typical_rms(F):
    """RMS (z units) of the median window of one recording-channel."""
    return np.sqrt(np.median(window_energy(F)) / WIN_N)


def rescale(F, s):
    out = F.copy()
    out[:, ENERGY] /= s ** 2
    out[:, AMPLITUDE] /= s
    return out


def rescale_groups(F, groups):
    out = np.empty_like(F)
    for g in np.unique(groups):
        m = groups == g
        out[m] = rescale(F[m], typical_rms(F[m]))
    return out


def heavy_tail(F):
    """Median window energy / mean window energy (1 = no heavy tail)."""
    e = window_energy(F)
    return np.median(e) / e.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    args = ap.parse_args()

    t = load_table()
    groups = np.char.add(np.char.add(t["recording"], "|"), t["channel"])
    recs = load_recordings(args.subjects)
    res = {}

    # 0. is the overall std inflated by artifacts?
    ht_t = [heavy_tail(t["features"][groups == g]) for g in np.unique(groups)]
    ht_s = [heavy_tail(r["F"][k]) for r in recs for k in (0, 1)]
    res["median_over_mean_energy"] = {"tuar": float(np.median(ht_t)),
                                      "seizeit2": float(np.median(ht_s))}
    print("Median window energy / mean window energy, per recording-channel "
          "(1.0 = artifacts don't inflate the scale):")
    print(f"  TUAR      median {np.median(ht_t):.2f}  "
          f"(10th-90th pct {np.percentile(ht_t, 10):.2f}-{np.percentile(ht_t, 90):.2f}, "
          f"n={len(ht_t)})")
    print(f"  SeizeIT2  median {np.median(ht_s):.2f}  "
          f"(range {min(ht_s):.2f}-{max(ht_s):.2f}, n={len(ht_s)})")

    # 1. TUAR: same patient-wise folds as step 5
    oof = np.load(OOF_PATH)
    fold, p_cur = oof["fold"], oof["p"]
    t_rs = dict(t, features=rescale_groups(t["features"], groups))
    p_rs, _ = cross_validate(t_rs, fold)
    y = t["noisy"]
    res["tuar"] = {}
    print("\nTUAR patient-wise CV (same folds as step 5):")
    for name, p in (("current", p_cur), ("typical-window scale", p_rs)):
        r = {"auroc": roc_auc_score(y, p), "f1@0.5": f1_score(y, p >= 0.5)}
        for ch in GATE_CHANNELS:
            m = t["channel"] == ch
            r[f"auroc {ch}"] = roc_auc_score(y[m], p[m])
        res["tuar"][name] = {k: float(v) for k, v in r.items()}
        print(f"  {name:<22}" + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))

    # 2. SeizeIT2 with the refitted model
    model = make_model().fit(t_rs["features"], y)
    for r in recs:
        r["F_rs"] = [rescale(f, typical_rms(f)) for f in r["F"]]
        r["p_rs"] = np.maximum(*[model.predict_proba(f)[:, 1] for f in r["F_rs"]])
    R = {k: np.concatenate([r[k] for r in recs])
         for k in ("p_current", "p_rs", "impd", "sz", "onset", "huge", "emg_top", "emg_low")}
    sub = np.concatenate([[r["subject"]] * len(r["p_current"]) for r in recs])
    subjects = sorted(set(sub))
    versions = {"A current, threshold 0.5": R["p_current"] >= 0.5,
                "B current, threshold 0.9": R["p_current"] >= 0.9,
                "F typical-window, thr 0.5": R["p_rs"] >= 0.5,
                "G typical-window, thr 0.9": R["p_rs"] >= 0.9}
    res["pooled"], res["per_subject"] = {}, {}
    print(f"\nSeizeIT2: share of windows flagged ({len(sub):,} windows, "
          f"{len(subjects)} subjects):")
    print(f"  {'version':<28}{'all':>7}{'impd':>7}{'>500µV':>8}{'EMG top10':>10}"
          f"{'EMG low50':>10}{'seizure':>9}{'onset':>7}")
    for name, flag in versions.items():
        s = summarize(flag, R)
        res["pooled"][name] = {k: float(v) for k, v in s.items()}
        print(f"  {name:<28}" + "".join(f"{v:>7.1%} " for v in s.values()))
    print("\nFlag rate per subject:")
    print(f"  {'version':<28}" + "".join(f"{s:>9}" for s in subjects))
    for name, flag in versions.items():
        rates = {s: float(flag[sub == s].mean()) for s in subjects}
        res["per_subject"][name] = rates
        print(f"  {name:<28}" + "".join(f"{v:>8.1%} " for v in rates.values()))

    # 3. gap between datasets, before and after
    clean_t = y == 0
    ok = [~(r["impd"] | r["sz"] | r["huge"]) for r in recs]
    gs = np.concatenate([np.repeat(r["subject"], 2 * m.sum()) for r, m in zip(recs, ok)])
    before = np.concatenate([r["F"][k][m] for r, m in zip(recs, ok) for k in (0, 1)])
    after = np.concatenate([r["F_rs"][k][m] for r, m in zip(recs, ok) for k in (0, 1)])
    res["domain_accuracy"] = {
        "before": domain_accuracy(t["features"][clean_t], t["patient"][clean_t], before, gs),
        "after": domain_accuracy(t_rs["features"][clean_t], t["patient"][clean_t], after, gs)}
    print("\nTUAR-vs-SeizeIT2 classifier accuracy on clean-looking windows "
          "(50% = indistinguishable):")
    print(f"  before {res['domain_accuracy']['before']:.1%}   "
          f"after {res['domain_accuracy']['after']:.1%}")
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n-> {OUT_PATH}")


if __name__ == "__main__":
    main()
