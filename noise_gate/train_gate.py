"""Train and evaluate the TUAR noise gate.

Evaluation = patient-wise 5-fold cross-validation (StratifiedGroupKFold):
every patient is tested exactly once and is never in training at the same
time; folds get a similar noisy share. Five test sets give a mean AND a
spread, which matters because a few heavily-noisy patients could swing one
80/20 split.

The model sees the 8 features only, never the channel name or the native
sampling rate: the gate must work on SeizeIT2 channels it has never seen.

HistGradientBoostingClassifier(class_weight="balanced"), defaults otherwise,
except early stopping is OFF: by default it holds out a random 10% of the
training windows to decide when to stop, which mixes windows of the same
patients. No hyperparameter tuning.

After cross-validation, one final model is fit on all patients and saved for
SeizeIT2; the CV numbers estimate how that model does on new patients.

    .venv/bin/python -m noise_gate.train_gate
"""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from .config import GATE_CHANNELS, OUTPUTS
from .features import FEATURE_NAMES
from .tuar_table import load_table

SEED = 0
N_FOLDS = 5
THRESHOLD = 0.5
MODEL_PATH = OUTPUTS / "gate_model.joblib"
OOF_PATH = OUTPUTS / "gate_oof.npz"


def make_model(seed=SEED):
    return HistGradientBoostingClassifier(
        class_weight="balanced", early_stopping=False, random_state=seed)


def fold_ids(t, n_folds=N_FOLDS, seed=SEED):
    """Fold number per row; all rows of a patient share one fold."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(t["noisy"]), dtype=int)
    for k, (_, test) in enumerate(cv.split(t["features"], t["noisy"],
                                           groups=t["patient"])):
        fold[test] = k
    return fold


def cross_validate(t, fold, train_rows=None, seed=SEED):
    """Out-of-fold p_noisy for every row, plus the fold models.

    train_rows (bool mask) limits which rows are used for TRAINING, e.g.
    channel != "A1-A2" for the ablation; every row is still predicted.
    """
    X, y, pid = t["features"], t["noisy"], t["patient"]
    train_rows = np.ones(len(y), bool) if train_rows is None else train_rows
    p, models = np.empty(len(y)), []
    for k in np.unique(fold):
        tr, te = (fold != k) & train_rows, fold == k
        assert set(pid[tr]).isdisjoint(pid[te]), "patient leak"
        model = make_model(seed).fit(X[tr], y[tr])
        p[te] = model.predict_proba(X[te])[:, 1]
        models.append(model)
    return p, models


def metrics(y, p, threshold=THRESHOLD):
    pred = p >= threshold
    both = 0 < y.mean() < 1
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auroc": roc_auc_score(y, p) if both else np.nan,
        "ap": average_precision_score(y, p) if both else np.nan,
        "noisy_share": y.mean(),
        "n": len(y),
    }


def heavy_rows(t, share=0.9):
    """Rows of recordings that are >share noisy on every gate channel."""
    y = t["noisy"]
    heavy = set()
    for r in np.unique(t["recording"]):
        m = t["recording"] == r
        if min(y[m & (t["channel"] == ch)].mean() for ch in GATE_CHANNELS) > share:
            heavy.add(r)
    return np.isin(t["recording"], list(heavy)), heavy


def _ms(vals):
    return f"{np.nanmean(vals):.3f} ± {np.nanstd(vals):.3f}"


def report(t, fold, p, title):
    y = t["noisy"]
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    keys = ("precision", "recall", "f1", "auroc", "ap")
    per_fold = [metrics(y[fold == k], p[fold == k]) for k in np.unique(fold)]
    print("Per fold (threshold 0.5):")
    print(f"  {'fold':<6}{'patients':>9}{'windows':>9}{'noisy':>7}"
          + "".join(f"{k:>11}" for k in keys))
    for k, m in enumerate(per_fold):
        print(f"  {k:<6}{len(np.unique(t['patient'][fold == k])):>9}{m['n']:>9}"
              f"{m['noisy_share']:>6.0%} " + "".join(f"{m[x]:>11.3f}" for x in keys))
    print("  mean ± sd   " + "  ".join(f"{x} {_ms([m[x] for m in per_fold])}"
                                       for x in keys))

    print("\nPer channel (mean ± sd over folds):")
    print(f"  {'channel':<8}" + "".join(f"{k:>17}" for k in keys))
    out = {"overall": {x: [m[x] for m in per_fold] for x in keys}}
    for ch in GATE_CHANNELS:
        ms = [metrics(y[(fold == k) & (t["channel"] == ch)],
                      p[(fold == k) & (t["channel"] == ch)]) for k in np.unique(fold)]
        out[ch] = {x: [m[x] for m in ms] for x in keys}
        print(f"  {ch:<8}" + "".join(f"{_ms(out[ch][x]):>17}" for x in keys))
    return out


def breakdowns(t, p):
    y = t["noisy"]
    fs = t["fs_native"]
    heavy, heavy_set = heavy_rows(t)
    slices = {
        "native 250 Hz": fs == 250,
        "native 256 Hz": fs == 256,
        "native 400/512/1000 Hz": (fs != 250) & (fs != 256),
        f"without {len(heavy_set)} heavy recordings": ~heavy,
        "only heavy recordings": heavy,
    }
    print("\nPooled out-of-fold slices (threshold 0.5):")
    print(f"  {'slice':<32}{'windows':>9}{'noisy':>7}{'precision':>11}"
          f"{'recall':>8}{'F1':>7}{'AUROC':>7}")
    rows = {}
    for name, m in slices.items():
        r = metrics(y[m], p[m])
        rows[name] = r
        print(f"  {name:<32}{r['n']:>9}{r['noisy_share']:>6.0%} {r['precision']:>11.3f}"
              f"{r['recall']:>8.3f}{r['f1']:>7.3f}{r['auroc']:>7.3f}")

    print("\nRecall by artifact label (noisy windows caught at 0.5):")
    art = t["artifact"]
    labels, counts = np.unique(art[y == 1], return_counts=True)
    order = np.argsort(-counts)
    by_label = {}
    for i in order[:10]:
        m = (art == labels[i]) & (y == 1)
        by_label[labels[i]] = ((p[m] >= THRESHOLD).mean(), m.sum())
        print(f"  {labels[i]:<20}{m.sum():>8} windows   recall {(p[m] >= THRESHOLD).mean():.3f}")
    wh = t["whole_head_only"]
    print(f"  whole-head-only noisy windows: recall {(p[(y == 1) & wh] >= THRESHOLD).mean():.3f}; "
          f"channel-specific: {(p[(y == 1) & ~wh] >= THRESHOLD).mean():.3f}")
    clean_flag = (p[y == 0] >= THRESHOLD).mean()
    print(f"  clean windows flagged (false-positive rate): {clean_flag:.3f}")

    best = max(((th, f1_score(y, p >= th)) for th in np.arange(0.2, 0.91, 0.05)),
               key=lambda x: x[1])
    print(f"\nReference points: predict-all-noisy F1 = "
          f"{f1_score(y, np.ones_like(y)):.3f}; best single feature (dwt_D1) AUROC = "
          f"{roc_auc_score(y, t['features'][:, 4]):.3f}; F1 at the best threshold "
          f"({best[0]:.2f}, chosen on these same predictions, optimistic) = {best[1]:.3f}")
    return rows, by_label


def importance(t, fold, models, n_repeats=3, max_rows=60000):
    """Permutation importance (drop in AUROC) on each test fold, averaged."""
    rng = np.random.default_rng(SEED)
    drops = []
    for k, model in enumerate(models):
        idx = np.nonzero(fold == k)[0]
        idx = rng.choice(idx, min(max_rows, len(idx)), replace=False)
        r = permutation_importance(model, t["features"][idx], t["noisy"][idx],
                                   scoring="roc_auc", n_repeats=n_repeats,
                                   random_state=SEED)
        drops.append(r.importances_mean)
    drops = np.array(drops)
    print("\nPermutation importance (AUROC drop when a feature is shuffled, mean ± sd over folds):")
    for j in np.argsort(-drops.mean(axis=0)):
        print(f"  {FEATURE_NAMES[j]:<13}{drops[:, j].mean():>7.3f} ± {drops[:, j].std():.3f}")
    return drops


def main():
    t = load_table()
    fold = fold_ids(t)
    p, models = cross_validate(t, fold)
    report(t, fold, p, "Gate trained on all 3 channels, patient-wise 5-fold CV")
    breakdowns(t, p)
    importance(t, fold, models)
    np.savez_compressed(OOF_PATH, p=p, fold=fold)

    final = make_model().fit(t["features"], t["noisy"])
    joblib.dump({"model": final, "feature_names": FEATURE_NAMES,
                 "threshold": THRESHOLD, "trained_on": "TUAR v3.0.1 01_tcp_ar, "
                 "T3-T5/T4-T6/A1-A2, all 201 patients"}, MODEL_PATH)
    print(f"\nFinal model (all {len(np.unique(t['patient']))} patients) -> {MODEL_PATH}")
    print(f"Out-of-fold predictions -> {OOF_PATH}")


if __name__ == "__main__":
    main()
