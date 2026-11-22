"""Step 6: does the A1-A2 cross-head stand-in help or hurt?

A. Gate trained on T3-T5 + T4-T6 + A1-A2 (step 5)
B. Gate trained on T3-T5 + T4-T6 only
Both use the SAME patient folds. Compared on:
  * T3-T5 / T4-T6: does adding A1-A2 training data help the same-side channels?
  * A1-A2: B has never seen this channel, so this is a "new channel" test,
    the situation the gate is in on SeizeIT2.
C. Label-rule check for A1-A2: A1-A2 borrows labels from A1-T3 / T4-A2, but
   an A1-T3 artifact may come from T3, which is not in A1-A2. Score the same
   predictions against a stricter rule: noisy only if BOTH A1-T3 and T4-A2
   are annotated in the window. If A1-A2 looks much better under the strict
   rule, borrowed-label noise explains part of its weakness.

Run from the repo root:   .venv/bin/python -m scripts.ablation_a1a2
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from noise_gate.config import FS, GATE_CHANNELS, OUTPUTS, TUAR_FOLDER, TUAR_ROOT, WIN_N
from noise_gate.io_tuar import read_annotations
from noise_gate.labels import event_mask
from noise_gate.preprocess import window
from noise_gate.train_gate import (OOF_PATH, cross_validate, heavy_rows,
                                   metrics)
from noise_gate.tuar_table import load_table


def strict_a1a2_labels(t):
    """Per A1-A2 row: 1 if BOTH A1-T3 and T4-A2 are annotated in the window."""
    a1 = t["channel"] == "A1-A2"
    strict = np.zeros(len(t["noisy"]), dtype=np.int8)
    for rec in np.unique(t["recording"]):
        idx = np.nonzero(a1 & (t["recording"] == rec))[0]
        idx = idx[np.argsort(t["start_s"][idx])]
        n = len(idx) * WIN_N  # same windows as the table (no partial window)
        events = read_annotations(TUAR_ROOT / "edf" / TUAR_FOLDER / f"{rec}.edf")
        covered = []
        for ch in ("A1-T3", "T4-A2"):
            evs = [e for e in events if e.channel == ch and e.label != "bckg"]
            wins, _ = window(event_mask(evs, n, FS))
            covered.append(wins.sum(axis=1) > 0)
        strict[idx] = (covered[0] & covered[1]).astype(np.int8)
    return strict


def row(name, y, p):
    m = metrics(y, p)
    return (f"  {name:<34}{m['noisy_share']:>6.0%}{m['precision']:>11.3f}"
            f"{m['recall']:>8.3f}{m['f1']:>7.3f}{m['auroc']:>8.3f}")


def main():
    t = load_table()
    oof = np.load(OOF_PATH)
    fold, p_all = oof["fold"], oof["p"]
    ch, y = t["channel"], t["noisy"]

    p_no_a1, _ = cross_validate(t, fold, train_rows=ch != "A1-A2")

    print(f"  {'evaluated on / trained on':<34}{'noisy':>6}{'precision':>11}"
          f"{'recall':>8}{'F1':>7}{'AUROC':>8}")
    for c in GATE_CHANNELS:
        m = ch == c
        print(row(f"{c} / all 3 channels", y[m], p_all[m]))
        print(row(f"{c} / T3-T5 + T4-T6 only", y[m], p_no_a1[m]))
    same = ch != "A1-A2"
    print(row("T3-T5+T4-T6 / all 3", y[same], p_all[same]))
    print(row("T3-T5+T4-T6 / T3-T5 + T4-T6 only", y[same], p_no_a1[same]))

    # per-fold spread for the same-side comparison
    d = [roc_auc_score(y[same & (fold == k)], p_no_a1[same & (fold == k)])
         - roc_auc_score(y[same & (fold == k)], p_all[same & (fold == k)])
         for k in np.unique(fold)]
    print(f"\nSame-side AUROC change from dropping A1-A2 training data, per fold: "
          + ", ".join(f"{x:+.3f}" for x in d))

    heavy, _ = heavy_rows(t)
    print("\nWithout the 12 heavy recordings:")
    for c in GATE_CHANNELS:
        m = (ch == c) & ~heavy
        print(row(f"{c} / all 3 channels", y[m], p_all[m]))
        print(row(f"{c} / T3-T5 + T4-T6 only", y[m], p_no_a1[m]))

    strict = strict_a1a2_labels(t)
    a1 = ch == "A1-A2"
    print("\nA1-A2 label rule (same predictions, different labels):")
    for name, lab in (("either A1-T3 or T4-A2 (current)", y), ("both A1-T3 and T4-A2", strict)):
        print(row(f"{name} / all 3", lab[a1], p_all[a1]))
        print(row(f"{name} / same-side only", lab[a1], p_no_a1[a1]))
    np.savez_compressed(OUTPUTS / "gate_oof_ablation.npz", p_no_a1=p_no_a1,
                        strict_a1a2=strict)


if __name__ == "__main__":
    main()
