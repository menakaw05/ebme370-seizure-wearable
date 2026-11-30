"""Step 4 sanity check for features.py.

Part 1 (always): features for one recording; do noisy windows have higher
  D1 / FFT 80-100 Hz energy than clean ones?
Part 2 (once outputs/tuar_windows.npz exists): the same question across all
  290 files, split by native sampling rate (step 2 found the high-frequency
  spectrum shape differs by hardware group), plus a check of whether
  z-scoring hides the noise in recordings that are noisy end to end.

"Separation" is the AUROC of one feature on its own: the chance that a random
noisy window has a higher value than a random clean one. 0.5 = useless,
1.0 = perfect, below 0.5 = noisy windows tend to be LOWER.

Run from the repo root:
    .venv/bin/python -m scripts.check_features --recording <TUAR recording id>
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from noise_gate.config import (GATE_CHANNELS, OUTPUTS, TUAR_FOLDER,  # noqa: E402
                               TUAR_ROOT)
from noise_gate.features import FEATURE_NAMES  # noqa: E402
from noise_gate.tuar_table import (TABLE_PATH, load_table,  # noqa: E402
                                   recording_rows)

# Which TUAR recording(s) to plot is given on the command line, so no
# recording names end up in the (public) repo.
MAIN = None


def auroc(noisy_vals, clean_vals):
    if len(noisy_vals) == 0 or len(clean_vals) == 0:
        return np.nan
    u = mannwhitneyu(noisy_vals, clean_vals).statistic
    return u / (len(noisy_vals) * len(clean_vals))


def separation_table(X, y, title):
    print(f"\n{title}")
    print(f"  {'feature':<13}{'median clean':>13}{'median noisy':>14}"
          f"{'ratio':>8}{'AUROC':>8}")
    for j, name in enumerate(FEATURE_NAMES):
        c, n = X[y == 0, j], X[y == 1, j]
        print(f"  {name:<13}{np.median(c):>13.3g}{np.median(n):>14.3g}"
              f"{np.median(n) / np.median(c):>8.2f}{auroc(n, c):>8.3f}")


def one_recording():
    parts = recording_rows(TUAR_ROOT / "edf" / TUAR_FOLDER / f"{MAIN}.edf")
    print(f"== {MAIN}")
    print(f"  {'channel':<8}{'clean':>7}{'noisy':>7}{'AUROC dwt_D1':>14}"
          f"{'AUROC fft_80_100':>18}")
    for p in parts:
        X, y = p["features"], p["noisy"]
        print(f"  {p['channel'][0]:<8}{(y == 0).sum():>7}{(y == 1).sum():>7}"
              f"{auroc(X[y == 1, 4], X[y == 0, 4]):>14.3f}"
              f"{auroc(X[y == 1, 5], X[y == 0, 5]):>18.3f}")
    X = np.concatenate([p["features"] for p in parts])
    y = np.concatenate([p["noisy"] for p in parts])
    separation_table(X, y, "All three channels pooled:")


def dataset(t):
    X, y = t["features"], t["noisy"]
    print(f"\n== full table: {len(y)} window-channels, {y.mean():.1%} noisy, "
          f"{len(np.unique(t['patient']))} patients")
    separation_table(X, y, "All files, all channels:")

    fs = t["fs_native"]
    groups = {"250 Hz": fs == 250, "256 Hz": fs == 256,
              "other": (fs != 250) & (fs != 256)}
    print("\nAUROC per feature, by native sampling rate (channels pooled):")
    print(f"  {'feature':<13}" + "".join(f"{g:>10}" for g in groups)
          + "".join(f"{ch:>9}" for ch in GATE_CHANNELS))
    for j, name in enumerate(FEATURE_NAMES):
        cells = [auroc(X[m & (y == 1), j], X[m & (y == 0), j])
                 for m in groups.values()]
        cells += [auroc(X[(t["channel"] == ch) & (y == 1), j],
                        X[(t["channel"] == ch) & (y == 0), j])
                  for ch in GATE_CHANNELS]
        print(f"  {name:<13}" + "".join(f"{c:>10.3f}" for c in cells[:3])
              + "".join(f"{c:>9.3f}" for c in cells[3:]))
    print("  windows: " + ", ".join(
        f"{g} {m.sum()} ({y[m].mean():.0%} noisy, "
        f"{len(np.unique(t['patient'][m]))} patients)"
        for g, m in groups.items()))

    # Does z-scoring hide noise in recordings that are noisy end to end?
    rec_share = {}
    for r in np.unique(t["recording"]):
        m = t["recording"] == r
        rec_share[r] = min(y[m & (t["channel"] == ch)].mean()
                           for ch in GATE_CHANNELS)
    heavy = np.array([rec_share[r] > 0.9 for r in t["recording"]])
    print(f"\nZ-score check: recordings >90% noisy on all channels "
          f"({len({r for r, s in rec_share.items() if s > 0.9})} files) vs the rest")
    print(f"  {'feature':<13}{'clean (rest)':>14}{'noisy (rest)':>14}"
          f"{'noisy (heavy)':>15}   medians")
    for j in (4, 5, 6, 7):
        print(f"  {FEATURE_NAMES[j]:<13}"
              f"{np.median(X[~heavy & (y == 0), j]):>14.3g}"
              f"{np.median(X[~heavy & (y == 1), j]):>14.3g}"
              f"{np.median(X[heavy & (y == 1), j]):>15.3g}")
    plot_histograms(X, y)


def plot_histograms(X, y):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j, ax in enumerate(axes.flat):
        v = np.log10(X[:, j] + 1e-12)
        lo, hi = np.percentile(v, [0.5, 99.5])
        bins = np.linspace(lo, hi, 80)
        ax.hist(v[y == 0], bins=bins, density=True, alpha=0.55,
                color="tab:blue", label="clean")
        ax.hist(v[y == 1], bins=bins, density=True, alpha=0.55,
                color="tab:red", label="noisy")
        ax.set_title(f"{FEATURE_NAMES[j]}  (AUROC "
                     f"{auroc(X[y == 1, j], X[y == 0, j]):.2f})", fontsize=10)
        ax.set_xlabel("log10(value)")
    axes[0, 0].legend()
    fig.suptitle("TUAR 01_tcp_ar, all channels: feature distributions, "
                 "noisy vs clean windows")
    fig.tight_layout()
    out = OUTPUTS / "step4_feature_histograms.png"
    fig.savefig(out, dpi=110)
    print(f"-> {out.relative_to(OUTPUTS.parent)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True,
                    help="TUAR recording id, e.g. <patient>_s001_t000")
    MAIN = ap.parse_args().recording
    one_recording()
    if TABLE_PATH.exists():
        dataset(load_table())
    else:
        print(f"\n(no {TABLE_PATH.name} yet: build it with "
              "`.venv/bin/python -m noise_gate.tuar_table`)")
