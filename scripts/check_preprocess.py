"""Step 2 sanity check for io_tuar + preprocess.

1. Load one 250 Hz recording, build T3-T5 / T4-T6 / A1-A2, filter, z-score,
   window; print amplitude stats at each stage.
2. Plot a clean and a noisy 10 s excerpt, raw vs filtered.
3. Plot raw vs filtered power spectra (is the 60 Hz notch working? is there
   real energy at 80-100 Hz for the muscle feature?).
4. Check 256 -> 250 Hz resampling leaves 0-100 Hz untouched.
5. Look for a hidden hardware low-pass in each sampling-rate group (the EDF
   pre-filter field is blank, so the spectrum is the only evidence).

Run from the repo root:
    .venv/bin/python -m scripts.check_preprocess \
        --recording <a 250 Hz TUAR recording> --resampled <a 256 Hz one>
Figures are written to outputs/ (gitignored: they show TUAR data).
"""

import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from noise_gate.config import (FS, LINE_FREQ, OUTPUTS, TUAR_FOLDER,  # noqa: E402
                               TUAR_ROOT)
from noise_gate.io_tuar import load_recording  # noqa: E402
from noise_gate.preprocess import (filter_signal, resample, window,  # noqa: E402
                                   zscore)

# Which TUAR recording(s) to plot is given on the command line, so no
# recording names end up in the (public) repo.
MAIN = RESAMPLED = None
LINE = LINE_FREQ["tuar"]
# annotation channels that label each gate channel
ANN_FOR = {"T3-T5": {"T3-T5"}, "T4-T6": {"T4-T6"}, "A1-A2": {"A1-T3", "T4-A2"}}
COLORS = {"T3-T5": "tab:blue", "T4-T6": "tab:orange", "A1-A2": "tab:green"}


def edf_path(stem):
    return TUAR_ROOT / "edf" / TUAR_FOLDER / f"{stem}.edf"


def events(stem):
    """All artifact events of a recording: (channel, start, stop, label)."""
    lines = [l for l in open(edf_path(stem).with_suffix(".csv"))
             if not l.startswith("#") and l.strip()]
    return [(r["channel"], float(r["start_time"]), float(r["stop_time"]),
             r["label"]) for r in csv.DictReader(lines)]


def psd(x, fs):
    return signal.welch(x, fs=fs, nperseg=int(4 * fs))   # 0.25 Hz bins


def band_db(f, p, lo, hi):
    return 10 * np.log10(p[(f >= lo) & (f < hi)].mean())


def line_peak_db(f, p, f0):
    """How far the line-frequency peak sticks out above its neighbours (dB)."""
    peak = p[(f >= f0 - 1) & (f <= f0 + 1)].max()
    near = ((f >= f0 - 6) & (f <= f0 - 3)) | ((f >= f0 + 3) & (f <= f0 + 6))
    return 10 * np.log10(peak / np.median(p[near]))


def main_recording():
    rec = load_recording(edf_path(MAIN))
    fs = rec["fs"]
    n = len(rec["channels"]["T3-T5"])
    print(f"== {rec['recording']}  patient {rec['patient']}  {fs:g} Hz  "
          f"{n / fs / 60:.1f} min")

    filt = {ch: filter_signal(x, fs, LINE) for ch, x in rec["channels"].items()}
    print(f"\n{'channel':<8}{'raw std':>9}{'raw p99.9':>11}{'filt std':>10}"
          f"{'filt p99.9':>11}{'z mean':>8}{'z std':>7}{'robust-z std':>14}")
    for ch, x in rec["channels"].items():
        y = filt[ch]
        z, zr = zscore(y), zscore(y, robust=True)
        print(f"{ch:<8}{x.std():>8.1f}µ{np.percentile(abs(x - x.mean()), 99.9):>10.1f}µ"
              f"{y.std():>9.1f}µ{np.percentile(abs(y), 99.9):>10.1f}µ"
              f"{z.mean():>8.0e}{z.std():>7.2f}{zr.std():>14.2f}")

    w, starts = window(zscore(filt["T3-T5"]))
    print(f"\nwindow(): {w.shape[0]} windows x {w.shape[1]} samples, "
          f"first start {starts[0]:.0f} s, last start {starts[-1]:.0f} s "
          f"(recording {n / fs:.0f} s -> expect {int(n / fs // 2)} windows)")
    return rec, filt


def plot_time(rec, filt):
    ev = events(MAIN)
    fs = rec["fs"]
    dur = len(rec["channels"]["T3-T5"]) / fs
    # noisy excerpt: centred on the first near-ear event lasting >= 2 s
    near = [e for e in ev if e[0] in set().union(*ANN_FOR.values())
            and e[2] - e[1] >= 2]
    mid = (near[0][1] + near[0][2]) / 2
    t_noisy = max(0.0, min(mid - 5, dur - 10))
    # clean excerpt: first 10 s after the first minute with no event anywhere
    t_clean = next(t for t in np.arange(60, dur - 10, 10)
                   if not any(s < t + 10 and e > t for _, s, e, _ in ev))

    fig, axes = plt.subplots(3, 2, figsize=(14, 8), sharex="col")
    for col, (t0, title) in enumerate(((t_clean, "clean"), (t_noisy, "noisy"))):
        for row, ch in enumerate(filt):
            ax = axes[row, col]
            i0, i1 = int(t0 * fs), int((t0 + 10) * fs)
            t = np.arange(i0, i1) / fs
            raw = rec["channels"][ch][i0:i1]
            ax.plot(t, raw - raw.mean(), color="0.6", lw=0.6, label="raw")
            ax.plot(t, filt[ch][i0:i1], color=COLORS[ch], lw=0.6,
                    label="filtered")
            for c, s, e, lab in ev:
                if c in ANN_FOR[ch] and s < t0 + 10 and e > t0:
                    ax.axvspan(max(s, t0), min(e, t0 + 10), color="red",
                               alpha=0.12)
                    ax.text(max(s, t0), ax.get_ylim()[1], f" {lab}",
                            va="top", fontsize=8, color="red")
            ax.set_ylabel(f"{ch} (µV)")
            if row == 0:
                ax.set_title(f"{title} excerpt, {t0:.0f}-{t0 + 10:.0f} s "
                             "(red = annotated on this channel)")
        axes[2, col].set_xlabel("time in recording (s)")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{MAIN}: raw (grey) vs notch + 0.5-100 Hz band-pass")
    fig.tight_layout()
    out = OUTPUTS / "step2_time_raw_vs_filtered.png"
    fig.savefig(out, dpi=110)
    print(f"\nclean excerpt {t_clean:.0f} s, noisy excerpt {t_noisy:.0f} s "
          f"-> {out.relative_to(OUTPUTS.parent)}")


def plot_psd(rec, filt):
    fs = rec["fs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    print(f"\n{'channel':<8}{'60 Hz peak raw':>16}{'after notch':>13}"
          f"{'80-100 Hz raw':>15}{'filtered':>10}   (dB; band power vs 30-45 Hz)")
    for ax, (ch, x) in zip(axes, rec["channels"].items()):
        f0, p0 = psd(x, fs)
        f1, p1 = psd(filt[ch], FS)
        ax.semilogy(f0, p0, color="0.5", lw=0.8, label="raw")
        ax.semilogy(f1, p1, color=COLORS[ch], lw=0.8, label="filtered")
        ax.axvspan(80, 100, color="gold", alpha=0.25, label="80-100 Hz feature")
        for fl in (LINE, 2 * LINE):
            ax.axvline(fl, color="red", ls=":", lw=0.8)
        ax.axvline(100, color="k", ls="--", lw=0.6)
        ax.set_title(ch)
        ax.set_xlabel("frequency (Hz)")
        ax.set_xlim(0, fs / 2)
        ref0, ref1 = band_db(f0, p0, 30, 45), band_db(f1, p1, 30, 45)
        print(f"{ch:<8}{line_peak_db(f0, p0, LINE):>14.1f}dB"
              f"{line_peak_db(f1, p1, LINE):>11.1f}dB"
              f"{band_db(f0, p0, 80, 100) - ref0:>13.1f}dB"
              f"{band_db(f1, p1, 80, 100) - ref1:>8.1f}dB")
    axes[0].set_ylabel("power (µV²/Hz)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{MAIN}: Welch PSD, raw vs filtered "
                 "(red dotted = 60/120 Hz, dashed = 100 Hz band edge)")
    fig.tight_layout()
    out = OUTPUTS / "step2_psd_raw_vs_filtered.png"
    fig.savefig(out, dpi=110)
    print(f"-> {out.relative_to(OUTPUTS.parent)}")


def check_resampling():
    rec = load_recording(edf_path(RESAMPLED))
    fs = rec["fs"]
    x = rec["channels"]["T3-T5"]
    y = resample(x, fs)
    print(f"\n== resampling {RESAMPLED}: {fs:g} Hz -> {FS} Hz")
    print(f"duration {len(x) / fs:.3f} s -> {len(y) / FS:.3f} s, "
          f"samples {len(x)} -> {len(y)}")
    f0, p0 = psd(x, fs)
    f1, p1 = psd(y, FS)
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (65, 80), (80, 100),
             (100, 115), (115, 125)]
    print("power change per band (resampled - original, dB): " + "  ".join(
        f"{lo}-{hi}: {band_db(f1, p1, lo, hi) - band_db(f0, p0, lo, hi):+.2f}"
        for lo, hi in bands))

    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
    a.semilogy(f0, p0, color="0.5", lw=1.6, label=f"original {fs:g} Hz")
    a.semilogy(f1, p1, color="tab:purple", lw=0.8, label=f"resampled {FS} Hz")
    a.axvline(100, color="k", ls="--", lw=0.6)
    a.set_ylabel("power (µV²/Hz)")
    a.legend()
    a.set_title(f"{RESAMPLED} T3-T5: resample_poly(125, 128)")
    common = f0[f0 <= FS / 2]
    diff = 10 * np.log10(np.interp(common, f1, p1) / np.interp(common, f0, p0))
    b.plot(common, diff, color="tab:purple", lw=0.8)
    b.axhline(0, color="k", lw=0.5)
    b.axvline(100, color="k", ls="--", lw=0.6)
    b.set_ylim(-6, 3)
    b.set_ylabel("dB change")
    b.set_xlabel("frequency (Hz)")
    fig.tight_layout()
    out = OUTPUTS / "step2_resampling_256_to_250.png"
    fig.savefig(out, dpi=110)
    print(f"-> {out.relative_to(OUTPUTS.parent)}")


def hidden_lowpass_check(per_rate=5):
    """Median raw T3-T5 band power (vs 30-45 Hz) for up to 5 files per rate.

    A hardware low-pass at, say, 70 Hz would show as a cliff between the
    70-80 and 80-100 Hz columns. A smooth spectrum falls only a few dB.
    """
    inv = [r for r in csv.DictReader(open(OUTPUTS / "tuar_inventory_per_file.csv"))
           if r["folder"] == TUAR_FOLDER]
    by_rate = defaultdict(list)
    for r in inv:
        by_rate[r["fs"]].append(r["file"])
    bands = [(55, 58), (70, 80), (80, 100), (100, 120)]
    print("\n== hidden low-pass check: raw T3-T5, median over up to "
          f"{per_rate} files per rate (dB vs 30-45 Hz)")
    print(f"{'rate':<9}{'files':>6}" + "".join(f"{f'{lo}-{hi}':>9}" for lo, hi in bands)
          + f"{'60 Hz peak':>12}")
    for rate in sorted(by_rate, key=lambda s: float(s.split()[0])):
        rows = []
        for name in by_rate[rate][:per_rate]:
            rec = load_recording(edf_path(name[:-4]))
            f, p = psd(rec["channels"]["T3-T5"], rec["fs"])
            ref = band_db(f, p, 30, 45)
            rows.append([band_db(f, p, lo, hi) - ref for lo, hi in bands]
                        + [line_peak_db(f, p, LINE)])
        med = np.median(rows, axis=0)
        print(f"{rate:<9}{len(rows):>6}" + "".join(f"{v:>9.1f}" for v in med[:-1])
              + f"{med[-1]:>12.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True,
                    help="250 Hz recording id with clean and noisy stretches, e.g. <patient>_s001_t000")
    ap.add_argument("--resampled", required=True, help="256 Hz recording id")
    a = ap.parse_args()
    MAIN, RESAMPLED = a.recording, a.resampled
    OUTPUTS.mkdir(exist_ok=True)
    rec, filt = main_recording()
    plot_time(rec, filt)
    plot_psd(rec, filt)
    check_resampling()
    hidden_lowpass_check()
