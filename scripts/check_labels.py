"""Step 3 sanity check for labels.py.

1. Label one recording's windows (T3-T5, T4-T6, A1-A2) and print counts.
2. Overlay: per-window signal size with noisy windows marked (whole
   recording), plus a 20 s zoom showing events vs the 2 s window grid.
3. Dataset-wide class balance over all 01_tcp_ar files (CSV only, no EDF
   signal reading): noisy share under different overlap rules, whole-head
   copies, recordings that are labeled noisy almost end to end.

Run from the repo root:
    .venv/bin/python -m scripts.check_labels --recording <TUAR recording id>
Figures are written to outputs/ (gitignored: they show TUAR data).
"""

import argparse
import csv
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from noise_gate.config import (ANNOTATION_CHANNELS, FS, GATE_CHANNELS,  # noqa: E402
                               LINE_FREQ, OUTPUTS, TUAR_FOLDER, TUAR_ROOT,
                               WIN_S)
from noise_gate.io_tuar import (find_edfs, load_recording,  # noqa: E402
                                read_annotations, recording_ids)
from noise_gate.labels import event_mask, label_windows  # noqa: E402
from noise_gate.preprocess import filter_signal, window  # noqa: E402

# Which TUAR recording(s) to plot is given on the command line, so no
# recording names end up in the (public) repo.
MAIN = None
COLORS = {"T3-T5": "tab:blue", "T4-T6": "tab:orange", "A1-A2": "tab:green"}


def label_one():
    path = TUAR_ROOT / "edf" / TUAR_FOLDER / f"{MAIN}.edf"
    rec = load_recording(path)
    filt = {ch: filter_signal(x, rec["fs"], LINE_FREQ["tuar"])
            for ch, x in rec["channels"].items()}
    n = len(filt["T3-T5"])
    events = read_annotations(path)
    labs = {ch: label_windows(events, ch, n) for ch in GATE_CHANNELS}

    print(f"== {MAIN}: {n / FS:.0f} s, {len(events)} annotation rows")
    print(f"{'channel':<8}{'windows':>8}{'noisy':>7}{'window %':>10}"
          f"{'time %':>8}{'whole-head only':>17}   labels in noisy windows")
    for ch, lab in labs.items():
        evs = [e for e in events if e.channel in ANNOTATION_CHANNELS[ch]]
        time_pct = 100 * event_mask(evs, n).mean()
        print(f"{ch:<8}{len(lab['noisy']):>8}{lab['noisy'].sum():>7}"
              f"{100 * lab['noisy'].mean():>9.1f}%{time_pct:>7.1f}%"
              f"{lab['whole_head_only'].sum():>17}   "
              f"{dict(Counter(l for l in lab['labels'] if l))}")
    return filt, events, labs


def plot_overview(filt, labs):
    fig, axes = plt.subplots(3, 1, figsize=(15, 7.5), sharex=True)
    for ax, ch in zip(axes, GATE_CHANNELS):
        wins, starts = window(filt[ch])
        sd = wins.std(axis=1)
        noisy = labs[ch]["noisy"].astype(bool)
        assert np.array_equal(starts, labs[ch]["start_s"])  # same windows
        ax.semilogy(starts + WIN_S / 2, sd, color=COLORS[ch], lw=0.7)
        ax.scatter(starts[noisy] + WIN_S / 2, sd[noisy], s=8, color="red",
                   zorder=3, label="labeled noisy")
        ax.set_ylabel(f"{ch}\nwindow std (µV)")
        ax.text(0.005, 0.92, f"{noisy.sum()} / {len(noisy)} windows noisy",
                transform=ax.transAxes, fontsize=9, va="top")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time in recording (s)")
    fig.suptitle(f"{MAIN}: std of each 2 s filtered window; red = labeled "
                 "noisy (should sit on the bumps if labels line up)")
    fig.tight_layout()
    out = OUTPUTS / "step3_overview_labels.png"
    fig.savefig(out, dpi=110)
    print(f"-> {out.relative_to(OUTPUTS.parent)}")


def plot_zoom(filt, events, labs):
    # a short event on an earlobe or right channel whose start is mid-window
    cands = [e for e in events if e.channel in ("A1-T3", "T4-A2", "T4-T6")
             and e.stop - e.start < 3 and (e.start % WIN_S) > 0.3]
    e0 = cands[0]
    t0 = max(0.0, np.floor((e0.start - 8) / WIN_S) * WIN_S)
    t1 = t0 + 20
    fig, axes = plt.subplots(3, 1, figsize=(15, 7.5), sharex=True)
    for ax, ch in zip(axes, GATE_CHANNELS):
        i0, i1 = int(t0 * FS), int(t1 * FS)
        ax.plot(np.arange(i0, i1) / FS, filt[ch][i0:i1], color=COLORS[ch],
                lw=0.6)
        for e in events:
            if e.channel in ANNOTATION_CHANNELS[ch] and e.start < t1 and e.stop > t0:
                ax.axvspan(max(e.start, t0), min(e.stop, t1), color="red",
                           alpha=0.18)
                ax.text(max(e.start, t0), 0.02, f" {e.channel} {e.label}",
                        transform=ax.get_xaxis_transform(), fontsize=7,
                        color="red")
        lab = labs[ch]
        for s, noisy in zip(lab["start_s"], lab["noisy"]):
            if t0 <= s < t1:
                ax.axvline(s, color="0.75", lw=0.6)
                ax.axvspan(s, s + WIN_S, ymin=0.93, ymax=1.0,
                           color="red" if noisy else "0.85")
        ax.set_ylabel(f"{ch} (µV)")
    axes[-1].set_xlabel("time in recording (s)")
    fig.suptitle(f"{MAIN}, {t0:.0f}-{t1:.0f} s: annotated events (light red) "
                 "vs 2 s windows (grey lines); top bar red = window labeled noisy")
    fig.tight_layout()
    out = OUTPUTS / "step3_zoom_labels.png"
    fig.savefig(out, dpi=110)
    print(f"zoom on {e0.channel} {e0.label} {e0.start:.2f}-{e0.stop:.2f} s "
          f"-> {out.relative_to(OUTPUTS.parent)}")


def dataset_wide():
    inv = {r["file"]: r for r in csv.DictReader(
        open(OUTPUTS / "tuar_inventory_per_file.csv"))}
    agg = {ch: defaultdict(float) for ch in GATE_CHANNELS}
    label_counts = {ch: Counter() for ch in GATE_CHANNELS}
    per_file = defaultdict(dict)   # file -> ch -> noisy share
    patients_noisy = {ch: set() for ch in GATE_CHANNELS}
    file_labels = defaultdict(Counter)

    for path in find_edfs():
        events = read_annotations(path)
        n = int(round(float(inv[path.name]["duration_s"]) * FS))
        pid = recording_ids(path)["patient"]
        for ch in GATE_CHANNELS:
            lab = label_windows(events, ch, n)
            ov = lab["overlap_s"]
            a = agg[ch]
            a["windows"] += len(ov)
            for t in (0.0, 0.5, 1.0, 2.0):
                a[f"noisy_{t}"] += (ov >= max(t, 1 / FS)).sum()
            a["whole"] += lab["whole_head_only"].sum()
            evs = [e for e in events if e.channel in ANNOTATION_CHANNELS[ch]]
            a["time"] += event_mask(evs, n).sum() / FS
            a["seconds"] += n / FS
            label_counts[ch].update(l for l in lab["labels"] if l)
            per_file[path.name][ch] = lab["noisy"].mean()
            file_labels[path.name].update(l for l in lab["labels"] if l)
            if lab["noisy"].any():
                patients_noisy[ch].add(pid)

    print(f"\n== dataset-wide, {len(per_file)} files in {TUAR_FOLDER}")
    print(f"{'channel':<8}{'windows':>9}{'time %':>8}{'any':>8}{'>=0.5s':>8}"
          f"{'>=1s':>8}{'full 2s':>8}{'whole-head only':>17}{'patients':>10}")
    for ch, a in agg.items():
        w = a["windows"]
        print(f"{ch:<8}{int(w):>9}{100 * a['time'] / a['seconds']:>7.1f}%"
              + "".join(f"{100 * a[f'noisy_{t}'] / w:>7.1f}%" for t in (0.0, 0.5, 1.0, 2.0))
              + f"{100 * a['whole'] / a['noisy_0.0']:>15.1f}%*"
              + f"{len(patients_noisy[ch]):>10}")
    print("  (window % = share of windows labeled noisy under each overlap "
          "rule; *share of 'any'-rule noisy windows)")

    print("\nTop labels in noisy windows ('a+b' = two different events in one window):")
    for ch, c in label_counts.items():
        total = sum(c.values())
        print(f"  {ch:<6} " + ", ".join(f"{l} {100 * k / total:.0f}%"
                                        for l, k in c.most_common(6)))

    print("\nRecordings by noisy share of windows (count of files):")
    bins = [(0, 0), (0, .1), (.1, .5), (.5, .9), (.9, 1.01)]
    names = ["none", "<10%", "10-50%", "50-90%", ">90%"]
    print(f"  {'channel':<8}" + "".join(f"{n:>9}" for n in names))
    for ch in GATE_CHANNELS:
        shares = [per_file[f][ch] for f in per_file]
        counts = [sum(s == 0 for s in shares)] + [
            sum(lo < s <= hi if lo > 0 else 0 < s <= hi for s in shares)
            for lo, hi in bins[1:]]
        print(f"  {ch:<8}" + "".join(f"{c:>9}" for c in counts))

    heavy = sorted(f for f in per_file if min(per_file[f].values()) > 0.9)
    heavy_w = sum(int(round(float(inv[f]["duration_s"]) / WIN_S)) for f in heavy)
    print(f"\nFiles >90% noisy on all three channels: {len(heavy)} "
          f"({len({f.split('_')[0] for f in heavy})} patients, ~{heavy_w} "
          f"windows per channel); their main labels:")
    for f in heavy[:8]:
        top = ", ".join(f"{l} {k}" for l, k in file_labels[f].most_common(2))
        print(f"  {f}  {float(inv[f]['duration_s']) / 60:5.1f} min  {top}")
    if len(heavy) > 8:
        print(f"  ... and {len(heavy) - 8} more")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", required=True,
                    help="TUAR recording id, e.g. <patient>_s001_t000")
    MAIN = ap.parse_args().recording
    OUTPUTS.mkdir(exist_ok=True)
    filt, events, labs = label_one()
    plot_overview(filt, labs)
    plot_zoom(filt, events, labs)
    dataset_wide()
