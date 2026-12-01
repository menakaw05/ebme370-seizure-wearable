"""Plot EEG and ECG around one annotated seizure from the SeizeIT2 dataset.

Usage:
    python plot_seizure.py                       # sub-001 run-03, first seizure
    python plot_seizure.py sub-001 run-05        # another recording
    python plot_seizure.py sub-001 run-05 --pad 120 --event 0
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from classes.annotation import Annotation
from classes.data import Data

DATA_PATH = Path.home() / 'Data' / 'SeizeIT2' / 'ds005873'   # outside iCloud-synced Documents


def bandpass(x, fs, lo, hi):
    sos = signal.butter(4, [lo, hi], btype='band', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('subject', nargs='?', default='sub-002')
    ap.add_argument('run', nargs='?', default='run-03')
    ap.add_argument('--event', type=int, default=0, help='which seizure in the recording (0 = first)')
    ap.add_argument('--pad', type=float, default=60, help='seconds shown before and after the seizure')
    ap.add_argument('--out', default=None, help='output image path (default: plots/<sub>_<run>_sz<event>.png)')
    args = ap.parse_args()

    rec = [args.subject, args.run]
    ann = Annotation.loadAnnotation(DATA_PATH.as_posix(), rec)
    if not ann.events:
        raise SystemExit(f'{args.subject} {args.run} has no seizures annotated.')
    sz_start, sz_stop = ann.events[args.event]

    data = Data.loadData(DATA_PATH.as_posix(), rec, modalities=['eeg', 'ecg'])
    wanted = [c for c in ('BTEleft SD', 'BTEright SD', 'CROSStop SD', 'ECG SD') if c in data.channels]

    t0, t1 = max(sz_start - args.pad, 0), sz_stop + args.pad
    margin = 10  # extra seconds filtered and then trimmed, to avoid filter edge effects

    fig, axes = plt.subplots(len(wanted), 1, figsize=(14, 2.4 * len(wanted)), sharex=True)
    for ax, ch in zip(np.atleast_1d(axes), wanted):
        i = data.channels.index(ch)
        fs = data.fs[i]
        a, b = int(max(t0 - margin, 0) * fs), int((t1 + margin) * fs)
        x = np.asarray(data.data[i][a:b])
        lo, hi = (0.5, 40) if ch.startswith('ECG') else (0.5, 30)
        x = bandpass(x, fs, lo, hi)
        t = a / fs + np.arange(len(x)) / fs
        keep = (t >= t0) & (t <= t1)
        t_rel = t[keep] - sz_start  # seconds relative to seizure onset

        ax.plot(t_rel, x[keep], lw=0.5, color='k')
        ax.axvspan(0, sz_stop - sz_start, color='tab:red', alpha=0.15, label='annotated seizure')
        ax.axvline(0, color='tab:red', lw=1)
        ax.set_ylabel(f'{ch}\n(µV)' if not ch.startswith('ECG') else f'{ch}\n(µV)', fontsize=9)
        ylim = np.percentile(np.abs(x[keep]), 99.5) * 1.2
        ax.set_ylim(-ylim, ylim)

    axes = np.atleast_1d(axes)
    axes[0].legend(loc='upper right', fontsize=8)
    axes[-1].set_xlabel('Time relative to seizure onset (s)')
    title = (f'{args.subject} {args.run}  |  seizure {args.event}: {ann.types[args.event]}, '
             f'{ann.lateralization[args.event]} {ann.localization[args.event]}, {ann.vigilance[args.event]}  |  '
             f'onset {sz_start:.0f} s, duration {sz_stop - sz_start:.0f} s')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()

    out = Path(args.out) if args.out else Path(__file__).resolve().parent / 'plots' / f'{args.subject}_{args.run}_sz{args.event}.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
