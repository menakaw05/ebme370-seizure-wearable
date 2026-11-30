"""Window labels for TUAR: is this 2 s window of this channel noisy?

Starting rule: a window-channel is noisy (1) if any artifact event on that
channel overlaps it at all, otherwise clean (0). A1-A2 has no annotations of
its own, so it is noisy if A1-T3 or T4-A2 is annotated.

How: paint each channel's events onto a per-sample 0/1 mask, then cut the
mask with the SAME window() used for the signal. That makes label window k
and signal window k identical by construction, whatever the window length
or step.

Extra columns, so later experiments don't need relabeling:
  overlap_s        seconds of the window covered by any event
                   (`min_overlap_s` turns "any overlap" into e.g. 0.5 s)
  labels           artifact labels touching a noisy window, e.g. "musc"
  whole_head_only  noisy only because of events that were copied onto all
                   22 montage channels (may not be visible on this channel)
"""

from collections import defaultdict

import numpy as np

from .config import (ANNOTATION_CHANNELS, CLEAN_LABELS, FS,
                     N_MONTAGE_CHANNELS, WIN_N)
from .preprocess import window


def whole_head_keys(events, n_channels=N_MONTAGE_CHANNELS):
    """(start, stop, label) of events annotated identically on every channel."""
    channels = defaultdict(set)
    for e in events:
        channels[(e.start, e.stop, e.label)].add(e.channel)
    return {k for k, chs in channels.items() if len(chs) >= n_channels}


def event_mask(events, n_samples, fs=FS):
    """1 where any of `events` is active, sample by sample (union of events)."""
    mask = np.zeros(n_samples)
    for e in events:
        i0 = max(0, int(np.floor(e.start * fs)))
        i1 = min(n_samples, int(np.ceil(e.stop * fs)))
        mask[i0:i1] = 1
    return mask


def label_windows(events, gate_channel, n_samples, fs=FS, win_n=WIN_N,
                  step_n=None, min_overlap_s=0.0):
    """Label every window of one gate channel of one recording.

    events: all Events of the recording (from io_tuar.read_annotations)
    n_samples: length of the preprocessed signal at `fs`, so the windows
        here match window() on the signal exactly.
    """
    ann_channels = ANNOTATION_CHANNELS[gate_channel]
    evs = [e for e in events
           if e.channel in ann_channels and e.label not in CLEAN_LABELS]
    whole = whole_head_keys(events)

    wins, starts = window(event_mask(evs, n_samples, fs), fs, win_n, step_n)
    overlap_n = wins.sum(axis=1).astype(int)          # samples covered
    min_n = max(1, int(np.ceil(min_overlap_s * fs)))  # "any" = 1 sample
    noisy = overlap_n >= min_n

    stops = starts + win_n / fs
    labels = [set() for _ in starts]
    specific = np.zeros(len(starts), dtype=bool)  # touched by a non-copied event
    for e in evs:
        idx = np.nonzero((e.start < stops) & (e.stop > starts))[0]
        for i in idx:
            labels[i].add(e.label)
        if (e.start, e.stop, e.label) not in whole:
            specific[idx] = True

    return {
        "start_s": starts,
        "overlap_s": overlap_n / fs,
        "noisy": noisy.astype(np.int8),
        "labels": ["+".join(sorted(s)) if n else ""
                   for s, n in zip(labels, noisy)],
        "whole_head_only": noisy & ~specific,
    }
