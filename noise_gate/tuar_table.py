"""Build the TUAR window table: one row per (recording, channel, 2 s window).

Each row: the 8 features, the noisy/clean label, and everything needed to
split and slice results later (patient, recording, channel, native sampling
rate, overlap seconds, artifact labels, whole-head flag).

Build once (reads every EDF, a few minutes):
    .venv/bin/python -m noise_gate.tuar_table
Writes outputs/tuar_windows.npz (gitignored: derived from TUAR).
"""

import time

import numpy as np

from .config import LINE_FREQ, OUTPUTS
from .features import FEATURE_NAMES, window_features
from .io_tuar import find_edfs, load_recording, read_annotations
from .labels import label_windows
from .preprocess import preprocess, window

TABLE_PATH = OUTPUTS / "tuar_windows.npz"


def recording_rows(path, robust=False):
    """All window rows of one recording, one dict of arrays per channel."""
    rec = load_recording(path)
    events = read_annotations(path)
    parts = []
    for ch, x in rec["channels"].items():
        z = preprocess(x, rec["fs"], LINE_FREQ["tuar"], robust=robust)
        wins, starts = window(z)
        lab = label_windows(events, ch, len(z))
        n = len(starts)
        parts.append({
            "features": window_features(wins),
            "noisy": lab["noisy"],
            "overlap_s": lab["overlap_s"],
            "whole_head_only": lab["whole_head_only"],
            "artifact": np.array(lab["labels"], dtype=str),
            "start_s": starts,
            "channel": np.full(n, ch),
            "patient": np.full(n, rec["patient"]),
            "recording": np.full(n, rec["recording"]),
            "fs_native": np.full(n, rec["fs"]),
        })
    return parts


def build_table(paths=None, robust=False):
    paths = find_edfs() if paths is None else paths
    parts, t0 = [], time.time()
    for i, p in enumerate(paths, 1):
        parts.extend(recording_rows(p, robust))
        if i % 25 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)} recordings, {time.time() - t0:.0f} s",
                  flush=True)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def save_table(table, path=TABLE_PATH):
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, feature_names=np.array(FEATURE_NAMES), **table)


def load_table(path=TABLE_PATH):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


if __name__ == "__main__":
    table = build_table()
    save_table(table)
    print(f"{len(table['noisy'])} rows, {table['noisy'].mean():.1%} noisy "
          f"-> {TABLE_PATH}")
