"""Find TUAR recordings, read the near-ear electrodes, build gate channels.

TUAR stores one signal per electrode against a common reference
("EEG T3-REF"). A bipolar channel is the difference of two of them:
(T3 - REF) - (T5 - REF) = T3 - T5, so the reference cancels out.
"""

import csv
import re
from collections import namedtuple
from pathlib import Path

import mne

from .config import ELECTRODES, GATE_CHANNELS, TUAR_FOLDER, TUAR_ROOT

# One artifact annotation: channel like "T3-T5", times in seconds, label like
# "musc". Seizure annotations live in separate *_seiz.csv files; never read.
Event = namedtuple("Event", "channel start stop label")

# "EEG T3-REF" (01, 03) or "EEG T3-LE" (02). We match on the electrode name
# because the "EEG" prefix alone is not enough: "EEG EKG1-REF" is ECG.
LABEL_RE = re.compile(r"^EEG\s+([A-Z0-9]+)-(REF|LE)$")


def find_edfs(root=TUAR_ROOT, folder=TUAR_FOLDER):
    """All EDF files under edf/<folder>, without assuming how deep they sit."""
    return sorted((Path(root) / "edf" / folder).rglob("*.edf"))


def recording_ids(path):
    """<patient>_s005_t000.edf -> patient <patient>, session <patient>_s005."""
    stem = Path(path).stem
    parts = stem.split("_")
    return {"patient": parts[0], "session": "_".join(parts[:2]),
            "recording": stem}


def electrode_labels(path, electrodes=ELECTRODES):
    """Map electrode name -> EDF signal label, e.g. 'T3' -> 'EEG T3-REF'."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    found = {}
    for label in raw.ch_names:
        m = LABEL_RE.match(label.strip().upper())
        if m and m.group(1) in electrodes and m.group(1) not in found:
            found[m.group(1)] = label
    missing = [e for e in electrodes if e not in found]
    if missing:
        raise ValueError(f"{Path(path).name}: missing electrodes {missing}")
    return found


def read_electrodes(path, electrodes=ELECTRODES):
    """Return ({electrode: signal in µV}, sampling rate in Hz).

    Only the requested signals are loaded (`include=`). This also matters for
    the sampling rate: MNE puts every loaded signal on one rate, so loading a
    faster non-EEG channel would silently upsample the EEG.
    """
    labels = electrode_labels(path, electrodes)
    raw = mne.io.read_raw_edf(path, include=list(labels.values()),
                              preload=True, verbose="error")
    data = raw.get_data(picks=list(labels.values()), units="uV")
    signals = {e: data[i] for i, e in enumerate(labels)}
    return signals, float(raw.info["sfreq"])


def build_channels(signals, channels=GATE_CHANNELS):
    """{electrode: signal} -> {"T3-T5": T3 - T5, ...} in µV."""
    return {name: signals[a] - signals[b] for name, (a, b) in channels.items()}


def read_annotations(edf_path):
    """Artifact events from the CSV next to the EDF (same name, .csv).

    The file starts with '#' header lines, then
    channel,start_time,stop_time,label,confidence.
    """
    csv_path = Path(edf_path).with_suffix(".csv")
    with open(csv_path, newline="") as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    return [Event(r["channel"].strip().upper(), float(r["start_time"]),
                  float(r["stop_time"]), r["label"].strip())
            for r in csv.DictReader(lines)]


def load_recording(path):
    """One TUAR recording as the 3 gate channels at the native rate, in µV."""
    signals, fs = read_electrodes(path)
    return {**recording_ids(path), "path": Path(path), "fs": fs,
            "channels": build_channels(signals)}
