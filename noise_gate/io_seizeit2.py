"""Load SeizeIT2 (OpenNeuro ds005873, BIDS) recordings.

Layout (confirmed from the files, Nov 21):
  sub-XXX/ses-01/eeg/sub-XXX_ses-01_task-szMonitoring_run-NN_eeg.edf
                    ..._eeg.json        SamplingFrequency 256, EEGMontage left/right/...
                    ..._events.tsv      onset, duration, eventType (sz*, bckg, impd)
                ses-01/ecg|emg|mov/...  (missing for ~3% of the data)

EEG EDFs are EDF+C (continuous, no gaps), 256 Hz, µV, 2 channels, e.g.
"BTEleft SD" (same-side) and "CROSStop SD" (cross-head). The README says the
device samples at 250 Hz, but the sidecars and the EDF headers say 256 Hz;
we trust the headers and resample to 250 Hz in preprocess.

Event types (events.json): sz* = seizure (ILAE subtypes), bckg = no seizure,
impd = impedance check ("likely to be artifactual").
"""

import csv
import json
import os
import re
from pathlib import Path

import mne
import numpy as np

SEIZEIT2_ROOT = Path(os.environ.get(
    "SEIZEIT2_ROOT", Path.home() / "data" / "seizeit2" / "ds005873")).expanduser()

TRAIN_SUBJECTS = [f"sub-{i:03d}" for i in range(1, 97)]      # official training
HELD_OUT_SUBJECTS = [f"sub-{i:03d}" for i in range(97, 126)]  # use once, at the end

RUN_RE = re.compile(r"(sub-\d+)_(ses-\d+)_task-(\w+)_run-(\d+)_eeg\.edf$")


def find_recordings(root=SEIZEIT2_ROOT, subjects=None):
    """One dict per EEG run that exists on disk, with sibling modality paths."""
    recs = []
    for eeg in sorted(Path(root).glob("sub-*/ses-*/eeg/*_eeg.edf")):
        m = RUN_RE.search(eeg.name)
        if not m or (subjects and m.group(1) not in subjects):
            continue
        stem = eeg.name[:-len("_eeg.edf")]
        ses_dir = eeg.parent.parent
        rec = {"subject": m.group(1), "session": m.group(2), "run": m.group(4),
               "recording_id": stem, "eeg": eeg,
               "eeg_json": eeg.with_name(f"{stem}_eeg.json"),
               "events": eeg.with_name(f"{stem}_events.tsv")}
        for mod in ("ecg", "emg", "mov"):
            p = ses_dir / mod / f"{stem}_{mod}.edf"
            rec[mod] = p if p.exists() else None
        recs.append(rec)
    return recs


def edf_duration_s(path):
    """Recording length from the EDF header (no signal data read)."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    return raw.n_times / float(raw.info["sfreq"])


def read_sidecar(path):
    with open(path) as f:
        return json.load(f)


def read_edf(path, units="uV"):
    """All data signals of an EDF -> ({label: array}, {label: fs}).

    units="uV" for EEG/ECG/EMG (MNE stores volts internally); units=None keeps
    MNE's native scaling (used for movement channels, which are not volts).
    Signals of one file must share one rate here (true for SeizeIT2).
    """
    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    data = raw.get_data(units=units) if units else raw.get_data()
    fs = float(raw.info["sfreq"])
    return ({ch: data[i] for i, ch in enumerate(raw.ch_names)},
            {ch: fs for ch in raw.ch_names})


def load_eeg(rec):
    """{"fs", "channels": {name: µV array}, "montage", "duration_s"}."""
    signals, rates = read_edf(rec["eeg"], units="uV")
    side = read_sidecar(rec["eeg_json"]) if rec["eeg_json"].exists() else {}
    fs = next(iter(rates.values()))
    if side.get("SamplingFrequency") not in (None, fs):
        raise ValueError(f"{rec['recording_id']}: sidecar says "
                         f"{side['SamplingFrequency']} Hz, EDF says {fs}")
    n = len(next(iter(signals.values())))
    return {"fs": fs, "channels": signals, "montage": side.get("EEGMontage"),
            "duration_s": n / fs}


def read_events(rec):
    """List of (onset_s, duration_s, eventType) from events.tsv."""
    if not rec["events"].exists():
        return []
    with open(rec["events"], newline="") as f:
        return [(float(r["onset"]), float(r["duration"]), r["eventType"])
                for r in csv.DictReader(f, delimiter="\t")]


def intervals(events, kind):
    """[(start, stop)] for seizures (kind="sz") or impedance checks ("impd")."""
    if kind == "sz":
        keep = [e for e in events if e[2].startswith("sz")]
    else:
        keep = [e for e in events if e[2] == kind]
    return [(on, on + dur) for on, dur, _ in keep]


def window_overlap(ivs, starts, win_s):
    """Boolean per window: does any interval overlap [start, start + win_s)?"""
    hit = np.zeros(len(starts), dtype=bool)
    for a, b in ivs:
        hit |= (starts < b) & (starts + win_s > a)
    return hit
