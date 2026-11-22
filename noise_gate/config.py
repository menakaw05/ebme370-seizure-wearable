"""Paths and constants shared by every step of the noise gate.

Anything both datasets must agree on (sampling rate, window length, filter
band) lives here, so TUAR and SeizeIT2 can't silently drift apart.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# TUAR currently sits inside the repo folder (gitignored). If you move it,
# set TUAR_ROOT in your shell instead of editing this line:
#   export TUAR_ROOT=~/data/tuar/v3.0.1
TUAR_ROOT = Path(os.environ.get("TUAR_ROOT", REPO / "v3.0.1")).expanduser()
TUAR_FOLDER = "01_tcp_ar"     # the only folder with A1/A2 (inventory, Nov 21)
OUTPUTS = REPO / "outputs"    # gitignored: tables, figures, models

FS = 250                  # Hz; every recording is resampled to this
WIN_S = 2.0               # s; matches the seizure model's window
WIN_N = int(FS * WIN_S)   # 500 samples

BAND = (0.5, 100.0)       # Hz; keeps most of the 62-125 Hz muscle range
BANDPASS_ORDER = 4        # Butterworth; doubled by forward-backward filtering
NOTCH_Q = 30              # notch width = f / Q -> 2 Hz wide at 60 Hz
LINE_FREQ = {"tuar": 60.0, "seizeit2": 50.0}   # US vs Europe

ELECTRODES = ("T3", "T4", "T5", "T6", "A1", "A2")
# gate channel -> (electrode a, electrode b); the channel is a - b
GATE_CHANNELS = {
    "T3-T5": ("T3", "T5"),   # left same-side stand-in
    "T4-T6": ("T4", "T6"),   # right same-side stand-in
    "A1-A2": ("A1", "A2"),   # cross-head stand-in (earlobe to earlobe)
}
# gate channel -> TUAR annotation channels that label it. A1-A2 is not in the
# TCP montage, so it borrows the two montage channels that touch an earlobe.
ANNOTATION_CHANNELS = {
    "T3-T5": ("T3-T5",),
    "T4-T6": ("T4-T6",),
    "A1-A2": ("A1-T3", "T4-A2"),
}
CLEAN_LABELS = ("bckg",)      # anything else counts as noisy
N_MONTAGE_CHANNELS = 22       # channels in DOCS/01_tcp_ar_montage.txt
