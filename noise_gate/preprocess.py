"""Shared preprocessing for TUAR and SeizeIT2.

Both datasets must go through exactly these functions. The only thing that
differs between them is `line_freq` (60 Hz in the US, 50 Hz in Europe).

Order: resample -> notch -> band-pass -> z-score -> window.
`filter_signal` stops before the z-score so the µV signal is still available
(the SeizeIT2 amplitude rule, 13-150 µV, needs real units).
"""

from fractions import Fraction

import numpy as np
from scipy import signal

from .config import BAND, BANDPASS_ORDER, FS, NOTCH_Q, WIN_N


def resample(x, fs_in, fs_out=FS):
    """Change the sampling rate by an exact rational factor (256->250 = 125/128).

    resample_poly low-passes at the new Nyquist (125 Hz at 250 Hz) before
    decimating, so nothing aliases into our 0.5-100 Hz band.
    """
    if fs_in == fs_out:
        return np.asarray(x, dtype=float)
    ratio = Fraction(int(round(fs_out)), int(round(fs_in)))
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)


def notch(x, line_freq, fs=FS, q=NOTCH_Q):
    """Remove power-line noise at line_freq and its first harmonic.

    Zero-phase (filtfilt), so events don't shift in time.
    """
    for f in (line_freq, 2 * line_freq):
        if f < fs / 2:
            b, a = signal.iirnotch(f, q, fs=fs)
            x = signal.filtfilt(b, a, x, axis=-1)
    return x


def bandpass(x, fs=FS, band=BAND, order=BANDPASS_ORDER):
    """Zero-phase Butterworth band-pass (second-order sections for stability)."""
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def filter_signal(x, fs_in, line_freq):
    """Resample to FS, notch, band-pass. Output is still in µV."""
    x = resample(x, fs_in)
    x = notch(x, line_freq)
    return bandpass(x)


def zscore(x, robust=False):
    """Scale each channel over the whole recording.

    robust=False: (x - mean) / std.
    robust=True:  (x - median) / (IQR / 1.349). Artifacts inflate the std,
    so a noisy recording gets squashed more by the plain version; the robust
    one is barely moved by them. (1.349 makes IQR equal std for a Gaussian.)
    """
    x = np.asarray(x, dtype=float)
    if robust:
        center = np.median(x, axis=-1, keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=-1, keepdims=True)
        scale = (q75 - q25) / 1.349
    else:
        center = x.mean(axis=-1, keepdims=True)
        scale = x.std(axis=-1, keepdims=True)
    scale = np.where(scale > 0, scale, 1.0)   # flat line: avoid divide by 0
    return (x - center) / scale


def preprocess(x, fs_in, line_freq, robust=False):
    """Full shared pipeline: µV at any rate -> z-scored signal at FS."""
    return zscore(filter_signal(x, fs_in, line_freq), robust=robust)


def window(x, fs=FS, win_n=WIN_N, step_n=None):
    """Cut a 1-D signal into windows; a trailing partial window is dropped.

    Returns (windows of shape [n, win_n], start time of each window in s).
    step_n defaults to win_n (non-overlapping). SeizeIT2 will use
    step_n = FS (2 s windows, 1 s step).
    """
    step_n = win_n if step_n is None else step_n
    n = (len(x) - win_n) // step_n + 1
    if n <= 0:
        return np.empty((0, win_n)), np.empty(0)
    starts = np.arange(n) * step_n
    windows = np.lib.stride_tricks.sliding_window_view(x, win_n)[starts]
    return windows, starts / fs
