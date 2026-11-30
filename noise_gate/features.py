"""Per-window features, shared by TUAR and SeizeIT2.

Input: z-scored windows, shape [n, 500] at 250 Hz. Output: [n, 8] matrix,
columns in FEATURE_NAMES order.

  dwt_A4 .. dwt_D1  energy (sum of squares) of each level of a 4-level Haar
                    wavelet decomposition. Nominal bands at 250 Hz:
                      D1 62-125 Hz  muscle
                      D2 31-62 Hz   muscle, chewing
                      D3 16-31 Hz   beta
                      D4 8-16 Hz    alpha
                      A4 0-8 Hz     eye movement, drift
                    Haar filters are only 2 taps long, so these bands overlap
                    a lot; the edges are nominal, not sharp.
  fft_80_100        energy between 80 and 100 Hz from the FFT. Muscle puts a
                    lot of power here, brain very little.
  max_abs           largest |sample|: electrode pops are big sudden jumps.
  line_length       sum of |x[i+1] - x[i]|: grows with fast jitter.

dwt_* and fft_80_100 follow Ingolfsson et al. 2024 (Sci Rep 14).
max_abs and line_length are our additions.

No log transform: the gate is a tree model, and trees only care about the
order of values within a feature, so log(x) and x give the same splits.
"""

import numpy as np
import pywt

from .config import FS

FEATURE_NAMES = ("dwt_A4", "dwt_D4", "dwt_D3", "dwt_D2", "dwt_D1",
                 "fft_80_100", "max_abs", "line_length")
DWT_WAVELET = "haar"
DWT_LEVEL = 4
FFT_BAND = (80.0, 100.0)


def dwt_energies(windows):
    """[n, 500] -> [n, 5] energies in the order A4, D4, D3, D2, D1."""
    coeffs = pywt.wavedec(windows, DWT_WAVELET, level=DWT_LEVEL, axis=-1)
    return np.stack([(c ** 2).sum(axis=-1) for c in coeffs], axis=-1)


def band_energy(windows, band=FFT_BAND, fs=FS):
    """Energy in [band[0], band[1]) Hz, in the same units as sum(x**2).

    Parseval: sum(x**2) = sum(|X_k|**2) / n over all FFT bins. rfft keeps
    only the positive-frequency half, so those bins are doubled (except DC
    and, for even n, the Nyquist bin, which have no negative twin).
    """
    n = windows.shape[-1]
    power = np.abs(np.fft.rfft(windows, axis=-1)) ** 2 / n
    power[..., 1:(n + 1) // 2] *= 2
    f = np.fft.rfftfreq(n, 1 / fs)
    return power[..., (f >= band[0]) & (f < band[1])].sum(axis=-1)


def relative_features(F, groups):
    """log10(feature) minus its median within each group (recording+channel).

    Cancels what is constant within a recording (device noise floor, spectral
    tilt, electrode spacing) and keeps how each window differs from its own
    recording's typical window. Experimental (step 9 follow-up).
    """
    L = np.log10(F + 1e-12)
    out = np.empty_like(L)
    for g in np.unique(groups):
        m = groups == g
        out[m] = L[m] - np.median(L[m], axis=0)
    return out


def window_features(windows, fs=FS):
    """[n, 500] z-scored windows -> [n, 8] features (FEATURE_NAMES order)."""
    windows = np.atleast_2d(windows)
    return np.column_stack([
        dwt_energies(windows),
        band_energy(windows, fs=fs),
        np.abs(windows).max(axis=-1),
        np.abs(np.diff(windows, axis=-1)).sum(axis=-1),
    ])
