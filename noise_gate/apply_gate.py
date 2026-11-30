"""Apply the TUAR-trained gate (and the comparison gates) to SeizeIT2.

Per recording, on 2 s windows with a 1 s step (team agreement):
  p_noisy_ch1/2  gate probability per EEG channel (SAME preprocessing and
                 features as TUAR, except the notch is 50/100 Hz)
  gate_tuar      1 if either channel's p_noisy >= threshold
  gate_amp       SeizeIT2's amplitude rule: 1 if any channel's window
                 statistic is outside 13-150 µV. The statistic is a setting
                 (default RMS of the 0.5-100 Hz µV signal); the exact one in
                 the baseline code was NOT verified (GitHub unreachable here).
  gate_motion    1 if neck accelerometer magnitude variance or EMG RMS is
                 above its threshold (thresholds from a percentile of the
                 tuning recordings; to be re-tuned on validation patients)
  gate_combined  gate_tuar OR gate_motion

Output: outputs/seizeit2_gate/<recording_id>.csv with exactly
  recording_id, window_start_s, p_noisy_ch1, p_noisy_ch2,
  gate_amp, gate_tuar, gate_motion, gate_combined
plus <recording_id>.json (channel names, thresholds) and a diagnostics .npz.
The seizure pipeline joins on (recording_id, window_start_s); gate = 1 means
skip the window (prediction forced to "no seizure").

Thresholds come from a frozen config (configs/gate_v1.json) so every job
on every machine applies the identical gate:

    .venv/bin/python -m noise_gate.apply_gate --subjects sub-001 sub-002
    # held-out test subjects (097-125), once, at the very end:
    .venv/bin/python -m noise_gate.apply_gate --subjects sub-097 --final-test
    # refit the motion thresholds on gated subjects (writes them into --config):
    .venv/bin/python -m noise_gate.apply_gate --subjects train --fit-motion \
        --config configs/gate_v1.1.json
"""

import argparse
import csv
import hashlib
import json
import traceback
from pathlib import Path

import joblib
import numpy as np
from scipy import signal

from .config import FS, LINE_FREQ, OUTPUTS, REPO, WIN_N, WIN_S
from .features import window_features
from .io_seizeit2 import (HELD_OUT_SUBJECTS, SEIZEIT2_ROOT, TRAIN_SUBJECTS,
                          find_recordings, load_eeg, read_edf)
from .preprocess import filter_signal, zscore

GATE_DIR = OUTPUTS / "seizeit2_gate"
CONFIG_PATH = REPO / "configs" / "gate_v1.json"
STEP_S = 1.0
AMP_RANGE_UV = (13.0, 150.0)
CHUNK = 8192   # windows per feature batch (keeps memory flat on 18 h runs)


def _stat(wins, stat):
    if stat == "rms":
        return np.sqrt((wins ** 2).mean(axis=1))
    if stat == "ptp":
        return np.ptp(wins, axis=1)
    if stat == "maxabs":
        return np.abs(wins).max(axis=1)
    raise ValueError(stat)


def eeg_windows(x_uv, fs, model):
    """One EEG channel -> per-window p_noisy and µV stats (1 s step)."""
    filt = filter_signal(x_uv, fs, LINE_FREQ["seizeit2"])   # µV, 250 Hz
    z = zscore(filt)
    step_n = int(STEP_S * FS)
    n_win = (len(z) - WIN_N) // step_n + 1
    starts = np.arange(n_win) * step_n
    view_z = np.lib.stride_tricks.sliding_window_view(z, WIN_N)
    view_u = np.lib.stride_tricks.sliding_window_view(filt, WIN_N)
    p = np.empty(n_win)
    feats = np.empty((n_win, 8))
    stats = {k: np.empty(n_win) for k in ("rms", "ptp", "maxabs")}
    for i in range(0, n_win, CHUNK):
        sl = starts[i:i + CHUNK]
        feats[i:i + CHUNK] = window_features(view_z[sl])
        p[i:i + CHUNK] = model.predict_proba(feats[i:i + CHUNK])[:, 1]
        wu = view_u[sl]
        for k in stats:
            stats[k][i:i + CHUNK] = _stat(wu, k)
    stats["features"] = feats   # kept in the diagnostics file
    return starts / FS, p, stats, float(filt.std())


def mov_channels(labels):
    """Pick the accelerometer x/y/z of the EEG SensorDot (neck), else any ACC."""
    acc = [l for l in labels if "acc" in l.lower()]
    eeg_sd = [l for l in acc if "eeg" in l.lower()]
    pick = eeg_sd if len(eeg_sd) >= 3 else acc
    return pick[:3]


def motion_windows(rec, starts):
    """Per EEG window: accel magnitude variance and EMG RMS (NaN if missing)."""
    acc_var = np.full(len(starts), np.nan)
    emg_rms = np.full(len(starts), np.nan)
    acc_names, emg_name = [], None
    if rec["mov"] is not None:
        sig, rates = read_edf(rec["mov"], units=None)
        acc_names = mov_channels(list(sig))
        if len(acc_names) == 3:
            fs = rates[acc_names[0]]
            mag = np.sqrt(sum(sig[c] ** 2 for c in acc_names))
            n = int(round(WIN_S * fs))
            idx = np.round(starts * fs).astype(int)
            ok = idx + n <= len(mag)
            view = np.lib.stride_tricks.sliding_window_view(mag, n)
            acc_var[ok] = view[idx[ok]].var(axis=1)
    if rec["emg"] is not None:
        sig, rates = read_edf(rec["emg"], units="uV")
        emg_name = next(iter(sig))
        fs = rates[emg_name]
        sos = signal.butter(4, 20, btype="highpass", fs=fs, output="sos")
        x = signal.sosfiltfilt(sos, sig[emg_name])
        n = int(round(WIN_S * fs))
        idx = np.round(starts * fs).astype(int)
        ok = idx + n <= len(x)
        sq = np.concatenate([[0.0], np.cumsum(x ** 2)])   # fast windowed RMS
        emg_rms[ok] = np.sqrt((sq[idx[ok] + n] - sq[idx[ok]]) / n)
    return acc_var, emg_rms, acc_names, emg_name


def gate_recording(rec, model):
    """All per-window quantities for one recording (thresholds applied later)."""
    eeg = load_eeg(rec)
    chans = list(eeg["channels"])
    if len(chans) != 2:
        raise ValueError(f"{rec['recording_id']}: expected 2 EEG channels, got {chans}")
    out = {"recording_id": rec["recording_id"], "subject": rec["subject"],
           "channels": chans, "montage": eeg["montage"], "fs": eeg["fs"]}
    for k, ch in enumerate(chans, 1):
        starts, p, stats, sd = eeg_windows(eeg["channels"][ch], eeg["fs"], model)
        out[f"p_noisy_ch{k}"] = p
        out[f"filt_std_uv_ch{k}"] = sd
        for s, v in stats.items():
            out[f"{s}_ch{k}"] = v
    out["window_start_s"] = starts
    acc_var, emg_rms, acc_names, emg_name = motion_windows(rec, starts)
    out.update(acc_var=acc_var, emg_rms=emg_rms, acc_channels=acc_names,
               emg_channel=emg_name)
    return out


def apply_thresholds(g, p_threshold=0.5, motion=None, amp_stat="rms",
                     amp_range=AMP_RANGE_UV):
    lo, hi = amp_range
    g["gate_tuar"] = ((g["p_noisy_ch1"] >= p_threshold)
                      | (g["p_noisy_ch2"] >= p_threshold)).astype(np.int8)
    a1, a2 = g[f"{amp_stat}_ch1"], g[f"{amp_stat}_ch2"]
    g["gate_amp"] = ((a1 < lo) | (a1 > hi) | (a2 < lo) | (a2 > hi)).astype(np.int8)
    motion = motion or {}
    acc_bad = np.nan_to_num(g["acc_var"], nan=-np.inf) > motion.get("acc_var", np.inf)
    emg_bad = np.nan_to_num(g["emg_rms"], nan=-np.inf) > motion.get("emg_rms", np.inf)
    g["gate_motion"] = (acc_bad | emg_bad).astype(np.int8)
    g["gate_combined"] = (g["gate_tuar"] | g["gate_motion"]).astype(np.int8)
    g["thresholds"] = {"p_noisy": p_threshold, "amp_stat": amp_stat,
                       "amp_range_uv": list(amp_range), "motion": motion}
    return g


def motion_thresholds(gates, pct=95):
    acc = np.concatenate([g["acc_var"] for g in gates])
    emg = np.concatenate([g["emg_rms"] for g in gates])
    out = {}
    if np.isfinite(acc).any():
        out["acc_var"] = float(np.nanpercentile(acc, pct))
    if np.isfinite(emg).any():
        out["emg_rms"] = float(np.nanpercentile(emg, pct))
    out["rule"] = f"{pct}th percentile over {len(gates)} tuning recordings"
    return out


COLUMNS = ["recording_id", "window_start_s", "p_noisy_ch1", "p_noisy_ch2",
           "gate_amp", "gate_tuar", "gate_motion", "gate_combined"]


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text())


def load_model(cfg):
    """Load the gate model named in the config and check it is the same file."""
    path = REPO / cfg["model_file"]
    if not path.exists():
        raise SystemExit(f"gate model not found at {path}. It is not in the repo: "
                         "get it from Krupa (see HANDOFF.md).")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != cfg["model_sha256"]:
        raise SystemExit(f"{path} has sha256 {sha}, config expects "
                         f"{cfg['model_sha256']}: wrong model file")
    return joblib.load(path)["model"]


def apply_config(g, cfg):
    return apply_thresholds(g, cfg["p_threshold"], cfg["motion"], cfg["amp_stat"],
                            tuple(cfg["amp_range_uv"]))


def write_gate_table(g, out_dir=GATE_DIR, version=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = g["recording_id"]
    with open(out_dir / f"{rid}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(len(g["window_start_s"])):
            w.writerow([rid, f"{g['window_start_s'][i]:.0f}",
                        f"{g['p_noisy_ch1'][i]:.4f}", f"{g['p_noisy_ch2'][i]:.4f}",
                        g["gate_amp"][i], g["gate_tuar"][i], g["gate_motion"][i],
                        g["gate_combined"][i]])
    meta = {"recording_id": rid, "gate_version": version,
            "ch1": g["channels"][0], "ch2": g["channels"][1],
            "montage": g["montage"], "native_fs": g["fs"], "window_s": WIN_S,
            "step_s": STEP_S, "thresholds": g["thresholds"],
            "acc_channels": g["acc_channels"], "emg_channel": g["emg_channel"]}
    (out_dir / f"{rid}.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(out_dir / f"{rid}_diag.npz", **{
        k: v for k, v in g.items() if isinstance(v, np.ndarray)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--root", default=SEIZEIT2_ROOT, help="SeizeIT2 BIDS root")
    ap.add_argument("--out-dir", default=GATE_DIR)
    ap.add_argument("--final-test", action="store_true",
                    help="allow held-out subjects 097-125 (final evaluation only)")
    ap.add_argument("--fit-motion", action="store_true",
                    help="recompute motion thresholds from these subjects' saved gate "
                         "diagnostics and save them in --config (then re-run with --overwrite)")
    ap.add_argument("--overwrite", action="store_true", help="redo recordings already gated")
    args = ap.parse_args()
    if args.subjects == ["train"]:      # shortcut: all official training subjects
        args.subjects = TRAIN_SUBJECTS
    elif args.subjects == ["test"]:
        args.subjects = HELD_OUT_SUBJECTS
    held = [s for s in args.subjects if s in HELD_OUT_SUBJECTS]
    if held and not args.final_test:
        raise SystemExit(f"{held} are held-out test subjects: run them once, at the end, "
                         "with --final-test")

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    recs = find_recordings(args.root, args.subjects)
    if args.fit_motion:   # from the per-window values apply_gate already saved
        diags = [np.load(out_dir / f"{r['recording_id']}_diag.npz") for r in recs
                 if (out_dir / f"{r['recording_id']}_diag.npz").exists()]
        if not diags:
            raise SystemExit("no gate diagnostics for these subjects: gate them first")
        cfg["motion"] = motion_thresholds(diags)
        Path(args.config).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"motion thresholds from {len(diags)} recordings: {cfg['motion']} -> "
              f"{args.config}\nre-run apply_gate with this --config and --overwrite to apply them")
        return
    model = load_model(cfg)
    print(f"{len(recs)} recordings for {args.subjects} (gate {cfg['version']})", flush=True)
    for rec in recs:
        rid = rec["recording_id"]
        if (out_dir / f"{rid}.csv").exists() and not args.overwrite:
            print(f"  {rid}: already gated, skipping", flush=True)
            continue
        try:
            g = gate_recording(rec, model)
        except Exception as e:   # one bad file must not kill a whole HPC job
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "failures.tsv", "a") as f:
                f.write(f"{rid}\t{type(e).__name__}: {e}\n")
            print(f"  {rid}: FAILED ({e}); logged to failures.tsv", flush=True)
            traceback.print_exc()
            continue
        print(f"  {rid}: {len(g['window_start_s'])} windows, "
              f"channels {g['channels']}, montage {g['montage']}", flush=True)
        write_gate_table(apply_config(g, cfg), out_dir, cfg["version"])
    print(f"gate tables -> {out_dir}")


if __name__ == "__main__":
    main()
