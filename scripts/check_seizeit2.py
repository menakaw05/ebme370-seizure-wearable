"""Step 9: indirect checks of the gate on SeizeIT2 (it has no artifact labels).

Uses the gate tables + diagnostics written by noise_gate.apply_gate for the
dev subjects, and re-reads their raw EEG.

  1. Obvious-noise rules (flatline, clipping, huge amplitude, strong 50 Hz):
     the gate should flag nearly all of these windows.
  2. EMG / accelerometer agreement: flag rate in the noisiest 10% of windows
     vs the quietest 50% (ranked within each recording).
  3. Impedance checks (events.tsv 'impd', "likely to be artifactual"):
     a positive control.
  4. Seizure windows flagged: what each gate would cost the seizure model.
  5. Synthetic injection: electrode pops and muscle bursts of known size
     added to windows the gate considers clean.
  6. Similarity to TUAR: power spectra and amplitude of clean windows,
     ranking of TUAR stand-in channels, and a domain classifier on the gate
     features (proxy A-distance).

Run from the repo root:   .venv/bin/python -m scripts.check_seizeit2 --subjects sub-013 ...
Writes outputs/step9_summary.json and outputs/step9_*.png.
"""

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from noise_gate.apply_gate import GATE_DIR  # noqa: E402
from noise_gate.config import FS, LINE_FREQ, OUTPUTS, WIN_N  # noqa: E402
from noise_gate.features import FEATURE_NAMES, window_features  # noqa: E402
from noise_gate.io_seizeit2 import (SEIZEIT2_ROOT, find_recordings,  # noqa: E402
                                    intervals, load_eeg, read_events,
                                    window_overlap)
from noise_gate.io_tuar import (find_edfs, read_annotations,  # noqa: E402
                                read_electrodes, recording_ids)
from noise_gate.labels import event_mask  # noqa: E402
from noise_gate.preprocess import filter_signal, zscore  # noqa: E402
from noise_gate.train_gate import MODEL_PATH  # noqa: E402

RNG = np.random.default_rng(0)
GATES = ("gate_amp", "gate_tuar", "gate_motion", "gate_combined")
TUAR_CANDIDATES = {"T3-T5": ("T3", "T5"), "T4-T6": ("T4", "T6"),
                   "A1-T3": ("A1", "T3"), "A1-A2": ("A1", "A2"),
                   "T5-T6": ("T5", "T6")}
EXCLUDE_HZ = [(45, 65), (95, 105)]   # notch regions differ (50/100 vs 60/120)
BANDS = {"delta 1-4": (1, 4), "theta 4-8": (4, 8), "alpha 8-13": (8, 13),
         "beta 13-30": (13, 30), "low gamma 30-45": (30, 45),
         "high 65-95": (65, 95)}


# ---------------------------------------------------------------- helpers

def edf_phys_ranges(path):
    b = open(path, "rb").read(256)
    ns = int(b[252:256])
    h = open(path, "rb").read(256 * (ns + 1))
    field = lambda off: [float(h[256 + off + i * 8: 256 + off + (i + 1) * 8])
                         for i in range(ns)]
    labels = [h[256 + i * 16: 256 + (i + 1) * 16].decode().strip() for i in range(ns)]
    return {l: (lo, hi) for l, lo, hi in zip(labels, field(ns * 104), field(ns * 112))}


def win_view(x, starts_s, fs, n):
    idx = np.round(starts_s * fs).astype(int)
    ok = idx + n <= len(x)
    return np.lib.stride_tricks.sliding_window_view(x, n)[idx[ok]], ok


def periodogram_db(wins):
    """Mean log10 power per 0.5 Hz bin over windows (Hann), at FS."""
    f, p = signal.periodogram(wins, fs=FS, window="hann", axis=-1)
    return f, np.log10(p.mean(axis=0) + 1e-20)


def keep_bins(f):
    m = (f >= 1) & (f <= 100)
    for lo, hi in EXCLUDE_HZ:
        m &= ~((f >= lo) & (f <= hi))
    return m


def rel_bands(f, logp):
    p = 10 ** logp
    tot = sum(p[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS.values())
    return np.array([p[(f >= lo) & (f < hi)].sum() / tot for lo, hi in BANDS.values()])


# ------------------------------------------------------- per recording

def per_recording(rec, model, n_sim=400, n_inj=150):
    rid = rec["recording_id"]
    d = dict(np.load(GATE_DIR / f"{rid}_diag.npz"))
    meta = json.loads((GATE_DIR / f"{rid}.json").read_text())
    starts = d["window_start_s"]
    eeg = load_eeg(rec)
    fs = eeg["fs"]
    chans = [meta["ch1"], meta["ch2"]]
    ranges = edf_phys_ranges(rec["eeg"])
    n_raw = int(round(2 * fs))

    flat = np.zeros(len(starts), bool)
    clip = np.zeros(len(starts), bool)
    line = np.zeros(len(starts), bool)
    huge = (d["maxabs_ch1"] > 500) | (d["maxabs_ch2"] > 500)
    for ch in chans:
        x = eeg["channels"][ch]
        lo, hi = ranges[ch]
        margin = 0.001 * (hi - lo)
        for i in range(0, len(starts), 8192):
            w, ok = win_view(x, starts[i:i + 8192], fs, n_raw)
            sl = np.arange(i, min(i + 8192, len(starts)))[ok]
            flat[sl] |= w.std(axis=1) < 1.0
            clip[sl] |= ((w <= lo + margin) | (w >= hi - margin)).sum(axis=1) >= 5
            spec = np.abs(np.fft.rfft(w - w.mean(axis=1, keepdims=True), axis=1)) ** 2
            f = np.fft.rfftfreq(n_raw, 1 / fs)
            p50 = spec[:, (f >= 48) & (f <= 52)].sum(axis=1)
            pe = spec[:, (f >= 1) & (f <= 40)].sum(axis=1)
            line[sl] |= p50 > pe
    events = read_events(rec)
    sz_iv = intervals(events, "sz")
    in_sz = window_overlap(sz_iv, starts, 2.0)
    near_sz = window_overlap([(a - 60, b + 60) for a, b in sz_iv], starts, 2.0)
    onset = window_overlap([(a, a + 10) for a, _ in sz_iv], starts, 2.0)
    impd = window_overlap(intervals(events, "impd"), starts, 2.0)

    # per-seizure flagged fraction
    per_sz = []
    for a, b in sz_iv:
        m = window_overlap([(a, b)], starts, 2.0)
        if m.any():
            per_sz.append({g: float(d[g][m].mean()) for g in GATES}
                          | {"duration_s": b - a})

    # re-run filtering to get z-scored + µV windows for sampling
    filt = {ch: filter_signal(eeg["channels"][ch], fs, LINE_FREQ["seizeit2"]) for ch in chans}
    z = {ch: zscore(filt[ch]) for ch in chans}
    acc, emg = d["acc_var"], d["emg_rms"]
    quiet = ((~np.isfinite(acc)) | (acc <= np.nanmedian(acc) if np.isfinite(acc).any() else True)) & \
            ((~np.isfinite(emg)) | (emg <= np.nanmedian(emg) if np.isfinite(emg).any() else True))
    obvious = flat | clip | huge | line
    clean_sim = (d["gate_amp"] == 0) & quiet & ~near_sz & ~impd & ~obvious
    idx_sim = np.nonzero(clean_sim)[0]
    idx_sim = RNG.choice(idx_sim, min(n_sim, len(idx_sim)), replace=False) if len(idx_sim) else idx_sim
    sim = {}
    for k, ch in enumerate(chans, 1):
        kind = "cross" if ch.upper().startswith("CROSS") else "same"
        s0 = (starts[idx_sim] * FS).astype(int)
        wz = np.stack([z[ch][s:s + WIN_N] for s in s0]) if len(s0) else np.empty((0, WIN_N))
        wu = np.stack([filt[ch][s:s + WIN_N] for s in s0]) if len(s0) else np.empty((0, WIN_N))
        sim[f"ch{k}"] = {"kind": kind, "name": ch, "z": wz, "uv": wu}

    clean_inj = clean_sim & (d["p_noisy_ch1"] < 0.2) & (d["p_noisy_ch2"] < 0.2)
    idx_inj = np.nonzero(clean_inj)[0]
    idx_inj = RNG.choice(idx_inj, min(n_inj, len(idx_inj)), replace=False) if len(idx_inj) else idx_inj
    s0 = (starts[idx_inj] * FS).astype(int)
    inj_z = np.stack([z[chans[0]][s:s + WIN_N] for s in s0]) if len(s0) else np.empty((0, WIN_N))

    return {"rid": rid, "subject": rec["subject"], "montage": meta["montage"],
            "chans": chans, "d": d, "flat": flat, "clip": clip, "huge": huge,
            "line": line, "in_sz": in_sz, "onset": onset, "impd": impd,
            "per_sz": per_sz, "sim": sim, "inj_z": inj_z,
            "inj_scale": float(filt[chans[0]].std()), "hours": len(starts) / 3600}


# ------------------------------------------------------------- injection

def inject(wz, scale_uv, kind, size_uv, rng):
    out = wz.copy()
    n = wz.shape[1]
    t = np.arange(n) / FS
    for i in range(len(out)):
        t0 = rng.uniform(0.3, 1.5)
        if kind == "pop":       # electrode pop: sudden jump, exponential decay
            sign = rng.choice([-1, 1])
            art = sign * size_uv * np.exp(-(t - t0) / 0.1) * (t >= t0)
        else:                   # muscle burst: 1 s of 30-100 Hz noise
            noise = rng.standard_normal(n)
            sos = signal.butter(4, (30, 100), btype="band", fs=FS, output="sos")
            noise = signal.sosfiltfilt(sos, noise)
            noise *= (t >= t0) & (t < t0 + 1.0)
            noise *= size_uv / np.sqrt((noise[noise != 0] ** 2).mean())
            art = noise
        out[i] += art / scale_uv
    return out


# --------------------------------------------------------- TUAR sample

def tuar_sample(n_rec=40, per_rec=60):
    paths = find_edfs()
    pick = RNG.choice(len(paths), n_rec, replace=False)
    out = {c: {"z": [], "uv": [], "pid": []} for c in TUAR_CANDIDATES}
    for i in pick:
        p = paths[i]
        sig, fs = read_electrodes(p, ("T3", "T4", "T5", "T6", "A1", "A2"))
        ann = read_annotations(p)
        clean_idx = None
        for c, (a, b) in TUAR_CANDIDATES.items():
            f = filter_signal(sig[a] - sig[b], fs, LINE_FREQ["tuar"])
            zz = zscore(f)
            if clean_idx is None:   # windows with no annotation on ANY channel
                n_win = len(f) // WIN_N
                m = event_mask(ann, n_win * WIN_N).reshape(n_win, WIN_N).sum(axis=1) == 0
                clean_idx = np.nonzero(m)[0]
                clean_idx = RNG.choice(clean_idx, min(per_rec, len(clean_idx)), replace=False)
            if len(clean_idx) == 0:   # recording noisy end to end: skip it
                break
            out[c]["z"].append(np.stack([zz[k * WIN_N:(k + 1) * WIN_N] for k in clean_idx]))
            out[c]["uv"].append(np.stack([f[k * WIN_N:(k + 1) * WIN_N] for k in clean_idx]))
            out[c]["pid"] += [recording_ids(p)["patient"]] * len(clean_idx)
    return {c: {"z": np.concatenate(v["z"]), "uv": np.concatenate(v["uv"]),
                "pid": np.array(v["pid"])} for c, v in out.items()}


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    args = ap.parse_args()
    model = joblib.load(MODEL_PATH)["model"]
    recs = find_recordings(SEIZEIT2_ROOT, args.subjects)
    R = [per_recording(r, model) for r in recs]
    S = {"subjects": args.subjects, "recordings": len(R),
         "hours": round(sum(r["hours"] for r in R), 1)}
    cat = lambda key: np.concatenate([r[key] for r in R])
    catd = lambda key: np.concatenate([r["d"][key] for r in R])
    G = {g: catd(g).astype(bool) for g in GATES}
    n = len(G["gate_tuar"])
    print(f"== {S['recordings']} recordings, {S['hours']} h, {n} windows (2 s, 1 s step)")

    # overall flag rates (+ threshold and amplitude-statistic sensitivity)
    p1, p2 = catd("p_noisy_ch1"), catd("p_noisy_ch2")
    S["flag_rate"] = {g: float(G[g].mean()) for g in GATES}
    S["gate_tuar_rate_by_threshold"] = {str(t): float(((p1 >= t) | (p2 >= t)).mean())
                                        for t in (0.5, 0.6, 0.7, 0.8, 0.9)}
    S["gate_amp_rate_by_stat"] = {}
    for st in ("rms", "ptp", "maxabs"):
        a1, a2 = catd(f"{st}_ch1"), catd(f"{st}_ch2")
        S["gate_amp_rate_by_stat"][st] = {
            "any": float(((a1 < 13) | (a1 > 150) | (a2 < 13) | (a2 > 150)).mean()),
            "below_13": float(((a1 < 13) | (a2 < 13)).mean()),
            "above_150": float(((a1 > 150) | (a2 > 150)).mean()),
            "median_uv": float(np.median(np.r_[a1, a2]))}
    S["per_channel_kind_rate"] = {}
    for r in R:
        for k in (1, 2):
            kind = "cross" if r["chans"][k - 1].upper().startswith("CROSS") else "same"
            S["per_channel_kind_rate"].setdefault(kind, []).append(
                float((r["d"][f"p_noisy_ch{k}"] >= 0.5).mean()))
    S["per_channel_kind_rate"] = {k: float(np.mean(v)) for k, v in S["per_channel_kind_rate"].items()}
    print("flag rates:", {k: f"{v:.1%}" for k, v in S["flag_rate"].items()})
    print("gate_tuar by threshold:", {k: f"{v:.1%}" for k, v in S["gate_tuar_rate_by_threshold"].items()})
    print("gate_amp by statistic:", S["gate_amp_rate_by_stat"])
    print("p_noisy>=0.5 by channel kind:", {k: f"{v:.1%}" for k, v in S["per_channel_kind_rate"].items()})

    # 1. obvious noise
    S["obvious"] = {}
    for rule in ("flat", "clip", "huge", "line"):
        m = cat(rule)
        S["obvious"][rule] = {"windows": int(m.sum()), "share": float(m.mean())}
        S["obvious"][rule].update({g: float(G[g][m].mean()) if m.any() else None for g in GATES})
    anyrule = cat("flat") | cat("clip") | cat("huge") | cat("line")
    S["obvious"]["any"] = {"windows": int(anyrule.sum()), "share": float(anyrule.mean())}
    S["obvious"]["any"].update({g: float(G[g][anyrule].mean()) if anyrule.any() else None for g in GATES})
    print("\n1. obvious-noise windows flagged by each gate:")
    for rule, v in S["obvious"].items():
        print(f"  {rule:<5} {v['windows']:>7} windows ({v['share']:.2%})  " + "  ".join(
            f"{g} {v[g]:.0%}" if v[g] is not None else f"{g} n/a" for g in GATES))

    # 2. EMG / accelerometer agreement (ranked within recording)
    S["motion_agreement"] = {}
    for key in ("emg_rms", "acc_var"):
        top, low = [], []
        for r in R:
            v = r["d"][key]
            if not np.isfinite(v).any():
                continue
            q90, q50 = np.nanpercentile(v, 90), np.nanpercentile(v, 50)
            gt = r["d"]["gate_tuar"].astype(bool)
            top.append(gt[v >= q90]); low.append(gt[v <= q50])
        if top:
            S["motion_agreement"][key] = {"top10_flag_rate": float(np.concatenate(top).mean()),
                                          "bottom50_flag_rate": float(np.concatenate(low).mean())}
    print("\n2. gate_tuar flag rate, noisiest 10% vs quietest 50% windows:", S["motion_agreement"])

    # 3. impedance checks
    im = cat("impd")
    S["impd"] = {"windows": int(im.sum())} | {g: float(G[g][im].mean()) if im.any() else None for g in GATES}
    print("\n3. impedance-check windows flagged:", S["impd"])

    # 4. seizures
    sz, on = cat("in_sz"), cat("onset")
    per_sz = [s for r in R for s in r["per_sz"]]
    S["seizure"] = {"seizures": len(per_sz), "seizure_windows": int(sz.sum())}
    for g in GATES:
        S["seizure"][g] = {"seizure_windows_flagged": float(G[g][sz].mean()) if sz.any() else None,
                           "onset_windows_flagged": float(G[g][on].mean()) if on.any() else None,
                           "non_seizure_flagged": float(G[g][~sz].mean()),
                           "seizures_mostly_flagged": int(sum(s[g] > 0.5 for s in per_sz))}
    print("\n4. seizure windows flagged:", json.dumps(S["seizure"], indent=1))

    # 5. synthetic injection
    inj_z = np.concatenate([r["inj_z"] for r in R if len(r["inj_z"])])
    scales = np.concatenate([[r["inj_scale"]] * len(r["inj_z"]) for r in R if len(r["inj_z"])])
    base = model.predict_proba(window_features(inj_z))[:, 1]
    S["injection"] = {"windows": len(inj_z), "baseline_flag_rate": float((base >= 0.5).mean()),
                      "median_recording_std_uv": float(np.median(scales))}
    rng = np.random.default_rng(1)
    sizes = {"pop": (25, 50, 100, 200, 400), "muscle": (2.5, 5, 10, 20, 40)}
    for kind, szs in sizes.items():
        S["injection"][kind] = {}
        for s in szs:
            w = np.concatenate([inject(inj_z[scales == sc], sc, kind, s, rng) for sc in np.unique(scales)])
            p = model.predict_proba(window_features(w))[:, 1]
            S["injection"][kind][str(s)] = float((p >= 0.5).mean())
    print("\n5. synthetic injection detection rate (threshold 0.5):", json.dumps(S["injection"], indent=1))

    # 6. similarity
    tu = tuar_sample()
    seiz = {"same": {"z": [], "uv": [], "sub": []}, "cross": {"z": [], "uv": [], "sub": []}}
    for r in R:
        for v in r["sim"].values():
            seiz[v["kind"]]["z"].append(v["z"]); seiz[v["kind"]]["uv"].append(v["uv"])
            seiz[v["kind"]]["sub"] += [r["subject"]] * len(v["z"])
    seiz = {k: {"z": np.concatenate(v["z"]), "uv": np.concatenate(v["uv"]), "sub": np.array(v["sub"])}
            for k, v in seiz.items() if v["z"]}
    S["similarity"] = {"tuar_windows_per_candidate": len(tu["T3-T5"]["z"]),
                       "seizeit2_windows": {k: len(v["z"]) for k, v in seiz.items()}}
    f, _ = periodogram_db(tu["T3-T5"]["uv"][:2])
    kb = keep_bins(f)
    psd = {f"TUAR {c}": periodogram_db(v["uv"])[1] for c, v in tu.items()}
    psd.update({f"SeizeIT2 {k}": periodogram_db(v["uv"])[1] for k, v in seiz.items()})
    S["similarity"]["amplitude_std_uv"] = {
        **{f"TUAR {c}": float(np.median(v["uv"].std(axis=1))) for c, v in tu.items()},
        **{f"SeizeIT2 {k}": float(np.median(v["uv"].std(axis=1))) for k, v in seiz.items()}}
    S["similarity"]["ranking"] = {}
    for k in seiz:
        rows = []
        for c in TUAR_CANDIDATES:
            corr = float(np.corrcoef(psd[f"TUAR {c}"][kb], psd[f"SeizeIT2 {k}"][kb])[0, 1])
            l1 = float(np.abs(rel_bands(f, psd[f"TUAR {c}"]) - rel_bands(f, psd[f"SeizeIT2 {k}"])).sum())
            rows.append({"candidate": c, "logpsd_corr": corr, "band_l1": l1})
        S["similarity"]["ranking"][k] = sorted(rows, key=lambda x: x["band_l1"])
    S["similarity"]["rel_bands"] = {name: dict(zip(BANDS, rel_bands(f, v).round(3).tolist()))
                                    for name, v in psd.items()}
    print("\n6. similarity:", json.dumps({k: S["similarity"][k] for k in ("amplitude_std_uv", "ranking")}, indent=1))

    # domain classifier on gate features (TUAR gate channels vs SeizeIT2, clean windows)
    Xt = np.concatenate([window_features(tu[c]["z"]) for c in ("T3-T5", "T4-T6", "A1-A2")])
    gt = np.concatenate([tu[c]["pid"] for c in ("T3-T5", "T4-T6", "A1-A2")])
    Xs = np.concatenate([window_features(v["z"]) for v in seiz.values()])
    gs = np.concatenate([v["sub"] for v in seiz.values()])
    m = min(len(Xt), len(Xs))
    it, is_ = RNG.choice(len(Xt), m, replace=False), RNG.choice(len(Xs), m, replace=False)
    X = np.concatenate([Xt[it], Xs[is_]]); y = np.r_[np.zeros(m), np.ones(m)]
    groups = np.concatenate([gt[it], gs[is_]])
    n_splits = min(4, len(np.unique(gs)))
    acc, imps = [], []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        clf = HistGradientBoostingClassifier(random_state=0).fit(X[tr], y[tr])
        acc.append(float((clf.predict(X[te]) == y[te]).mean()))
        imps.append(permutation_importance(clf, X[te], y[te], n_repeats=3, random_state=0).importances_mean)
    err = 1 - np.mean(acc)
    imp = np.mean(imps, axis=0)
    S["domain_classifier"] = {"accuracy_mean": float(np.mean(acc)), "accuracy_folds": acc,
                              "proxy_A_distance": float(2 * (1 - 2 * err)),
                              "windows_per_domain": int(m),
                              "top_features": [(FEATURE_NAMES[j], float(imp[j])) for j in np.argsort(-imp)[:4]]}
    print("\ndomain classifier:", S["domain_classifier"])

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    pairs = {"same": ("T3-T5", "A1-T3", "T4-T6"), "cross": ("A1-A2", "T5-T6")}
    for ax, (k, cands) in zip(axes, pairs.items()):
        if f"SeizeIT2 {k}" not in psd:
            continue
        ax.plot(f, psd[f"SeizeIT2 {k}"], color="k", lw=1.6, label=f"SeizeIT2 {k}-side" if k == "same" else "SeizeIT2 cross-head")
        for c in cands:
            ax.plot(f, psd[f"TUAR {c}"], lw=0.9, label=f"TUAR {c}")
        for lo, hi in EXCLUDE_HZ:
            ax.axvspan(lo, hi, color="0.9")
        ax.set_xlim(0, 110); ax.set_xlabel("frequency (Hz)"); ax.legend(fontsize=8)
        ax.set_title(f"clean windows, filtered µV ({'same-side' if k == 'same' else 'cross-head'})")
    axes[0].set_ylabel("log10 power (µV²/Hz)")
    fig.suptitle("SeizeIT2 dev subjects vs TUAR stand-in channels (grey = notch regions, excluded from scores)")
    fig.tight_layout(); fig.savefig(OUTPUTS / "step9_psd_similarity.png", dpi=110)

    (OUTPUTS / "step9_summary.json").write_text(json.dumps(S, indent=2, default=float))
    print(f"\n-> {OUTPUTS / 'step9_summary.json'}, step9_psd_similarity.png")


if __name__ == "__main__":
    main()
