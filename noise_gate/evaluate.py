"""Baseline vs gated seizure detection on SeizeIT2: the comparison table.

Question: if the seizure model skips the windows the gate flags as noisy, how
do event-based sensitivity, false positives per hour and detection latency
change, and what does the gate cost in model size, compute and memory?

Inputs
  --pred      per-window seizure probabilities from the seizure model
              (Person B), BEFORE any post-processing, on the gate's window
              grid (2 s windows, 1 s step, first window at 0 s). CSV files,
              or folders of them, with columns
                  recording_id, window_start_s, p_seizure
  --gate-dir  gate tables from noise_gate.apply_gate
  events      seizure onsets/offsets, read from each recording's events.tsv
  --scorer    optional JSON with Person A's scorer settings (threshold, k, n,
              merge_s, pre_s, post_s); defaults are downstream.DEFAULTS
  --baseline-compute  optional JSON with the seizure model's own costs:
              {"model_size_mb": .., "ms_per_window": .., "peak_ram_mb": ..}
  --gate-compute      gate costs from scripts/benchmark_gate.py

Outputs (outputs/eval/<name>/)
  summary.md, summary.csv   one row per system (the table for the report)
  per_subject.csv
  sweep.csv                 TUAR gate and TUAR+motion at several p_noisy cutoffs
                            (pick the cutoff on VALIDATION subjects only)

Systems
  baseline                    seizure model alone
  + amplitude rule            SeizeIT2's 13-150 µV rule
  + TUAR gate                 ours, at the config threshold
  + motion gate               neck accelerometer / EMG
  + TUAR gate + motion        ours, combined

Gating = the seizure model's p_seizure is set to 0 in flagged windows, then
the usual post-processing (k-of-n alarm rule, merging) and event scoring run.

    .venv/bin/python -m noise_gate.evaluate --pred preds/ --name validation
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .apply_gate import CONFIG_PATH, GATE_DIR, load_config
from .config import OUTPUTS
from .downstream import DEFAULTS, compare_gates
from .io_seizeit2 import (SEIZEIT2_ROOT, edf_duration_s, find_recordings,
                          intervals, read_events)

SYSTEMS = [("baseline", "none"), ("+ amplitude rule", "gate_amp"),
           ("+ TUAR gate", "gate_tuar"), ("+ motion gate", "gate_motion"),
           ("+ TUAR gate + motion", "gate_combined")]
SWEEP = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
GATE_COMPUTE = OUTPUTS / "benchmark_gate.json"


# ------------------------------------------------------------------ inputs

def csv_files(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(p.glob("*.csv")) if p.is_dir() else [p]
    return out


def read_predictions(paths):
    """{recording_id: (window_start_s int array, p_seizure array)}."""
    rows = defaultdict(list)
    for f in csv_files(paths):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                rows[r["recording_id"]].append((float(r["window_start_s"]),
                                                float(r["p_seizure"])))
    out = {}
    for rid, v in rows.items():
        v.sort()
        s = np.array([a for a, _ in v])
        if not np.allclose(s, np.round(s)):
            raise ValueError(f"{rid}: window starts are not on the 1 s grid")
        out[rid] = (np.round(s).astype(int), np.array([b for _, b in v]))
    return out


def read_gate(gate_dir, rid):
    with open(Path(gate_dir) / f"{rid}.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    col = lambda k, t=float: np.array([t(r[k]) for r in rows])
    return {"start": np.round(col("window_start_s")).astype(int),
            "p1": col("p_noisy_ch1"), "p2": col("p_noisy_ch2"),
            "gate_amp": col("gate_amp", int), "gate_motion": col("gate_motion", int)}


def load_eval_set(pred, gate_dir=GATE_DIR, root=SEIZEIT2_ROOT):
    """Join predictions, gate tables and seizure events per recording."""
    recs = {r["recording_id"]: r for r in find_recordings(root)}
    missing = [rid for rid in pred if rid not in recs]
    if missing:
        raise SystemExit(f"no EEG on disk for {len(missing)} predicted recordings, "
                         f"e.g. {missing[:3]} (check --root)")
    out = []
    for rid, (starts, p) in sorted(pred.items()):
        rec = recs[rid]
        g = read_gate(gate_dir, rid)
        pos = {s: i for i, s in enumerate(g["start"])}
        idx = np.array([pos.get(s, -1) for s in starts])
        out.append({"recording_id": rid, "subject": rec["subject"], "starts": starts,
                    "p_seizure": p, "gate_rows": idx,
                    "unmatched": int((idx < 0).sum()), "gate": g,
                    "seizures": intervals(read_events(rec), "sz"),
                    "duration_s": edf_duration_s(rec["eeg"])})
    return out


def set_gates(recs, p_threshold):
    """Per recording, one 0/1 array per gate on the prediction windows
    (TUAR gate re-thresholded from the stored p_noisy; unmatched windows = 0)."""
    for r in recs:
        g, idx = r["gate"], r["gate_rows"]
        ok = idx >= 0
        tuar = ((g["p1"] >= p_threshold) | (g["p2"] >= p_threshold)).astype(int)
        cols = {"gate_tuar": tuar, "gate_amp": g["gate_amp"], "gate_motion": g["gate_motion"],
                "gate_combined": tuar | g["gate_motion"]}
        for k, v in cols.items():
            a = np.zeros(len(idx), dtype=int)
            a[ok] = v[idx[ok]]
            r[k] = a
    return recs


# ----------------------------------------------------------------- tables

def seizure_window_mask(r, win_s=2.0):
    s = r["starts"]
    m = np.zeros(len(s), dtype=bool)
    for on, off in r["seizures"]:
        m |= (s < off) & (s + win_s > on)
    return m


def evaluate(recs, p_threshold, scorer, names=SYSTEMS):
    set_gates(recs, p_threshold)
    res = compare_gates(recs, [g for _, g in names], **scorer)
    sz = np.concatenate([seizure_window_mask(r) for r in recs])
    for _, g in names:
        flags = (np.zeros(len(sz), dtype=bool) if g == "none"
                 else np.concatenate([r[g] for r in recs]).astype(bool))
        res[g]["windows_skipped"] = float(flags.mean())
        res[g]["seizure_windows_skipped"] = float(flags[sz].mean()) if sz.any() else np.nan
    return res


def compute_columns(kind, base, gate):
    """Model size / ms per window / peak RAM for one system, as strings."""
    def fmt(key, gate_val):
        b = base.get(key)
        if kind == "none":
            return f"{b:g}" if b is not None else "seizure model: fill in"
        if gate_val is None:
            return "negligible" if b is None else f"{b:g} (+ negligible)"
        return f"{b + gate_val:.3g}" if b is not None else f"+{gate_val:.3g} (gate)"
    uses_model = kind in ("gate_tuar", "gate_combined")
    return [fmt(k, gate.get(k) if uses_model else None)
            for k in ("model_size_mb", "ms_per_window", "peak_ram_mb")]


def write_outputs(out_dir, res, per_subject, sweep, info, base_cost, gate_cost):
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["seizures", "detected", "sensitivity", "sensitivity_ci_lo", "sensitivity_ci_hi",
            "false_alarms", "hours", "fa_per_hour", "fa_per_24h", "median_delay_s",
            "mean_delay_s", "lost_vs_none", "windows_skipped", "seizure_windows_skipped"]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system"] + keys)
        for name, g in SYSTEMS:
            w.writerow([name] + [res[g][k] for k in keys])
    with open(out_dir / "per_subject.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "system"] + keys)
        for sub, r in per_subject.items():
            for name, g in SYSTEMS:
                w.writerow([sub, name] + [r[g][k] for k in keys])
    with open(out_dir / "sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p_noisy_threshold", "system"] + keys)
        for thr, r in sweep.items():
            for name, g in SYSTEMS[2:3] + SYSTEMS[4:5]:
                w.writerow([thr, name] + [r[g][k] for k in keys])

    head = ["System", "Event sensitivity (95% CI)", "False positives / h",
            "Detection latency, median (s)", "Windows skipped", "Seizures lost",
            "Model size (MB)", "Compute (ms / 2 s window)", "Peak RAM (MB)"]
    lines = [f"# Baseline vs gated: {info['name']}", "",
             f"{info['recordings']} recordings, {info['subjects']} subjects, "
             f"{res['none']['hours']:.1f} h, {res['none']['seizures']} seizures. "
             f"Gate {info['gate_version']}, TUAR-gate cutoff p_noisy >= {info['p_threshold']}. "
             f"Scorer: {json.dumps(info['scorer'])}.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, g in SYSTEMS:
        r = res[g]
        lines.append("| " + " | ".join([
            name,
            f"{r['sensitivity']:.1%} ({r['sensitivity_ci_lo']:.0%}-{r['sensitivity_ci_hi']:.0%}), "
            f"{r['detected']}/{r['seizures']}",
            f"{r['fa_per_hour']:.3f} ({r['false_alarms']} in {r['hours']:.0f} h)",
            "-" if np.isnan(r["median_delay_s"]) else f"{r['median_delay_s']:.1f}",
            f"{r['windows_skipped']:.1%}",
            "-" if g == "none" else str(r["lost_vs_none"]),
            *compute_columns(g, base_cost, gate_cost)]) + " |")
    lines += ["", "Detection latency = alarm time minus seizure onset, detected seizures "
              "only (negative = alarm inside the pre-onset tolerance). Compute = per-window "
              "cost on one CPU thread; gate numbers from "
              f"{info['gate_compute_source']}."]
    if info["unmatched"]:
        lines += ["", f"WARNING: {info['unmatched']} prediction windows had no gate row "
                  "(treated as not gated). Check the window grids match."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="output folder name, e.g. validation")
    ap.add_argument("--gate-dir", default=GATE_DIR)
    ap.add_argument("--root", default=SEIZEIT2_ROOT)
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--p-threshold", type=float, help="TUAR-gate cutoff (default: config)")
    ap.add_argument("--scorer", help="JSON file with scorer settings (Person A)")
    ap.add_argument("--baseline-compute", help="JSON with the seizure model's costs")
    ap.add_argument("--gate-compute", default=GATE_COMPUTE)
    args = ap.parse_args()

    cfg = load_config(args.config)
    thr = args.p_threshold if args.p_threshold is not None else cfg["p_threshold"]
    scorer = {**DEFAULTS, **(json.loads(Path(args.scorer).read_text()) if args.scorer else {})}
    base_cost = json.loads(Path(args.baseline_compute).read_text()) if args.baseline_compute else {}
    gpath = Path(args.gate_compute)
    gate_cost = json.loads(gpath.read_text())["summary"] if gpath.exists() else {}

    recs = load_eval_set(read_predictions(args.pred), args.gate_dir, args.root)
    res = evaluate(recs, thr, scorer)
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[r["subject"]].append(r)
    per_subject = {s: evaluate(v, thr, scorer) for s, v in sorted(by_sub.items())}
    sweep = {t: evaluate(recs, t, scorer) for t in SWEEP}
    info = {"name": args.name, "recordings": len(recs), "subjects": len(by_sub),
            "gate_version": cfg["version"], "p_threshold": thr, "scorer": scorer,
            "unmatched": sum(r["unmatched"] for r in recs),
            "gate_compute_source": str(gpath.name) if gate_cost else "(not benchmarked yet)"}
    out_dir = OUTPUTS / "eval" / args.name
    print(write_outputs(out_dir, res, per_subject, sweep, info, base_cost, gate_cost))
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
