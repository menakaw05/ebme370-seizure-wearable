#!/usr/bin/env python3
"""Inventory of the TUAR v3.0.1 artifact corpus (standard library only).

Usage:
    python scripts/tuar_inventory.py /path/to/v3.0.1 [--per-file out.csv]

Reads only EDF *headers* (never the signal data) and the artifact CSVs, and
reports per montage folder (edf/01_tcp_ar, edf/02_tcp_le, edf/03_tcp_ar_a):

  * file / patient / session counts and hours of recording
  * sampling rate and units of the near-ear electrodes (T3 T4 T5 T6 A1 A2)
  * hardware pre-filter strings (a 70 Hz low-pass would kill the >80 Hz
    muscle feature, so we need to know)
  * which files have each near-ear electrode
  * artifact events and minutes on the near-ear channels, by label
  * share of recording time annotated noisy on each gate channel
    (T3-T5, T4-T6, and A1-A2 built from A1-T3 / T4-A2) -> class balance

Why headers only: the decisions this informs (which files, resample or not)
need metadata, and reading 5 GB of samples would take minutes for no gain.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

NEAR_EAR = ("T3", "T4", "T5", "T6", "A1", "A2")
ANNOTATED_NEAR_EAR = ("T3-T5", "T4-T6", "A1-T3", "T4-A2")

# gate channel -> (annotation channels that label it, electrodes it needs)
GATE_CHANNELS = {
    "T3-T5": (("T3-T5",), ("T3", "T5")),
    "T4-T6": (("T4-T6",), ("T4", "T6")),
    "A1-A2": (("A1-T3", "T4-A2"), ("A1", "A2")),
}

# "EEG T3-REF" (01, 03) or "EEG T3-LE" (02). Non-EEG signals such as
# "EEG EKG1-REF" also match, which is fine: we only look up NEAR_EAR names.
LABEL_RE = re.compile(r"^EEG\s+([A-Z0-9]+)-(REF|LE)$")


# ----------------------------------------------------------------- readers

def read_edf_header(path):
    """Parse the fixed EDF header plus the per-signal header block."""
    with open(path, "rb") as f:
        fixed = f.read(256)
        ns = int(fixed[252:256])
        sig = f.read(256 * ns)

    n_records = int(fixed[236:244])
    record_s = float(fixed[244:252])

    # The per-signal block stores each field for all signals in turn:
    # label(16) transducer(80) unit(8) physmin(8) physmax(8) digmin(8)
    # digmax(8) prefilter(80) n_samples(8) reserved(32)
    pos = 0

    def take(width):
        nonlocal pos
        vals = [sig[pos + i * width: pos + (i + 1) * width]
                .decode("ascii", "replace").strip() for i in range(ns)]
        pos += width * ns
        return vals

    labels = take(16)
    take(80)
    units = take(8)
    for _ in range(4):
        take(8)
    prefilters = take(80)
    n_samples = [int(x) for x in take(8)]

    header_bytes = 256 * (ns + 1)
    bytes_per_record = 2 * sum(n_samples)  # EDF samples are 16-bit
    data_bytes = path.stat().st_size - header_bytes
    if n_records < 0:  # header says "unknown": derive it from file size
        n_records = data_bytes // bytes_per_record
    size_ok = data_bytes == n_records * bytes_per_record

    signals = [dict(label=l, unit=u, prefilter=p, fs=n / record_s)
               for l, u, p, n in zip(labels, units, prefilters, n_samples)]
    return dict(duration_s=n_records * record_s, signals=signals,
                size_ok=size_ok)


def electrode(label):
    m = LABEL_RE.match(label.strip().upper())
    return m.group(1) if m else None


def read_annotations(path):
    """Return (duration_s from the '# duration' line, list of rows)."""
    duration = None
    body = []
    with open(path, newline="") as f:
        for line in f:
            if line.startswith("#"):
                m = re.search(r"duration\s*=\s*([\d.]+)", line)
                if m:
                    duration = float(m.group(1))
            elif line.strip():
                body.append(line)
    rows = [(r["channel"].strip().upper(), float(r["start_time"]),
             float(r["stop_time"]), r["label"].strip())
            for r in csv.DictReader(body)]
    return duration, rows


def union_seconds(intervals):
    """Total time covered by possibly-overlapping (start, stop) intervals."""
    total, cur_start, cur_stop = 0.0, None, None
    for start, stop in sorted(intervals):
        if cur_stop is None or start > cur_stop:
            if cur_stop is not None:
                total += cur_stop - cur_start
            cur_start, cur_stop = start, stop
        else:
            cur_stop = max(cur_stop, stop)
    if cur_stop is not None:
        total += cur_stop - cur_start
    return total


# --------------------------------------------------------------- per file

def inspect_file(edf_path, folder_name):
    hdr = read_edf_header(edf_path)
    found = {}
    for s in hdr["signals"]:
        e = electrode(s["label"])
        if e in NEAR_EAR and e not in found:
            found[e] = s

    rates = {found[e]["fs"] for e in found}
    fs = rates.pop() if len(rates) == 1 else ("mixed" if rates else None)

    parts = edf_path.stem.split("_")
    rec = dict(
        folder=folder_name,
        file=edf_path.name,
        patient=parts[0],
        session="_".join(parts[:2]),
        duration_s=hdr["duration_s"],
        size_ok=hdr["size_ok"],
        fs=fs,
        units=sorted({found[e]["unit"] for e in found}),
        prefilters=sorted({found[e]["prefilter"] for e in found}),
        has={e: e in found for e in NEAR_EAR},
        csv_found=False,
        csv_duration_s=None,
        ann=defaultdict(list),  # channel -> [(start, stop, label)]
        noisy_s={},
    )

    csv_path = edf_path.with_suffix(".csv")
    if csv_path.exists():
        rec["csv_found"] = True
        rec["csv_duration_s"], rows = read_annotations(csv_path)
        for ch, start, stop, label in rows:
            rec["ann"][ch].append((start, stop, label))

    for gate, (ann_chs, needed) in GATE_CHANNELS.items():
        if rec["csv_found"] and all(rec["has"][e] for e in needed):
            ivs = [(a, b) for ch in ann_chs for a, b, _ in rec["ann"][ch]]
            rec["noisy_s"][gate] = union_seconds(ivs)
    return rec


# ----------------------------------------------------------------- report

def fmt_rate(fs):
    return "none" if fs is None else (fs if isinstance(fs, str) else f"{fs:g} Hz")


def report_folder(name, recs, all_csvs):
    hours = sum(r["duration_s"] for r in recs) / 3600
    patients = {r["patient"] for r in recs}
    sessions = {r["session"] for r in recs}
    print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
    print(f"EDF files: {len(recs)}   patients: {len(patients)}   "
          f"sessions: {len(sessions)}   hours: {hours:.1f}")

    # --- sanity checks
    no_csv = [r["file"] for r in recs if not r["csv_found"]]
    bad_size = [r["file"] for r in recs if not r["size_ok"]]
    mismatch = [r["file"] for r in recs if r["csv_duration_s"] is not None
                and abs(r["csv_duration_s"] - r["duration_s"]) > 1.0]
    edf_stems = {Path(r["file"]).stem for r in recs}
    orphans = [p.name for p in all_csvs
               if "seiz" not in p.name and p.stem not in edf_stems]
    print(f"Sanity: EDF without artifact CSV: {len(no_csv)} | "
          f"artifact CSV without EDF: {len(orphans)} | "
          f"file size != header: {len(bad_size)} | "
          f"CSV vs EDF duration off by >1 s: {len(mismatch)}")
    for label, items in (("  no CSV", no_csv), ("  orphan CSV", orphans),
                         ("  bad size", bad_size), ("  duration", mismatch)):
        if items:
            print(f"{label}: {', '.join(items[:5])}"
                  f"{' ...' if len(items) > 5 else ''}")

    # --- sampling rate (of the near-ear electrodes)
    print("\nSampling rate of near-ear electrodes:")
    print(f"  {'rate':<10}{'files':>7}{'patients':>10}{'hours':>9}"
          f"{'near-ear noisy min':>21}")
    by_fs = defaultdict(list)
    for r in recs:
        by_fs[fmt_rate(r["fs"])].append(r)
    for fs, rs in sorted(by_fs.items(), key=lambda kv: -len(kv[1])):
        noisy = sum(sum(r["noisy_s"].values()) for r in rs) / 60
        print(f"  {fs:<10}{len(rs):>7}{len({r['patient'] for r in rs}):>10}"
              f"{sum(r['duration_s'] for r in rs) / 3600:>9.1f}{noisy:>21.1f}")

    units = Counter(u for r in recs for u in r["units"])
    print(f"\nUnits (near-ear electrodes, files): {dict(units)}")
    pf = Counter(p for r in recs for p in r["prefilters"])
    print("Pre-filter strings (near-ear electrodes, files):")
    for p, n in pf.most_common(8):
        print(f"  {n:>4}  {p!r}")

    # --- electrode availability
    print("\nNear-ear electrode availability (files):")
    print("  " + "  ".join(f"{e}:{sum(r['has'][e] for r in recs)}"
                           for e in NEAR_EAR))
    all6 = sum(all(r["has"].values()) for r in recs)
    temporal_only = sum(all(r["has"][e] for e in ("T3", "T4", "T5", "T6"))
                        and not (r["has"]["A1"] and r["has"]["A2"])
                        for r in recs)
    print(f"  all six: {all6}   T3-T6 present but A1 or A2 missing: "
          f"{temporal_only}")

    # --- annotations on near-ear channels
    ev = defaultdict(Counter)    # label -> channel -> events
    mins = defaultdict(Counter)  # label -> channel -> minutes
    all_ev = Counter()
    for r in recs:
        for ch, items in r["ann"].items():
            for start, stop, label in items:
                all_ev[label] += 1
                if ch in ANNOTATED_NEAR_EAR:
                    ev[label][ch] += 1
                    mins[label][ch] += (stop - start) / 60
    seen = {ch for r in recs for ch in r["ann"]}
    missing = [ch for ch in ANNOTATED_NEAR_EAR if ch not in seen]
    print(f"\nAnnotated channels in this folder: {len(seen)}"
          + (f"  (never annotated here: {', '.join(missing)})" if missing else ""))
    print("Artifact events / minutes on near-ear channels, by label:")
    print(f"  {'label':<11}" + "".join(f"{ch:>16}" for ch in ANNOTATED_NEAR_EAR)
          + f"{'all-ch events':>15}")
    labels = sorted(all_ev, key=lambda l: -sum(mins[l].values()))
    for label in labels:
        cells = "".join(f"{ev[label][ch]:>7} /{mins[label][ch]:>7.1f}"
                        for ch in ANNOTATED_NEAR_EAR)
        print(f"  {label:<11}{cells}{all_ev[label]:>15}")

    # --- class balance per gate channel
    print("\nNoisy share of recording time per gate channel "
          "(union of overlapping events; files that have the electrodes):")
    for gate, (ann_chs, _) in GATE_CHANNELS.items():
        rs = [r for r in recs if gate in r["noisy_s"]]
        if not rs:
            print(f"  {gate:<6} no usable files")
            continue
        noisy = sum(r["noisy_s"][gate] for r in rs) / 60
        total = sum(r["duration_s"] for r in rs) / 60
        pts = {r["patient"] for r in rs if r["noisy_s"][gate] > 0}
        print(f"  {gate:<6} {noisy:>8.1f} of {total:>8.1f} min = "
              f"{100 * noisy / total:5.2f}%   files: {len(rs)}   "
              f"patients with any noise here: {len(pts)}"
              f"   (labels from {' + '.join(ann_chs)})")


def write_per_file(path, recs):
    fields = (["folder", "file", "patient", "session", "duration_s", "fs",
               "units", "csv_found", "size_ok"]
              + [f"has_{e}" for e in NEAR_EAR]
              + [f"noisy_s_{g}" for g in GATE_CHANNELS])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in recs:
            w.writerow([r["folder"], r["file"], r["patient"], r["session"],
                        f"{r['duration_s']:.1f}", fmt_rate(r["fs"]),
                        "|".join(r["units"]), r["csv_found"], r["size_ok"]]
                       + [int(r["has"][e]) for e in NEAR_EAR]
                       + [f"{r['noisy_s'][g]:.1f}" if g in r["noisy_s"] else ""
                          for g in GATE_CHANNELS])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, help="path to the v3.0.1 folder")
    ap.add_argument("--per-file", type=Path,
                    help="optional CSV with one row per EDF (keep out of git)")
    args = ap.parse_args()

    edf_root = args.root / "edf"
    folders = sorted(p for p in edf_root.iterdir() if p.is_dir())
    every = []
    for folder in folders:
        recs = [inspect_file(p, folder.name) for p in sorted(folder.rglob("*.edf"))]
        report_folder(folder.name, recs, sorted(folder.rglob("*.csv")))
        every.extend(recs)

    print(f"\nALL folders: {len(every)} EDF files, "
          f"{len({r['patient'] for r in every})} patients, "
          f"{len({r['session'] for r in every})} sessions, "
          f"{sum(r['duration_s'] for r in every) / 3600:.1f} hours")

    if args.per_file:
        args.per_file.parent.mkdir(parents=True, exist_ok=True)
        write_per_file(args.per_file, every)
        print(f"Per-file table written to {args.per_file}")


if __name__ == "__main__":
    main()
