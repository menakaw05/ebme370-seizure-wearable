"""Gate compute cost: model size, latency per window, memory, throughput.

Two views, because the gate can run in two ways:

  streaming (what a wearable would do): one new 2 s window arrives, we
      resample it, filter it causally (with filter state carried over),
      compute the 8 features and run the model. Timed per window on ONE CPU
      thread. Memory = model + one window's working buffers (Python/NumPy
      allocations traced with tracemalloc).
  offline (what the HPC runs): whole recordings at once, as apply_gate does.
      Timed per stage, reported as seconds of compute per hour of EEG, plus
      the process's peak resident memory (to size HPC jobs).

Writes outputs/benchmark_gate.json; its "summary" block feeds the
comparison table in noise_gate.evaluate.

    .venv/bin/python -m scripts.benchmark_gate --subjects sub-013 sub-016 sub-036 sub-037
"""

import argparse
import json
import os
import platform
import resource
import sys
import time
import tracemalloc

import numpy as np
import sklearn
from scipy import signal
from threadpoolctl import threadpool_limits

from noise_gate.apply_gate import (CHUNK, CONFIG_PATH, STEP_S, load_config,
                                   load_model, motion_windows)
from noise_gate.config import BAND, BANDPASS_ORDER, FS, LINE_FREQ, NOTCH_Q, REPO, WIN_N
from noise_gate.features import window_features
from noise_gate.io_seizeit2 import SEIZEIT2_ROOT, find_recordings, load_eeg
from noise_gate.preprocess import filter_signal, zscore

OUT_PATH = REPO / "outputs" / "benchmark_gate.json"


def model_size(cfg, model):
    trees = [p for it in model._predictors for p in it]
    return {"file_mb": (REPO / cfg["model_file"]).stat().st_size / 1e6,
            "trees": len(trees), "nodes": int(sum(p.nodes.shape[0] for p in trees)),
            "features": len(model.feature_names_in_) if hasattr(model, "feature_names_in_") else 8}


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3   # bytes on macOS, KB on Linux


class StreamingGate:
    """Per-window gate with causal filters that keep their state between windows."""

    def __init__(self, model, fs_in, scale):
        self.model, self.fs_in, self.scale = model, fs_in, scale
        sections = [signal.tf2sos(*signal.iirnotch(f, NOTCH_Q, fs=FS))
                    for f in (LINE_FREQ["seizeit2"], 2 * LINE_FREQ["seizeit2"]) if f < FS / 2]
        sections.append(signal.butter(BANDPASS_ORDER, BAND, btype="bandpass", fs=FS, output="sos"))
        self.sos = np.vstack(sections)
        self.zi = signal.sosfilt_zi(self.sos) * 0.0

    def __call__(self, chunk_native):
        x = signal.resample_poly(chunk_native, FS, int(self.fs_in))   # 512 -> 500 samples
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        f = window_features((y / self.scale)[None, :WIN_N])
        return self.model.predict_proba(f)[0, 1]


def streaming_benchmark(cfg, rec, n=2000):
    eeg = load_eeg(rec)
    x = next(iter(eeg["channels"].values()))
    fs = eeg["fs"]
    nat = int(round(2.0 * fs))
    scale = float(np.std(filter_signal(x[: int(600 * fs)], fs, LINE_FREQ["seizeit2"])))
    starts = np.arange(0, len(x) - nat, nat)[:n]
    with threadpool_limits(1):
        tracemalloc.start()
        model = load_model(cfg)             # counted: the model lives on the device
        gate = StreamingGate(model, fs, scale)
        for s in starts[:50]:               # warm-up
            gate(x[s:s + nat])
        tracemalloc.reset_peak()
        t = []
        for s in starts:
            t0 = time.perf_counter()
            gate(x[s:s + nat])
            t.append(time.perf_counter() - t0)
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    t = np.array(t) * 1e3
    return {"windows_timed": len(t), "ms_median": float(np.median(t)),
            "ms_p95": float(np.percentile(t, 95)), "ms_max": float(t.max()),
            "traced_mb_model_plus_window": peak / 1e6, "traced_mb_after": cur / 1e6,
            "realtime_factor": float(2000.0 / np.median(t))}


def offline_benchmark(rec, model):
    tm = {"read": 0.0, "filter": 0.0, "features": 0.0, "model": 0.0, "motion": 0.0}
    t0 = time.perf_counter()
    eeg = load_eeg(rec)
    tm["read"] += time.perf_counter() - t0
    for x in eeg["channels"].values():
        t0 = time.perf_counter()
        filt = filter_signal(x, eeg["fs"], LINE_FREQ["seizeit2"])
        tm["filter"] += time.perf_counter() - t0
        z = zscore(filt)
        step = int(STEP_S * FS)
        starts = np.arange((len(z) - WIN_N) // step + 1) * step
        view = np.lib.stride_tricks.sliding_window_view(z, WIN_N)
        for i in range(0, len(starts), CHUNK):
            t0 = time.perf_counter()
            f = window_features(view[starts[i:i + CHUNK]])
            tm["features"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            model.predict_proba(f)
            tm["model"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    motion_windows(rec, starts / FS)
    tm["motion"] += time.perf_counter() - t0
    hours = len(x) / eeg["fs"] / 3600
    return hours, tm, len(starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--config", default=CONFIG_PATH)
    args = ap.parse_args()
    cfg = load_config(args.config)
    model = load_model(cfg)
    recs = find_recordings(SEIZEIT2_ROOT, args.subjects)

    size = model_size(cfg, model)
    print(f"model: {size['file_mb']:.2f} MB on disk, {size['trees']} trees, "
          f"{size['nodes']} nodes, {size['features']} input features")

    stream = streaming_benchmark(cfg, recs[0])
    print(f"streaming, 1 thread, {stream['windows_timed']} windows: median "
          f"{stream['ms_median']:.2f} ms per 2 s window (p95 {stream['ms_p95']:.2f}, "
          f"max {stream['ms_max']:.2f}); {stream['realtime_factor']:.0f}x faster than "
          f"real time; traced memory model + window {stream['traced_mb_model_plus_window']:.2f} MB")

    hours, totals, windows = 0.0, {}, 0
    for rec in recs:
        h, tm, n = offline_benchmark(rec, model)
        hours += h
        windows += n
        for k, v in tm.items():
            totals[k] = totals.get(k, 0.0) + v
        print(f"  {rec['recording_id']}: {h:.1f} h EEG, {sum(tm.values()):.1f} s", flush=True)
    per_h = {k: v / hours for k, v in totals.items()}
    rss = peak_rss_mb()
    print(f"offline ({os.cpu_count()} cores): {sum(per_h.values()):.2f} s compute per hour of "
          "EEG; " + ", ".join(f"{k} {v:.2f}" for k, v in per_h.items()))
    print(f"offline peak resident memory: {rss:.0f} MB (largest recording "
          "held in memory at once)")

    out = {"machine": {"platform": platform.platform(), "processor": platform.processor(),
                       "cpu_count": os.cpu_count(), "python": platform.python_version(),
                       "sklearn": sklearn.__version__},
           "gate_version": cfg["version"], "model": size, "streaming": stream,
           "offline": {"recordings": len(recs), "eeg_hours": hours, "windows": windows,
                       "s_per_eeg_hour": per_h, "s_per_eeg_hour_total": sum(per_h.values()),
                       "peak_rss_mb": rss},
           "summary": {"model_size_mb": size["file_mb"], "ms_per_window": stream["ms_median"],
                       "peak_ram_mb": stream["traced_mb_model_plus_window"]}}
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    main()
