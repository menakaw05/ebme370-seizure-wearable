"""Downstream scoring harness: what does a gate do to seizure detection?

Per recording you need, on the shared 2 s / 1 s window grid:
  window_start_s   from the gate table
  p_seizure        the seizure model's per-window probability BEFORE
                   post-processing (Person B)
  gate             0/1 per window from apply_gate (any variant)
  seizures         [(onset_s, offset_s)] from events.tsv
  duration_s       recording length

Pipeline (mirrors the SeizeIT2 baseline as described in our plan):
  1. gate:   p_seizure[gate == 1] = 0   ("skip the window")
  2. binarize at `threshold`
  3. alarm rule: a window is alarm-on when >= k of the last n windows
     (including itself) are positive (default 8 of 10)
  4. alarm events: runs of alarm-on windows; runs closer than `merge_s` merge
  5. event scoring, any-overlap with tolerance: a seizure is detected if an
     alarm overlaps [onset - pre_s, offset + post_s]; an alarm that overlaps
     no such interval is a false alarm. Delay = first overlapping alarm's
     onset - seizure onset.

The tolerances and merge gap are PLACEHOLDERS (pre 30 s, post 60 s, merge
90 s): Person A owns the official event scoring, and these defaults should be
replaced by whatever that scorer uses so all teammates report the same thing.
"""

import numpy as np

DEFAULTS = {"threshold": 0.5, "k": 8, "n": 10, "merge_s": 90.0,
            "pre_s": 30.0, "post_s": 60.0, "win_s": 2.0}


def alarm_mask(positive, k=8, n=10):
    """True where >= k of the last n windows (inclusive) are positive."""
    run = np.convolve(positive.astype(int), np.ones(n, dtype=int))[:len(positive)]
    return run >= k


def alarm_events(starts, mask, win_s=2.0, merge_s=90.0):
    """Runs of alarm-on windows -> [(t_on, t_off)], t = when the decision is
    available (end of the window that fires)."""
    events = []
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return events
    breaks = np.nonzero(np.diff(idx) > 1)[0]
    for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(idx) - 1]):
        t_on, t_off = starts[idx[a]] + win_s, starts[idx[b]] + win_s
        if events and t_on - events[-1][1] < merge_s:
            events[-1] = (events[-1][0], t_off)
        else:
            events.append((t_on, t_off))
    return events


def score(events, seizures, duration_s, pre_s=30.0, post_s=60.0):
    detected, delays = [], []
    for on, off in seizures:
        hits = [e for e in events if e[0] <= off + post_s and e[1] >= on - pre_s]
        detected.append(bool(hits))
        delays.append(min(e[0] for e in hits) - on if hits else np.nan)
    fa = sum(1 for e in events
             if not any(e[0] <= off + post_s and e[1] >= on - pre_s
                        for on, off in seizures))
    return {"detected": detected, "delays": delays, "false_alarms": fa,
            "hours": duration_s / 3600}


def run_recording(starts, p_seizure, gate, seizures, duration_s, **kw):
    cfg = {**DEFAULTS, **kw}
    p = np.where(np.asarray(gate) == 1, 0.0, p_seizure)
    mask = alarm_mask(p >= cfg["threshold"], cfg["k"], cfg["n"])
    ev = alarm_events(np.asarray(starts), mask, cfg["win_s"], cfg["merge_s"])
    return score(ev, seizures, duration_s, cfg["pre_s"], cfg["post_s"])


def wilson_ci(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n (sensible for small n)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def summarize(results):
    """Pool per-recording results -> sensitivity, FA/h, detection delay."""
    det = [d for r in results for d in r["detected"]]
    dly = [x for r in results for x in r["delays"] if np.isfinite(x)]
    hours = sum(r["hours"] for r in results)
    fa = sum(r["false_alarms"] for r in results)
    lo, hi = wilson_ci(int(sum(det)), len(det))
    return {"seizures": len(det), "detected": int(sum(det)),
            "sensitivity": float(np.mean(det)) if det else np.nan,
            "sensitivity_ci_lo": lo, "sensitivity_ci_hi": hi,
            "false_alarms": fa, "hours": hours,
            "fa_per_hour": fa / hours if hours else np.nan,
            "fa_per_24h": fa / hours * 24 if hours else np.nan,
            "median_delay_s": float(np.median(dly)) if dly else np.nan,
            "mean_delay_s": float(np.mean(dly)) if dly else np.nan}


def compare_gates(recordings, gate_names=("none", "gate_amp", "gate_tuar",
                                          "gate_motion", "gate_combined"), **kw):
    """recordings: list of dicts with starts, p_seizure, seizures, duration_s
    and one 0/1 array per gate name ("none" = no gate).
    Returns {gate: summary} plus seizures lost relative to no gate."""
    out, base = {}, None
    for g in gate_names:
        res = [run_recording(r["starts"], r["p_seizure"],
                             np.zeros(len(r["starts"])) if g == "none" else r[g],
                             r["seizures"], r["duration_s"], **kw)
               for r in recordings]
        s = summarize(res)
        flags = [d for r in res for d in r["detected"]]
        if g == "none":
            base = flags
        s["lost_vs_none"] = int(sum(b and not f for b, f in zip(base, flags)))
        out[g] = s
    return out
