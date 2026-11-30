# Noise gate: HPC hand-off

For whoever runs the gate on the full SeizeIT2 dataset and produces the
baseline-vs-gated comparison. Written by Krupa, 2026-11-30.

## What the gate does

The seizure model looks at EEG in 2 s windows. Some windows are mostly
artifact: chewing, muscle, electrode pops, movement. On those windows, false
alarms are likely. The gate scores every window for "is this noise?" and
skips the noisy ones: their seizure probability is set to 0 before the
alarm rule runs.

The gate is a small gradient-boosted tree model: 8 features per window, 100
trees, 0.38 MB. It was trained on TUAR (an artifact-labelled scalp-EEG
dataset), where it reaches AUROC ≈ 0.83 on patients it never saw. Next to it
sit two simpler gates: SeizeIT2's own 13–150 µV amplitude rule, and a motion
gate from the neck accelerometer and EMG.

**The question to answer:** with the gate on, do false positives per hour
drop more than event sensitivity does? The comparison table below answers
that.

## 1. What you need

| Item | Where from |
|---|---|
| Code | `git clone https://github.com/menakaw05/ebme370-seizure-wearable.git` |
| `outputs/gate_model.joblib` | from Krupa directly (it is not in the repo). Check that `shasum -a 256 outputs/gate_model.joblib` prints `a796df6e02bb6bb73a048edcb77d31299b0983437ed57794b02557a7b50ee584`; the code refuses any other file. |
| `configs/gate_v1.json` | in the code: frozen thresholds (p_noisy cutoff, amplitude range, motion thresholds) |
| SeizeIT2 (OpenNeuro ds005873, CC0) | download it yourself, step 3. You do **not** need TUAR. |
| Seizure model predictions | from whoever runs the seizure model, in the format in section 5 |
| Scorer settings and validation list | from whoever owns the event scoring and the data split |

## 2. Set up (once)

```bash
cd ebme370-seizure-wearable
python3 -m venv .venv          # Python 3.10+; tested on 3.13.5
.venv/bin/pip install -r requirements.txt
mkdir -p logs outputs           # put gate_model.joblib into outputs/
```

`requirements.txt` pins scikit-learn 1.9.1. Keep that exact version: the
model is a pickled scikit-learn object.

## 3. Get SeizeIT2 (117 GB)

```bash
export SEIZEIT2_ROOT=/scratch/$USER/seizeit2/ds005873     # any big disk
python3 scripts/seizeit2_fetch.py get "$SEIZEIT2_ROOT" --subjects $(seq -f 'sub-%03g' 1 125)
# or, if the aws CLI is available (often faster):
# aws s3 sync --no-sign-request s3://openneuro.org/ds005873 "$SEIZEIT2_ROOT"
```

The fetch script resumes: run it again if it stops.

## 4. Run the gate

```bash
export SEIZEIT2_ROOT=/scratch/$USER/seizeit2/ds005873
sbatch scripts/hpc/run_gate.sbatch            # training subjects sub-001..096
```

Without SLURM, run
`.venv/bin/python -m noise_gate.apply_gate --subjects train --root "$SEIZEIT2_ROOT"`.

- **Speed and memory:** on a laptop the gate processed 108 h of EEG in 16 s. Peak memory was about 3.8 GB (one recording is held in memory at a time). The job script asks for 8 GB and 2 h, which is generous.
- **Resuming:** recordings already gated are skipped, so a re-submitted job carries on where it stopped. A recording that fails is logged to `outputs/seizeit2_gate/failures.tsv` and the job continues.
- **Held-out test subjects (097–125):** the code refuses them unless you pass `--final-test` (`sbatch scripts/hpc/run_gate.sbatch test`). Run that **once**, after every choice has been made on validation subjects.

### See the outputs

```bash
.venv/bin/python -m scripts.gate_report       # % of windows each gate flags, per subject
```

On the 4 dev subjects the pooled rates were:

| gate_tuar | gate_amp | gate_motion | gate_combined |
|---|---|---|---|
| 17.2% | 58.9% | 9.4% | 22.8% |

Rates far from these on many subjects mean something is wrong (units, channels).

The gate writes three files per recording to `outputs/seizeit2_gate/`:

- **`<recording_id>.csv`**, the table to join on. Columns:
  - `recording_id`, `window_start_s`
  - `p_noisy_ch1`, `p_noisy_ch2`: the gate's noise probability for each EEG channel
  - `gate_amp`, `gate_tuar`, `gate_motion`, `gate_combined`: 0/1 per window, 1 = skip
- **`<recording_id>.json`**: channel names, montage, gate version, the thresholds used.
- **`<recording_id>_diag.npz`**: per-window features and amplitudes, for debugging.

## 5. Integration contract with the seizure model

1. **Window grid.** The gate uses 2 s windows with a 1 s step. Window *k* starts *k* seconds after the start of the EEG EDF. The seizure model must give one probability per window on the same grid.
2. **Prediction files** (one CSV per recording, or one big CSV):
   ```
   recording_id,window_start_s,p_seizure
   sub-013_ses-01_task-szMonitoring_run-01,0,0.0132
   sub-013_ses-01_task-szMonitoring_run-01,1,0.0127
   ```
   - `recording_id` is the BIDS file stem, as in the gate CSVs.
   - `p_seizure` is the raw per-window output, **before** smoothing or the alarm rule.
   - Working examples in this exact format: `outputs/smoke_predictions/`.
3. **Gating rule.** Where the chosen gate column is 1, set `p_seizure = 0`. Then run the normal post-processing:
   - binarize at the seizure model's threshold
   - 8-of-10 alarm rule
   - merge alarms closer than 90 s

   `noise_gate/evaluate.py` does all of this for you. If the seizure model uses a different window length, tell Krupa before mapping anything.

## 6. Produce the comparison table

```bash
.venv/bin/python -m noise_gate.evaluate \
    --pred /path/to/validation_predictions/ \
    --name validation \
    --scorer configs/scorer.json \
    --baseline-compute configs/baseline_compute.json
```

- `--scorer`: the team's official scorer settings: threshold, k, n, merge_s, pre_s, post_s. Leave it out to use the placeholders in `noise_gate/downstream.py`.
- `--baseline-compute`: copy `configs/baseline_compute.template.json` and fill in the seizure model's costs.

It writes to `outputs/eval/<name>/`:

| File | What it holds |
|---|---|
| `summary.md` / `summary.csv` | the table: one row per system |
| `per_subject.csv` | the same metrics per subject |
| `sweep.csv` | the TUAR gate (and TUAR+motion) at p_noisy cutoffs from 0.5 to 0.98 |

The table compares five systems:

- baseline (the seizure model alone)
- \+ amplitude rule
- \+ TUAR gate
- \+ motion gate
- \+ TUAR gate + motion (our proposed system)

For each system, the columns are defined as follows.

| Column | Meaning |
|---|---|
| Event sensitivity (95% CI) | seizures detected / all seizures. A seizure counts as detected if an alarm overlaps [onset − 30 s, offset + 60 s]. These tolerances are placeholders until the team's official scorer settings are in. |
| False positives / h | alarms that overlap no seizure tolerance window, divided by recording hours |
| Detection latency | alarm time minus seizure onset; median over detected seizures |
| Windows skipped | share of windows the gate removed |
| Seizures lost | seizures the baseline detects but the gated system misses. **Must stay near 0.** |
| Model size | MB on disk: seizure model + gate |
| Compute | ms per 2 s window on one CPU thread: seizure model + gate |
| Peak RAM | model plus one window's working memory, in MB: seizure model + gate |

Gate costs, measured by `scripts/benchmark_gate.py`:

| Model size | Compute | Memory | Offline (HPC) |
|---|---|---|---|
| 0.38 MB | 1.7 ms per window (p95 1.9 ms), about 1,200× faster than real time | 1.0 MB for model + window | 0.11 s per hour of EEG |

Measure the seizure model the same way: one window at a time, one thread, and model + buffers for memory. That keeps the columns comparable.

### Order of work (keep the test set clean)

1. Gate the training subjects. Evaluate on **the team's validation subjects**.
2. In `sweep.csv`, pick the p_noisy cutoff with the lowest false positives per hour while "seizures lost" stays at 0 (or the tolerance the team agrees). Re-evaluate with `--p-threshold <x>`. No need to re-run the gate: the CSVs keep `p_noisy`. Record the choice by copying `configs/gate_v1.json` to `gate_v1.1.json` with the new `p_threshold`.
3. Only then, once:
   ```bash
   sbatch scripts/hpc/run_gate.sbatch test
   .venv/bin/python -m noise_gate.evaluate --pred test_predictions/ --name test --config configs/gate_v1.1.json ...
   ```
   Report that table.

## 7. What is provisional (read before reporting)

- **The p_noisy cutoff of 0.9 was picked on only 4 dev subjects, using proxies.**
  - At 0.9 the gate flags 17% of windows and catches 96% of impedance-check windows.
  - But it also flags **13% of seizure windows**.
  - At 0.5 it flags 62% of windows: the TUAR-trained gate does not transfer cleanly to behind-the-ear EEG.
  - Tune the cutoff on validation subjects (section 6).
- **Two fixes for the transfer were tried, and neither helped**, so neither is used:
  - re-scaling the SeizeIT2 features to TUAR's typical window
  - scaling each recording by its typical window instead of its standard deviation (better on TUAR, AUROC 0.83 → 0.84, but worse on seizure windows)

  The scripts are `scripts/experiment_calibration.py` and `scripts/experiment_robust_scale.py`.
- **The amplitude rule's statistic is not verified.** We used the RMS of the 0.5–100 Hz signal, but have not checked it against the SeizeIT2 baseline code. Whoever runs the baseline should confirm.
- **The motion thresholds come from only 4 subjects** (95th percentile). To refit them on the training subjects, after they are gated:
  1. `cp configs/gate_v1.json configs/gate_v1.1.json`
  2. `apply_gate --subjects train --fit-motion --config configs/gate_v1.1.json`. This reads the saved per-window values and needs about a second.
  3. Re-run `apply_gate --subjects train --config configs/gate_v1.1.json --overwrite` to apply the new thresholds.
- **The scorer settings are placeholders.** Use the team's official ones.
- **Sensitivity has an upper bound under the 8-of-10 rule:** seizures shorter than about 10 s can never raise an alarm. A perfect detector found 9/9 seizures on the dev subjects (shortest 21 s), so this is not an issue there.

## 8. Rules

- **Cite the corpus** in any report that uses the gate: Buckwalter, G., Chhin, S., Rahman, S., Obeid, I., & Picone, J. (2021). Recent Advances in the TUH EEG Corpus: Improving the Interrater Agreement for Artifacts and Epileptiform Events. *IEEE SPMB 2021*, pp. 1–3. https://doi.org/10.1109/SPMB52430.2021.9672302
- **Keep data outside the repo.** `outputs/` is gitignored.
- **Held-out subjects 097–125: once, at the end.**

## Quick check that everything works

```bash
.venv/bin/python -m scripts.smoke_eval --subjects sub-013 sub-016 sub-036 sub-037
```

This needs those 4 subjects gated first. It checks the scoring with an oracle detector, which must give 0 false alarms, and with everything gated, which must give 0 detections. It also writes toy predictions. The toy line-length "detector" is **not** a baseline: it exists only to exercise the pipeline.
