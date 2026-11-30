#!/bin/bash
# Run the noise gate (gate-v1) over SeizeIT2 on a SLURM cluster.
#
#   mkdir -p logs
#   export SEIZEIT2_ROOT=/path/to/ds005873
#   sbatch scripts/hpc/run_gate.sbatch          # training subjects 001-096
#   sbatch scripts/hpc/run_gate.sbatch test     # held-out 097-125: final evaluation ONLY
#
# Add the --partition / --account lines your cluster requires.
# Sizing: on a laptop the gate processed 108 h of EEG in 16 s; peak memory was
# about 3.8 GB on a 23 h recording (one recording is held in memory at a time).
# Recordings already gated are skipped, so a re-submitted job resumes.
#SBATCH --job-name=noise-gate
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/noise-gate-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${SEIZEIT2_ROOT:?export SEIZEIT2_ROOT=/path/to/ds005873 before sbatch}"
WHICH=${1:-train}
EXTRA=()
if [ "$WHICH" = "test" ]; then EXTRA=(--final-test); fi
.venv/bin/python -m noise_gate.apply_gate --subjects "$WHICH" ${EXTRA[@]+"${EXTRA[@]}"} --root "$SEIZEIT2_ROOT"
.venv/bin/python -m scripts.gate_report
