# EBME 370 Team 12: seizure detection wearable

Software for a behind-the-ear seizure monitor, built on SeizeIT2
(OpenNeuro ds005873).

## Signal quality gate (`noise_gate/`)

Flags noisy 2 s EEG windows (muscle, chewing, electrode pops, movement) so
the seizure model can skip them. Trained on the TUH EEG Artifact Corpus
(TUAR) and applied to SeizeIT2. See [HANDOFF.md](HANDOFF.md) for running it
on the HPC and comparing the seizure model with and without the gate.

## Data

No data is stored in this repo. SeizeIT2 is downloaded separately (see
HANDOFF.md).
