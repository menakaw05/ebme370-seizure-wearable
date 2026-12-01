#!/bin/bash
#SBATCH -J sz2_full
#SBATCH -A cxd
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 36:00:00                # account cxd max per job
#SBATCH -o /home/nhh28/seizeit2/logs/full_%j.log
#
# Full SeizeIT2 run: train (86 subj) -> predict (29 test subj) -> evaluate -> model size/memory/compute time.
# If it hits the time limit, just `sbatch run_full.sh` again: training resumes from the last saved epoch
# and predictions that already exist are skipped.
# Change the number of epochs with:  SZ2_EPOCHS=50 sbatch run_full.sh   (default 100)

module load Miniconda3/23.10.0-1
source activate seizeit2
cd /home/nhh28/seizeit2

echo "Node: $(hostname)   GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)   Start: $(date)"
python -c "import tensorflow as tf; print('TF sees GPUs:', tf.config.list_physical_devices('GPU'))"

python -u main_full.py || exit 1
python -u compute_model_metrics.py || exit 1

echo "Finished: $(date)"
echo "Results in net/save_dir/results/:"
ls -1 net/save_dir/results/
