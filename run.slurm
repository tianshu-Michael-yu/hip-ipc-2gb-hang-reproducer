#!/bin/bash
#SBATCH --job-name=hip-2gb-hang
#SBATCH --partition=gpuworker
#SBATCH --account=pretraining
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

export PYTHONUNBUFFERED=1

uv run --project . python3 -u hip_ipc_2gb_hang_reproducer.py --full --timeout 20 --device 0
