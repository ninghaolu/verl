#!/bin/bash
#SBATCH --job-name=verl-eurus-assets
#SBATCH --account=torch_pr_147_syang
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail

export HF_HOME=${HF_HOME:-/scratch/$USER/_cache/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HF_HUB_OFFLINE=0
PYTHON=${VERL_ENV:-/scratch/$USER/miniconda3/envs/verl}/bin/python

"$PYTHON" -u - <<'PY'
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import snapshot_download

assets = {
    "dataset": dict(repo_id="PRIME-RL/Eurus-2-RL-Data", repo_type="dataset",
                    revision="9776b13264b5aaa0b16495fcf086a0a8d86fd655", allow_patterns="*.parquet"),
    "model": dict(repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
                  revision="c03e6d358207e414f1eca0bb1891e29f1db0e242",
                  allow_patterns=["*.json", "merges.txt", "*.safetensors"]),
}

with ThreadPoolExecutor() as executor:
    downloads = {name: executor.submit(snapshot_download, max_workers=2, **options) for name, options in assets.items()}
    for name, download in downloads.items():
        print(f"{name}: {download.result()}", flush=True)
PY
