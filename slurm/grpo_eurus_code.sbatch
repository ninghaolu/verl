#!/bin/bash
#SBATCH --job-name=verl-eurus-grpo
#SBATCH --account=torch_pr_147_syang
#SBATCH --partition=h200_syang_2
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077

export HF_HOME=${HF_HOME:-/scratch/$USER/_cache/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HF_HUB_OFFLINE=1
export PATH="${VERL_ENV:-/scratch/$USER/miniconda3/envs/verl}/bin:/usr/bin:/bin:/scratch/$USER/bin:$PATH"

cd "${VERL_ROOT:-$SLURM_SUBMIT_DIR}"
nvidia-smi -L
export NGPUS=${NGPUS:-${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}}

launcher=examples/grpo_trainer/run_qwen2_5_coder_7b_eurus.sh
if [[ -n ${SANDBOX_FUSION_URL:-} || ${1:-} == --dry-run ]]; then
    exec bash "$launcher" "$@"
fi

judge_dir=$(mktemp -d)
judge_pid=
cleanup() {
    if [[ -n $judge_pid ]]; then
        kill "$judge_pid" 2>/dev/null || true
        wait "$judge_pid" 2>/dev/null || true
    fi
    if [[ -e $judge_dir/url ]]; then
        unlink "$judge_dir/url"
    fi
    rmdir "$judge_dir"
}
trap cleanup EXIT

python -u examples/grpo_trainer/eurus_local_judge.py --ready-file "$judge_dir/url" &
judge_pid=$!
for ((attempt = 0; attempt < 30; attempt++)); do
    [[ -s $judge_dir/url ]] && break
    if ! kill -0 "$judge_pid" 2>/dev/null; then
        echo "Local Eurus verifier exited before it was ready." >&2
        exit 2
    fi
    sleep 1
done
if [[ ! -s $judge_dir/url ]]; then
    echo "Local Eurus verifier did not start in time." >&2
    exit 2
fi
export SANDBOX_FUSION_URL=$(<"$judge_dir/url")
bypass=127.0.0.1,localhost${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}
export NO_PROXY=$bypass no_proxy=$bypass
bash "$launcher" "$@"
