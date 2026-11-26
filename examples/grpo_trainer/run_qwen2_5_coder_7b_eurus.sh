#!/usr/bin/env bash
# Run from the repository root. Select smoke, mini, or pilot with EURUS_PROFILE.
set -euo pipefail

HF_HOME=${HF_HOME:-/scratch/$USER/_cache/hf}
HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
WORK=${EURUS_WORK_DIR:-/scratch/$USER/verl_eurus_code}
MODEL=${EURUS_MODEL:-$HF_HUB_CACHE/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242}
PROFILE=${EURUS_PROFILE:-smoke}
NGPUS=${NGPUS:-2}
RUN=${EURUS_RUN_DIR:-$WORK/runs/$PROFILE-${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}}
SANDBOX_URL=${SANDBOX_FUSION_URL:-}
LOGGER='[console]'
if [[ ${EURUS_WANDB:-0} == 1 ]]; then
    LOGGER='[console,wandb]'
fi

case "$PROFILE" in
    smoke)
        DATA_SUBDIR=data
        SUFFIX=_smoke
        STEPS=2
        TEST_FREQ=1
        ;;
    mini)
        DATA_SUBDIR=mini-data
        SUFFIX=
        STEPS=10
        TEST_FREQ=10
        ;;
    pilot)
        DATA_SUBDIR=full-data
        SUFFIX=
        STEPS=null
        TEST_FREQ=62
        ;;
    *) echo "EURUS_PROFILE must be smoke, mini, or pilot" >&2; exit 2 ;;
esac

DATA=${EURUS_DATA_DIR:-$WORK/$DATA_SUBDIR}

DRY_RUN=false
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=true
    SANDBOX_URL=${SANDBOX_URL:-http://127.0.0.1:8080/run_code}
    shift
fi

TRAIN=$DATA/train${SUFFIX}.parquet
VAL=$DATA/validation${SUFFIX}.parquet
ARGS=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$TRAIN"
    data.val_files="$VAL"
    data.train_batch_size=16
    data.max_prompt_length=1024
    data.max_response_length=1024
    data.filter_overlong_prompts=True
    data.truncation=error
    actor_rollout_ref.model.path="$MODEL"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=16
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4
    actor_rollout_ref.rollout.n=4
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    reward_model.sandbox_fusion.max_concurrent=8
    trainer.logger="$LOGGER"
    trainer.log_val_generations=0
    trainer.project_name=eurus-code-grpo
    trainer.experiment_name="${RUN##*/}"
    trainer.n_gpus_per_node="$NGPUS"
    trainer.nnodes=1
    trainer.total_epochs=1
    trainer.total_training_steps="$STEPS"
    trainer.val_before_train=True
    trainer.test_freq="$TEST_FREQ"
    trainer.save_freq=20
    trainer.max_actor_ckpt_to_keep=1
    trainer.resume_mode=disable
    trainer.rollout_data_dir="$RUN/rollout_generations"
    trainer.validation_data_dir="$RUN/val_generations"
    trainer.default_local_dir="$RUN/checkpoints"
    ray_init.num_cpus="${SLURM_CPUS_PER_TASK:-16}"
    "$@"
    reward_model.enable=False
    reward_model.reward_manager=naive
    custom_reward_function.path=null
    reward_model.sandbox_fusion.url="'${SANDBOX_URL}'"
)

if $DRY_RUN; then
    exec python -m verl.trainer.main_ppo --cfg job --resolve "${ARGS[@]}"
fi

if [[ ! $SANDBOX_URL =~ ^https?://[^[:space:]\']+/run_code$ ]]; then
    echo "Set SANDBOX_FUSION_URL to a reachable isolated SandboxFusion /run_code endpoint." >&2
    exit 2
fi
for file in "$DATA/manifest.json" "$TRAIN" "$VAL" "$MODEL/config.json" "$MODEL/model.safetensors.index.json"; do
    if [[ ! -s $file ]]; then
        echo "Missing experiment input $file" >&2
        exit 2
    fi
done

python - "$SANDBOX_URL" <<'PY'
import json
import sys
import urllib.request

payload = dict(code="print(input())", language="python", stdin="eurus-probe\n", compile_timeout=5, run_timeout=5)
request = urllib.request.Request(sys.argv[1], json.dumps(payload).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=12) as response:
    result = json.load(response)
run = result.get("run_result") or {}
if (
    result.get("status") != "Success"
    or run.get("status") != "Finished"
    or run.get("return_code") != 0
    or run.get("stdout") not in ("eurus-probe", "eurus-probe\n")
):
    sys.exit("SandboxFusion preflight did not return the expected stdout")
print("SandboxFusion stdin/stdout preflight passed")
PY

mkdir -p "$RUN"
if [[ ${EURUS_WANDB:-0} == 1 ]]; then
    export WANDB_ENTITY=${WANDB_ENTITY:-nl2752-new-york-university}
    export WANDB_MODE=online WANDB_DIR="$RUN" WANDB_CONSOLE=off WANDB_DISABLE_CODE=true WANDB_DISABLE_GIT=true
    if [[ -z ${WANDB_API_KEY:-} ]]; then
        key_file=${WANDB_KEY_FILE:-$HOME/.config/pear/wandb_nyu.key}
        if [[ ! -r $key_file ]]; then
            echo "Set WANDB_API_KEY or point WANDB_KEY_FILE at the team's credential file." >&2
            exit 2
        fi
        WANDB_API_KEY=$(tr -d '[:space:]' < "$key_file")
        export WANDB_API_KEY
    fi
fi
PYTHONUNBUFFERED=1 python -m verl.trainer.main_ppo "${ARGS[@]}" 2>&1 | tee -a "$RUN/train.log"
