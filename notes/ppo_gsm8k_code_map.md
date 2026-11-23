# veRL code map for GSM8K PPO

Start with the [GSM8K launcher](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L27) and then read [`RayPPOTrainer.fit`](../verl/trainer/ppo/ray_trainer.py#L945). The launcher shows exactly what this experiment configures. The training loop shows the order in which veRL generates answers, computes rewards, estimates advantages, and updates the models. This map follows `lab/ppo-gsm8k` at `43f57c67` (veRL v0.4.0). The [experiment notes](ppo_gsm8k.md) cover the equations, runs, and results.

## Launch and setup

```text
slurm/ppo_gsm8k.sbatch
  → examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh  (model, GPU count, environment)
    → verl/trainer/main_ppo.py                        (CLI overrides and ppo_trainer.yaml)
      → Ray TaskRunner.run                            (resolved config)
        → verl/trainer/ppo/ray_trainer.py             (datasets, reward managers, worker roles)
          → RayPPOTrainer.init_workers() → fit()
```

| File (relative to the repository root) | What happens |
| --- | --- |
| [`slurm/ppo_gsm8k.sbatch`](../slurm/ppo_gsm8k.sbatch#L1) | Requests two H200s, sets up the Conda environment and offline model cache, and calls the launcher. |
| [`examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh`](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L27) | Starts `python -m verl.trainer.main_ppo` with the dataset, model, batch sizes, and output paths. The launcher enables KL in the reward with coefficient `0.001`. Arguments at the end of the launcher can override those settings. |
| [`verl/trainer/config/ppo_trainer.yaml`](../verl/trainer/config/ppo_trainer.yaml) | Supplies defaults including GAE, synchronous vLLM, one response per training prompt, and the `naive` reward manager. |
| [`verl/trainer/main_ppo.py`](../verl/trainer/main_ppo.py#L25) | Hydra composes the configuration. `run_ppo` initializes Ray and starts the remote `TaskRunner`, which builds the tokenizer, datasets, and reward managers. |
| [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L765) and [`verl/single_controller/ray/base.py`](../verl/single_controller/ray/base.py#L230) | `init_workers` places the actor and rollout, critic, and frozen reference policy in `RayWorkerGroup`s on the configured GPU pool. |

## One training step

The GSM8K preprocessor writes Parquet that `RLHFDataset` reads. In `RayPPOTrainer.fit`, the driver wraps the collated dataset rows in a `DataProto`. Follow that batch through the calls below. The table links to the source for each module.

```text
ray_trainer.fit
  1. Call fsdp_workers.generate_sequences → vllm_rollout_spmd.generate_sequences.
     Send prompt tensors. Join returned response tokens to the original row metadata.

  2. Call reward.compute_reward → NaiveRewardManager → reward_score.default_compute_score → gsm8k.compute_score.
     The manager decodes the response, passes its text and ground truth to the scorer,
     and places the returned scalar at the final valid token. The driver stores token_level_scores.

  3. Call FSDP workers for old actor log-probabilities, reference log-probabilities, and critic values.
     Add old_log_probs, ref_log_prob, and values to the same batch.

  4. Call apply_kl_penalty → core_algos.kl_penalty, then compute_advantage → core_algos.compute_gae_advantage_return.
     Convert scores and log-probabilities into token_level_rewards. Use those rewards,
     values, and the response mask to produce advantages and returns.

  5. Call fsdp_workers.update_critic → dp_critic.update_critic → core_algos.compute_value_loss.
     Call fsdp_workers.update_actor → dp_actor.update_policy → core_algos.compute_policy_loss.
     The critic consumes returns. The actor consumes advantages and old_log_probs.
     Workers return metrics. The next rollout uses the updated actor weights.
```

The validation path goes through `ray_trainer._validate`, generates responses from held-out rows, calls the validation reward manager, and sends those scores to `metric_utils.process_validation_metrics`. On checkpoint steps, `ray_trainer._save_checkpoint` calls the actor and critic workers, which delegate state persistence to `FSDPCheckpointManager`.

| Module | Repository-relative path | What to trace |
| --- | --- | --- |
| Data preparation | [`examples/data_preprocess/gsm8k.py`](../examples/data_preprocess/gsm8k.py#L35) | Writes the chat `prompt`, `data_source`, and `reward_model.ground_truth` to Parquet. |
| Dataset and batch | [`verl/utils/dataset/rl_dataset.py`](../verl/utils/dataset/rl_dataset.py#L181) · [`verl/protocol.py`](../verl/protocol.py#L201) | `RLHFDataset` applies the chat template. `DataProto` carries prompt tensors in `batch` and per-example objects such as ground truth in `non_tensor_batch`. |
| Training driver | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L945) | `fit` calls the worker groups, rejoins each completion to its example metadata, and builds the response mask. |
| Rollout and weight sync | [`verl/workers/fsdp_workers.py`](../verl/workers/fsdp_workers.py#L612) · [`verl/workers/sharding_manager/fsdp_vllm.py`](../verl/workers/sharding_manager/fsdp_vllm.py#L101) · [`verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`](../verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py#L215) | The worker makes current FSDP actor weights available to vLLM and generates response tokens. |
| Reward loading and scoring | [`verl/trainer/ppo/reward.py`](../verl/trainer/ppo/reward.py#L60) · [`verl/workers/reward_manager/naive.py`](../verl/workers/reward_manager/naive.py#L32) · [`verl/utils/reward_score/__init__.py`](../verl/utils/reward_score/__init__.py#L35) · [`verl/utils/reward_score/gsm8k.py`](../verl/utils/reward_score/gsm8k.py#L44) | The manager decodes the response, calls the scorer selected by `data_source`, and writes the `####` answer score to the last valid response token. The driver stores it in `token_level_scores`. |
| KL and advantages | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L1062) · [`verl/trainer/ppo/core_algos.py`](../verl/trainer/ppo/core_algos.py#L67) | The driver gets old actor and frozen reference log-probabilities and critic values. It applies KL to form `token_level_rewards`. GAE produces `advantages` and `returns`. |
| Actor and critic updates | [`verl/workers/actor/dp_actor.py`](../verl/workers/actor/dp_actor.py#L318) · [`verl/workers/critic/dp_critic.py`](../verl/workers/critic/dp_critic.py#L186) · [`verl/trainer/ppo/core_algos.py`](../verl/trainer/ppo/core_algos.py#L455) | The actor applies the clipped PPO policy loss. The critic fits value estimates to the returns with a clipped value loss. |
| Validation and metrics | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L651) · [`verl/trainer/ppo/metric_utils.py`](../verl/trainer/ppo/metric_utils.py#L324) | `_validate` generates and scores held-out answers. `process_validation_metrics` aggregates scores by dataset source. |
| Checkpoint and resume | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L848) · [`verl/utils/checkpoint/fsdp_checkpoint_manager.py`](../verl/utils/checkpoint/fsdp_checkpoint_manager.py#L33) | The driver coordinates save and resume. The FSDP manager handles sharded model and optimizer state. |

## Where the experiment variants change the code path

| Variant | First place to look |
| --- | --- |
| Baseline | The [launcher](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L27) uses actor LR `1e-6` and the built-in strict GSM8K reward. |
| Actor LR `1e-4` | Override `actor_rollout_ref.actor.optim.lr`. The launcher passes the override to Hydra, and the [actor worker's model and optimizer builder](../verl/workers/fsdp_workers.py#L165) consumes the resulting optimizer config. The [variant results](ppo_gsm8k.md#83-lr-1e-4-the-policy-collapses-in-two-steps-and-never-recovers) trace the collapse through policy KL, clip fraction, and entropy. |
| Format reward `0.1` | `FORMAT_SCORE=0.1` enables the launcher's [custom reward overrides](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L14). [`load_reward_manager`](../verl/trainer/ppo/reward.py#L60) loads [`gsm8k_reward.compute_score`](../verl/utils/reward_score/gsm8k_reward.py#L22). A correctly formatted wrong answer earns partial credit. |

## What to align before a new run

Start with the Slurm script and experiment launcher. For a run that reuses the same pipeline, put experiment choices in launcher overrides. Use the trainer and worker files to trace how veRL interprets those choices.

| Check | What needs to agree | Start here |
| --- | --- | --- |
| Environment and GPUs | The Slurm allocation must agree with `NGPUS`, `trainer.n_gpus_per_node`, and `trainer.nnodes`. Each rollout worker group's world size must be divisible by its inference tensor-parallel size. With `HF_HUB_OFFLINE=1`, the model and tokenizer need to be staged in advance. | [`slurm/ppo_gsm8k.sbatch`](../slurm/ppo_gsm8k.sbatch#L16) · [`verl/workers/fsdp_workers.py`](../verl/workers/fsdp_workers.py#L378) |
| Model and data | Confirm the model and tokenizer, train and validation Parquet paths, chat-template token lengths, response budget, and overlong-prompt behavior. Verify that the filtered training split still contains at least one full batch. | [`examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh`](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L27) · [`verl/utils/dataset/rl_dataset.py`](../verl/utils/dataset/rl_dataset.py#L128) · [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L538) |
| Prompt and reward | The answer format requested by the prompt must agree with the scorer. Confirm which `data_source` values route to the scorer and what it expects in `reward_model.ground_truth`. Check a known correct and wrong completion through the same reward manager used by the run. | [`examples/data_preprocess/gsm8k.py`](../examples/data_preprocess/gsm8k.py#L35) · [`verl/trainer/ppo/reward.py`](../verl/trainer/ppo/reward.py#L60) · [`verl/workers/reward_manager/naive.py`](../verl/workers/reward_manager/naive.py#L65) |
| Algorithm and batch sizes | Align the advantage estimator, critic and reference roles, KL settings, `rollout.n`, training batch size, PPO minibatches, and per-GPU microbatches. For this FSDP path, `train_batch_size × rollout.n` must be divisible by the total GPU count. | [`verl/trainer/config/ppo_trainer.yaml`](../verl/trainer/config/ppo_trainer.yaml) · [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L400) · [Trainer config checks](../verl/trainer/ppo/ray_trainer.py#L418) |
| Evaluation and outputs | Set the held-out split, validation sampling and frequency, checkpoint frequency, and a run name and output directory. The default `resume_mode: auto` can pick up an existing checkpoint in that directory. Use a fresh output directory for a new run or choose the intended resume mode. | [`examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh`](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L47) · [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L881) |

From the repo root in the veRL environment, the launcher can print its resolved configuration. Export the same model, data, and GPU settings as the Slurm job first. The temporary output directory keeps this preview's `train.log` separate from the run's outputs.

```bash
OUT_DIR="$(mktemp -d)" bash examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh --cfg job --resolve
```

The preview resolves Hydra values. `RayPPOTrainer._validate_config` and GPU memory checks happen when training starts.

## Interview walkthrough

Trace one GSM8K response through these files. The link labels are paths relative to the repository root.

1. **Where does training start?** Follow the launcher into `TaskRunner.run`. Explain which settings come from Hydra defaults, which come from the experiment, and how Ray starts the trainer. [`examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh`](../examples/ppo_trainer/run_qwen2_5_0_5b_ppo_gsm8k.sh#L27) · [`verl/trainer/config/ppo_trainer.yaml`](../verl/trainer/config/ppo_trainer.yaml) · [`verl/trainer/main_ppo.py`](../verl/trainer/main_ppo.py#L25)
2. **How does a problem become a rollout?** Find where `RLHFDataset` applies the chat template, then follow `RayPPOTrainer.fit` into the rollout worker. Explain how the vLLM sharding manager makes the latest actor weights available for generation. [`verl/utils/dataset/rl_dataset.py`](../verl/utils/dataset/rl_dataset.py#L181) · [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L988) · [`verl/workers/fsdp_workers.py`](../verl/workers/fsdp_workers.py#L612) · [`verl/workers/sharding_manager/fsdp_vllm.py`](../verl/workers/sharding_manager/fsdp_vllm.py#L101)
3. **Where does the score land?** Follow the decoded answer through the `####` parser and find where the reward manager writes the score to the final valid response token. If an apparently correct answer gets zero, check the extracted answer, the decoded tokens, and whether generation hit the response length limit. [`verl/workers/reward_manager/naive.py`](../verl/workers/reward_manager/naive.py#L57) · [`verl/utils/reward_score/gsm8k.py`](../verl/utils/reward_score/gsm8k.py#L18)
4. **How does a terminal score become an advantage?** Follow the driver's KL adjustment and then GAE. Explain how the frozen reference contributes to the KL penalty and how the critic's value estimates enter the advantage and return. [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L149) · [`verl/trainer/ppo/core_algos.py`](../verl/trainer/ppo/core_algos.py#L67)
5. **What do the actor and critic update?** The old actor supplies the denominator of the PPO probability ratio. The current actor supplies the numerator and receives the policy gradient. The critic fits its value estimates to the returns. Find the loss calls in each worker and the clipping logic in `core_algos.py`. [`verl/workers/actor/dp_actor.py`](../verl/workers/actor/dp_actor.py#L318) · [`verl/workers/critic/dp_critic.py`](../verl/workers/critic/dp_critic.py#L186) · [`verl/trainer/ppo/core_algos.py`](../verl/trainer/ppo/core_algos.py#L455)
6. **How do you check whether training improved the model?** Follow `_validate` to see how the run produces greedy responses on the held-out set and scores them. Compare the step-zero and final validation results in the experiment notes. [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L651) · [`notes/ppo_gsm8k.md`](ppo_gsm8k.md#72-evaluation-before-vs-after-rl)
