# GRPO on Eurus coding problems

The policy starts from Qwen2.5-Coder-7B-Instruct and learns to generate fenced Python solutions for competitive-programming problems. For each prompt, veRL samples four solutions, scores them against the problem's tests, and updates the policy using their relative scores. The experiment uses the stdin/stdout subset of Eurus-2-RL-Data on upstream veRL v0.4.0. [Eurus dataset](https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data) · [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)

## Data and prompt

The published data has 25,276 training and 1,024 validation coding rows. The preprocessor keeps well-formed stdin/stdout tests, removes the PRIME reasoning instruction, and asks for a Python code block. It checks the rewritten prompt against the 1,024-token budget using Qwen's chat template with the assistant generation prompt. It samples up to 1,000 eligible training rows with seed 42 and keeps all eligible validation rows. The smoke splits sample up to 32 train and 16 validation rows with at most 10 test cases per problem. [Preprocessor](../examples/data_preprocess/eurus_code.py) · [Dataset statistics](https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data#statistics)

This toy output row shows the Parquet schema. The full problem goes in the user message, and the JSON-encoded test suite stays in the original reward field.

```json
{
  "prompt": [
    {"role": "system", "content": "You are a competitive programming assistant."},
    {"role": "user", "content": "Read the problem below and write a Python solution that reads from stdin and writes to stdout.\nReturn only one Python code block, with no explanations.\n\nProblem:\nRead two integers and print their sum."}
  ],
  "data_source": "codecontests",
  "ability": "code",
  "reward_model": {
    "style": "rule",
    "ground_truth": "{\"inputs\":[\"2 3\\n\",\"-4 1\\n\"],\"outputs\":[\"5\\n\",\"-3\\n\"]}"
  },
  "extra_info": {"index": 0, "split": "dummy"}
}
```

The model sees the system and user messages. The reward manager gets the tests after generation. `data_source` routes the scorer and groups validation metrics. `extra_info` preserves the published row metadata. A ground truth with `fn_name` expects a callable interface and falls outside this stdin/stdout pilot.

The first staged smoke-training row is from `codecontests`. Its rewritten Qwen prompt is 570 tokens and its ground truth contains two input/output pairs. The prepared validation split has 903 rows after filtering callable tasks and rows with non-string test values. [Filtering code](../examples/data_preprocess/eurus_code.py#L46)

## Reward and objective

veRL's SandboxFusion client sends the extracted Python solution and each test input to a `/run_code` verifier. In the default veRL v0.4.0 dispatch, the scalar reward is the fraction passed among the first ten cases, or among all cases if the problem has fewer than ten. The native client still submits every case in the row, so sandbox time depends on the full case count. An unfenced completion scores zero. Training and validation both use this partial-credit score. [Reward dispatcher](../verl/utils/reward_score/__init__.py#L65) · [SandboxFusion score](../verl/utils/reward_score/sandbox_fusion/__init__.py#L28) · [SandboxFusion tutorial](../docs/examples/sandbox_fusion_example.rst)

The reward manager places the scalar on the last valid response token. veRL groups responses by prompt ID and computes the GRPO advantage for response \(i\) as \((r_i-\bar r)/(\operatorname{std}(r)+\epsilon)\). A group with rewards `0.0, 0.25, 0.5, 0.75` gives positive advantages to the two higher-scoring solutions and negative advantages to the two lower-scoring ones. Equal scores give the group zero outcome advantage. veRL broadcasts each response's advantage across its valid tokens. [GRPO advantage implementation](../verl/trainer/ppo/core_algos.py#L113)

The actor minimizes the clipped policy loss plus a `0.001` KL penalty against the frozen reference. Old actor log-probabilities supply the denominator in the policy ratio. Current actor log-probabilities supply the numerator and receive gradients. Reference log-probabilities supply the KL term. The pilot uses one epoch, 16 problems per batch, four sampled responses per problem, and 1,024 tokens each for prompt and response. [Policy loss](../verl/trainer/ppo/core_algos.py#L455) · [Actor update](../verl/workers/actor/dp_actor.py#L318) · [Experiment launcher](../examples/grpo_trainer/run_qwen2_5_coder_7b_eurus.sh)


## Running on Torch

Run from the repo root. The CPU jobs cache the pinned model and dataset and build the Parquet splits. Use an alternate `EURUS_DATA_DIR` to rebuild alongside existing data. The preprocessor writes `manifest.json` with source revisions, filtering counts, and split sizes.

```bash
work=/scratch/$USER/verl_eurus_code
mkdir -p "$work/logs"
assets=$(sbatch --parsable --output="$work/logs/%x-%j.out" slurm/eurus_assets.sbatch | cut -d ';' -f1)
sbatch --dependency="afterok:$assets" --kill-on-invalid-dep=yes \
  --output="$work/logs/%x-%j.out" slurm/eurus_prepare.sbatch
```

In the veRL Conda environment, preview the merged configuration with `bash examples/grpo_trainer/run_qwen2_5_coder_7b_eurus.sh --dry-run`. The preview resolves Hydra values and uses a placeholder sandbox URL if the environment has none.

For a live run on Torch, the Slurm script starts a job-local `/run_code` verifier on loopback. The verifier launches a fresh CPU process per test case, with up to eight cases in flight. It uses Bubblewrap, a syscall allowlist, and wall-time, memory, and output limits. It checks isolation on the job node before publishing the URL. The local runner requires Bubblewrap on `PATH` and Python 3.9 or later at `/usr/bin/python3`. Set `SANDBOX_FUSION_URL` to use an existing isolated service. Both paths use the same veRL reward client and launcher probe. [Local verifier](../examples/grpo_trainer/eurus_local_judge.py) · [Slurm wrapper](../slurm/grpo_eurus_code.sbatch)

The default profile runs two GRPO steps on the smoke splits. Inspect baseline scores, reward spread, response lengths, verifier time, and GPU memory before using `EURUS_PROFILE=pilot`. The pilot uses the 1,000-row training split and the full prepared validation split.

```bash
sbatch --output="/scratch/$USER/verl_eurus_code/logs/%x-%j.out" slurm/grpo_eurus_code.sbatch
```

Each GPU job writes logs, validation generations, and checkpoints under `/scratch/$USER/verl_eurus_code/runs/`. The smoke profile also writes sampled rollouts and their scores so the four responses for one prompt can be compared. See the [benchmark results](eurus_code_map.md#benchmarks-and-results) for verification.



### One-epoch budget

Capping the full 1,000-row training split leaves 8,391 test pairs. The full 903-row held-out split has 7,609 pairs after the same cap. The 124-second median from ordinary pilot steps projects to about 2h 8m for 62 training steps. Scaling the 98-second pilot validation by the capped case count adds roughly 23 minutes per full validation. A 4-hour allocation on two H200s with 320 GiB of host memory gives time for baseline and final validation, startup, and checkpoints. This estimate assumes capped views for the first-ten reward and the same rollout and verifier settings. An all-test evaluation uses the original suites and needs a separate time budget.

The `pilot` profile starts from the pinned Qwen checkpoint and runs one epoch on the capped full data. At 16 prompts per step, the dataloader forms 62 complete batches and drops the final eight rows. It evaluates the same 903 held-out problems before training and after the last update. The launcher also saves rollouts for measuring reward variation across the four completions per prompt.

```bash
work=/scratch/$USER/verl_eurus_code
python examples/data_preprocess/eurus_code_mini.py --full \
  --prepared-dir "$work/data" --output-dir "$work/full-data"
EURUS_PROFILE=pilot sbatch --mem=320G --time=04:00:00 \
  --output="$work/logs/%x-%j.out" slurm/grpo_eurus_code.sbatch
```

Compare baseline and final scores from this run on its own fixed held-out split. The ten-step run established feasibility and produced a lower held-out score, so the one-epoch result will inform whether to train longer.

Set `EURUS_WANDB=1` to log metrics to `nl2752-new-york-university/eurus-code-grpo` while retaining the local training log. The launcher uses `WANDB_API_KEY` or reads the team credential from `WANDB_KEY_FILE`. The W&B config redacts the local sandbox URL and the launcher keeps generated solutions in local files. [W&B setup](../examples/grpo_trainer/run_qwen2_5_coder_7b_eurus.sh) · [Configuration redaction](../verl/utils/tracking.py#L58)
