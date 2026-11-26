# veRL code map for Eurus GRPO

Start with the GRPO launcher and follow one prompt through `RayPPOTrainer.fit`. The [experiment notes](eurus_code.md) describe the dataset and objective. The [benchmark results](#benchmarks-and-results) record the validation scores and judge timings.

## Entry points

| Repository-relative file | Handoff |
| --- | --- |
| [`slurm/eurus_assets.sbatch`](../slurm/eurus_assets.sbatch) | Stages the pinned training and validation Parquet files and the Qwen checkpoint in the shared Hugging Face cache. |
| [`slurm/eurus_prepare.sbatch`](../slurm/eurus_prepare.sbatch) → [`examples/data_preprocess/eurus_code.py`](../examples/data_preprocess/eurus_code.py) | Converts cached data to the train, validation, and smoke splits. The launcher reads the resulting Parquet files. |
| [`examples/data_preprocess/eurus_code_mini.py`](../examples/data_preprocess/eurus_code_mini.py) | Builds capped views from the prepared Parquet for the ten-step pilot or a full epoch. Each selected problem keeps at most its first ten test pairs. |
| [`slurm/grpo_eurus_code.sbatch`](../slurm/grpo_eurus_code.sbatch) → [`examples/grpo_trainer/run_qwen2_5_coder_7b_eurus.sh`](../examples/grpo_trainer/run_qwen2_5_coder_7b_eurus.sh) | Starts the job-local verifier when needed and passes its URL and the GPU count to the launcher. The launcher configures the cached model and prepared splits. |
| [`examples/grpo_trainer/eurus_local_judge.py`](../examples/grpo_trainer/eurus_local_judge.py) | Serves a loopback `/run_code` route and returns stdout, exit status, and execution time from an isolated Python process. The veRL client's comparison with expected stdout still happens in the reward worker. |
| [`verl/trainer/main_ppo.py`](../verl/trainer/main_ppo.py#L25) + [`verl/trainer/config/ppo_trainer.yaml`](../verl/trainer/config/ppo_trainer.yaml) | Hydra merges launcher settings with framework defaults. The remote Ray `TaskRunner` creates the tokenizer, datasets, reward managers, and worker roles before calling `fit`. |

## One training step

```text
eurus_code.py → Parquet → RLHFDataset → DataProto
    prompt tensors ──→ FSDP rollout worker → vLLM → four responses per prompt
    response tokens + repeated reward metadata ──→ NaiveRewardManager
        → default_compute_score → SandboxFusion client → /run_code
        ← per-test outcomes ← stdout, exit code, and execution status
    token_level_scores + prompt uid + response_mask ──→ GRPO advantages
    advantages + old_log_probs + ref_log_prob ──→ FSDP actor update
        → clipped policy loss + reference KL → weights for the next rollout
```

| Handoff | Repository-relative files |
| --- | --- |
| Parquet → batch | [`verl/utils/dataset/rl_dataset.py`](../verl/utils/dataset/rl_dataset.py#L181) applies the checkpoint's chat template. [`verl/protocol.py`](../verl/protocol.py#L201) carries prompt tensors separately from `data_source` and `reward_model.ground_truth`. |
| Driver → rollout → driver | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L988) sends prompt tensors to [`verl/workers/fsdp_workers.py`](../verl/workers/fsdp_workers.py#L612). [`verl/workers/sharding_manager/fsdp_vllm.py`](../verl/workers/sharding_manager/fsdp_vllm.py#L101) makes current weights available to [`verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`](../verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py#L215). The driver repeats the row metadata and joins it to the generated responses. |
| Response → tests → score | [`verl/trainer/ppo/reward.py`](../verl/trainer/ppo/reward.py#L60) binds the sandbox URL to the scorer. [`verl/workers/reward_manager/naive.py`](../verl/workers/reward_manager/naive.py#L32) decodes a response, then [`verl/utils/reward_score/__init__.py`](../verl/utils/reward_score/__init__.py#L65) dispatches by source. [`verl/utils/reward_score/sandbox_fusion/__init__.py`](../verl/utils/reward_score/sandbox_fusion/__init__.py#L28) extracts Python and scores the test outcomes returned by [`verl/utils/reward_score/sandbox_fusion/utils.py`](../verl/utils/reward_score/sandbox_fusion/utils.py#L367). |
| Group scores → advantages | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L255) passes scores, mask, and prompt IDs into [`verl/trainer/ppo/core_algos.py`](../verl/trainer/ppo/core_algos.py#L113). This GRPO estimator uses rewards within each prompt group and the trainer skips the critic. |
| Advantages → actor gradient | [`verl/workers/fsdp_workers.py`](../verl/workers/fsdp_workers.py#L569) dispatches to [`verl/workers/actor/dp_actor.py`](../verl/workers/actor/dp_actor.py#L318), which uses the clipped objective in [`verl/trainer/ppo/core_algos.py`](../verl/trainer/ppo/core_algos.py#L455) and adds reference KL. |
| Validation and checkpointing | [`verl/trainer/ppo/ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py#L651) runs greedy validation through the same verifier. [`verl/trainer/ppo/metric_utils.py`](../verl/trainer/ppo/metric_utils.py#L324) aggregates by source. [`verl/utils/checkpoint/fsdp_checkpoint_manager.py`](../verl/utils/checkpoint/fsdp_checkpoint_manager.py#L33) writes the actor's sharded state. |

## From generated Python to reward

### What runs on the Slurm node

- **Sandbox.** An execution environment that limits what the generated program can access or do. Each test case gets a fresh sandboxed Python process.
- **Bubblewrap (`bwrap`).** The Linux tool that creates the sandbox. The judge uses it to give the Python process a restricted view of the filesystem and isolate its network. It also uses a seccomp filter, which limits which Linux system calls the program can make, and sets time, memory, and output limits. [Bubblewrap documentation](https://github.com/containers/bubblewrap) · [Process setup](../examples/grpo_trainer/eurus_local_judge.py#L72)
- **SandboxFusion.** An upstream code-execution service with an HTTP endpoint called `/run_code`. veRL ships a client that speaks this API. In the completed Eurus run, our own judge served the Python stdin/stdout portion of that API. The Slurm wrapper can also point the same client at an existing service through `SANDBOX_FUSION_URL`. [SandboxFusion API](https://bytedance.github.io/SandboxFusion/docs/docs/get-started/) · [Slurm wrapper](../slurm/grpo_eurus_code.sbatch#L22)
- **Local judge.** Our Python HTTP server receives test requests and starts Bubblewrap. Slurm starts the judge once on `127.0.0.1`, the loopback address reachable on that machine. The two H200s generate responses and train the model. The judge and the sandboxed programs use CPU cores on that same node. [Server](../examples/grpo_trainer/eurus_local_judge.py#L139) · [Judge startup](../slurm/grpo_eurus_code.sbatch#L41)

### What happens to one response

The source excerpts below omit surrounding setup and error handling.

#### 1. Match the response to its tests

vLLM returns four sampled responses per training prompt. The trainer gives the prompt a `uid`, repeats its row metadata for the four responses, and joins that metadata to the response tokens. `NaiveRewardManager` decodes the valid tokens for one response and reads its tests from `reward_model.ground_truth`, which contains parallel `inputs` and `outputs` lists. [Trainer](../verl/trainer/ppo/ray_trainer.py#L1008) · [Reward manager](../verl/workers/reward_manager/naive.py#L57)

```python
response_ids = data_item.batch["responses"]
valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
valid_response_ids = response_ids[:valid_response_length]
response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
```

#### 2. Send one request per test

The scorer extracts the code from the fenced block. A completion without a code fence receives `0.0` before any execution request. The client sends the same code with a different `stdin` for each case, with `language` set to `python` and a 10-second execution timeout. The expected outputs stay in veRL. [Code extraction](../verl/utils/reward_score/sandbox_fusion/__init__.py#L45) · [HTTP request](../verl/utils/reward_score/sandbox_fusion/utils.py#L63)

```python
payload = json.dumps({
    "compile_timeout": compile_timeout,
    "run_timeout": run_timeout,
    "code": code,
    "stdin": stdin,
    "language": language,
    "files": {},
    "fetch_files": [],
})
response = requests.post(
    sandbox_fusion_url, headers=headers, data=payload, timeout=request_timeout
)
```

#### 3. Execute the Python program

For each request, the judge writes `submission.py` to a temporary directory and launches `/usr/bin/python3` under Bubblewrap. `subprocess.run` feeds the case input to stdin and captures stdout and stderr. The judge returns those streams, the exit code, and the execution status in the HTTP response. [Process setup and output capture](../examples/grpo_trainer/eurus_local_judge.py#L72) · [HTTP response](../examples/grpo_trainer/eurus_local_judge.py#L181)

```python
program = Path(directory) / "submission.py"
program.write_text(source, encoding="utf-8")
command = [
    "/usr/bin/prlimit", ..., "--",  # Resource limits.
    self.bwrap, ...,                 # Sandbox settings and read-only mounts.
    "/usr/bin/python3", "-I", "-B", "-X", "utf8", "/submission.py",
]
proc = subprocess.run(
    command,
    input=stdin.encode(),
    stdout=stdout,
    stderr=stderr,
    pass_fds=(seccomp.fileno(),),
    timeout=timeout,
)
```

The HTTP handler puts the execution result under `run_result`.

```python
result = judge.run(program, stdin, timeout)
status = "Success" if result["return_code"] == 0 else "Failed"
self.send_json(200, {"status": status, "compile_result": None, "run_result": result})
```

#### 4. Turn test results into a reward

For a successful process, veRL marks the case as passed if stdout matches the expected output after stripping trailing newline characters from both strings. Wrong answers, timeouts, and execution errors contribute zero passes. [Output comparison](../verl/utils/reward_score/sandbox_fusion/utils.py#L340)

```python
actual_output = metadata["stdout"] if metadata["stdout"] is not None else ""
if str(actual_output).rstrip("\n") == str(expected_output).rstrip("\n"):
    result_status = True
else:
    result_status = False
```

The scorer counts the passes among the first ten cases, or all cases when there are fewer than ten, and divides by the number of cases scored. The full-epoch splits already cap each suite at ten because the client submits every case in a row before the scorer calculates the reward. [Reward calculation](../verl/utils/reward_score/sandbox_fusion/__init__.py#L77) · [Test capping](../examples/data_preprocess/eurus_code_mini.py#L17)

```python
num_to_consider = min(len(res_list), 10)
passed_count = sum(1 for r in res_list[:num_to_consider] if r is True)
score = passed_count / num_to_consider
```

#### 5. Use the reward in GRPO

`NaiveRewardManager` places the scalar reward on the last valid response token. The tensor starts at zero, so summing across the response recovers the scalar. [Reward tensor initialization](../verl/workers/reward_manager/naive.py#L42) · [Reward placement](../verl/workers/reward_manager/naive.py#L86)

```python
reward_tensor[i, valid_response_length - 1] = reward
```

GRPO groups the four response scores by `uid` and normalizes each against the group's mean and standard deviation. The normalized score is the response's *advantage*, which is applied to every valid token in that response. A group of four equal rewards gives zero outcome advantage. [GRPO advantage](../verl/trainer/ppo/core_algos.py#L140)

### Worked example

Suppose the problem asks for the sum of two integers and the model emits this Python block.

```python
a, b = map(int, input().split())
print(abs(a) + b)
```

The client sends the same code in three requests, each with its own stdin. The judge runs the program from scratch each time. veRL compares the three returned outputs with the expected answers.

| stdin | Expected stdout | Actual stdout | Result |
| --- | --- | --- | --- |
| `2 3\n` | `5\n` | `5\n` | Pass |
| `7 0\n` | `7\n` | `7\n` | Pass |
| `-4 1\n` | `-3\n` | `5\n` | Fail |

The response earns `2 / 3 ≈ 0.667`. GRPO uses that score alongside the scores of the other three completions for the same prompt.

## Benchmarks and results

### Held-out coding benchmark

We evaluated Qwen2.5-Coder-7B-Instruct before and after GRPO on the stdin/stdout subset of the Eurus-2-RL-Data validation split. The 903 problems in the full evaluation came from CodeContests (377), TACO (287), Codeforces (123), and APPS (116). The judge ran up to the first ten tests per problem, for 7,609 test pairs in the full held-out split. Each evaluation used one greedily generated solution per problem. [Dataset and prompt](eurus_code.md#data-and-prompt) · [Validation defaults](../verl/trainer/config/ppo_trainer.yaml#L135)

Mean reward averages the per-problem fraction of tests passed. A full pass means the solution passed every test in that problem's capped suite. Each row compares the same held-out prompts at step zero and at the final step of that run.

| Run | Evaluation problems | Mean reward before → after | Full passes before → after |
| --- | ---: | ---: | ---: |
| Two-step smoke (`24168723`) | 16 | 0.2324 → 0.2272 | 2 → 1 |
| Ten-step pilot (`24196880`) | 64 | 0.2258 → 0.1956 | 6 → 5 |
| 62-step full epoch (`24210787`, resumed by `24293838`) | 903 | **0.3067 → 0.3276** | **132 → 142** |

The full epoch improved mean reward by `0.0209`. The saved baseline and final files contain the same prompts in the same order. Rewards rose on 148 problems, held steady on 638, and fell on 117. The resumed job loaded the step-40 checkpoint and finished at step 62.

The split manifests and saved generations are under `/scratch/nl2752/verl_eurus_code`. The full-epoch baseline is `runs/pilot-24210787/val_generations/0.jsonl`, the final evaluation is `runs/pilot-24293838/val_generations/62.jsonl`, and the capped split counts are in `full-data/manifest.json`.
