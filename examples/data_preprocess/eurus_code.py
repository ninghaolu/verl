"""Prepare reproducible stdin/stdout Eurus Parquet files for veRL GRPO."""

import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

DATASET = "PRIME-RL/Eurus-2-RL-Data"
DATASET_REVISION = "9776b13264b5aaa0b16495fcf086a0a8d86fd655"
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODEL_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
CODE_SOURCES = {"apps", "codecontests", "codeforces", "taco"}
SMOKE_TEST_LIMIT = 10
SMOKE_ROWS = {"train": 32, "validation": 16}
SCHEMA = pa.schema([
    ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
    ("data_source", pa.string()),
    ("ability", pa.string()),
    ("reward_model", pa.struct([("ground_truth", pa.string()), ("style", pa.string())])),
    ("extra_info", pa.struct([("index", pa.int64()), ("split", pa.string())])),
])


def build_prompt(problem):
    return [
        {"role": "system", "content": "You are a competitive programming assistant."},
        {
            "role": "user",
            "content": (
                "Read the problem below and write a Python solution that reads from stdin "
                "and writes to stdout.\nReturn only one Python code block, with no explanations.\n\n"
                f"Problem:\n{problem}"
            ),
        },
    ]


def process_split(path, tokenizer, max_prompt_length, limit, rng):
    dataset = ds.dataset(path, format="parquet")
    batches = dataset.to_batches(columns=SCHEMA.names, filter=ds.field("ability") == "code", batch_size=128)
    counts = Counter()
    rows = []
    test_counts = []
    for batch in batches:
        candidates = []
        for row in batch.to_pylist():
            counts["code"] += 1
            if row["data_source"] not in CODE_SOURCES:
                raise ValueError(f"No SandboxFusion dispatch for {row['data_source']!r}")

            ground_truth = (row["reward_model"] or {}).get("ground_truth")
            try:
                tests = json.loads(ground_truth)
            except (TypeError, ValueError):
                counts["invalid_tests"] += 1
                continue
            if not isinstance(tests, dict):
                counts["invalid_tests"] += 1
                continue
            if tests.get("fn_name"):
                counts["function_call"] += 1
                continue
            inputs, outputs = tests.get("inputs"), tests.get("outputs")
            if not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs or len(inputs) != len(outputs):
                counts["invalid_tests"] += 1
                continue
            if any(not isinstance(value, str) for values in (inputs, outputs) for value in values):
                counts["non_string_io"] += 1
                continue

            problem = next((msg["content"] for msg in row["prompt"] or [] if msg["role"] == "user"), None)
            if not problem or not problem.strip():
                counts["missing_problem"] += 1
                continue
            row["prompt"] = build_prompt(problem)
            candidates.append((row, len(inputs)))

        if not candidates:
            continue
        tokens = tokenizer.apply_chat_template([row["prompt"] for row, _ in candidates], add_generation_prompt=True)
        for (row, num_tests), token_ids in zip(candidates, tokens, strict=True):
            if len(token_ids) > max_prompt_length:
                counts["overlong_prompt"] += 1
                continue
            counts["eligible"] += 1
            if limit is None or len(rows) < limit:
                rows.append(row)
                test_counts.append(num_tests)
            else:
                position = rng.randrange(counts["eligible"])
                if position < limit:
                    rows[position] = row
                    test_counts[position] = num_tests

    if not rows:
        raise ValueError(f"No eligible rows in {path}")
    return rows, test_counts, dict(counts)


def write_split(output, split, rows, test_counts, counts, rng):
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), output / f"{split}.parquet")
    candidates = [row for row, num_tests in zip(rows, test_counts, strict=True) if num_tests <= SMOKE_TEST_LIMIT]
    smoke = rng.sample(candidates, min(len(candidates), SMOKE_ROWS[split]))
    pq.write_table(pa.Table.from_pylist(smoke, schema=SCHEMA), output / f"{split}_smoke.parquet")
    return {
        **counts,
        "written": len(rows),
        "written_by_source": dict(Counter(row["data_source"] for row in rows)),
        "max_test_cases": max(test_counts),
        "smoke_candidates": len(candidates),
        "smoke_written": len(smoke),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Directory with train.parquet and validation.parquet")
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer directory. Defaults to the pinned Qwen snapshot.")
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_prompt_length <= 0 or args.train_samples <= 0:
        parser.error("Prompt length and training sample count must be positive")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    if args.tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    manifest = {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION if args.raw_dir is None else None,
        "raw_dir": str(args.raw_dir.resolve()) if args.raw_dir else None,
        "tokenizer": str(args.tokenizer.resolve()) if args.tokenizer else MODEL,
        "tokenizer_revision": MODEL_REVISION if args.tokenizer is None else None,
        "seed": args.seed,
        "max_prompt_length": args.max_prompt_length,
        "train_samples_requested": args.train_samples,
        "max_smoke_tests_per_problem": SMOKE_TEST_LIMIT,
        "splits": {},
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eurus-prep-", dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for offset, (split, limit) in enumerate((("train", args.train_samples), ("validation", None))):
            if args.raw_dir is None:
                path = hf_hub_download(DATASET, f"{split}.parquet", repo_type="dataset", revision=DATASET_REVISION)
            else:
                path = args.raw_dir / f"{split}.parquet"
            rows, test_counts, counts = process_split(path, tokenizer, args.max_prompt_length, limit, random.Random(args.seed))
            stats = write_split(staging, split, rows, test_counts, counts, random.Random(args.seed + 1 + offset))
            manifest["splits"][split] = stats
            print(f"[{split}] {json.dumps(stats, sort_keys=True)}", flush=True)

        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(args.output_dir)
    print(f"Prepared data in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
