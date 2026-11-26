"""Build capped Eurus views for the ten-step pilot or the full epoch."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

SPLIT_SIZES = {"train": 160, "validation": 64}
TEST_LIMIT = 10  # The continuous SandboxFusion reward scores the first ten.


def cap_tests(row):
    reward = row["reward_model"]
    tests = json.loads(reward["ground_truth"])
    inputs, outputs = tests["inputs"], tests["outputs"]
    if tests.get("fn_name") or not inputs or len(inputs) != len(outputs):
        raise ValueError("Expected matched, nonempty stdin/stdout tests in the prepared input")
    capped = {**tests, "inputs": inputs[:TEST_LIMIT], "outputs": outputs[:TEST_LIMIT]}
    return {**row, "reward_model": {**reward, "ground_truth": json.dumps(capped)}}, len(inputs)


def write_split(prepared_dir, staging, split, size, rng):
    source = pq.read_table(prepared_dir / f"{split}.parquet")
    if size is None:
        indices = list(range(source.num_rows))
        selected = source
    else:
        indices = sorted(rng.sample(range(source.num_rows), size))
        selected = source.take(indices)
    capped_rows, original_counts = zip(*(cap_tests(row) for row in selected.to_pylist()), strict=True)
    pq.write_table(pa.Table.from_pylist(capped_rows, schema=source.schema), staging / f"{split}.parquet")
    return {
        "rows": len(capped_rows),
        "source_row_offsets": indices,
        "rows_by_source": dict(Counter(row["data_source"] for row in capped_rows)),
        "original_tests": sum(original_counts),
        "capped_tests": sum(min(n, TEST_LIMIT) for n in original_counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true", help="Keep every prepared row in both splits")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    source_manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    manifest = {
        "prepared_dir": str(args.prepared_dir.resolve()),
        "dataset_revision": source_manifest["dataset_revision"],
        "tokenizer_revision": source_manifest["tokenizer_revision"],
        "seed": None if args.full else args.seed,
        "test_limit": TEST_LIMIT,
        "splits": {},
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eurus-capped-", dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for offset, (split, size) in enumerate(SPLIT_SIZES.items()):
            limit = None if args.full else size
            stats = write_split(args.prepared_dir, staging, split, limit, random.Random(args.seed + offset))
            manifest["splits"][split] = stats
            print(f"{split}: {stats['rows']} problems, {stats['original_tests']} → {stats['capped_tests']} test cases", flush=True)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(args.output_dir)


if __name__ == "__main__":
    main()
