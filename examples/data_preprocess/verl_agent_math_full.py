
"""Build a richer math test parquet from multiple HF datasets.

Unlike verl_agent_math.py (AIME-2024 only -> 30 rows, test.parquet only), this
script concatenates several test sets and is field-name tolerant (AIME uses
"Problem"/"Answer", MATH-500 uses "problem"/"answer", etc.) so it won't break on
whichever subset you pick.

Usage:
    python -m examples.data_preprocess.verl_agent_math_full \
        --local_dir ./data/math_opd \
        --test_sets aime24,math500
"""
import argparse
import os

import datasets
from datasets import concatenate_datasets

from verl.utils.hdfs_io import copy, makedirs


def _get_field(example, *candidates):
    """Return the first present field among candidates (case-insensitive)."""
    for c in candidates:
        if c in example:
            return example.pop(c)
    # case-insensitive fallback over remaining keys
    lowered = {k.lower(): k for k in example.keys()}
    for c in candidates:
        cl = c.lower()
        if cl in lowered:
            return example.pop(lowered[cl])
    raise KeyError(f"none of {candidates} found in example keys {list(example.keys())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="./data/math_opd")
    parser.add_argument("--hdfs_dir", default=None)
    # available: aime24, aime25, math500, amc23, minerva, olympiadbench
    parser.add_argument("--test_sets", default="aime24,math500",
                        help="comma-separated test dataset tags to include")
    args = parser.parse_args()

    loaders = {
        "aime24":         lambda: datasets.load_dataset("Maxwell-Jia/AIME_2024", split="train"),
        "aime25":         lambda: datasets.load_dataset("MathArena/aime_2025", split="train"),
        "math500":        lambda: datasets.load_dataset("HuggingFaceH4/MATH-500", split="test"),
        "amc23":          lambda: datasets.load_dataset("knoveleng/AMC-23", split="train"),
        "minerva":        lambda: datasets.load_dataset("zwhe99/simplerl-minerva-math", split="test"),
        "olympiadbench":  lambda: datasets.load_dataset("realtreetune/olympiadbench", split="test"),
    }

    def make_map_fn_test(split, data_source):
        def process_fn(example, idx):
            # tolerant to "Problem"/"problem" and "Answer"/"answer"
            question = _get_field(example, "Problem", "problem", "question")
            ground_truth = _get_field(example, "Answer", "answer", "ground_truth")
            if not isinstance(ground_truth, str):
                ground_truth = str(ground_truth)
            data = {
                "data_source": data_source,
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "prompt": [{"role": "user", "content": question}],
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": ground_truth,
                    "question": question,
                },
                "env_kwargs": {"ground_truth": ground_truth, "question": question, "data_source": data_source},
            }
            return data
        return process_fn

    test_sets = [s.strip() for s in args.test_sets.split(",") if s.strip()]
    test_parts = []
    for tag in test_sets:
        if tag not in loaders:
            raise ValueError(f"unknown test set '{tag}'. available: {list(loaders.keys())}")
        print(f"[load] {tag} ...")
        ds = loaders[tag]()
        ds = ds.map(function=make_map_fn_test("test", tag), with_indices=True)
        print(f"[load] {tag} -> {len(ds)} rows")
        test_parts.append(ds)

    test_dataset_full = concatenate_datasets(test_parts)
    print(f"Combined test_dataset_full length: {len(test_dataset_full)}")

    local_dir = args.local_dir
    os.makedirs(local_dir, exist_ok=True)
    out_path = os.path.join(local_dir, "test.parquet")
    test_dataset_full.to_parquet(out_path)
    print(f"[OK] Test saved to {out_path} | size={len(test_dataset_full)}")

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
