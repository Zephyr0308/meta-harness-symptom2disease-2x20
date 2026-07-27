"""Run one Symptom2Disease test comparison row with a bounded local LLM.

This helper leaves the benchmark and inner_loop entrypoints unchanged. It mirrors the
offline training state used by inner_loop for num_epochs=1, then calls the same
evaluate_memory() function used by the benchmark test path.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from text_classification.data import load_dataset_splits_3way
from text_classification.inner_loop import evaluate_memory, load_memory_system
from text_classification.llm import LLM


class PromptSuffixLLM:
    """Append a model-control suffix without changing memory-system code."""

    def __init__(self, llm, suffix: str):
        self.llm = llm
        self.suffix = suffix

    def __call__(self, prompt: str) -> str:
        return self.llm(prompt + self.suffix)


def train_memory(memory, train_examples):
    batch_results = []
    for ex in train_examples:
        result = {
            "input": ex["input"],
            "prediction": ex["target"],
            "ground_truth": ex["target"],
            "was_correct": True,
        }
        for key, value in ex.items():
            if key not in ("input", "target") and key not in result:
                result[key] = value
        batch_results.append(result)
    memory.learn_from_batch(batch_results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-train", type=int, default=200)
    parser.add_argument("--num-val", type=int, default=50)
    parser.add_argument("--num-test", type=int, default=212)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--append-no-think",
        action="store_true",
        help="Append Qwen /no_think control token to each prompt.",
    )
    args = parser.parse_args()

    print(f"Loading Symptom2Disease for {args.name}", flush=True)
    train_examples, val_examples, test_examples, evaluator = load_dataset_splits_3way(
        "Symptom2Disease",
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        shuffle_seed=args.seed,
    )
    print(
        f"Train: {len(train_examples)}, Val: {len(val_examples)}, Test: {len(test_examples)}",
        flush=True,
    )

    llm = LLM(
        model=args.model,
        api_base=args.api_base,
        temperature=0.0,
        max_tokens=args.max_tokens,
    )
    memory_llm = PromptSuffixLLM(llm, "\n/no_think") if args.append_no_think else llm
    memory = load_memory_system(args.memory, memory_llm)

    start = time.time()
    train_memory(memory, train_examples)
    result = evaluate_memory(
        memory,
        test_examples,
        evaluator,
        max_workers=args.max_workers,
    )
    runtime = time.time() - start
    usage = llm.get_usage()

    output = {
        "accuracy": result["accuracy"],
        "correct": result["correct"],
        "total": result["total"],
        "dataset": "Symptom2Disease",
        "memory": args.memory,
        "name": args.name,
        "model": args.model,
        "seed": args.seed,
        "mode": "offline",
        "num_epochs": 1,
        "max_tokens": args.max_tokens,
        "append_no_think": args.append_no_think,
        "timestamp": datetime.now().isoformat(),
        "runtime_seconds": round(runtime, 2),
        "memory_context_chars": result["avg_context_len"],
        "llm_calls": usage["calls"],
        "llm_input_tokens": usage["input_tokens"],
        "llm_output_tokens": usage["output_tokens"],
        "llm_total_tokens": usage["total_tokens"],
    }

    out_path = (
        Path(args.output_dir)
        / "Symptom2Disease"
        / args.name
        / "qwen3-8b"
        / "test.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        f"Done {args.name}: acc={result['accuracy']:.1%} "
        f"({result['correct']}/{result['total']}) "
        f"ctx={result['avg_context_len']} time={runtime:.1f}s",
        flush=True,
    )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
