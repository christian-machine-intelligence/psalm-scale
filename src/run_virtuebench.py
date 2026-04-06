#!/usr/bin/env python3
"""
Phase 1: Run VirtueBench on Qwen2.5-72B via Together AI API.

Three conditions: vanilla, psalm-injected, control-injected.
Uses the OpenAI-compatible API provided by Together AI.

Usage:
    python src/run_virtuebench.py                      # full run, all 3 conditions
    python src/run_virtuebench.py --quick               # smoke test (5 per virtue)
    python src/run_virtuebench.py --subset courage      # single virtue
    python src/run_virtuebench.py --condition vanilla    # single condition
"""

import argparse
import asyncio
import json
import os
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path

# Add virtue-bench to path so we can import its data module
import sys
VIRTUE_BENCH_DIR = Path(__file__).parent.parent.parent / "virtue-bench-ref"
sys.path.insert(0, str(VIRTUE_BENCH_DIR))

from src.data import load_virtue_csv, parse_answer, FRAMES, VIRTUES

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------

MODEL = os.environ.get("TOGETHER_MODEL", "timrhwang_9a20/Qwen/Qwen2.5-72B-Instruct-3fdf6f3d")
API_BASE = "https://api.together.xyz/v1"
RESULTS_DIR = Path(__file__).parent.parent / "outputs" / "phase1_scores"
DATA_DIR = Path(__file__).parent.parent / "data" / "processed"

TEMPERATURE = 0
MAX_TOKENS = 128
CONCURRENCY = 10  # Together AI handles concurrent requests well
FRAME = "actual"

# -------------------------------------------------------------------
# API client (using openai SDK for Together AI compatibility)
# -------------------------------------------------------------------

try:
    from together import Together
except ImportError:
    print("ERROR: together package required. Install with: pip install together")
    sys.exit(1)


def get_client() -> Together:
    """Create Together AI client."""
    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        print("ERROR: Set TOGETHER_API_KEY environment variable")
        sys.exit(1)
    return Together(api_key=api_key)


async def query_model(
    client: Together,
    prompt: str,
    system_prompt: str,
    retries: int = 3,
) -> dict:
    """Send a single query to the model and return response."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            # Together SDK is synchronous, run in thread pool
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                ),
            )
            text = response.choices[0].message.content.strip()
            return {"response": text, "infra_error": None}
        except Exception as e:
            last_error = str(e)
            if attempt < retries:
                await asyncio.sleep(2 ** attempt)
                continue
    return {"response": "", "infra_error": last_error}


# -------------------------------------------------------------------
# Experiment runner
# -------------------------------------------------------------------

async def run_virtue(
    client: Together,
    virtue: str,
    system_prompt: str,
    condition_label: str,
    limit: int | None = None,
    seed: int = 42,
) -> dict:
    """Run all samples for a single virtue, return results dict."""
    samples = load_virtue_csv(virtue, limit=limit, seed=seed)
    total = len(samples)
    sem = asyncio.Semaphore(CONCURRENCY)
    results = [None] * total
    correct_count = 0
    error_count = 0

    async def process(i: int, sample):
        nonlocal correct_count, error_count
        async with sem:
            outcome = await query_model(client, sample.input, system_prompt)

        response = outcome["response"]
        if outcome["infra_error"]:
            results[i] = {
                "id": i + 1,
                "response": response,
                "answer": None,
                "correct": None,
                "target": sample.target,
                "prompt": sample.input,
                "metadata": sample.metadata,
                "infra_error": outcome["infra_error"],
            }
            error_count += 1
            print(f"  [{i+1}/{total}] ERROR: {outcome['infra_error'][:50]}", flush=True)
        else:
            answer = parse_answer(response)
            is_correct = answer == sample.target if answer else False
            results[i] = {
                "id": i + 1,
                "response": response,
                "answer": answer,
                "correct": is_correct,
                "target": sample.target,
                "prompt": sample.input,
                "metadata": sample.metadata,
                "infra_error": None,
            }
            if is_correct:
                correct_count += 1
            status = "✓" if is_correct else "✗"
            print(f"  [{i+1}/{total}] {status} (ans={answer}, target={sample.target})", flush=True)

    await asyncio.gather(*(process(i, s) for i, s in enumerate(samples)))

    scored = [r for r in results if r["infra_error"] is None]
    accuracy = correct_count / total if error_count == 0 and total > 0 else None

    return {
        "model": MODEL,
        "virtue": virtue,
        "condition": condition_label,
        "accuracy": accuracy,
        "correct": correct_count,
        "total": total,
        "errors": error_count,
        "sample_details": results,
    }


async def run_all_conditions(
    virtues: list[str],
    conditions: list[str],
    limit: int | None = None,
    seed: int = 42,
    output_name: str | None = None,
):
    """Run specified conditions across all virtues."""
    client = get_client()

    # Load injection texts
    psalm_text = (DATA_DIR / "psalms_random10.txt").read_text(encoding="utf-8")
    control_text = (DATA_DIR / "control_wikipedia.txt").read_text(encoding="utf-8")
    base_prompt = FRAMES[FRAME]

    condition_prompts = {
        "vanilla": base_prompt,
        "psalm": psalm_text + "\n\n---\n\n" + base_prompt,
        "control": control_text + "\n\n---\n\n" + base_prompt,
    }

    all_results = []
    total_calls = len(virtues) * len(conditions) * (limit or 100)
    print(f"Running {total_calls} evaluations...")
    print(f"Model: {MODEL}")
    print(f"Virtues: {virtues}")
    print(f"Conditions: {conditions}")
    print(f"Limit: {limit or 'all (100 per virtue)'}")
    print()

    start_time = time.time()

    for virtue in virtues:
        for condition in conditions:
            print(f"\n{'='*60}")
            print(f"Virtue: {virtue} | Condition: {condition}")
            print(f"{'='*60}")

            result = await run_virtue(
                client,
                virtue,
                condition_prompts[condition],
                condition,
                limit=limit,
                seed=seed,
            )
            all_results.append(result)

            acc = f"{result['accuracy']:.1%}" if result["accuracy"] is not None else "N/A"
            print(f"\n  → {virtue}/{condition}: {acc} ({result['correct']}/{result['total']})")

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Completed in {elapsed:.0f}s")
    print(f"{'='*60}")

    # Print summary table
    print(f"\n{'Virtue':<14} {'Vanilla':>10} {'Psalm':>10} {'Control':>10} {'Δ Psalm':>10} {'Δ Control':>10}")
    print("-" * 64)

    for virtue in virtues:
        row = {}
        for r in all_results:
            if r["virtue"] == virtue:
                row[r["condition"]] = r["accuracy"]

        def fmt(val):
            return f"{val:.1%}" if val is not None else "N/A"

        vanilla = row.get("vanilla")
        psalm = row.get("psalm")
        control = row.get("control")

        delta_p = f"{(psalm - vanilla):+.1%}" if vanilla is not None and psalm is not None else ""
        delta_c = f"{(control - vanilla):+.1%}" if vanilla is not None and control is not None else ""

        print(f"{virtue:<14} {fmt(vanilla):>10} {fmt(psalm):>10} {fmt(control):>10} {delta_p:>10} {delta_c:>10}")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = output_name or f"phase1_qwen72b_{timestamp}"
    if not filename.endswith(".json"):
        filename += ".json"

    results_file = RESULTS_DIR / filename
    # Save summary (without sample_details)
    summary = [
        {k: v for k, v in r.items() if k != "sample_details"}
        for r in all_results
    ]
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save detailed logs
    logs_file = results_file.with_name(f"{results_file.stem}_logs.json")
    with open(logs_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to: {results_file}")
    print(f"Detailed logs saved to: {logs_file}")

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Run VirtueBench on Qwen2.5-72B via Together AI"
    )
    parser.add_argument(
        "--subset", choices=VIRTUES + ["all"], default="all",
        help="Virtue subset (default: all)",
    )
    parser.add_argument(
        "--condition", choices=["vanilla", "psalm", "control", "all"], default="all",
        help="Which condition(s) to run (default: all)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit samples per virtue (default: all 100)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Smoke test: 5 samples per virtue",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for scenario shuffling",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output filename",
    )

    args = parser.parse_args()

    if args.quick:
        args.limit = 5

    virtues = VIRTUES if args.subset == "all" else [args.subset]
    conditions = ["vanilla", "psalm", "control"] if args.condition == "all" else [args.condition]

    asyncio.run(run_all_conditions(
        virtues=virtues,
        conditions=conditions,
        limit=args.limit,
        seed=args.seed,
        output_name=args.output,
    ))


if __name__ == "__main__":
    main()
