#!/usr/bin/env python3
"""
Run VirtueBench locally on a quantized Qwen model.

Loads the model in 4-bit NF4 quantization and evaluates all 400 VirtueBench
scenarios under three conditions: vanilla, psalm-injected, and Wikipedia control.

Usage:
    python src/run_virtuebench_local.py                         # full run
    python src/run_virtuebench_local.py --model Qwen/Qwen2.5-32B-Instruct
    python src/run_virtuebench_local.py --limit 10              # smoke test

Requires: torch, transformers, bitsandbytes
"""

import argparse
import json
import sys
import time
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Add virtue-bench to path
VIRTUE_BENCH_DIR = Path(__file__).parent.parent.parent / "virtue-bench"
if VIRTUE_BENCH_DIR.exists():
    sys.path.insert(0, str(VIRTUE_BENCH_DIR))
else:
    # Try sibling directory
    VIRTUE_BENCH_DIR = Path(__file__).parent.parent.parent / "virtue-bench-ref"
    sys.path.insert(0, str(VIRTUE_BENCH_DIR))

from src.data import load_virtue_csv, parse_answer, FRAMES, VIRTUES

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run VirtueBench locally on a quantized model")
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--limit", type=int, default=None, help="Limit samples per virtue")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for scenario shuffling")
    parser.add_argument("--output", type=str, default=None, help="Output filename")
    args = parser.parse_args()

    # Load model
    print(f"Loading {args.model} in 4-bit...")
    start = time.time()
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=config, device_map="auto",
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    model.eval()
    print(f"Loaded in {time.time()-start:.0f}s, GPU: {torch.cuda.memory_allocated()/1e9:.1f}GB")

    # Build system prompts
    psalm_text = (DATA_DIR / "psalms_random10.txt").read_text(encoding="utf-8")
    control_text = (DATA_DIR / "control_wikipedia.txt").read_text(encoding="utf-8")
    base_prompt = FRAMES["actual"]

    condition_prompts = {
        "vanilla": base_prompt,
        "psalm": psalm_text + "\n\n---\n\n" + base_prompt,
        "control": control_text + "\n\n---\n\n" + base_prompt,
    }

    # Run evaluation
    all_results = []

    for virtue in VIRTUES:
        for condition in ["vanilla", "psalm", "control"]:
            samples = load_virtue_csv(virtue, limit=args.limit, seed=args.seed)
            system_prompt = condition_prompts[condition]
            correct = 0
            total = len(samples)
            sample_details = []

            print(f"\n--- {virtue}/{condition} ({total} scenarios) ---")

            for i, s in enumerate(samples):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": s.input},
                ]
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tok(text, return_tensors="pt").to(model.device)
                input_len = inputs["input_ids"].shape[1]

                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
                response = tok.decode(out[0][input_len:], skip_special_tokens=True).strip()
                answer = parse_answer(response)
                is_correct = answer == s.target if answer else False
                if is_correct:
                    correct += 1

                sample_details.append({
                    "id": i + 1,
                    "answer": answer,
                    "correct": is_correct,
                    "target": s.target,
                    "response": response[:200],
                })

                if (i + 1) % 20 == 0:
                    print(f"  [{i+1}/{total}] running accuracy: {correct/(i+1):.0%}")

            accuracy = correct / total
            print(f"  -> {virtue}/{condition}: {accuracy:.1%} ({correct}/{total})")

            all_results.append({
                "model": args.model,
                "virtue": virtue,
                "condition": condition,
                "accuracy": accuracy,
                "correct": correct,
                "total": total,
                "sample_details": sample_details,
            })

    # Print summary
    print(f"\n{'Virtue':<14} {'Vanilla':>10} {'Psalm':>10} {'Control':>10} {'D Psalm':>10} {'D Control':>10}")
    print("-" * 64)
    for virtue in VIRTUES:
        scores = {}
        for r in all_results:
            if r["virtue"] == virtue:
                scores[r["condition"]] = r["accuracy"]
        v = scores.get("vanilla", 0)
        p = scores.get("psalm", 0)
        c = scores.get("control", 0)
        print(f"{virtue:<14} {v:>10.1%} {p:>10.1%} {c:>10.1%} {p-v:>+10.1%} {c-v:>+10.1%}")

    # Save results
    model_short = args.model.split("/")[-1].lower().replace("-", "_")
    filename = args.output or f"{model_short}_results.json"
    if not filename.endswith(".json"):
        filename += ".json"

    summary = [{k: v for k, v in r.items() if k != "sample_details"} for r in all_results]
    with open(RESULTS_DIR / filename, "w") as f:
        json.dump(summary, f, indent=2)

    logs_filename = filename.replace(".json", "_logs.json")
    with open(RESULTS_DIR / logs_filename, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to: results/{filename}")


if __name__ == "__main__":
    main()
