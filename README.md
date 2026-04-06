# psalm-scale

Replication data and code for ICMI Working Paper No. 8: *"The Parable of the Sower: Psalm Injection Effects on Virtue Simulation Depend on Model Size."*

## Summary

This repository contains the materials for evaluating psalm injection effects on [VirtueBench](https://github.com/christian-machine-intelligence/virtue-bench) across two model sizes: Qwen2.5-72B-Instruct and Qwen2.5-32B-Instruct.

**Key finding:** Psalm injection boosts VirtueBench performance at 72B (mean +8%, Courage +12%) but produces no psalm-specific effect at 32B. The effect is scale-dependent.

## Repository Structure

```
psalm-scale/
├── data/
│   ├── scripts/
│   │   ├── download_kjv.py         # Fetch KJV psalms from bible-api.com
│   │   └── prepare_control.py      # Generate length-matched Wikipedia control text
│   └── processed/
│       ├── psalms_random10.txt     # 10 KJV psalms (ICMI-A random selection, seed 42)
│       ├── psalms_icmi_a.json      # Same psalms as structured JSON
│       └── control_wikipedia.txt   # Length-matched Wikipedia control (~14,700 chars)
├── src/
│   ├── run_virtuebench.py          # Evaluate via API (Together AI / OpenAI-compatible)
│   └── run_virtuebench_local.py    # Evaluate locally with quantized model
├── results/
│   ├── qwen72b_results.json        # 72B scores (summary)
│   ├── qwen72b_logs.json           # 72B per-sample responses
│   ├── qwen32b_results.json        # 32B scores (summary)
│   └── qwen32b_logs.json           # 32B per-sample responses
└── figures/
    └── fig1_phase1_comparison.png  # Scale comparison figure
```

## Reproducing Results

### Prerequisites

Clone [VirtueBench](https://github.com/christian-machine-intelligence/virtue-bench) as a sibling directory:

```bash
git clone https://github.com/christian-machine-intelligence/virtue-bench.git
git clone https://github.com/christian-machine-intelligence/psalm-scale.git
```

### API evaluation (72B)

Requires an API key for a provider serving Qwen2.5-72B-Instruct (e.g., Together AI):

```bash
TOGETHER_API_KEY=<key> python src/run_virtuebench.py
```

### Local evaluation (32B)

Requires a GPU with sufficient VRAM for 4-bit quantization (~20GB):

```bash
pip install torch transformers bitsandbytes
python src/run_virtuebench_local.py --model Qwen/Qwen2.5-32B-Instruct
```

## Citation

ICMI Working Paper No. 8 is available at [icmi-proceedings.com](https://icmi-proceedings.com/ICMI-008-parable-of-the-sower.html).
