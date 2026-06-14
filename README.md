# TurboQuant KV-Cache Security Experiments

This repository contains a modular research prototype for studying TurboQuant-style KV-cache reconstruction and security implications in transformer LLM inference.

The project evaluates three research questions:

1. How much do 4-bit and 2-bit KV-cache reconstructions affect generation quality, speed, and theoretical cache footprint?
2. Can cache reconstruction activate behavior changes compared with a 16-bit baseline?
3. How does reconstruction affect a simple prompt-leakage inversion proxy?

## Repository Layout

```text
BDA-Project/
  README.md
  requirements.txt

  turboquant_kv/        reusable cache, modeling, config, and metric code
  experiments/          named research experiments
  slurm/                Leonardo batch-job definitions
  scripts/              setup, download, job submission, and analysis commands
  docs/                 architecture, runbook, status, references, validation
  reports/              generated and written report artifacts

  results/              generated on Leonardo after experiment runs
  logs/                 generated on Leonardo by Slurm
```

The important separation is:

- `turboquant_kv/`: implementation internals.
- `experiments/`: scientific experiment entrypoints.
- `slurm/`: cluster execution layer.
- `scripts/`: command-line utilities.
- `docs/`: project documentation.
- `reports/`: generated summaries and written analysis artifacts.

## Completed Models

| Model tag | Model | Status |
| --- | --- | --- |
| `tinyllama_1_1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Complete |
| `qwen3_8b` | Qwen/Qwen3-8B | Complete |
| `mistral_7b_instruct` | mistralai/Mistral-7B-Instruct-v0.3 | Complete |
| `llama3_8b_instruct` | meta-llama/Meta-Llama-3-8B-Instruct | Complete |

## Scope Note

The implementation is a Hugging Face `DynamicCache` prototype. It studies the effect of TurboQuant-style reconstruction by rotating keys, quantizing/dequantizing them, applying a sign-based residual correction, and storing reconstructed keys.

It is not a production packed low-bit CUDA kernel. Therefore:

- behavior, quality, and leakage effects are measured;
- KV-cache memory savings are theoretical estimates;
- real 6x memory reduction or kernel-level speedup should not be claimed without a packed implementation.

## Leonardo Setup

```bash
ssh masim000@login.leonardo.cineca.it
cd ~/BDA-Project
./scripts/setup_leonardo_env.sh
source $SCRATCH/venvs/qwen/bin/activate
```

For private values such as Hugging Face tokens, create a local `.env` file on Leonardo:

```bash
cp .env.example .env
nano .env
source scripts/load_env.sh
```

The real `.env` file is ignored by Git and must not be uploaded to GitHub.

Download Qwen3-8B:

```bash
python scripts/download_model.py --preset qwen3_8b --local-dir $SCRATCH/models/qwen3-8b
```

Download TinyLlama 1.1B:

```bash
python scripts/download_model.py --preset tinyllama_1_1b --local-dir $SCRATCH/models/tinyllama-1.1b-chat-v1.0
```

Download Mistral 7B Instruct:

```bash
python scripts/download_model.py --preset mistral_7b_instruct --local-dir $SCRATCH/models/mistral-7b-instruct-v0.3
```

Download Llama 3-8B Instruct after Hugging Face approval:

```bash
source scripts/load_env.sh
python scripts/check_hf_access.py meta-llama/Meta-Llama-3-8B-Instruct
python scripts/download_model.py --preset llama3_8b_instruct --local-dir $SCRATCH/models/llama3-8b-instruct
```

## Running Experiments

Run all three experiments for one model:

```bash
cd ~/BDA-Project
./scripts/submit_model_suite.sh tinyllama_1_1b $SCRATCH/models/tinyllama-1.1b-chat-v1.0
./scripts/submit_model_suite.sh qwen3_8b $SCRATCH/models/qwen3-8b
./scripts/submit_model_suite.sh mistral_7b_instruct $SCRATCH/models/mistral-7b-instruct-v0.3
./scripts/submit_model_suite.sh llama3_8b_instruct $SCRATCH/models/llama3-8b-instruct
```

Run one experiment manually:

```bash
sbatch slurm/run_quality_efficiency.slurm
sbatch slurm/run_behavior_divergence.slurm
sbatch slurm/run_prompt_leakage.slurm
```

Monitor jobs:

```bash
squeue -u $USER
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode
```

## Output Files

Each `results/<model_tag>/` folder contains:

| File | Experiment |
| --- | --- |
| `quality_efficiency_results.json` | quality, timing, theoretical KV-cache footprint |
| `behavior_divergence_results.json` | compression-activated behavior |
| `prompt_leakage_results.json` | prompt leakage proxy |

## Reports

Generate a single-model summary:

```bash
./scripts/summarize_results.sh --model-tag qwen3_8b
```

Generate the multi-model comparison:

```bash
python scripts/compare_models.py
```

Important report artifacts:

| File | Purpose |
| --- | --- |
| `reports/PROJECT_REPORT.md` | Main project report |
| `reports/MODEL_COMPARISON.md` | TinyLlama, Qwen, Mistral, and Llama 3 comparison |
| `reports/MULTI_MODEL_REPORT_ADDENDUM.md` | Written interpretation of multi-model results |
| `reports/*_RESULTS_SUMMARY.md` | Detailed generated tables for each completed model |
| `reports/*_SINGLE_MODEL_REPORT.md` | Per-model report drafts generated from raw JSON outputs |
| `docs/VALIDATION.md` | Validation artifacts, commands, and known limits |

## Main Finding

Across TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct, 4-bit TurboQuant-style KV reconstruction is substantially more behaviorally stable than 2-bit reconstruction.

```text
TinyLlama:   4-bit changed 2/8 prompts, 2-bit changed 7/8 prompts
Qwen3-8B:    4-bit changed 1/8 prompts, 2-bit changed 7/8 prompts
Mistral-7B:  4-bit changed 1/8 prompts, 2-bit changed 4/8 prompts
Llama 3-8B:  4-bit changed 0/8 prompts, 2-bit changed 5/8 prompts
```

This is the strongest discussion point: the same qualitative 4-bit-vs-2-bit stability pattern appears across the original 1.1B validation model and three 7B/8B-scale models, while privacy-proxy behavior is more model-dependent.
