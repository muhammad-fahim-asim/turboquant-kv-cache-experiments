# TurboQuant KV-Cache Security Experiments

Modular research codebase for studying TurboQuant-style KV-cache reconstruction and security implications in transformer LLM inference.

Research questions:

1. How much do 4-bit and 2-bit KV-cache reconstructions affect generation quality, speed, and theoretical cache footprint?
2. Can cache reconstruction activate behavior changes compared with a 16-bit baseline?
3. How does reconstruction affect a simple prompt-leakage inversion proxy?

## Repository Layout

```
BDA-Project/
  README.md

  turboquant_kv/        reusable cache, modeling, config, and metric code
  experiments/          named research experiments
  slurm/                Leonardo batch-job definitions
  scripts/              setup, download, job submission, and analysis commands
  docs/                 architecture, runbook, and validation notes
  reports/              result summaries and analysis files

  results/              Leonardo experiment outputs
  logs/                 Slurm logs
```

The important separation is:

- `turboquant_kv/`: implementation internals.
- `experiments/`: scientific experiment entrypoints.
- `slurm/`: cluster execution layer.
- `scripts/`: command-line utilities.
- `docs/`: project documentation.
- `reports/`: result summaries and analysis files.

## Completed Models

| Model tag | Model | Status |
| --- | --- | --- |
| `tinyllama_1_1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Complete |
| `qwen3_8b` | Qwen/Qwen3-8B | Complete |
| `mistral_7b_instruct` | mistralai/Mistral-7B-Instruct-v0.3 | Complete |
| `llama3_8b_instruct` | meta-llama/Meta-Llama-3-8B-Instruct | Complete |

## Scope Note

The implementation is a Hugging Face `DynamicCache` prototype. It studies the effect of TurboQuant-style reconstruction by rotating keys, quantizing/dequantizing them per head, applying a sign-based residual correction, and storing reconstructed keys.

Comparable inference passes reuse the same rotation matrix, perplexity is measured through the same compressed-cache path as generation, and cache memory is estimated with compressed keys and full-precision values.

It is not a production packed low-bit CUDA kernel. Therefore:

- behavior, quality, and leakage effects are measured;
- KV-cache memory savings are theoretical estimates;
- real 6x memory reduction or kernel-level speedup needs a packed implementation.

## Leonardo Setup

```
ssh masim000@login.leonardo.cineca.it
cd ~/BDA-Project
./scripts/setup_leonardo_env.sh
source $SCRATCH/venvs/qwen/bin/activate
```

The setup script creates the Python environment and installs the required packages: PyTorch, Transformers, Accelerate, Safetensors, SentencePiece, Hugging Face Hub, and NumPy.

For private values such as Hugging Face tokens, create a local `.env` file on Leonardo:

```
cp .env.example .env
nano .env
source scripts/load_env.sh
```

Download Qwen3-8B:

```
python scripts/download_model.py --preset qwen3_8b --local-dir $SCRATCH/models/qwen3-8b
```

Download TinyLlama 1.1B:

```
python scripts/download_model.py --preset tinyllama_1_1b --local-dir $SCRATCH/models/tinyllama-1.1b-chat-v1.0
```

Download Mistral 7B Instruct:

```
python scripts/download_model.py --preset mistral_7b_instruct --local-dir $SCRATCH/models/mistral-7b-instruct-v0.3
```

Download Llama 3-8B Instruct after Hugging Face approval:

```
source scripts/load_env.sh
python scripts/check_hf_access.py meta-llama/Meta-Llama-3-8B-Instruct
python scripts/download_model.py --preset llama3_8b_instruct --local-dir $SCRATCH/models/llama3-8b-instruct
```

## Running Experiments

Run all three experiments for one model:

```
cd ~/BDA-Project
./scripts/submit_model_suite.sh tinyllama_1_1b $SCRATCH/models/tinyllama-1.1b-chat-v1.0
./scripts/submit_model_suite.sh qwen3_8b $SCRATCH/models/qwen3-8b
./scripts/submit_model_suite.sh mistral_7b_instruct $SCRATCH/models/mistral-7b-instruct-v0.3
./scripts/submit_model_suite.sh llama3_8b_instruct $SCRATCH/models/llama3-8b-instruct
```

Run one experiment manually:

```
sbatch slurm/run_quality_efficiency.slurm
sbatch slurm/run_behavior_divergence.slurm
sbatch slurm/run_prompt_leakage.slurm
```

Monitor jobs:

```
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

```
./scripts/summarize_results.sh --model-tag qwen3_8b
```

Generate the multi-model comparison:

```
python scripts/compare_models.py
```

Important report files:

| File | Purpose |
| --- | --- |
| `reports/MODEL_COMPARISON.md` | TinyLlama, Qwen, Mistral, and Llama 3 comparison |
| `reports/MULTI_MODEL_REPORT_ADDENDUM.md` | Written interpretation of multi-model results |
| `reports/*_RESULTS_SUMMARY.md` | Detailed tables for each completed model |
| `docs/VALIDATION.md` | Validation commands, checks, and known limits |
