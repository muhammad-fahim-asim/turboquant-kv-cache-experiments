# Project Status

Last updated: 2026-06-14

## Current State

This project is a modular research codebase for TurboQuant-style KV-cache compression and security analysis, with named experiment modules, shared implementation code, and named Leonardo Slurm entrypoints.

## Project Requirements Covered

- Quality and efficiency analysis of TurboQuant-style KV-cache reconstruction.
- Compression-activated behavior-divergence analysis.
- Prompt-leakage analysis using a nearest-embedding inversion proxy.
- Experiments on realistic 7B/8B-scale models rather than only toy models.

## Completed Models

| Model tag | Model | Status |
| --- | --- | --- |
| `tinyllama_1_1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Complete |
| `qwen3_8b` | Qwen/Qwen3-8B | Complete |
| `mistral_7b_instruct` | mistralai/Mistral-7B-Instruct-v0.3 | Complete |
| `llama3_8b_instruct` | meta-llama/Meta-Llama-3-8B-Instruct | Complete |

## Leonardo Evidence

- Leonardo SSH/VS Code access works for user `masim000`.
- The project lives independently under:

```bash
/leonardo/home/userexternal/masim000/BDA-Project
```

- Qwen3-8B is available under:

```bash
$SCRATCH/models/qwen3-8b
```

- Mistral 7B Instruct is available under:

```bash
$SCRATCH/models/mistral-7b-instruct-v0.3
```

- The Python environment is available under:

```bash
$SCRATCH/venvs/qwen
```

## Current Architecture

```text
turboquant_kv/               shared cache, config, modeling, and metrics code
experiments/                 named experiment modules
slurm/                       Leonardo batch-job launchers
scripts/                     setup, download, submission, and analysis utilities
docs/                        architecture, run documentation, references, validation
reports/                     generated and written report artifacts
results/<model_tag>/         model-specific experiment outputs
```

Primary experiment entrypoints:

```bash
python -m experiments.quality_efficiency
python -m experiments.behavior_divergence
python -m experiments.prompt_leakage
```

Primary Slurm entrypoints:

```bash
sbatch slurm/run_quality_efficiency.slurm
sbatch slurm/run_behavior_divergence.slurm
sbatch slurm/run_prompt_leakage.slurm
```

## Result Files

Each model folder uses descriptive result names:

```text
quality_efficiency_results.json
behavior_divergence_results.json
prompt_leakage_results.json
```
