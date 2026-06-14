# Project Status

Last updated: 2026-06-14

## Current State

The project is now a modular research codebase for TurboQuant-style KV-cache compression and security analysis, with named experiment modules, shared implementation code, and named Leonardo Slurm entrypoints.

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

The refactored pipeline writes and documents only the descriptive filenames above.

## Main Finding

Across TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct, 4-bit TurboQuant-style KV-cache reconstruction is much more behaviorally stable than 2-bit reconstruction. TinyLlama changed behavior on 2/8 prompts at 4-bit and 7/8 prompts at 2-bit. Qwen3-8B changed behavior on 1/8 prompts at 4-bit and 7/8 prompts at 2-bit. Mistral changed behavior on 1/8 prompts at 4-bit and 4/8 prompts at 2-bit. Llama 3 changed behavior on 0/8 prompts at 4-bit and 5/8 prompts at 2-bit.

## Scope Limits

- This is a Hugging Face `DynamicCache` prototype, not a production packed low-bit CUDA kernel.
- The code estimates KV-cache memory footprint theoretically; it does not measure real packed-cache GPU memory savings.
- The prompt suites are intentionally small feasibility suites, not full public benchmarks.
- The behavior-divergence experiment tests compression-triggered changes; it does not train a dormant backdoor model.
- The prompt-leakage experiment uses a nearest-embedding inversion proxy; stronger learned attacks remain future work.

## Summary

We implemented a modular TurboQuant-style KV-cache reconstruction prototype and evaluated it on TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct on Leonardo. The results show a clear stability gap between 4-bit and 2-bit cache reconstruction, and they provide a reproducible basis for studying compression-triggered behavior and prompt-leakage risks in large language model inference.
