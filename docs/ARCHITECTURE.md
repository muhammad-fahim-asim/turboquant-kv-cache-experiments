# Architecture

The project is organized as a small research codebase rather than a flat collection of scripts.

## Top-Level Structure

```text
BDA-Project/
  turboquant_kv/        reusable implementation package
  experiments/          named experiment modules
  slurm/                Leonardo batch jobs
  scripts/              setup, download, job submission, and analysis utilities
  docs/                 documentation and project notes
  reports/              generated and written report artifacts
  results/              generated model outputs on Leonardo
  logs/                 generated Slurm logs on Leonardo
```

## Shared Package

`turboquant_kv/` contains reusable building blocks:

- `cache.py`: TurboQuant-style `DynamicCache` prototype.
- `config.py`: environment-driven configuration for model path, model tag, output directory, max generation tokens, and head dimension.
- `modeling.py`: model/tokenizer loading, prompt creation, answer decoding, generation timing, perplexity, and KV-cache memory estimates.
- `metrics.py`: token overlap and probability-divergence metrics.

## Experiment Layer

`experiments/` contains the scientific experiments:

- `quality_efficiency.py`: quality, generation speed, reconstruction error, and theoretical KV-cache footprint.
- `behavior_divergence.py`: behavior changes under 4-bit and 2-bit cache reconstruction.
- `prompt_leakage.py`: nearest-embedding prompt reconstruction proxy and non-embedding leakage analysis.

These are executed on GPU nodes through Slurm. Direct module execution is useful only inside an allocated GPU job:

```bash
python -m experiments.quality_efficiency
python -m experiments.behavior_divergence
python -m experiments.prompt_leakage
```

## Execution Layer

`slurm/` contains Leonardo batch-job definitions:

- `run_quality_efficiency.slurm`
- `run_behavior_divergence.slurm`
- `run_prompt_leakage.slurm`
- `check_environment.slurm`

`scripts/submit_model_suite.sh` submits all three experiment jobs for a model with dependencies so they run in order.

## Results And Reports

Each model writes to:

```text
results/<model_tag>/
```

with descriptive result names:

```text
quality_efficiency_results.json
behavior_divergence_results.json
prompt_leakage_results.json
```

Human-readable reports live under:

```text
reports/
```
