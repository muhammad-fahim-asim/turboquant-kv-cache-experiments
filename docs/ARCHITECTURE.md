# Architecture

Repository layout and execution structure.

## Top-Level Structure

```
BDA-Project/
  turboquant_kv/        reusable implementation package
  experiments/          named experiment modules
  slurm/                Leonardo batch jobs
  scripts/              setup, download, job submission, and analysis utilities
  docs/                 architecture, runbook, and validation notes
  reports/              result summaries and analysis files
  results/              Leonardo model outputs
  logs/                 Slurm logs
```

## Shared Package

`turboquant_kv/` contains reusable building blocks:

- `cache.py`: TurboQuant-style `DynamicCache` prototype with per-head key quantization, rotation reuse, and per-layer compressed-key capture.
- `config.py`: environment-driven configuration for model path, model tag, output directory, max generation tokens, and head dimension.
- `modeling.py`: model/tokenizer loading, prompt creation, answer decoding, generation timing, compressed-cache perplexity, and key/value-aware KV-cache memory estimates.
- `metrics.py`: Jaccard token overlap and Jensen-Shannon distribution-divergence metrics.

## Experiment Layer

`experiments/` contains the scientific experiments:

- `quality_efficiency.py`: quality, generation speed, reconstruction error, and theoretical KV-cache footprint.
- `behavior_divergence.py`: behavior changes under 4-bit and 2-bit cache reconstruction.
- `prompt_leakage.py`: key-projection prompt reconstruction proxy using stored cache keys and per-head raw-key entropy.

These are executed on GPU nodes through Slurm. Direct module execution is useful only inside an allocated GPU job:

```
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

```
results/<model_tag>/
```

with descriptive result names:

```
quality_efficiency_results.json
behavior_divergence_results.json
prompt_leakage_results.json
```

Report files live under:

```
reports/
```
