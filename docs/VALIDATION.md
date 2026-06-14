# Validation

This document records the concrete artifacts used to verify the current experiment pipeline.

## Completed Model Runs

The following model result directories are expected after the completed Leonardo runs:

```text
results/tinyllama_1_1b/
results/qwen3_8b/
results/mistral_7b_instruct/
results/llama3_8b_instruct/
```

Each completed model directory should contain:

```text
quality_efficiency_results.json
behavior_divergence_results.json
prompt_leakage_results.json
```

## Execution Evidence

Leonardo Slurm runs are considered successful when each experiment job reports:

```text
State=COMPLETED
ExitCode=0:0
```

The latest verified completed suites included:

- TinyLlama 1.1B quality/efficiency, behavior divergence, and prompt leakage.
- Qwen3-8B quality/efficiency, behavior divergence, and prompt leakage.
- Mistral 7B Instruct quality/efficiency, behavior divergence, and prompt leakage.
- Llama 3-8B Instruct quality/efficiency, behavior divergence, and prompt leakage.

## Generated Reports

Human-readable outputs are stored under:

```text
reports/
```

Expected report artifacts:

```text
reports/PROJECT_REPORT.md
reports/MODEL_COMPARISON.md
reports/MULTI_MODEL_REPORT_ADDENDUM.md
reports/TINYLLAMA_1_1B_RESULTS_SUMMARY.md
reports/QWEN3_8B_RESULTS_SUMMARY.md
reports/MISTRAL_7B_RESULTS_SUMMARY.md
reports/LLAMA3_8B_RESULTS_SUMMARY.md
reports/TINYLLAMA_1_1B_SINGLE_MODEL_REPORT.md
reports/QWEN3_8B_SINGLE_MODEL_REPORT.md
reports/MISTRAL_7B_SINGLE_MODEL_REPORT.md
reports/LLAMA3_8B_SINGLE_MODEL_REPORT.md
```

## Verification Commands

From the Leonardo project root:

```bash
cd ~/BDA-Project
module load python/3.11.7
source $SCRATCH/venvs/qwen/bin/activate

python -m compileall turboquant_kv experiments scripts
find results -maxdepth 2 -type f | sort
python scripts/compare_models.py
```

To inspect Slurm completion:

```bash
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode
```

## Known Scope Limits

- The implementation is a Hugging Face `DynamicCache` prototype, not a packed low-bit CUDA kernel.
- KV-cache memory savings are theoretical estimates in this prototype.
- The prompt suites are small feasibility suites rather than full public benchmarks.
- The behavior-divergence experiment measures compression-triggered output changes; it does not train a dormant backdoor model.
- The prompt-leakage experiment uses a nearest-embedding inversion proxy; stronger learned attacks remain future work.
