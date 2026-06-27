# Validation

Validation record for the current experiment workflow.

## Completed Model Runs

Model result directories after completed Leonardo runs:

```
results/tinyllama_1_1b/
results/qwen3_8b/
results/mistral_7b_instruct/
results/llama3_8b_instruct/
```

Each completed model directory contains:

```
quality_efficiency_results.json
behavior_divergence_results.json
prompt_leakage_results.json
```

## Execution Evidence

Leonardo Slurm runs are considered successful when each experiment job reports:

```
State=COMPLETED
ExitCode=0:0
```

The verified completed suites included:

- TinyLlama 1.1B quality/efficiency, behavior divergence, and prompt leakage.
- Qwen3-8B quality/efficiency, behavior divergence, and prompt leakage.
- Mistral 7B Instruct quality/efficiency, behavior divergence, and prompt leakage.
- Llama 3-8B Instruct quality/efficiency, behavior divergence, and prompt leakage.

## Reports

Report files are stored under:

```
reports/
```

Expected report files:

```
reports/MODEL_COMPARISON.md
reports/MULTI_MODEL_REPORT_ADDENDUM.md
reports/TINYLLAMA_1_1B_RESULTS_SUMMARY.md
reports/QWEN3_8B_RESULTS_SUMMARY.md
reports/MISTRAL_7B_RESULTS_SUMMARY.md
reports/LLAMA3_8B_RESULTS_SUMMARY.md
```

## Verification Commands

From the Leonardo project root:

```
cd ~/BDA-Project
module load python/3.11.7
source $SCRATCH/venvs/qwen/bin/activate

python -m compileall turboquant_kv experiments scripts
python -m unittest discover -s tests -v
find results -maxdepth 2 -type f | sort
python scripts/compare_models.py
```

The unit tests require the project ML dependencies. On a plain Python installation without Torch, they skip cleanly; inside the Leonardo virtual environment they should execute normally.

To inspect Slurm completion:

```
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode
```
