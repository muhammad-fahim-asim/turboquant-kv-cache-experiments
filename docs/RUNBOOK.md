# Leonardo Runbook

This is the shortest reproducible path for running the project on Leonardo.

## 1. Connect

```bash
ssh masim000@login.leonardo.cineca.it
cd ~/BDA-Project
```

## 2. Activate Environment

```bash
module load python/3.11.7
module load cuda/12.2
source $SCRATCH/venvs/qwen/bin/activate
```

## 3. Load Private Environment

Create `.env` once on Leonardo:

```bash
cp .env.example .env
nano .env
```

Put the Hugging Face token there only if you need gated models:

```bash
HF_TOKEN=PASTE_YOUR_PRIVATE_TOKEN_HERE
```

Load it when needed:

```bash
source scripts/load_env.sh
```

## 4. Check Models

```bash
ls $SCRATCH/models/tinyllama-1.1b-chat-v1.0
ls $SCRATCH/models/qwen3-8b
ls $SCRATCH/models/mistral-7b-instruct-v0.3
ls $SCRATCH/models/llama3-8b-instruct
```

## 5. Submit Full Suites

```bash
./scripts/submit_model_suite.sh tinyllama_1_1b $SCRATCH/models/tinyllama-1.1b-chat-v1.0
./scripts/submit_model_suite.sh qwen3_8b $SCRATCH/models/qwen3-8b
./scripts/submit_model_suite.sh mistral_7b_instruct $SCRATCH/models/mistral-7b-instruct-v0.3
./scripts/submit_model_suite.sh llama3_8b_instruct $SCRATCH/models/llama3-8b-instruct
```

## 6. Monitor

```bash
squeue -u $USER
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,ExitCode
tail -f logs/<job-log-name>.out
```

## 7. Verify Results

```bash
find results -maxdepth 2 -type f | sort
python scripts/compare_models.py
```

Expected result files per model:

```text
quality_efficiency_results.json
behavior_divergence_results.json
prompt_leakage_results.json
```

## 8. Gated Llama 3 Access

Llama 3 is already integrated in the project, but downloading it on a new account requires Hugging Face gated-model approval.

```bash
source scripts/load_env.sh
python scripts/check_hf_access.py meta-llama/Meta-Llama-3-8B-Instruct
python scripts/download_model.py --preset llama3_8b_instruct --local-dir $SCRATCH/models/llama3-8b-instruct
./scripts/submit_model_suite.sh llama3_8b_instruct $SCRATCH/models/llama3-8b-instruct
```
