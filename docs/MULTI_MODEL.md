# Multi-Model Extension

The completed project evaluates the same three experiments on TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct. This keeps the original small-model validation while adding the 7B/8B-scale evidence requested by the tutor.

## Completed Models

| Tag | Hugging Face repo | Notes |
| --- | --- | --- |
| `tinyllama_1_1b` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Original 1.1B validation model. |
| `qwen3_8b` | `Qwen/Qwen3-8B` | Main 8B open-weight model. |
| `mistral_7b_instruct` | `mistralai/Mistral-7B-Instruct-v0.3` | Independent 7B comparison model. |
| `llama3_8b_instruct` | `meta-llama/Meta-Llama-3-8B-Instruct` | Gated 8B model; requires Meta license approval and an HF token. |

## Download TinyLlama 1.1B

```bash
cd ~/BDA-Project
source $SCRATCH/venvs/qwen/bin/activate
python scripts/download_model.py \
  --preset tinyllama_1_1b \
  --local-dir $SCRATCH/models/tinyllama-1.1b-chat-v1.0
```

## Download Llama 3

First accept the Meta Llama license on Hugging Face for `meta-llama/Meta-Llama-3-8B-Instruct`.

Then on Leonardo:

```bash
cd ~/BDA-Project
source $SCRATCH/venvs/qwen/bin/activate
source scripts/load_env.sh
python scripts/download_model.py \
  --preset llama3_8b_instruct \
  --local-dir $SCRATCH/models/llama3-8b-instruct
```

If the account is not approved, Hugging Face will return an access/gated-model error. That is not a code problem.

## Download Mistral 7B Instruct

```bash
cd ~/BDA-Project
source $SCRATCH/venvs/qwen/bin/activate
python scripts/download_model.py \
  --preset mistral_7b_instruct \
  --local-dir $SCRATCH/models/mistral-7b-instruct-v0.3
```

## Run A Model Suite

Each model suite runs the three named experiments and writes to `results/<model_tag>/`.

```bash
cd ~/BDA-Project
./scripts/submit_model_suite.sh tinyllama_1_1b $SCRATCH/models/tinyllama-1.1b-chat-v1.0
./scripts/submit_model_suite.sh qwen3_8b $SCRATCH/models/qwen3-8b
./scripts/submit_model_suite.sh mistral_7b_instruct $SCRATCH/models/mistral-7b-instruct-v0.3
./scripts/submit_model_suite.sh llama3_8b_instruct $SCRATCH/models/llama3-8b-instruct
```

Check jobs:

```bash
squeue -u $USER
```

## Compare Models

After runs finish:

```bash
python scripts/compare_models.py
```

This creates:

```text
reports/MODEL_COMPARISON.md
```

Each model writes:

```text
results/<model_tag>/quality_efficiency_results.json
results/<model_tag>/behavior_divergence_results.json
results/<model_tag>/prompt_leakage_results.json
```

## What To Say In The Report

The strongest claim is:

> We validated the TurboQuant-style KV-cache security experiments on TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct. Across all four models, 4-bit reconstruction is much more stable than 2-bit reconstruction, while the prompt-leakage proxy remains model-dependent.
