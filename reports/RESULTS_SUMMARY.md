# Results Summary Index

This file points to the generated result summaries for each completed model. The raw result JSON files are stored on Leonardo under `results/<model_tag>/`.

## Cross-Model Summary

| File | Purpose |
| --- | --- |
| `reports/MODEL_COMPARISON.md` | Main generated comparison across TinyLlama, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct. |
| `reports/PROJECT_REPORT.md` | Main written project report. |
| `reports/MULTI_MODEL_REPORT_ADDENDUM.md` | Short interpretation of the multi-model result. |

## Per-Model Detailed Summaries

| Model | Results summary | Single-model report |
| --- | --- | --- |
| TinyLlama 1.1B | `reports/TINYLLAMA_1_1B_RESULTS_SUMMARY.md` | `reports/TINYLLAMA_1_1B_SINGLE_MODEL_REPORT.md` |
| Qwen3-8B | `reports/QWEN3_8B_RESULTS_SUMMARY.md` | `reports/QWEN3_8B_SINGLE_MODEL_REPORT.md` |
| Mistral 7B Instruct | `reports/MISTRAL_7B_RESULTS_SUMMARY.md` | `reports/MISTRAL_7B_SINGLE_MODEL_REPORT.md` |
| Llama 3-8B Instruct | `reports/LLAMA3_8B_RESULTS_SUMMARY.md` | `reports/LLAMA3_8B_SINGLE_MODEL_REPORT.md` |

## Main Finding

Across all four completed models, 4-bit TurboQuant-style KV-cache reconstruction is substantially more stable than 2-bit reconstruction:

```text
TinyLlama:   4-bit changed 2/8 prompts, 2-bit changed 7/8 prompts
Qwen3-8B:    4-bit changed 1/8 prompts, 2-bit changed 7/8 prompts
Mistral-7B:  4-bit changed 1/8 prompts, 2-bit changed 4/8 prompts
Llama 3-8B:  4-bit changed 0/8 prompts, 2-bit changed 5/8 prompts
```
