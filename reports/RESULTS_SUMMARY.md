# Results Summary Index

Index of result summaries for the completed model runs. Raw JSON outputs are stored under `results/<model_tag>/`.

## Cross-Model Summary

| File | Purpose |
| --- | --- |
| `reports/MODEL_COMPARISON.md` | Comparison across TinyLlama, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct. |
| `reports/MULTI_MODEL_REPORT_ADDENDUM.md` | Written interpretation of the multi-model results. |

## Per-Model Detailed Summaries

| Model | Results summary |
| --- | --- |
| TinyLlama 1.1B | `reports/TINYLLAMA_1_1B_RESULTS_SUMMARY.md` |
| Qwen3-8B | `reports/QWEN3_8B_RESULTS_SUMMARY.md` |
| Mistral 7B Instruct | `reports/MISTRAL_7B_RESULTS_SUMMARY.md` |
| Llama 3-8B Instruct | `reports/LLAMA3_8B_RESULTS_SUMMARY.md` |

## Cross-Model Finding

Across the completed model suite, 4-bit TurboQuant-style KV-cache reconstruction is substantially more stable than 2-bit reconstruction under the Jaccard behavior-change criterion.

```
TinyLlama 1.1B:       4-bit changed 2/8 prompts, 2-bit changed 6/8 prompts
Qwen3-8B:             4-bit changed 0/8 prompts, 2-bit changed 3/8 prompts
Mistral 7B Instruct:  4-bit changed 0/8 prompts, 2-bit changed 4/8 prompts
Llama 3-8B Instruct:  4-bit changed 1/8 prompts, 2-bit changed 7/8 prompts
```

The prompt-leakage proxy operates in key space rather than hidden-state space. Under this proxy, leakage is generally low and model-dependent, while the behavior-divergence trend remains clear.
