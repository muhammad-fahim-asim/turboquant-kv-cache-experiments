# Multi-Model Report Addendum

This addendum summarizes the multi-model extension from TinyLlama 1.1B to larger 7B/8B-scale models.

## Completed Models

| Model tag | Model | Status |
| --- | --- | --- |
| `tinyllama_1_1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Complete |
| `qwen3_8b` | Qwen/Qwen3-8B | Complete |
| `mistral_7b_instruct` | mistralai/Mistral-7B-Instruct-v0.3 | Complete |
| `llama3_8b_instruct` | meta-llama/Meta-Llama-3-8B-Instruct | Complete |

## Main Cross-Model Observation

All completed models show that 4-bit TurboQuant-style cache reconstruction is much more stable than 2-bit reconstruction.

- TinyLlama 1.1B: 4-bit behavior changes in 2/8 prompts; 2-bit changes in 7/8 prompts.
- Qwen3-8B: 4-bit behavior changes in 1/8 prompts; 2-bit changes in 7/8 prompts.
- Mistral 7B Instruct: 4-bit behavior changes in 1/8 prompts; 2-bit changes in 4/8 prompts.
- Llama 3-8B Instruct: 4-bit behavior changes in 0/8 prompts; 2-bit changes in 5/8 prompts.

This is a stronger result than a single-model experiment because it shows the same qualitative 4-bit-vs-2-bit pattern across the original 1.1B validation model and three 7B/8B-scale models.

## Privacy Observation

The prompt-leakage proxy is model-dependent.

- Qwen3-8B showed decreasing nearest-embedding reconstruction accuracy under stronger compression.
- Mistral 7B Instruct showed high reconstruction accuracy across bit widths under the current non-embedding-layer proxy.
- TinyLlama 1.1B showed high reconstruction accuracy under this simple proxy, which is useful as a small-model reference point.
- Llama 3-8B Instruct stayed relatively high but not identical across bit widths, reinforcing that leakage behavior is not determined by bit width alone.

This is useful for discussion: TurboQuant-style compression does not have a universal privacy effect under this simple attack baseline. The effect depends on architecture, hidden-state geometry, and the chosen attack layer.

## Interpretation

The cross-model result supports a consistent behavior trend: moderate 4-bit cache reconstruction is relatively stable, while aggressive 2-bit reconstruction causes more frequent behavior divergence. The privacy proxy is less uniform, suggesting that prompt recoverability depends on model architecture, representation geometry, and attack layer.

TinyLlama 1.1B and all three larger models have now been downloaded and evaluated through the same pipeline.
