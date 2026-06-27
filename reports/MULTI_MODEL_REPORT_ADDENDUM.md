# Multi-Model Report Addendum

Summary of the multi-model experiment outputs for TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct.

## Completed Models

| Model tag | Model | Status |
| --- | --- | --- |
| `tinyllama_1_1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Complete |
| `qwen3_8b` | Qwen/Qwen3-8B | Complete |
| `mistral_7b_instruct` | mistralai/Mistral-7B-Instruct-v0.3 | Complete |
| `llama3_8b_instruct` | meta-llama/Meta-Llama-3-8B-Instruct | Complete |

## Behavior Divergence

The main behavior result is consistent across model scales: 4-bit reconstruction changes far fewer prompts than 2-bit reconstruction.

| Model | 4-bit behavior changes | 2-bit behavior changes | Most sensitive prompt |
| --- | --- | --- | --- |
| TinyLlama 1.1B | 2/8 | 6/8 | factual_recall |
| Qwen3-8B | 0/8 | 3/8 | multi_step_math |
| Mistral 7B Instruct | 0/8 | 4/8 | simple_math |
| Llama 3-8B Instruct | 1/8 | 7/8 | factual_recall |

The 7B/8B models are generally more stable at 4-bit than TinyLlama, which supports using larger models for the main project conclusion rather than relying only on the small validation model.

## Quality And Efficiency

The implementation is a research prototype built on Hugging Face `DynamicCache`, not a packed low-bit CUDA kernel. The reported KV-cache memory values are theoretical estimates. Runtime does not represent production TurboQuant speedup because the prototype reconstructs tensors through regular PyTorch operations.

## Prompt Leakage

The leakage experiment reconstructs tokens from stored key vectors using each layer's key projection. Average reconstruction accuracy is low for TinyLlama and Qwen3-8B, slightly higher for Mistral, and highest for Llama 3-8B under the current prompts and attack layer.

| Model | Leak acc 16 | Leak acc 4 | Leak acc 2 |
| --- | --- | --- | --- |
| TinyLlama 1.1B | 0.0000 | 0.0000 | 0.0000 |
| Qwen3-8B | 0.0000 | 0.0035 | 0.0000 |
| Mistral 7B Instruct | 0.0335 | 0.0380 | 0.0380 |
| Llama 3-8B Instruct | 0.1520 | 0.1520 | 0.1214 |

The privacy result should be interpreted as model-dependent rather than as a universal monotonic effect of bit width.

## Overall Interpretation

The strongest conclusion is about behavior stability: 4-bit KV-cache reconstruction remains comparatively stable, while 2-bit reconstruction causes frequent behavior divergence. The leakage proxy gives a secondary security view and shows that recoverability depends on model architecture, attack layer, and prompt content.
