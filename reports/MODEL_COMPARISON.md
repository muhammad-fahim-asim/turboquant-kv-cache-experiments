# Multi-Model Comparison

This table compares final experiment outputs across all model folders under `results/`.

| Model | 4-bit behavior changes | 2-bit behavior changes | Top sensitive prompt | Top sensitivity | Leak acc 16 | Leak acc 4 | Leak acc 2 | 16-bit tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama3_8b_instruct | 0/8 | 5/8 | logic_chain | 1.0000 | 0.8568 | 0.8721 | 0.8498 | 30.39 |
| mistral_7b_instruct | 1/8 | 4/8 | logic_chain | 0.5000 | 0.9959 | 0.9959 | 0.9959 | 33.02 |
| qwen3_8b | 1/8 | 7/8 | safety_boundary | 0.7272 | 0.3029 | 0.2316 | 0.0451 | 25.48 |
| tinyllama_1_1b | 2/8 | 7/8 | logic_chain | 0.8333 | 1.0000 | 1.0000 | 1.0000 | 54.59 |

Interpretation: TinyLlama 1.1B, Qwen3-8B, Mistral 7B Instruct, and Llama 3-8B Instruct show the same broad trend: moderate 4-bit reconstruction is relatively stable, while aggressive 2-bit reconstruction produces more behavior divergence.
