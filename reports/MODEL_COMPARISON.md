# Multi-Model Comparison

Summary across all model folders under `results/`.

| Model | 4-bit behavior changes | 2-bit behavior changes | Top sensitive prompt | Top sensitivity | Leak acc 16 | Leak acc 4 | Leak acc 2 | 16-bit tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama3_8b_instruct | 1/8 | 7/8 | factual_recall | 1.0000 | 0.1520 | 0.1520 | 0.1214 | 36.93 |
| mistral_7b_instruct | 0/8 | 4/8 | simple_math | 0.6051 | 0.0335 | 0.0380 | 0.0380 | 34.36 |
| qwen3_8b | 0/8 | 3/8 | multi_step_math | 0.6672 | 0.0000 | 0.0035 | 0.0000 | 28.45 |
| tinyllama_1_1b | 2/8 | 6/8 | factual_recall | 0.9697 | 0.0000 | 0.0000 | 0.0000 | 49.99 |

