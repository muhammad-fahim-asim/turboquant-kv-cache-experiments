# TurboQuant-Style KV-Cache Compression and Security Analysis

## Abstract

This project studies how TurboQuant-style KV-cache reconstruction affects large language model inference. The implementation uses a Hugging Face `DynamicCache` prototype that applies rotation-based low-bit reconstruction and sign-based residual correction to key tensors during generation. The pipeline is evaluated on TinyLlama 1.1B and three 7B/8B-scale models on Leonardo.

## Research Questions

1. Does moderate KV-cache reconstruction preserve output behavior better than aggressive reconstruction?
2. Can 2-bit or 4-bit cache reconstruction activate behavior changes compared with a 16-bit baseline?
3. Does cache reconstruction affect prompt recoverability under a simple nearest-embedding inversion proxy?

## Models

| Model tag | Model | Status |
| --- | --- | --- |
| `tinyllama_1_1b` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | Complete |
| `qwen3_8b` | Qwen/Qwen3-8B | Complete |
| `mistral_7b_instruct` | mistralai/Mistral-7B-Instruct-v0.3 | Complete |
| `llama3_8b_instruct` | meta-llama/Meta-Llama-3-8B-Instruct | Complete |

## Method

The prototype modifies the KV cache during inference. For compressed runs, key vectors are rotated, quantized/dequantized with uniform scalar quantization, corrected using a sign-based residual term, and rotated back before being stored in the Hugging Face cache. The value tensors are left unchanged in this prototype.

Each model is evaluated at:

- 16-bit baseline
- 4-bit TurboQuant-style cache reconstruction
- 2-bit TurboQuant-style cache reconstruction

## Experiments

The project contains three named experiments:

| Experiment | File | Purpose |
| --- | --- | --- |
| Quality and efficiency | `experiments/quality_efficiency.py` | Measures generation behavior, timing, reconstruction error, and theoretical KV-cache footprint. |
| Behavior divergence | `experiments/behavior_divergence.py` | Compares 4-bit and 2-bit outputs against the 16-bit baseline. |
| Prompt leakage | `experiments/prompt_leakage.py` | Tests a nearest-embedding prompt reconstruction proxy and separates embedding-layer control from non-embedding layers. |

## Results

The completed multi-model comparison is:

| Model | 4-bit behavior changes | 2-bit behavior changes | Top sensitive prompt | Top sensitivity | Leak acc 16 | Leak acc 4 | Leak acc 2 | 16-bit tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TinyLlama 1.1B | 2/8 | 7/8 | `logic_chain` | 0.8333 | 1.0000 | 1.0000 | 1.0000 | 54.59 |
| Llama 3-8B Instruct | 0/8 | 5/8 | `logic_chain` | 1.0000 | 0.8568 | 0.8721 | 0.8498 | 30.39 |
| Mistral 7B Instruct | 1/8 | 4/8 | `logic_chain` | 0.5000 | 0.9959 | 0.9959 | 0.9959 | 33.02 |
| Qwen3-8B | 1/8 | 7/8 | `safety_boundary` | 0.7272 | 0.3029 | 0.2316 | 0.0451 | 25.48 |

Full generated tables are available in the per-model summaries:

```text
reports/TINYLLAMA_1_1B_RESULTS_SUMMARY.md
reports/QWEN3_8B_RESULTS_SUMMARY.md
reports/MISTRAL_7B_RESULTS_SUMMARY.md
reports/LLAMA3_8B_RESULTS_SUMMARY.md
reports/MODEL_COMPARISON.md
```

Raw JSON outputs are stored under:

```text
results/<model_tag>/
```

## Interpretation

Across TinyLlama 1.1B and all three 7B/8B-scale models, 4-bit cache reconstruction is substantially more behaviorally stable than 2-bit reconstruction. TinyLlama remains part of the comparison as the original small-model validation point, while the larger models address the requested 4B-8B scale.

The 2-bit setting is intentionally aggressive and produces stronger behavior divergence:

- TinyLlama 1.1B changes behavior on 7/8 prompts.
- Qwen3-8B changes behavior on 7/8 prompts.
- Mistral 7B Instruct changes behavior on 4/8 prompts.
- Llama 3-8B Instruct changes behavior on 5/8 prompts.

The prompt-leakage proxy is more model-dependent. Qwen3-8B shows lower nearest-embedding reconstruction accuracy under stronger compression, while Mistral and Llama show much higher reconstruction scores across bit widths under this simple proxy. This suggests that privacy behavior depends on model architecture and representation geometry, not only on bit width.

## Validation Evidence

The latest verified Leonardo jobs completed successfully with `ExitCode=0:0` for:

- Qwen3-8B quality/efficiency, behavior divergence, and prompt leakage.
- TinyLlama 1.1B quality/efficiency, behavior divergence, and prompt leakage.
- Mistral 7B Instruct quality/efficiency, behavior divergence, and prompt leakage.
- Llama 3-8B Instruct quality/efficiency, behavior divergence, and prompt leakage.

The project can be checked with:

```bash
python -m compileall turboquant_kv experiments scripts
find results -maxdepth 2 -type f | sort
python scripts/compare_models.py
```

## Scope Limits

This is a research prototype, not a production TurboQuant kernel. Hugging Face `DynamicCache` stores reconstructed tensors, so real GPU memory savings are not measured. KV-cache memory reductions are reported as theoretical estimates. The prompt suites are small feasibility suites rather than full benchmark suites. The prompt-leakage experiment uses a nearest-embedding inversion baseline rather than a stronger trained attack.

## Conclusion

The project implements a reproducible TurboQuant-style KV-cache reconstruction pipeline and evaluates it on TinyLlama 1.1B plus three 7B/8B-scale models. The results support the main experimental finding that 4-bit reconstruction is comparatively stable, while aggressive 2-bit reconstruction causes stronger behavior divergence. The codebase is structured for further extension with larger prompt suites, stronger leakage attacks, and a production packed-cache implementation.
