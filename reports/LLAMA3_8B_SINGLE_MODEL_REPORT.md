# Final Report Draft

## Title

TurboQuant-Style KV-Cache Compression and Security Behavior in Llama 3-8B Instruct

## Abstract

This report summarizes the single-model TurboQuant-style KV-cache experiment results for Llama 3-8B Instruct on the Leonardo HPC cluster. The implementation uses a Hugging Face `DynamicCache` prototype that applies rotation-based low-bit reconstruction and sign-based residual correction to key tensors during inference. We evaluate generation behavior, theoretical KV-cache footprint, compression-activated behavior divergence, and prompt leakage proxies from hidden states.

## Research Questions

1. Can a TurboQuant-style KV-cache transformation preserve model behavior at moderate bit widths?
2. Do lower-bit KV-cache reconstructions activate behavior changes compared with full precision?
3. Does compression make prompt reconstruction harder or easier under a simple inversion baseline?

## Experimental Setup

- Cluster: Leonardo HPC.
- GPU validation: NVIDIA A100-SXM-64GB.
- Model: Llama 3-8B Instruct, loaded from the corresponding local model directory under `$SCRATCH/models/`.
- Environment: Python 3.11.7, PyTorch CUDA 12.1 wheel, Transformers.
- Bit widths: 16-bit baseline, 4-bit compressed, 2-bit compressed.

## Method

The prototype modifies the KV cache during inference. For compressed runs, key vectors are rotated, quantized/dequantized with uniform scalar quantization, corrected with a sign-based 1-bit residual term, and rotated back before being stored in the cache. The value tensors are left unchanged in this simplified prototype.

## Results

See the generated results summary for full tables.

Key observations:

- The quality/efficiency experiment produced baseline generation quality, timing, and theoretical KV-cache footprint estimates.
- The behavior-divergence experiment found behavior divergence counts of 0/8 at 4-bit and 5/8 at 2-bit.
- The most sensitive prompt in the behavior-divergence ranking was `logic_chain` with score `1.0000`.
- The prompt-leakage experiment separates layer 0 as an embedding control and focuses interpretation on non-embedding hidden layers.

## Limitations

This work is a prototype rather than a production TurboQuant kernel. Hugging Face `DynamicCache` stores reconstructed tensors, so real GPU memory savings are not measured. The prompt suites are small and are intended for feasibility analysis rather than benchmark-level conclusions. The behavior-divergence experiment does not train a dormant malicious model; it tests whether compression itself creates behavior divergence. The prompt-leakage experiment uses a nearest-embedding inversion baseline rather than a stronger learned attack.

## Conclusion

The project demonstrates that TurboQuant-style KV-cache transformations can be studied reproducibly on Llama 3-8B Instruct within the available Leonardo resources. The result provides one model-specific component of the full multi-model comparison.
