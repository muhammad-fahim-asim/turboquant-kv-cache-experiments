# References

These references frame the project background and experimental direction.

## TurboQuant And KV-Cache Compression

- TurboQuant is described in the proposal as a KV-cache compression method with rotation and 1-bit residual correction.
- Main relevance: longer context windows, lower KV-cache memory, and faster attention without retraining.

## Security Motivation

- Watch Your Steps: Dormant Adversarial Behaviors that Activate upon LLM Finetuning.
  - arXiv: https://arxiv.org/abs/2505.16567
  - Motivation: benign behavior can become harmful after a model transformation.

- Exploiting LLM Quantization.
  - arXiv: https://arxiv.org/abs/2405.18137
  - Motivation: quantization can activate hidden unsafe behavior.

- Mind the Gap: A Practical Attack on GGUF Quantization.
  - arXiv: https://arxiv.org/abs/2505.23786
  - Motivation: practical quantization pipelines can introduce exploitable gaps.

- RobustKV.
  - OpenReview: https://openreview.net/forum?id=L5godAOC2z
  - Motivation: KV caches can be involved in leakage, collision, and injection-style attacks.

## Model

- Qwen3-8B.
  - Hugging Face: https://huggingface.co/Qwen/Qwen3-8B
  - Used to evaluate the pipeline on a 4B-8B scale model.
