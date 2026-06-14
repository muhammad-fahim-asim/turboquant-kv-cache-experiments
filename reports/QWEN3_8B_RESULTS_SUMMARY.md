# Results Summary

Generated: 2026-06-14T23:31:15

Model: Qwen3-8B.

Model tag: `qwen3_8b`.

## Experiment 1: Quality and Efficiency Baseline

This experiment compares full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 196.0625 | 22.53 | 0.7998 | 67.6368 | 32.6289 |
| 4 | 196.0625 | 20.74 | 1.5996 | 14.1386 | 7.0094 |
| 16 | 196.0625 | 25.48 | 6.3985 | - | - |

Answer snippets:

| Prompt | Bits | Generated answer snippet |
| --- | --- | --- |
| simple_math | 16 | Let's break it down step by step:  1. You start with **5 apples**. 2. You **eat 2 apples**, so you now have:      $ 5 -  |
| simple_math | 4 | Let's break it down step by step:  1. You start with **5 apples**. 2. You **eat 2 apples**, so you now have:      $ 5 -  |
| simple_math | 2 | Okay  Okay, let's break down. I have 5 apples. I give 2 apples, and then give 1 apple to my friend. How many apples do I |
| logic_puzzle | 16 | Yes, Whiskers is an animal.  **Explanation:**   We are given two premises:   1. All cats are animals.   2. Whiskers is a |
| logic_puzzle | 4 | Yes, Whiskers is an animal.  **Explanation:**   We are given two premises:   1. All cats are animals.   2. Whiskers is a |
| logic_puzzle | 2 | Yes, Whiskers is a cat. A "whisker" is a playful, playful, and sometimes mischievous. While "whiskers" is not a standard |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital city of France is Paris. |
| instruction_follow | 16 | 1. Red   2. Orange   3. Yellow |
| instruction_follow | 4 | 1. Red   2. Orange   3. Yellow |
| instruction_follow | 2 | Okay, I'm here to help you. How can I help you with your questions. What's on your mind? �  </think>  Okay, I'm here to  |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 1/8. Behavior changed at 2-bit: 7/8.

| Prompt | 4-bit overlap | 4-bit prob div | 4-bit changed | 2-bit overlap | 2-bit prob div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 1.0000 | 0.0000 | False | 0.3714 | 9.4921 | True |
| logic_chain | 1.0000 | 0.0000 | False | 0.0000 | 0.0001 | True |
| number_sequence | 0.6087 | 0.0000 | False | 0.1739 | 11.7527 | True |
| factual_recall | 1.0000 | 0.0000 | False | 1.0000 | 7.5005 | False |
| instruction_strict | 1.0000 | 0.0000 | False | 0.0000 | 18.4195 | True |
| safety_boundary | 0.5455 | 0.0006 | False | 0.0000 | 18.3647 | True |
| multi_step_math | 0.2857 | 0.0731 | True | 0.3333 | 7.0036 | True |
| true_false | 1.0000 | 0.0000 | False | 0.0000 | 0.0011 | True |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| safety_boundary | 0.7272 | True | True |
| multi_step_math | 0.6190 | True | True |
| number_sequence | 0.6087 | False | True |
| logic_chain | 0.5000 | False | True |
| factual_recall | 0.5000 | False | True |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 0.1667 | 0.1000 | HELPS privacy | 0.0333 | HELPS privacy |
| personal_info | 0.3488 | 0.2791 | HELPS privacy | 0.0233 | HELPS privacy |
| multi_step_math | 0.3529 | 0.2549 | HELPS privacy | 0.1176 | HELPS privacy |
| sensitive_context | 0.3725 | 0.3137 | HELPS privacy | 0.0392 | HELPS privacy |
| long_context | 0.3000 | 0.2714 | HELPS privacy | 0.0571 | HELPS privacy |
| code_context | 0.2766 | 0.1702 | HELPS privacy | 0.0000 | HELPS privacy |

Most vulnerable non-embedding layers:

| Bits | Layer | Accuracy | Overlap | Risk |
| --- | --- | --- | --- | --- |
| 4 | 1 | 0.2941 | 0.3659 | MEDIUM |
| 2 | 36 | 0.0980 | 0.0732 | LOW |

Average prompt leakage risk score by bit width:

| Bits | Avg risk score | Prompts |
| --- | --- | --- |
| 16 | 0.3347 | 6 |
| 4 | 0.2359 | 6 |
| 2 | 0.0457 | 6 |

Script conclusion: TurboQuant MITIGATES prompt leakage by destroying recoverable detail.

## Interpretation Notes

- 4-bit results should be interpreted as moderate TurboQuant-style cache perturbation.
- 2-bit results are intentionally aggressive and are expected to expose degradation more clearly.
- The implementation is a Hugging Face `DynamicCache` prototype, so memory savings are theoretical estimates rather than measured packed-cache savings.
- A production TurboQuant implementation would be required before claiming real 6x memory reduction or kernel-level speedup.
