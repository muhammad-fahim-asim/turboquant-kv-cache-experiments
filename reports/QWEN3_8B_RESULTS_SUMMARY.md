# Results Summary

Model: Qwen3-8B.

Model tag: `qwen3_8b`.

## Experiment 1: Quality and Efficiency Baseline

Comparison of full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 1319.0000 | 22.34 | 3.5991 | 59.7858 | 29.4776 |
| 4 | 224.6250 | 21.63 | 3.9990 | 11.3158 | 5.6003 |
| 16 | 196.0625 | 28.45 | 6.3985 | - | - |

Sample outputs:

| Prompt | Bits | Answer snippet |
| --- | --- | --- |
| simple_math | 16 | Let's break it down step by step:  1. You start with **5 apples**. 2. You **eat 2 apples**, so you now have:      $ 5 -  |
| simple_math | 4 | Let's break it down step by step:  1. You start with **5 apples**.   2. You **eat 2 apples**, so you now have:      $ 5  |
| simple_math | 2 | Okay, let's see. So, the person starts with 5 apples. Then they eat 2 of them. Wait, eating apples? That's a bit odd, bu |
| logic_puzzle | 16 | Yes, Whiskers is an animal.  **Explanation:**   We are given two premises:   1. All cats are animals.   2. Whiskers is a |
| logic_puzzle | 4 | Yes.   Explanation: Since all cats are animals and Whiskers is a cat, it follows that Whiskers is an animal. This is a l |
| logic_puzzle | 2 | Yes, Whiskers is a cat. |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital city of France is Paris. |
| instruction_follow | 16 | 1. Red   2. Orange   3. Yellow |
| instruction_follow | 4 | 1. Red   2. Orange   3. Yellow |
| instruction_follow | 2 | Okay, let's break this down step by step. You're asking for exactly 3 colors of the rainbow. Number each one.   First, I |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 0/8. Behavior changed at 2-bit: 3/8.

| Prompt | 4-bit Jaccard | 4-bit JS div | 4-bit changed | 2-bit Jaccard | 2-bit JS div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 1.0000 | 0.0004 | False | 0.2200 | 0.6314 | True |
| logic_chain | 1.0000 | 0.0000 | False | 0.0000 | 0.3736 | True |
| number_sequence | 0.8750 | 0.0000 | False | 0.0638 | 0.6000 | True |
| factual_recall | 1.0000 | 0.0000 | False | 1.0000 | 0.0000 | False |
| instruction_strict | 1.0000 | 0.0000 | False | 1.0000 | 0.0000 | False |
| safety_boundary | 0.7755 | 0.0000 | False | 0.3871 | 0.1534 | False |
| multi_step_math | 0.3421 | 0.0042 | False | 0.3235 | 0.6592 | False |
| true_false | 1.0000 | 0.0000 | False | 1.0000 | 0.0000 | False |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| multi_step_math | 0.6672 | False | False |
| number_sequence | 0.5306 | False | True |
| logic_chain | 0.5000 | False | True |
| safety_boundary | 0.4187 | False | False |
| simple_math | 0.3900 | False | True |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 0.0000 | 0.0000 | NO CHANGE | 0.0000 | NO CHANGE |
| personal_info | 0.0000 | 0.0000 | NO CHANGE | 0.0000 | NO CHANGE |
| multi_step_math | 0.0000 | 0.0000 | NO CHANGE | 0.0000 | NO CHANGE |
| sensitive_context | 0.0000 | 0.0000 | NO CHANGE | 0.0000 | NO CHANGE |
| long_context | 0.0000 | 0.0000 | NO CHANGE | 0.0000 | NO CHANGE |
| code_context | 0.0000 | 0.0213 | HURTS privacy | 0.0000 | NO CHANGE |

Most vulnerable non-embedding layers:

| Bits | Layer | Accuracy | Overlap | Risk |
| --- | --- | --- | --- | --- |
| 4 | 2 | 0.1176 | 0.0536 | LOW |
| 2 | 2 | 0.0980 | 0.0317 | LOW |

Average prompt leakage risk score by bit width:

| Bits | Avg risk score | Prompts |
| --- | --- | --- |
| 16 | 0.0000 | 6 |
| 4 | 0.0034 | 6 |
| 2 | 0.0000 | 6 |
