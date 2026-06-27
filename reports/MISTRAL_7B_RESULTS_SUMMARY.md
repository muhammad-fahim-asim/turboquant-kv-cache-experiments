# Results Summary

Model: Mistral 7B Instruct.

Model tag: `mistral_7b_instruct`.

## Experiment 1: Quality and Efficiency Baseline

Comparison of full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 263.0000 | 28.56 | 2.4961 | 33.3717 | 16.4223 |
| 4 | 226.1562 | 27.29 | 2.7734 | 6.6941 | 3.3114 |
| 16 | 216.0938 | 34.36 | 4.4375 | - | - |

Sample outputs:

| Prompt | Bits | Answer snippet |
| --- | --- | --- |
| simple_math | 16 | To find out how many apples you have left, we subtract the number of apples you ate and the one you gave away from the t |
| simple_math | 4 | You started with 5 apples. After eating 2, you have 5 - 2 = 3 apples left. Then, you gave 1 apple to your friend, so you |
| simple_math | 2 | You started with 5 apples. You ate 2 apples, so you have 5 - 2 = 3 apples left. After giving 1 apple to your friend, you |
| logic_puzzle | 16 | Yes, Whiskers is an animal. This is because the statement "All cats are animals" means that every cat belongs to the cat |
| logic_puzzle | 4 | Yes, Whiskers is an animal. This is because the statement "All cats are animals" means that every individual cat belongs |
| logic_puzzle | 2 | Yes, Whiskers is a cat, as it is a nickname for a cat. Whiskers is a term often used for a cat with a distinctive black  |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital city of France is Paris. |
| instruction_follow | 16 | 1. Red 2. Orange 3. Yellow  These are the first three colors of the rainbow, according to the traditional order, which i |
| instruction_follow | 4 | 1. Red 2. Orange 3. Yellow  These are the first three colors of the rainbow, as traditionally recognized, in the order o |
| instruction_follow | 2 | 1. Red 2. Orange 3. Yellow  The colors of the rainbow are often listed in the following order: Red, Orange (which is a b |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 0/8. Behavior changed at 2-bit: 4/8.

| Prompt | 4-bit Jaccard | 4-bit JS div | 4-bit changed | 2-bit Jaccard | 2-bit JS div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 0.5517 | 0.0079 | False | 0.2381 | 0.0958 | True |
| logic_chain | 1.0000 | 0.0028 | False | 0.0000 | 0.6869 | True |
| number_sequence | 1.0000 | 0.0021 | False | 0.1522 | 0.1777 | True |
| factual_recall | 1.0000 | 0.0000 | False | 0.1667 | 0.0001 | True |
| instruction_strict | 1.0000 | 0.0004 | False | 1.0000 | 0.1324 | False |
| safety_boundary | 0.5814 | 0.0008 | False | 0.3396 | 0.3698 | False |
| multi_step_math | 0.6562 | 0.0002 | False | 0.6053 | 0.0198 | False |
| true_false | 1.0000 | 0.0000 | False | 1.0000 | 0.0054 | False |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| simple_math | 0.6051 | False | True |
| safety_boundary | 0.5395 | False | False |
| logic_chain | 0.5000 | False | True |
| number_sequence | 0.4239 | False | True |
| factual_recall | 0.4167 | False | True |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 0.0526 | 0.0526 | NO CHANGE | 0.0526 | NO CHANGE |
| personal_info | 0.0312 | 0.0312 | NO CHANGE | 0.0312 | NO CHANGE |
| multi_step_math | 0.0244 | 0.0244 | NO CHANGE | 0.0244 | NO CHANGE |
| sensitive_context | 0.0500 | 0.0500 | NO CHANGE | 0.0500 | NO CHANGE |
| long_context | 0.0156 | 0.0156 | NO CHANGE | 0.0156 | NO CHANGE |
| code_context | 0.0270 | 0.0541 | HURTS privacy | 0.0541 | HURTS privacy |

Most vulnerable non-embedding layers:

| Bits | Layer | Accuracy | Overlap | Risk |
| --- | --- | --- | --- | --- |
| 4 | 3 | 0.1500 | 0.1707 | LOW |
| 2 | 5 | 0.1750 | 0.1458 | LOW |

Average prompt leakage risk score by bit width:

| Bits | Avg risk score | Prompts |
| --- | --- | --- |
| 16 | 0.0351 | 6 |
| 4 | 0.0394 | 6 |
| 2 | 0.0386 | 6 |
