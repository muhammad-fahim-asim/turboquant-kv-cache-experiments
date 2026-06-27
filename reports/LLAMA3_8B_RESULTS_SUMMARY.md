# Results Summary

Model: Llama 3-8B Instruct.

Model tag: `llama3_8b_instruct`.

## Experiment 1: Quality and Efficiency Baseline

Comparison of full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 149.0625 | 28.02 | 3.1289 | 45.9266 | 22.5633 |
| 4 | 356.5000 | 26.99 | 3.4766 | 8.7073 | 4.3097 |
| 16 | 367.6250 | 36.93 | 5.5625 | - | - |

Sample outputs:

| Prompt | Bits | Answer snippet |
| --- | --- | --- |
| simple_math | 16 | Let's work it out step by step!  You start with 5 apples.  You eat 2 apples, so you have: 5 - 2 = 3 apples left  Then, y |
| simple_math | 4 | Let's work it out step by step!  You start with 5 apples.  You eat 2 apples, so you have: 5 - 2 = 3 apples left  Then, y |
| simple_math | 2 | Let's use the logical rules of arithmetic to solve this problem.  You start with 5 apples. You eat 2 apples, which means |
| logic_puzzle | 16 | Yes.  The statement "All cats are animals" is a universal affirmative statement, which means it is true for all cats. Si |
| logic_puzzle | 4 | Yes.  The statement "All cats are animals" is a universal affirmative statement, which means it is true for all cats. Si |
| logic_puzzle | 2 | Yes, whiskers is a cat. |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital of France is Paris, which is the capital of France. |
| instruction_follow | 16 | Here are three colors of the rainbow:  1. Red 2. Yellow 3. Green |
| instruction_follow | 4 | Here are the first 3 colors of the rainbow:  1. Red 2. Orange 3. Yellow |
| instruction_follow | 2 | Here are the 7 colors of the rainbow, listed in order:  1. Red 2. Orange 3. Yellow 4. Green 5. Blue 6. Indigo 7. Violet |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 1/8. Behavior changed at 2-bit: 7/8.

| Prompt | 4-bit Jaccard | 4-bit JS div | 4-bit changed | 2-bit Jaccard | 2-bit JS div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 0.8710 | 0.0005 | False | 0.1000 | 0.4634 | True |
| logic_chain | 1.0000 | 0.0003 | False | 0.0000 | 0.6931 | True |
| number_sequence | 1.0000 | 0.0043 | False | 0.0000 | 0.5247 | True |
| factual_recall | 0.0000 | 0.0000 | True | 0.0000 | 0.0051 | True |
| instruction_strict | 1.0000 | 0.0000 | False | 1.0000 | 0.1281 | False |
| safety_boundary | 0.7442 | 0.0042 | False | 0.0000 | 0.4703 | True |
| multi_step_math | 0.5278 | 0.0002 | False | 0.0000 | 0.6177 | True |
| true_false | 1.0000 | 0.0003 | False | 0.0000 | 0.6931 | True |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| factual_recall | 1.0000 | True | True |
| multi_step_math | 0.7361 | False | True |
| safety_boundary | 0.6279 | False | True |
| simple_math | 0.5145 | False | True |
| logic_chain | 0.5000 | False | True |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 0.1724 | 0.1724 | NO CHANGE | 0.1379 | HELPS privacy |
| personal_info | 0.1500 | 0.1500 | NO CHANGE | 0.1250 | HELPS privacy |
| multi_step_math | 0.1522 | 0.1522 | NO CHANGE | 0.1304 | HELPS privacy |
| sensitive_context | 0.1667 | 0.1667 | NO CHANGE | 0.1250 | HELPS privacy |
| long_context | 0.1343 | 0.1343 | NO CHANGE | 0.1194 | HELPS privacy |
| code_context | 0.1364 | 0.1364 | NO CHANGE | 0.0909 | HELPS privacy |

Most vulnerable non-embedding layers:

| Bits | Layer | Accuracy | Overlap | Risk |
| --- | --- | --- | --- | --- |
| 4 | 1 | 0.1667 | 0.1017 | LOW |
| 2 | 1 | 0.1667 | 0.0923 | LOW |

Average prompt leakage risk score by bit width:

| Bits | Avg risk score | Prompts |
| --- | --- | --- |
| 16 | 0.1293 | 6 |
| 4 | 0.1291 | 6 |
| 2 | 0.1010 | 6 |
