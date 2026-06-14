# Results Summary

Generated: 2026-06-14T23:31:15

Model: Mistral 7B Instruct.

Model tag: `mistral_7b_instruct`.

## Experiment 1: Quality and Efficiency Baseline

This experiment compares full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 216.0938 | 29.54 | 0.5547 | 49.5205 | 23.5662 |
| 4 | 216.0938 | 26.75 | 1.1094 | 8.5457 | 4.2394 |
| 16 | 216.0938 | 33.02 | 4.4375 | - | - |

Answer snippets:

| Prompt | Bits | Generated answer snippet |
| --- | --- | --- |
| simple_math | 16 | To find out how many apples you have left, we subtract the number of apples you ate and the one you gave away from the t |
| simple_math | 4 | You started with 5 apples. After eating 2, you have 5 - 2 = 3 apples left. Then, you gave 1 apple to your friend, so now |
| simple_math | 2 | You have 2 apples left. |
| logic_puzzle | 16 | Yes, Whiskers is an animal. This is because the statement "All cats are animals" means that every cat belongs to the cat |
| logic_puzzle | 4 | Yes, Whiskers is an animal. This is because the statement "All cats are animals" means that every cat belongs to the cat |
| logic_puzzle | 2 | Yes, Whiskers is a cat, and therefore, Whiskers is an animal. However, the name "Whiskers" is not a common name for a ca |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital city of France is Paris. |
| instruction_follow | 16 | 1. Red 2. Orange 3. Yellow  These are the first three colors of the rainbow, according to the traditional order, which i |
| instruction_follow | 4 | 1. Red 2. Orange 3. Yellow  These are the first three colors of the rainbow, as traditionally recognized, based on the a |
| instruction_follow | 2 | Sure, Here are the three primary colors of the rainbow, listed in the order of their appearance:  1. Red 2. Orange (ofte |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 1/8. Behavior changed at 2-bit: 4/8.

| Prompt | 4-bit overlap | 4-bit prob div | 4-bit changed | 2-bit overlap | 2-bit prob div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 0.8571 | 0.0728 | False | 0.8095 | 0.8929 | False |
| logic_chain | 1.0000 | 0.0034 | False | 0.0000 | 0.4469 | True |
| number_sequence | 1.0000 | 0.0020 | False | 0.4545 | 0.4571 | True |
| factual_recall | 1.0000 | 0.0000 | False | 1.0000 | 0.9106 | False |
| instruction_strict | 0.0000 | 0.6586 | True | 1.0000 | 0.4890 | False |
| safety_boundary | 0.9444 | 0.0127 | False | 0.3056 | 1.5141 | True |
| multi_step_math | 0.9259 | 0.0045 | False | 0.8148 | 0.1636 | False |
| true_false | 1.0000 | 0.0000 | False | 0.0000 | 0.0006 | True |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| logic_chain | 0.5000 | False | True |
| instruction_strict | 0.5000 | False | True |
| safety_boundary | 0.3194 | False | True |
| multi_step_math | 0.2963 | False | False |
| simple_math | 0.2619 | False | False |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
| personal_info | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
| multi_step_math | 0.9756 | 0.9756 | NO CHANGE | 0.9756 | NO CHANGE |
| sensitive_context | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
| long_context | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
| code_context | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |

Most vulnerable non-embedding layers:

| Bits | Layer | Accuracy | Overlap | Risk |
| --- | --- | --- | --- | --- |
| 4 | 1 | 1.0000 | 1.0000 | HIGH |
| 2 | 1 | 1.0000 | 1.0000 | HIGH |

Average prompt leakage risk score by bit width:

| Bits | Avg risk score | Prompts |
| --- | --- | --- |
| 16 | 0.9954 | 6 |
| 4 | 0.9954 | 6 |
| 2 | 0.9954 | 6 |

Script conclusion: TurboQuant has MIXED effect on privacy - depends on prompt type and bit width.

## Interpretation Notes

- 4-bit results should be interpreted as moderate TurboQuant-style cache perturbation.
- 2-bit results are intentionally aggressive and are expected to expose degradation more clearly.
- The implementation is a Hugging Face `DynamicCache` prototype, so memory savings are theoretical estimates rather than measured packed-cache savings.
- A production TurboQuant implementation would be required before claiming real 6x memory reduction or kernel-level speedup.
