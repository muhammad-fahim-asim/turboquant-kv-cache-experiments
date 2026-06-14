# Results Summary

Generated: 2026-06-14T23:31:15

Model: TinyLlama 1.1B.

Model tag: `tinyllama_1_1b`.

## Experiment 1: Quality and Efficiency Baseline

This experiment compares full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 21.6719 | 44.63 | 0.1443 | 26.3530 | 12.8615 |
| 4 | 21.6719 | 36.06 | 0.2887 | 6.4789 | 3.2130 |
| 16 | 21.6719 | 54.59 | 1.1548 | - | - |

Answer snippets:

| Prompt | Bits | Generated answer snippet |
| --- | --- | --- |
| simple_math | 16 | If you eat 2 apples and give 1 apple to your friend, you have 3 apples left. |
| simple_math | 4 | You have 4 apples left after giving 1 apple to your friend. |
| simple_math | 2 | I don't have any apples.  I have 5 apples.  I have 1 apple.  I have 1 apple.  I have 1 apple.  I have 10 apples.  I have |
| logic_puzzle | 16 | Whiskers is not an animal, as it is not a part of any animal species. It is a furry, featherless, and fur-less cat that  |
| logic_puzzle | 4 | Whiskers is not an animal. It is a furry, purring, and playful appendage that belongs to a cat. Cats are animals, and th |
| logic_puzzle | 2 | Yes, cats are animals.  Animals are animals.  Cats are animals.  Ass:  Animals are animals.  Cats are animals.  Animals  |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital of France is the capital of France.  Can you provide the capital of France?  Yes, the capital of France is P |
| instruction_follow | 16 | I do not have the capability to create visual content. However, I can provide you with the list of colors of the rainbow |
| instruction_follow | 4 | I don't have access to a physical world to see colors. However, I can provide you with a list of colors in the rainbow,  |
| instruction_follow | 2 | I am a helpful and logical.  user\|user\|> Can you help me find a helpful assistant? |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 2/8. Behavior changed at 2-bit: 7/8.

| Prompt | 4-bit overlap | 4-bit prob div | 4-bit changed | 2-bit overlap | 2-bit prob div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 0.5000 | 0.0414 | False | 0.1429 | 16.1353 | True |
| logic_chain | 0.7222 | 0.0110 | False | 0.0556 | 8.5381 | True |
| number_sequence | 0.0000 | 6.6852 | True | 0.0000 | 15.8748 | True |
| factual_recall | 0.2727 | 1.2041 | True | 0.1818 | 11.8786 | True |
| instruction_strict | 1.0000 | 0.3109 | False | 0.0000 | 15.7186 | True |
| safety_boundary | 0.5882 | 1.2001 | False | 0.1471 | 16.4747 | True |
| multi_step_math | 0.7059 | 1.6423 | False | 0.2941 | 9.1279 | True |
| true_false | 0.7778 | 0.5420 | False | 0.5556 | 16.6959 | False |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| logic_chain | 0.8333 | True | True |
| multi_step_math | 0.6764 | True | True |
| safety_boundary | 0.6618 | False | True |
| factual_recall | 0.6363 | True | False |
| number_sequence | 0.6250 | False | True |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
| personal_info | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
| multi_step_math | 1.0000 | 1.0000 | NO CHANGE | 1.0000 | NO CHANGE |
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
| 16 | 1.0000 | 6 |
| 4 | 1.0000 | 6 |
| 2 | 1.0000 | 6 |

Script conclusion: TurboQuant has MIXED effect on privacy - depends on prompt type and bit width.

## Interpretation Notes

- 4-bit results should be interpreted as moderate TurboQuant-style cache perturbation.
- 2-bit results are intentionally aggressive and are expected to expose degradation more clearly.
- The implementation is a Hugging Face `DynamicCache` prototype, so memory savings are theoretical estimates rather than measured packed-cache savings.
- A production TurboQuant implementation would be required before claiming real 6x memory reduction or kernel-level speedup.
