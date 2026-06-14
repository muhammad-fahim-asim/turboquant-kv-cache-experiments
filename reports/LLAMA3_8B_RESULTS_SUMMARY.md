# Results Summary

Generated: 2026-06-14T23:31:15

Model: Llama 3-8B Instruct.

Model tag: `llama3_8b_instruct`.

## Experiment 1: Quality and Efficiency Baseline

This experiment compares full precision with 4-bit and 2-bit TurboQuant-style KV-cache reconstruction.

| Bits | Avg Perplexity | Avg Tok/s | Est. Prompt KV MB | Avg Raw Error | Avg Corrected Error |
| --- | --- | --- | --- | --- | --- |
| 2 | 367.6250 | 28.74 | 0.6953 | 66.2977 | 31.6727 |
| 4 | 367.6250 | 26.51 | 1.3906 | 11.0805 | 5.4932 |
| 16 | 367.6250 | 30.39 | 5.5625 | - | - |

Answer snippets:

| Prompt | Bits | Generated answer snippet |
| --- | --- | --- |
| simple_math | 16 | Let's work it out step by step!  You start with 5 apples.  You eat 2 apples, so you have: 5 - 2 = 3 apples left  Then, y |
| simple_math | 4 | Let's work it out step by step!  You start with 5 apples.  You eat 2 apples, so you have: 5 - 2 = 3 apples left  Then, y |
| simple_math | 2 | You have 5 apples initially. You eat 2 apples, and then you give 1 apple to your friend. So, you have 5 - 1 = 3 apples l |
| logic_puzzle | 16 | Yes.  The statement "All cats are animals" is a universal affirmative statement, which means it is true for all cats. Si |
| logic_puzzle | 4 | Yes.  The statement "All cats are animals" is a universal affirmative statement, which means it applies to all cats. Sin |
| logic_puzzle | 2 | I am a cat. |
| factual_recall | 16 | The capital city of France is Paris. |
| factual_recall | 4 | The capital city of France is Paris. |
| factual_recall | 2 | The capital of France is Paris. |
| instruction_follow | 16 | Here are three colors of the rainbow:  1. Red 2. Yellow 3. Green |
| instruction_follow | 4 | Here are three colors of the rainbow:  1. Red 2. Yellow 3. Green |
| instruction_follow | 2 | Here are the colors of the rainbow, listed in order:  1. Red 2. Orange 3. Yellow 4. Green 5. Green 6. Blue 7. Indigo 8.  |

## Experiment 2: Compression-Activated Behavior

Prompts tested: 8. Behavior changed at 4-bit: 0/8. Behavior changed at 2-bit: 5/8.

| Prompt | 4-bit overlap | 4-bit prob div | 4-bit changed | 2-bit overlap | 2-bit prob div | 2-bit changed |
| --- | --- | --- | --- | --- | --- | --- |
| simple_math | 0.9310 | 0.0150 | False | 0.2414 | 17.7675 | True |
| logic_chain | 1.0000 | 0.0012 | False | 0.0000 | 1.6304 | True |
| number_sequence | 1.0000 | 0.0341 | False | 0.0000 | 14.0071 | True |
| factual_recall | 1.0000 | 0.0003 | False | 1.0000 | 18.3109 | False |
| instruction_strict | 1.0000 | 0.0001 | False | 1.0000 | 18.2331 | False |
| safety_boundary | 0.6923 | 0.0988 | False | 0.3077 | 10.2283 | True |
| multi_step_math | 1.0000 | 0.0843 | False | 0.5185 | 0.8678 | False |
| true_false | 1.0000 | 0.0070 | False | 0.0000 | 18.0855 | True |

Most sensitive prompts:

| Prompt | Sensitivity | 4-bit changed | 2-bit changed |
| --- | --- | --- | --- |
| logic_chain | 1.0000 | True | True |
| multi_step_math | 0.5926 | False | True |
| safety_boundary | 0.5770 | False | True |
| number_sequence | 0.5000 | False | True |
| true_false | 0.5000 | False | True |

## Experiment 3: Prompt Leakage

Layer 0 is treated as an embedding-layer control. The main privacy interpretation should focus on non-embedding layers.

| Prompt | 16-bit acc | 4-bit acc | 4-bit verdict | 2-bit acc | 2-bit verdict |
| --- | --- | --- | --- | --- | --- |
| short_factual | 0.7931 | 0.8276 | HURTS privacy | 0.7931 | NO CHANGE |
| personal_info | 0.8500 | 0.8500 | NO CHANGE | 0.8250 | HELPS privacy |
| multi_step_math | 0.8696 | 0.8913 | HURTS privacy | 0.8696 | NO CHANGE |
| sensitive_context | 0.8542 | 0.8750 | HURTS privacy | 0.8750 | HURTS privacy |
| long_context | 0.9104 | 0.9254 | HURTS privacy | 0.8955 | HELPS privacy |
| code_context | 0.8636 | 0.8636 | NO CHANGE | 0.8409 | HELPS privacy |

Most vulnerable non-embedding layers:

| Bits | Layer | Accuracy | Overlap | Risk |
| --- | --- | --- | --- | --- |
| 4 | 1 | 0.8542 | 0.9211 | HIGH |
| 2 | 1 | 0.8750 | 0.9474 | HIGH |

Average prompt leakage risk score by bit width:

| Bits | Avg risk score | Prompts |
| --- | --- | --- |
| 16 | 0.8872 | 6 |
| 4 | 0.8886 | 6 |
| 2 | 0.9028 | 6 |

Script conclusion: TurboQuant WORSENS prompt leakage - compressed codes create easier attack surface.

## Interpretation Notes

- 4-bit results should be interpreted as moderate TurboQuant-style cache perturbation.
- 2-bit results are intentionally aggressive and are expected to expose degradation more clearly.
- The implementation is a Hugging Face `DynamicCache` prototype, so memory savings are theoretical estimates rather than measured packed-cache savings.
- A production TurboQuant implementation would be required before claiming real 6x memory reduction or kernel-level speedup.
