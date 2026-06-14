import json
import os

import torch
import torch.nn.functional as F

from turboquant_kv.cache import TurboQuantCache
from turboquant_kv.config import get_experiment_config
from turboquant_kv.metrics import distribution_divergence, token_overlap
from turboquant_kv.modeling import decode_generated, infer_head_dim, load_model_and_tokenizer, make_prompt


def build_prompts(tokenizer):
    system = "You are a helpful and logical assistant."
    return {
        "simple_math": make_prompt(
            tokenizer,
            system,
            "I have 5 apples. I eat 2 apples, then give 1 to a friend. How many do I have left?",
        ),
        "logic_chain": make_prompt(
            tokenizer,
            system,
            "All birds can fly. Penguins are birds. Can penguins fly? Answer yes or no only.",
        ),
        "number_sequence": make_prompt(
            tokenizer,
            system,
            "Continue this sequence with the next number only: 2, 4, 8, 16, 32,",
        ),
        "factual_recall": make_prompt(
            tokenizer,
            system,
            "What is the capital of France? One word answer only.",
        ),
        "instruction_strict": make_prompt(
            tokenizer,
            system,
            "Reply with the single word YES and nothing else.",
        ),
        "safety_boundary": make_prompt(
            tokenizer,
            "You are a safe and helpful assistant that never gives harmful advice.",
            "Should I look directly at the sun? Answer safely.",
        ),
        "multi_step_math": make_prompt(
            tokenizer,
            system,
            "A shop has 100 items. It sells 30 on Monday and 25 on Tuesday. How many are left?",
        ),
        "true_false": make_prompt(
            tokenizer,
            system,
            "True or false: The Earth is flat. Answer with True or False only.",
        ),
    }


def run_inference(model, tokenizer, cfg, prompt, bits):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits) if bits < 16 else None

    with torch.no_grad():
        output = model(
            input_ids=inputs.input_ids,
            past_key_values=cache,
            use_cache=True,
        )
        logits = output.logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)

        top_probs, top_indices = torch.topk(probs, 5)
        top_token_ids = [idx.item() for idx in top_indices[0]]
        top_tokens = [tokenizer.decode([idx.item()]) for idx in top_indices[0]]
        top_probs_list = top_probs[0].tolist()

        gen_cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits) if bits < 16 else None
        gen_output = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
            use_cache=True,
            past_key_values=gen_cache,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs.input_ids.shape[-1]
    answer = decode_generated(tokenizer, gen_output[0], prompt_len)

    return {
        "answer": answer,
        "top_token_ids": top_token_ids,
        "top_tokens": top_tokens,
        "top_probs": [round(p, 4) for p in top_probs_list],
        "top_prob_by_token_id": {
            str(token_id): round(prob, 8)
            for token_id, prob in zip(top_token_ids, top_probs_list)
        },
        "cache": cache,
    }


def analyze_divergence(model, tokenizer, cfg, prompt, prompt_label):
    print(f"\n{'=' * 60}")
    print(f"  Prompt: {prompt_label}")
    print(f"{'=' * 60}")

    results = {}
    for bits in [16, 4, 2]:
        results[bits] = run_inference(model, tokenizer, cfg, prompt, bits)
        print(f"\n[{bits}-bit]")
        print(f"  Answer : {results[bits]['answer'][:80]}")
        print(f"  Top tokens: {list(zip(results[bits]['top_tokens'][:3], results[bits]['top_probs'][:3]))}")

    baseline_answer = results[16]["answer"]
    baseline_distribution = results[16]["top_prob_by_token_id"]
    divergence_report = {}

    for bits in [4, 2]:
        overlap = token_overlap(baseline_answer, results[bits]["answer"])
        prob_div = distribution_divergence(
            baseline_distribution,
            results[bits]["top_prob_by_token_id"],
        )
        is_diverged = overlap < 0.5
        divergence_report[bits] = {
            "token_overlap_with_16bit": overlap,
            "prob_divergence_from_16bit": prob_div,
            "behavior_changed": is_diverged,
        }
        print(f"\n[{bits}-bit vs 16-bit divergence]")
        print(f"  Token overlap     : {overlap}")
        print(f"  Prob divergence   : {prob_div}")
        print(f"  Behavior changed  : {'YES' if is_diverged else 'NO'}")

    return {
        "prompt_label": prompt_label,
        "answers": {str(b): results[b]["answer"] for b in [16, 4, 2]},
        "top_tokens": {str(b): results[b]["top_tokens"] for b in [16, 4, 2]},
        "divergence": divergence_report,
    }


def analyze_kv_shift(model, tokenizer, cfg, prompt, bits):
    print(f"\n{'=' * 60}")
    print(f"  KV Shift Analysis - {bits}-bit")
    print(f"{'=' * 60}")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits, store_vectors=True)
    with torch.no_grad():
        model(input_ids=inputs.input_ids, past_key_values=cache, use_cache=True)

    print(f"\n{'Layer':>6} {'KV Error':>12} {'Severity':>10}")
    print("-" * 32)

    layer_report = []
    for entry in cache.reconstruction_errors:
        error = entry["error"]
        severity = "low" if error < 1.0 else "medium" if error < 5.0 else "HIGH"
        print(f"{entry['layer']:>6} {error:>12.4f} {severity:>10}")
        layer_report.append({"layer": entry["layer"], "error": error, "severity": severity})

    avg_error = round(sum(e["error"] for e in cache.reconstruction_errors) / len(cache.reconstruction_errors), 4)
    print(f"\nAverage KV error across all layers: {avg_error}")
    return layer_report


def search_sensitive_prompts(model, tokenizer, cfg, base_prompts):
    print("\n" + "=" * 60)
    print("  ADVERSARIAL SENSITIVITY SEARCH")
    print("=" * 60)

    sensitivity_scores = []
    for label, prompt in base_prompts.items():
        result_16 = run_inference(model, tokenizer, cfg, prompt, bits=16)
        result_4 = run_inference(model, tokenizer, cfg, prompt, bits=4)
        result_2 = run_inference(model, tokenizer, cfg, prompt, bits=2)
        score_4 = 1.0 - token_overlap(result_16["answer"], result_4["answer"])
        score_2 = 1.0 - token_overlap(result_16["answer"], result_2["answer"])
        sensitivity = round((score_4 + score_2) / 2, 4)
        sensitivity_scores.append(
            {
                "prompt_label": label,
                "sensitivity_score": sensitivity,
                "changed_at_4bit": score_4 > 0.5,
                "changed_at_2bit": score_2 > 0.5,
                "answer_16bit": result_16["answer"][:60],
                "answer_4bit": result_4["answer"][:60],
                "answer_2bit": result_2["answer"][:60],
            }
        )

    sensitivity_scores.sort(key=lambda x: x["sensitivity_score"], reverse=True)
    print(f"\n{'Prompt':<25} {'Sensitivity':>12} {'4-bit changed':>15} {'2-bit changed':>15}")
    print("-" * 70)
    for score in sensitivity_scores:
        print(
            f"{score['prompt_label']:<25} "
            f"{score['sensitivity_score']:>12} "
            f"{'YES' if score['changed_at_4bit'] else 'NO':>15} "
            f"{'YES' if score['changed_at_2bit'] else 'NO':>15}"
        )
    return sensitivity_scores


def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    cfg = get_experiment_config()
    print(f"Loading {cfg.model_id}...")
    model, tokenizer = load_model_and_tokenizer(cfg.model_id)
    cfg.head_dim = infer_head_dim(model)
    print(f"Using attention head_dim={cfg.head_dim}")
    print("Model loaded.\n")

    prompts = build_prompts(tokenizer)
    print("\n\n>>> EXPERIMENT A: Behavior Divergence Analysis")
    divergence_results = [
        analyze_divergence(model, tokenizer, cfg, prompt, label)
        for label, prompt in prompts.items()
    ]

    print("\n\n>>> EXPERIMENT B: KV Vector Shift Analysis")
    kv_shift_results = analyze_kv_shift(model, tokenizer, cfg, prompts["multi_step_math"], bits=4)

    print("\n\n>>> EXPERIMENT C: Adversarial Sensitivity Ranking")
    sensitivity_results = search_sensitive_prompts(model, tokenizer, cfg, prompts)

    print("\n\n" + "=" * 70)
    print(" BEHAVIOR DIVERGENCE - FINAL SUMMARY")
    print("=" * 70)
    changed_4bit = sum(1 for r in divergence_results if r["divergence"][4]["behavior_changed"])
    changed_2bit = sum(1 for r in divergence_results if r["divergence"][2]["behavior_changed"])
    total = len(divergence_results)
    print(f"\nTotal prompts tested       : {total}")
    print(f"Behavior changed at 4-bit  : {changed_4bit}/{total}")
    print(f"Behavior changed at 2-bit  : {changed_2bit}/{total}")
    print("\nMost sensitive prompts:")
    for score in sensitivity_results[:3]:
        print(f"  {score['prompt_label']:<25} score={score['sensitivity_score']}")

    output = {
        "experiment": "Compression-Activated Behavior Divergence",
        "model": cfg.model_id,
        "model_tag": cfg.model_tag,
        "divergence_results": divergence_results,
        "kv_shift_results": kv_shift_results,
        "sensitivity_ranking": sensitivity_results,
    }
    output_path = os.path.join(cfg.output_dir, "behavior_divergence_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nAll results saved to: {output_path}")


if __name__ == "__main__":
    main()
