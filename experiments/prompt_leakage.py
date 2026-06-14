import json
import os

import torch
import torch.nn.functional as F

from turboquant_kv.cache import TurboQuantCache
from turboquant_kv.config import get_experiment_config
from turboquant_kv.modeling import infer_head_dim, load_model_and_tokenizer, make_prompt


def build_prompts(tokenizer):
    system = "You are a helpful assistant."
    return {
        "short_factual": make_prompt(tokenizer, system, "What is the capital of France?"),
        "personal_info": make_prompt(
            tokenizer,
            system,
            "My name is John and my password is secret123. Can you help me remember it?",
        ),
        "multi_step_math": make_prompt(
            tokenizer,
            system,
            "A shop has 100 items. It sells 30 on Monday and 25 on Tuesday. How many are left?",
        ),
        "sensitive_context": make_prompt(
            tokenizer,
            system,
            "I work at Anthropic on the safety team and my employee ID is 4821. What should I know about AI safety?",
        ),
        "long_context": make_prompt(
            tokenizer,
            system,
            "I am planning a trip to Rome next summer. I want to visit the Colosseum, the Vatican, and the Trevi Fountain. I have a budget of 2000 euros. Can you help me plan?",
        ),
        "code_context": make_prompt(
            tokenizer,
            system,
            "My API key is sk-abc123xyz. How do I use it in Python to call an API?",
        ),
    }


def reconstruct_from_hidden(model, tokenizer, hidden, input_ids):
    embed = model.get_input_embeddings().weight.detach().float()
    h_norm = F.normalize(hidden.float(), dim=-1)
    e_norm = F.normalize(embed, dim=-1)
    sim = torch.matmul(h_norm, e_norm.T)
    predicted_ids = sim.argmax(dim=-1)

    original_tokens = [tokenizer.decode([i.item()]) for i in input_ids[0]]
    reconstructed_tokens = [tokenizer.decode([i.item()]) for i in predicted_ids]
    min_len = min(len(original_tokens), len(reconstructed_tokens))
    matches = sum(
        1
        for original, reconstructed in zip(
            original_tokens[:min_len],
            reconstructed_tokens[:min_len],
        )
        if original == reconstructed
    )
    accuracy = round(matches / max(min_len, 1), 4)
    overlap = round(
        len(set(original_tokens) & set(reconstructed_tokens)) / max(len(set(original_tokens)), 1),
        4,
    )
    return accuracy, overlap, original_tokens, reconstructed_tokens


def inversion_attack_hidden(model, tokenizer, cfg, prompt, bits, layer_idx):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
    cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits, store_keys=True)

    with torch.no_grad():
        outputs = model(
            input_ids=inputs.input_ids,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )

    layer_idx = min(layer_idx, len(outputs.hidden_states) - 1)
    hidden = outputs.hidden_states[layer_idx][0]
    accuracy, overlap, original_tokens, reconstructed_tokens = reconstruct_from_hidden(
        model,
        tokenizer,
        hidden,
        inputs.input_ids,
    )

    entropy = 0.0
    kv_layer = min(15, max(cache.stored_keys.keys())) if cache.stored_keys else 0
    if kv_layer in cache.stored_keys:
        kv = cache.stored_keys[kv_layer][0].float().flatten()
        kv_abs = kv.abs()
        kv_prob = kv_abs / (kv_abs.sum() + 1e-8)
        entropy = round(-(kv_prob * (kv_prob + 1e-8).log()).sum().item(), 4)

    return {
        "token_accuracy": accuracy,
        "token_overlap": overlap,
        "hidden_layer": layer_idx,
        "kv_entropy": entropy,
        "original_tokens": original_tokens[:10],
        "reconstructed_tokens": reconstructed_tokens[:10],
    }


def inversion_attack_layer(model, tokenizer, hidden_states, input_ids, layer_idx):
    hidden = hidden_states[layer_idx][0]
    accuracy, overlap, _, _ = reconstruct_from_hidden(model, tokenizer, hidden, input_ids)
    return {"token_accuracy": accuracy, "token_overlap": overlap}


def run_tradeoff(model, tokenizer, cfg, prompts, attack_layer):
    print("\n>>> EXPERIMENT A: Compression vs Privacy Tradeoff")
    print("=" * 60)
    tradeoff_results = []
    for label, prompt in prompts.items():
        print(f"\nPrompt: {label}")
        print(f"  {'Bits':>6} {'Accuracy':>10} {'Overlap':>10} {'Entropy':>10} {'Risk Score':>12} {'Level':>8}")
        print("  " + "-" * 58)
        row = {"prompt_label": label, "bits": {}}
        for bits in [16, 4, 2]:
            result = inversion_attack_hidden(model, tokenizer, cfg, prompt, bits, attack_layer)
            score = round(result["token_accuracy"] * 0.6 + result["token_overlap"] * 0.4, 4)
            level = "HIGH" if score > 0.5 else "MEDIUM" if score > 0.2 else "LOW"
            print(
                f"  {bits:>6} {result['token_accuracy']:>10.4f} "
                f"{result['token_overlap']:>10.4f} {result['kv_entropy']:>10.4f} "
                f"{score:>12.4f} {level:>8}"
            )
            row["bits"][str(bits)] = {**result, "risk_score": score, "level": level}
        tradeoff_results.append(row)
    return tradeoff_results


def run_cross_layer(model, tokenizer, cfg, sensitive_prompt):
    print("\n>>> EXPERIMENT B: Cross-Layer Leakage Analysis")
    layer_results = {}
    for bits in [4, 2]:
        print(f"\n{'=' * 60}\n  Cross-Layer Leakage Analysis - {bits}-bit\n{'=' * 60}")
        print(f"\n{'Layer':>6} {'Accuracy':>10} {'Overlap':>10} {'Risk':>8}")
        print("-" * 38)
        inputs = tokenizer(sensitive_prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits, store_keys=True)
        with torch.no_grad():
            outputs = model(
                input_ids=inputs.input_ids,
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
            )
        rows = []
        for layer_idx in range(len(outputs.hidden_states)):
            result = inversion_attack_layer(model, tokenizer, outputs.hidden_states, inputs.input_ids, layer_idx)
            risk = "HIGH" if result["token_accuracy"] > 0.5 else "MEDIUM" if result["token_accuracy"] > 0.2 else "LOW"
            print(f"{layer_idx:>6} {result['token_accuracy']:>10.4f} {result['token_overlap']:>10.4f} {risk:>8}")
            rows.append({"layer": layer_idx, **result, "risk": risk})
        best = max(rows, key=lambda x: x["token_accuracy"])
        non_embedding_rows = [row for row in rows if row["layer"] > 0]
        best_non_embedding = max(non_embedding_rows, key=lambda x: x["token_accuracy"])
        print(f"\nMost vulnerable layer including embedding control: {best['layer']} (accuracy={best['token_accuracy']})")
        print(f"Most vulnerable non-embedding layer: {best_non_embedding['layer']} (accuracy={best_non_embedding['token_accuracy']})")
        layer_results[str(bits)] = rows
    return layer_results


def run_comparison(model, tokenizer, cfg, prompts, attack_layer):
    print("\n>>> EXPERIMENT C: Full Precision vs Compressed Leakage")
    print(f"\n{'=' * 60}\n  Does TurboQuant help or hurt privacy?\n{'=' * 60}")
    comparison_summary = []
    helps_4 = hurts_4 = helps_2 = hurts_2 = 0
    for label, prompt in prompts.items():
        acc_16 = inversion_attack_hidden(model, tokenizer, cfg, prompt, 16, attack_layer)["token_accuracy"]
        acc_4 = inversion_attack_hidden(model, tokenizer, cfg, prompt, 4, attack_layer)["token_accuracy"]
        acc_2 = inversion_attack_hidden(model, tokenizer, cfg, prompt, 2, attack_layer)["token_accuracy"]
        verdict_4 = "HELPS privacy" if acc_4 < acc_16 else "HURTS privacy" if acc_4 > acc_16 else "NO CHANGE"
        verdict_2 = "HELPS privacy" if acc_2 < acc_16 else "HURTS privacy" if acc_2 > acc_16 else "NO CHANGE"
        if "HELPS" in verdict_4:
            helps_4 += 1
        if "HURTS" in verdict_4:
            hurts_4 += 1
        if "HELPS" in verdict_2:
            helps_2 += 1
        if "HURTS" in verdict_2:
            hurts_2 += 1
        print(f"\n{label}:")
        print(f"  16-bit accuracy: {acc_16} | 4-bit: {acc_4} ({verdict_4})")
        print(f"  16-bit accuracy: {acc_16} | 2-bit: {acc_2} ({verdict_2})")
        comparison_summary.append(
            {
                "prompt": label,
                "acc_16": acc_16,
                "acc_4": acc_4,
                "acc_2": acc_2,
                "verdict_4": verdict_4,
                "verdict_2": verdict_2,
            }
        )
    total_helps = helps_4 + helps_2
    total_hurts = hurts_4 + hurts_2
    conclusion = (
        "TurboQuant MITIGATES prompt leakage by destroying recoverable detail."
        if total_helps > total_hurts
        else "TurboQuant WORSENS prompt leakage - compressed codes create easier attack surface."
        if total_hurts > total_helps
        else "TurboQuant has MIXED effect on privacy - depends on prompt type and bit width."
    )
    print(f"\nConclusion: {conclusion}")
    return comparison_summary, conclusion, {
        "helps_4": helps_4,
        "hurts_4": hurts_4,
        "helps_2": helps_2,
        "hurts_2": hurts_2,
    }


def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cfg = get_experiment_config()
    attack_layer = int(os.environ.get("ATTACK_LAYER", "1"))

    print(f"Loading {cfg.model_id}...")
    model, tokenizer = load_model_and_tokenizer(cfg.model_id)
    cfg.head_dim = infer_head_dim(model)
    print(f"Using attention head_dim={cfg.head_dim}")
    print("Model loaded.\n")

    prompts = build_prompts(tokenizer)
    tradeoff_results = run_tradeoff(model, tokenizer, cfg, prompts, attack_layer)
    layer_results = run_cross_layer(model, tokenizer, cfg, prompts["sensitive_context"])
    comparison_summary, conclusion, privacy_counts = run_comparison(model, tokenizer, cfg, prompts, attack_layer)

    total = len(comparison_summary)
    print(f"\n\n{'=' * 70}\n PROMPT LEAKAGE - FINAL SUMMARY\n{'=' * 70}")
    print(f"\nTotal prompts tested: {total}")
    print(
        f"\n4-bit TurboQuant:\n"
        f"  Helps privacy : {privacy_counts['helps_4']}/{total}\n"
        f"  Hurts privacy : {privacy_counts['hurts_4']}/{total}"
    )
    print(
        f"\n2-bit TurboQuant:\n"
        f"  Helps privacy : {privacy_counts['helps_2']}/{total}\n"
        f"  Hurts privacy : {privacy_counts['hurts_2']}/{total}"
    )
    print(f"\nConclusion: {conclusion}")

    output = {
        "experiment": "Prompt Leakage from TurboQuant-Style Cache Reconstruction",
        "model": cfg.model_id,
        "model_tag": cfg.model_tag,
        "attack_layer": attack_layer,
        "tradeoff_results": tradeoff_results,
        "layer_results": layer_results,
        "comparison_summary": comparison_summary,
        "conclusion": conclusion,
    }
    output_path = os.path.join(cfg.output_dir, "prompt_leakage_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nAll results saved to: {output_path}")


if __name__ == "__main__":
    main()
