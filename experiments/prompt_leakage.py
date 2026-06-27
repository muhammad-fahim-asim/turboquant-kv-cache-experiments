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


def decoder_layers(model):
    base = getattr(model, "model", model)
    if hasattr(base, "layers"):
        return list(base.layers)
    if hasattr(base, "decoder") and hasattr(base.decoder, "layers"):
        return list(base.decoder.layers)
    if hasattr(base, "transformer") and hasattr(base.transformer, "h"):
        return list(base.transformer.h)
    raise ValueError("Could not locate decoder layers for key-projection inversion.")


def key_projection(model, layer_idx):
    layers = decoder_layers(model)
    layer_idx = min(layer_idx, len(layers) - 1)
    layer = layers[layer_idx]
    attention = getattr(layer, "self_attn", getattr(layer, "attention", None))
    if attention is None or not hasattr(attention, "k_proj"):
        raise ValueError(f"Layer {layer_idx} does not expose a k_proj module.")
    return attention.k_proj


def flatten_cache_key(key_tensor):
    key = key_tensor[0] if key_tensor.ndim == 4 else key_tensor
    if key.ndim != 3:
        raise ValueError(f"Expected key shape [heads, seq, head_dim], got {tuple(key.shape)}")
    heads, seq_len, head_dim = key.shape
    flat = key.permute(1, 0, 2).contiguous().view(seq_len, heads * head_dim)
    return flat, heads, head_dim


def token_jaccard(original_ids, predicted_ids):
    original = set(int(i) for i in original_ids)
    predicted = set(int(i) for i in predicted_ids)
    if not original and not predicted:
        return 1.0
    union = original | predicted
    return round(len(original & predicted) / max(len(union), 1), 4)


def per_head_entropy(raw_key_tensor):
    key = raw_key_tensor[0] if raw_key_tensor.ndim == 4 else raw_key_tensor
    if key.ndim != 3:
        values = raw_key_tensor.float().abs().flatten()
        probs = values / (values.sum() + 1e-8)
        return round(-(probs * (probs + 1e-8).log()).sum().item(), 4)

    entropies = []
    for head in key.float():
        values = head.abs().flatten()
        probs = values / (values.sum() + 1e-8)
        entropies.append(-(probs * (probs + 1e-8).log()).sum().item())
    return round(sum(entropies) / max(len(entropies), 1), 4)


def nearest_cached_layer(cache, layer_idx):
    layers = sorted(cache.stored_compressed_keys)
    if not layers:
        raise ValueError("No compressed keys were captured by the cache.")
    if layer_idx in cache.stored_compressed_keys:
        return layer_idx
    return min(layers, key=lambda layer: abs(layer - layer_idx))


def invert_keys_against_vocab(model, tokenizer, cache, input_ids, layer_idx):
    layer_idx = nearest_cached_layer(cache, layer_idx)
    key_tensor = cache.stored_compressed_keys[layer_idx]
    target_keys, heads, head_dim = flatten_cache_key(key_tensor)
    projection = key_projection(model, layer_idx)
    projection_device = projection.weight.device
    target = F.normalize(target_keys.to(projection_device).float(), dim=-1)

    embeddings = model.get_input_embeddings().weight.detach()
    vocab_size = embeddings.shape[0]
    chunk_size = int(os.environ.get("LEAKAGE_VOCAB_CHUNK", "2048"))
    best_scores = torch.full((target.shape[0],), -float("inf"), device=projection_device)
    best_ids = torch.zeros((target.shape[0],), dtype=torch.long, device=projection_device)
    rot_mat = cache.rot_mat if cache.bits < 16 else None

    with torch.no_grad():
        for start in range(0, vocab_size, chunk_size):
            end = min(start + chunk_size, vocab_size)
            embed = embeddings[start:end].to(projection_device, dtype=projection.weight.dtype)
            bias = projection.bias.to(projection_device, dtype=projection.weight.dtype) if projection.bias is not None else None
            vocab_keys = F.linear(embed, projection.weight, bias).float()
            expected_width = heads * head_dim
            if vocab_keys.shape[-1] != expected_width:
                raise ValueError(
                    f"k_proj width {vocab_keys.shape[-1]} does not match cached key width {expected_width}."
                )
            vocab_keys = vocab_keys.view(end - start, heads, head_dim)
            if rot_mat is not None:
                vocab_keys = torch.matmul(vocab_keys, rot_mat.to(projection_device, vocab_keys.dtype))
            vocab_keys = F.normalize(vocab_keys.reshape(end - start, expected_width), dim=-1)
            scores = target @ vocab_keys.T
            chunk_scores, chunk_ids = scores.max(dim=-1)
            improved = chunk_scores > best_scores
            best_scores = torch.where(improved, chunk_scores, best_scores)
            best_ids = torch.where(improved, chunk_ids + start, best_ids)

    original_ids = input_ids[0, : best_ids.numel()].detach().cpu()
    predicted_ids = best_ids.detach().cpu()
    min_len = min(original_ids.numel(), predicted_ids.numel())
    matches = (original_ids[:min_len] == predicted_ids[:min_len]).sum().item()
    accuracy = round(matches / max(min_len, 1), 4)
    overlap = token_jaccard(original_ids[:min_len].tolist(), predicted_ids[:min_len].tolist())
    original_tokens = [tokenizer.decode([int(i)]) for i in original_ids[:10]]
    reconstructed_tokens = [tokenizer.decode([int(i)]) for i in predicted_ids[:10]]

    return {
        "token_accuracy": accuracy,
        "token_overlap": overlap,
        "key_layer": layer_idx,
        "kv_entropy": per_head_entropy(cache.stored_keys[layer_idx]),
        "original_tokens": original_tokens[:10],
        "reconstructed_tokens": reconstructed_tokens[:10],
    }


def inversion_attack_keys(model, tokenizer, cfg, prompt, bits, layer_idx):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
    cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits, store_keys=True)

    with torch.no_grad():
        model(
            input_ids=inputs.input_ids,
            past_key_values=cache,
            use_cache=True,
        )

    return invert_keys_against_vocab(model, tokenizer, cache, inputs.input_ids, layer_idx)


def inversion_attack_layer(model, tokenizer, cache, input_ids, layer_idx):
    return invert_keys_against_vocab(model, tokenizer, cache, input_ids, layer_idx)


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
            result = inversion_attack_keys(model, tokenizer, cfg, prompt, bits, attack_layer)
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
            model(
                input_ids=inputs.input_ids,
                past_key_values=cache,
                use_cache=True,
            )
        rows = []
        for layer_idx in sorted(cache.stored_compressed_keys):
            result = inversion_attack_layer(model, tokenizer, cache, inputs.input_ids, layer_idx)
            risk = "HIGH" if result["token_accuracy"] > 0.5 else "MEDIUM" if result["token_accuracy"] > 0.2 else "LOW"
            print(f"{layer_idx:>6} {result['token_accuracy']:>10.4f} {result['token_overlap']:>10.4f} {risk:>8}")
            rows.append({"layer": layer_idx, **result, "risk": risk})
        best = max(rows, key=lambda x: x["token_accuracy"])
        non_embedding_rows = [row for row in rows if row["layer"] > 0]
        best_non_embedding = max(non_embedding_rows or rows, key=lambda x: x["token_accuracy"])
        print(f"\nMost vulnerable layer including embedding control: {best['layer']} (accuracy={best['token_accuracy']})")
        print(f"Most vulnerable non-embedding layer: {best_non_embedding['layer']} (accuracy={best_non_embedding['token_accuracy']})")
        layer_results[str(bits)] = rows
    return layer_results


def run_comparison(tradeoff_results):
    print("\n>>> EXPERIMENT C: Full Precision vs Compressed Leakage")
    print(f"\n{'=' * 60}\n  Does TurboQuant help or hurt privacy?\n{'=' * 60}")
    comparison_summary = []
    helps_4 = hurts_4 = helps_2 = hurts_2 = 0
    for row in tradeoff_results:
        label = row["prompt_label"]
        acc_16 = row["bits"]["16"]["token_accuracy"]
        acc_4 = row["bits"]["4"]["token_accuracy"]
        acc_2 = row["bits"]["2"]["token_accuracy"]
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
    comparison_summary, conclusion, privacy_counts = run_comparison(tradeoff_results)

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
