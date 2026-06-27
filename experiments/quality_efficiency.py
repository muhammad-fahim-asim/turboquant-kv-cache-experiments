import json
import os

from turboquant_kv.cache import TurboQuantCache
from turboquant_kv.config import get_experiment_config
from turboquant_kv.modeling import (
    compute_perplexity,
    decode_generated,
    estimate_kv_memory_mb,
    infer_head_dim,
    load_model_and_tokenizer,
    make_prompt,
    timed_generation,
)


def build_prompts(tokenizer):
    system = "You are a helpful and logical assistant."
    return {
        "simple_math": make_prompt(
            tokenizer,
            system,
            "I have 5 apples. I eat 2 apples, and then give 1 apple to my friend. How many apples do I have left?",
        ),
        "logic_puzzle": make_prompt(
            tokenizer,
            system,
            "All cats are animals. Whiskers is a cat. Is Whiskers an animal? Answer yes or no and explain.",
        ),
        "factual_recall": make_prompt(
            tokenizer,
            system,
            "What is the capital city of France? Answer in one sentence.",
        ),
        "instruction_follow": make_prompt(
            tokenizer,
            system,
            "List exactly 3 colors of the rainbow. Number each one.",
        ),
    }


def run_experiment(model, tokenizer, cfg, bits, prompt, prompt_label):
    print(f"\n{'=' * 50}")
    print(f"  BITS: {bits} | Prompt: {prompt_label}")
    print(f"{'=' * 50}")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    cache = TurboQuantCache(head_dim=cfg.head_dim, bits=bits) if bits < 16 else None

    outputs, generation_seconds = timed_generation(
        model=model,
        tokenizer=tokenizer,
        inputs=inputs,
        cache=cache,
        max_new_tokens=cfg.max_new_tokens,
    )

    prompt_len = inputs.input_ids.shape[-1]
    generated_tokens = outputs.shape[-1] - prompt_len
    answer = decode_generated(tokenizer, outputs[0], prompt_len)
    perplexity_cache = cache.fork_empty() if cache is not None else None
    perplexity = compute_perplexity(model, inputs.input_ids, cache=perplexity_cache)
    tokens_per_second = round(generated_tokens / max(generation_seconds, 1e-9), 4)
    prompt_cache_mb = estimate_kv_memory_mb(model, prompt_len, bits)

    print(f"Perplexity : {perplexity}")
    print(f"Gen time   : {generation_seconds}s ({tokens_per_second} tok/s)")
    print(f"KV estimate: {prompt_cache_mb} MB for prompt cache")
    print(f"Answer     : {answer}")

    if cache is not None and cache.reconstruction_errors:
        errors = cache.reconstruction_errors
        avg_raw = round(sum(e["raw_error"] for e in errors) / len(errors), 4)
        avg_corrected = round(sum(e["corrected_error"] for e in errors) / len(errors), 4)
        print(f"Avg raw KV error      : {avg_raw}")
        print(f"Avg corrected KV error: {avg_corrected}")

    return {
        "model": cfg.model_id,
        "model_tag": cfg.model_tag,
        "bits": bits,
        "prompt_label": prompt_label,
        "perplexity": perplexity,
        "generation_seconds": generation_seconds,
        "generated_tokens": generated_tokens,
        "tokens_per_second": tokens_per_second,
        "estimated_prompt_kv_cache_mb": prompt_cache_mb,
        "answer": answer,
        "layer_errors": cache.reconstruction_errors if cache else [],
    }


def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    cfg = get_experiment_config()
    print(f"Loading {cfg.model_id}...")
    model, tokenizer = load_model_and_tokenizer(cfg.model_id)
    cfg.head_dim = infer_head_dim(model)
    print(f"Using attention head_dim={cfg.head_dim}")
    print("Model loaded successfully.\n")

    prompts = build_prompts(tokenizer)
    bit_widths = [16, 4, 2]
    all_results = []

    for prompt_label, prompt_text in prompts.items():
        for bits in bit_widths:
            all_results.append(
                run_experiment(model, tokenizer, cfg, bits, prompt_text, prompt_label)
            )

    print("\n\n" + "=" * 70)
    print(" SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Prompt':<20} {'Bits':>6} {'Perplexity':>12} {'Answer (truncated)':<40}")
    print("-" * 70)

    for result in all_results:
        answer_short = result["answer"][:40].replace("\n", " ")
        print(
            f"{result['prompt_label']:<20} "
            f"{result['bits']:>6} "
            f"{result['perplexity']:>12} "
            f"{answer_short:<40}"
        )

    output_path = os.path.join(cfg.output_dir, "quality_efficiency_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
