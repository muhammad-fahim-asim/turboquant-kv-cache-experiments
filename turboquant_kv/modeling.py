import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer


def infer_head_dim(model):
    cfg = model.config
    if getattr(cfg, "head_dim", None):
        return int(cfg.head_dim)
    hidden_size = int(getattr(cfg, "hidden_size", 0))
    num_heads = int(getattr(cfg, "num_attention_heads", 1))
    return hidden_size // max(num_heads, 1)


def make_prompt(tokenizer, system_msg, user_msg):
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def decode_generated(tokenizer, output_ids, prompt_len):
    return tokenizer.decode(output_ids[prompt_len:], skip_special_tokens=True).strip()


def compute_perplexity(model, input_ids, cache=None):
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=cache is not None,
        )
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
    return round(torch.exp(loss).item(), 4)


def sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_generation(model, tokenizer, inputs, cache, max_new_tokens):
    sync_device()
    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            past_key_values=cache,
            use_cache=True,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    sync_device()
    elapsed = round(time.perf_counter() - start_time, 4)
    return outputs, elapsed


def estimate_kv_memory_mb(model, num_tokens, bits):
    cfg = model.config
    layers = getattr(cfg, "num_hidden_layers", 0)
    kv_heads = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0))
    attn_heads = getattr(cfg, "num_attention_heads", kv_heads)
    head_dim = getattr(cfg, "head_dim", getattr(cfg, "hidden_size", 0) // max(attn_heads, 1))
    values_per_cache_side = layers * kv_heads * head_dim * num_tokens
    key_bytes_per_value = 2 if bits >= 16 else bits / 8
    value_bytes_per_value = 2
    total_bytes = values_per_cache_side * (key_bytes_per_value + value_bytes_per_value)
    return round(total_bytes / (1024 ** 2), 4)
