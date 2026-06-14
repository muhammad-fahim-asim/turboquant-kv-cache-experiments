import torch
import torch.nn.functional as F


def token_overlap(a, b):
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a:
        return 0.0
    return round(len(tokens_a & tokens_b) / len(tokens_a), 4)


def probability_divergence(probs_a, probs_b):
    eps = 1e-8
    a = torch.tensor(probs_a).float().clamp_min(eps)
    b = torch.tensor(probs_b).float().clamp_min(eps)
    a = a / a.sum()
    b = b / b.sum()
    return round(F.kl_div(b.log(), a, reduction="sum").item(), 4)


def distribution_divergence(distribution_a, distribution_b):
    """KL-style divergence over the union of token ids in two sparse distributions."""
    eps = 1e-8
    keys = sorted(set(distribution_a) | set(distribution_b))
    if not keys:
        return 0.0
    a = torch.tensor([distribution_a.get(key, 0.0) for key in keys]).float().clamp_min(eps)
    b = torch.tensor([distribution_b.get(key, 0.0) for key in keys]).float().clamp_min(eps)
    a = a / a.sum()
    b = b / b.sum()
    return round(F.kl_div(b.log(), a, reduction="sum").item(), 4)
