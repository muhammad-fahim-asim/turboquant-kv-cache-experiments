import torch


def token_overlap(a, b):
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a and not tokens_b:
        return 1.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return round(len(tokens_a & tokens_b) / len(union), 4)


def _jensen_shannon(a, b):
    eps = 1e-12
    a = a.float().clamp_min(eps)
    b = b.float().clamp_min(eps)
    a = a / a.sum()
    b = b / b.sum()
    midpoint = 0.5 * (a + b)
    js = 0.5 * torch.sum(a * (a.log() - midpoint.log()))
    js += 0.5 * torch.sum(b * (b.log() - midpoint.log()))
    return round(js.item(), 4)


def probability_divergence(probs_a, probs_b):
    a = torch.tensor(probs_a)
    b = torch.tensor(probs_b)
    return _jensen_shannon(a, b)


def distribution_divergence(distribution_a, distribution_b):
    """Jensen-Shannon divergence over the union of token ids in two sparse distributions."""
    keys = sorted(set(distribution_a) | set(distribution_b))
    if not keys:
        return 0.0
    a = torch.tensor([distribution_a.get(key, 0.0) for key in keys])
    b = torch.tensor([distribution_b.get(key, 0.0) for key in keys])
    return _jensen_shannon(a, b)
