import torch
import numpy as np


def symlog(x):
    """Symmetric log: sign(x) * log(|x| + 1). Used in DreamerV3 for reward normalization."""
    return torch.sign(x) * torch.log(torch.abs(x) + 1)


def symexp(x):
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def two_hot_encode(x, bins):
    """
    Two-hot encoding: distribute value x over adjacent bins.
    x: (B,) or (T, B)
    bins: (num_bins,)
    Returns: (B, num_bins) or (T, B, num_bins)
    """
    below = (bins[None] <= x[..., None]).sum(-1) - 1
    below = below.clamp(0, len(bins) - 2)
    above = below + 1

    lower = bins[below]
    upper = bins[above]
    frac_upper = (x - lower) / (upper - lower + 1e-8)
    frac_lower = 1.0 - frac_upper

    out = torch.zeros(*x.shape, len(bins), device=x.device)
    out.scatter_(-1, below.unsqueeze(-1), frac_lower.unsqueeze(-1))
    out.scatter_(-1, above.unsqueeze(-1), frac_upper.unsqueeze(-1))
    return out


def percentile_norm(x, low=0.05, high=0.95):
    lo = torch.quantile(x, low)
    hi = torch.quantile(x, high)
    return x / max((hi - lo).item(), 1.0), lo.item(), hi.item()


def compute_explained_variance(y_pred, y_true):
    var_y = torch.var(y_true)
    if var_y == 0:
        return 0.0
    return (1 - torch.var(y_true - y_pred) / var_y).item()
