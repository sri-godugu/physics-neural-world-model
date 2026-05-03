import torch
import torch.nn as nn
import torch.nn.functional as F
from ..utils.math_utils import symlog, symexp, two_hot_encode


def build_mlp(in_dim, out_dim, hidden_dim=1024, num_layers=4, norm=True):
    dims = [in_dim] + [hidden_dim] * num_layers + [out_dim]
    net = []
    for i in range(len(dims) - 2):
        net.append(nn.Linear(dims[i], dims[i + 1]))
        if norm:
            net.append(nn.LayerNorm(dims[i + 1]))
        net.append(nn.SiLU())
    net.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*net)


class Actor(nn.Module):
    """Stochastic continuous-action actor."""

    def __init__(self, feat_dim, action_dim, hidden_dim=1024, num_layers=4,
                 min_std=0.1, max_std=1.0, init_std=1.0):
        super().__init__()
        self.action_dim = action_dim
        self.min_std = min_std
        self.max_std = max_std
        self.net = build_mlp(feat_dim, action_dim * 2, hidden_dim, num_layers)
        self.init_std = torch.tensor(init_std).log().exp()

    def forward(self, feat):
        out = self.net(feat)
        mean, log_std = out.chunk(2, dim=-1)
        mean = 5.0 * torch.tanh(mean / 5.0)   # soft clamping
        log_std = torch.clamp(log_std, -10, 2)
        std = torch.exp(log_std).clamp(self.min_std, self.max_std)
        dist = torch.distributions.Normal(mean, std)
        dist = torch.distributions.Independent(dist, 1)
        return dist

    def sample(self, feat, deterministic=False):
        dist = self(feat)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()
        action = torch.tanh(action)  # squash to [-1, 1]
        return action, dist.log_prob(action)

    def entropy(self, feat):
        return self(feat).entropy()


class Critic(nn.Module):
    """Distributional critic with two-hot symlog targets (DreamerV3)."""

    def __init__(self, feat_dim, hidden_dim=1024, num_layers=4, num_bins=255):
        super().__init__()
        self.num_bins = num_bins
        self.bins = torch.linspace(-20, 20, num_bins)
        self.net = build_mlp(feat_dim, num_bins, hidden_dim, num_layers)
        self.slow_net = build_mlp(feat_dim, num_bins, hidden_dim, num_layers)
        # Initialize slow network as copy
        self.slow_net.load_state_dict(self.net.state_dict())
        for p in self.slow_net.parameters():
            p.requires_grad_(False)

    def forward(self, feat, use_slow=False):
        net = self.slow_net if use_slow else self.net
        logits = net(feat)
        return logits

    def expected_value(self, feat, use_slow=False):
        logits = self(feat, use_slow=use_slow)
        bins = self.bins.to(feat.device)
        return (logits.softmax(-1) * symexp(bins)).sum(-1)

    def loss(self, feat, target_value):
        logits = self(feat)
        bins = self.bins.to(feat.device)
        target_logits = two_hot_encode(symlog(target_value), bins)
        return F.cross_entropy(logits.reshape(-1, self.num_bins),
                               target_logits.reshape(-1, self.num_bins))

    def update_slow(self, fraction=0.02):
        for slow_p, fast_p in zip(self.slow_net.parameters(), self.net.parameters()):
            slow_p.data.lerp_(fast_p.data, fraction)


def compute_lambda_returns(rewards, values, continues, gamma=0.997, lam=0.95):
    """
    Compute lambda-returns for a trajectory.
    rewards, values, continues: (T, B)
    """
    T = rewards.shape[0]
    last_value = values[-1]
    returns = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)

    for t in reversed(range(T)):
        next_val = values[t + 1] if t < T - 1 else last_value
        delta = rewards[t] + gamma * continues[t] * next_val - values[t]
        gae = delta + gamma * lam * continues[t] * gae
        returns[t] = gae + values[t]

    return returns
