import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple, NamedTuple


class RSSMState(NamedTuple):
    deter: torch.Tensor   # deterministic hidden state h_t
    stoch: torch.Tensor   # stochastic categorical state z_t (flattened)
    logit: torch.Tensor   # pre-softmax logits for z_t


class RSSM(nn.Module):
    """
    Recurrent State Space Model (DreamerV3-style).
    Factorized state: h_t (deterministic GRU) + z_t (stochastic categorical).
    """

    def __init__(self, deter_dim=4096, stoch_dim=32, stoch_classes=32,
                 embed_dim=1536, action_dim=12, hidden_dim=1024):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.stoch_classes = stoch_classes
        self.stoch_flat = stoch_dim * stoch_classes

        # GRU for deterministic state
        self.gru_cell = nn.GRUCell(stoch_dim * stoch_classes + action_dim, deter_dim)
        self.gru_norm = nn.LayerNorm(deter_dim)

        # Prior: p(z_t | h_t)
        self.prior_mlp = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, stoch_dim * stoch_classes),
        )

        # Posterior: q(z_t | h_t, x_t)
        self.posterior_mlp = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, stoch_dim * stoch_classes),
        )

    def initial_state(self, batch_size, device):
        return RSSMState(
            deter=torch.zeros(batch_size, self.deter_dim, device=device),
            stoch=torch.zeros(batch_size, self.stoch_flat, device=device),
            logit=torch.zeros(batch_size, self.stoch_flat, device=device),
        )

    def _categorical_sample(self, logit):
        """Sample from categorical distribution using straight-through estimator."""
        logit = logit.reshape(*logit.shape[:-1], self.stoch_dim, self.stoch_classes)
        dist = torch.distributions.OneHotCategorical(logits=logit)
        sample = dist.sample()
        # Straight-through gradient
        sample = sample + (dist.probs - dist.probs.detach())
        return sample.reshape(*logit.shape[:-2], self.stoch_flat), logit

    def observe(self, embed: torch.Tensor, action: torch.Tensor,
                state: RSSMState) -> Tuple[RSSMState, RSSMState]:
        """Single-step observation update: returns prior and posterior states."""
        # Update deterministic state
        gru_input = torch.cat([state.stoch, action], dim=-1)
        deter = self.gru_norm(self.gru_cell(gru_input, state.deter))

        # Prior from deterministic state only
        prior_logit = self.prior_mlp(deter)
        prior_stoch, prior_logit_shaped = self._categorical_sample(prior_logit)
        prior_state = RSSMState(deter=deter, stoch=prior_stoch, logit=prior_logit)

        # Posterior from deterministic + observation embedding
        post_input = torch.cat([deter, embed], dim=-1)
        post_logit = self.posterior_mlp(post_input)
        post_stoch, _ = self._categorical_sample(post_logit)
        post_state = RSSMState(deter=deter, stoch=post_stoch, logit=post_logit)

        return prior_state, post_state

    def imagine(self, action: torch.Tensor, state: RSSMState) -> RSSMState:
        """Single-step imagination: predict next state without observation."""
        gru_input = torch.cat([state.stoch, action], dim=-1)
        deter = self.gru_norm(self.gru_cell(gru_input, state.deter))
        prior_logit = self.prior_mlp(deter)
        stoch, _ = self._categorical_sample(prior_logit)
        return RSSMState(deter=deter, stoch=stoch, logit=prior_logit)

    def imagine_trajectory(self, actor, init_state: RSSMState, horizon: int):
        """Roll out a trajectory of length horizon in imagination."""
        states = [init_state]
        state = init_state
        for _ in range(horizon):
            feat = self.get_feat(state)
            action = actor(feat)
            state = self.imagine(action, state)
            states.append(state)
        return states

    def get_feat(self, state: RSSMState) -> torch.Tensor:
        return torch.cat([state.deter, state.stoch], dim=-1)

    @property
    def feat_dim(self):
        return self.deter_dim + self.stoch_flat

    def kl_loss(self, prior: RSSMState, posterior: RSSMState, free_nats=1.0):
        """KL(posterior || prior) with free nats."""
        prior_logit = prior.logit.reshape(*prior.logit.shape[:-1], self.stoch_dim, self.stoch_classes)
        post_logit = posterior.logit.reshape(*posterior.logit.shape[:-1], self.stoch_dim, self.stoch_classes)

        prior_dist = torch.distributions.Categorical(logits=prior_logit)
        post_dist = torch.distributions.Categorical(logits=post_logit)

        kl = torch.distributions.kl_divergence(post_dist, prior_dist).sum(dim=-1)
        kl = torch.clamp(kl, min=free_nats)
        return kl.mean()
