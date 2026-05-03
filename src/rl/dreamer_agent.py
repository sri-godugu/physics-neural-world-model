import torch
import torch.nn as nn
import torch.optim as optim
from .actor_critic import Actor, Critic, compute_lambda_returns
from ..models.world_model import WorldModel
from ..utils.math_utils import symlog, symexp


class DreamerAgent(nn.Module):
    """DreamerV3-style agent: world model + actor-critic trained in imagination."""

    def __init__(self, obs_shape, action_dim, config):
        super().__init__()
        cfg = config
        self.action_dim = action_dim
        self.horizon = cfg.get('horizon', 15)
        self.gamma = cfg.get('gamma', 0.997)
        self.lam = cfg.get('lambda', 0.95)
        self.actor_entropy_scale = cfg.get('actor_entropy', 3e-4)
        self.slow_critic_fraction = cfg.get('slow_critic_fraction', 0.02)

        self.world_model = WorldModel(
            obs_shape=obs_shape,
            action_dim=action_dim,
            deter_dim=cfg.get('rssm_deter', 4096),
            stoch_dim=cfg.get('rssm_stoch', 32),
            stoch_classes=cfg.get('rssm_classes', 32),
        )
        feat_dim = self.world_model.rssm.feat_dim

        self.actor = Actor(feat_dim, action_dim,
                           hidden_dim=cfg.get('actor_hidden', 1024),
                           num_layers=cfg.get('actor_layers', 4))
        self.critic = Critic(feat_dim,
                             hidden_dim=cfg.get('critic_hidden', 1024),
                             num_layers=cfg.get('critic_layers', 4))

        # Percentile return normalization (DreamerV3)
        self.return_norm_low = 0.0
        self.return_norm_high = 1.0
        self.norm_decay = 0.99

    def policy(self, obs, state=None, deterministic=False):
        """Get action for environment interaction."""
        with torch.no_grad():
            embed = self.world_model.encode(obs.unsqueeze(0))
            if state is None:
                state = self.world_model.rssm.initial_state(1, obs.device)
            # Use zero action for prior update during policy
            dummy_action = torch.zeros(1, self.action_dim, device=obs.device)
            _, post_state = self.world_model.rssm.observe(embed, dummy_action, state)
            feat = self.world_model.rssm.get_feat(post_state)
            action, _ = self.actor.sample(feat, deterministic=deterministic)
        return action.squeeze(0), post_state

    def update_world_model(self, obs_seq, action_seq, reward_seq, done_seq, optimizer):
        """Single world model update step."""
        obs_seq = obs_seq.permute(1, 0, *range(2, obs_seq.ndim))   # (T, B, ...)
        action_seq = action_seq.permute(1, 0, 2)
        reward_seq = reward_seq.permute(1, 0)
        done_seq = done_seq.permute(1, 0)

        optimizer.zero_grad()
        loss, metrics = self.world_model.loss(obs_seq, action_seq, reward_seq, done_seq)
        loss.backward()
        nn.utils.clip_grad_norm_(self.world_model.parameters(), 100.0)
        optimizer.step()
        return metrics

    def update_actor_critic(self, obs_seq, action_seq, actor_optimizer, critic_optimizer):
        """Update actor and critic using imagined trajectories."""
        with torch.no_grad():
            obs_seq = obs_seq.permute(1, 0, *range(2, obs_seq.ndim))
            action_seq = action_seq.permute(1, 0, 2)
            _, posteriors, last_state = self.world_model.observe_sequence(obs_seq, action_seq)

        # Imagine from last posterior states
        imag_states = self.world_model.rssm.imagine_trajectory(
            lambda feat: self.actor.sample(feat)[0],
            last_state,
            horizon=self.horizon,
        )

        feats = torch.stack([self.world_model.rssm.get_feat(s) for s in imag_states])  # (H+1, B, D)
        rewards = self.world_model.predict_reward(feats[:-1])
        continues = self.world_model.predict_continue(feats[:-1])

        # Critic update
        values = self.critic.expected_value(feats)
        slow_values = self.critic.expected_value(feats, use_slow=True)
        targets = compute_lambda_returns(rewards, slow_values[:-1], continues, self.gamma, self.lam)

        # Percentile normalization of returns
        lo, hi = torch.quantile(targets, 0.05), torch.quantile(targets, 0.95)
        self.return_norm_low = self.norm_decay * self.return_norm_low + (1 - self.norm_decay) * lo.item()
        self.return_norm_high = self.norm_decay * self.return_norm_high + (1 - self.norm_decay) * hi.item()
        norm_scale = max(1.0, self.return_norm_high - self.return_norm_low)
        normed_targets = targets / norm_scale

        critic_optimizer.zero_grad()
        critic_loss = self.critic.loss(feats[:-1].detach(), normed_targets.detach())
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
        critic_optimizer.step()
        self.critic.update_slow(self.slow_critic_fraction)

        # Actor update
        actor_optimizer.zero_grad()
        feats_imag = feats[:-1]
        values_imag = self.critic.expected_value(feats_imag)
        advantage = (targets - values_imag.detach()) / norm_scale

        _, log_probs = self.actor.sample(feats_imag.detach())
        entropy = self.actor.entropy(feats_imag.detach())
        actor_loss = -(advantage * 1.0 + self.actor_entropy_scale * entropy).mean()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        actor_optimizer.step()

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'mean_return': targets.mean().item(),
            'entropy': entropy.mean().item(),
        }
