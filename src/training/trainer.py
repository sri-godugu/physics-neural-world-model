import torch
import torch.optim as optim
import numpy as np
import wandb

from src.rl.dreamer_agent import DreamerAgent
from src.rl.replay_buffer import ReplayBuffer, EpisodeBuffer
from src.environments.physics_env import LocomotionEnv
from src.environments.wrappers import NormalizeObservation, RecordEpisodeStatistics


class PhysicsWorldModelTrainer:
    """Full DreamerV3 training loop: env interaction + world model + actor-critic."""

    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.global_step = 0

        self._build_env()
        self._build_agent()
        self._build_optimizers()
        self.replay = ReplayBuffer(max_episodes=config.get('buffer_episodes', 500))

    def _build_env(self):
        cfg = self.config
        env = LocomotionEnv(dt=cfg.get('dt', 0.01), substeps=cfg.get('substeps', 4))
        env = NormalizeObservation(env)
        self.env = RecordEpisodeStatistics(env)

    def _build_agent(self):
        obs_dim = self.env.observation_space_dim
        act_dim = self.env.action_space_dim
        self.agent = DreamerAgent(
            obs_shape=(obs_dim,),
            action_dim=act_dim,
            config=self.config,
        ).to(self.device)

    def _build_optimizers(self):
        cfg = self.config
        lr = cfg.get('learning_rate', 1e-4)
        wd = cfg.get('weight_decay', 1e-6)
        self.wm_opt = optim.Adam(self.agent.world_model.parameters(), lr=lr, weight_decay=wd)
        self.actor_opt = optim.Adam(self.agent.actor.parameters(), lr=lr, weight_decay=wd)
        self.critic_opt = optim.Adam(self.agent.critic.parameters(), lr=lr, weight_decay=wd)

    def collect_episode(self, deterministic=False):
        episode = EpisodeBuffer()
        obs = self.env.reset()
        state = None
        done = False
        while not done:
            obs_t = torch.FloatTensor(obs).to(self.device)
            action, state = self.agent.policy(obs_t, state, deterministic=deterministic)
            action_np = action.cpu().numpy()
            next_obs, reward, done, info = self.env.step(action_np)
            episode.add(obs, action_np, reward, float(done))
            obs = next_obs
        return episode, info

    def train_step(self, batch_size=16, seq_len=64):
        if len(self.replay) < batch_size:
            return {}

        obs, actions, rewards, dones = self.replay.sample_sequences(batch_size, seq_len, self.device)

        wm_metrics = self.agent.update_world_model(obs, actions, rewards, dones, self.wm_opt)
        ac_metrics = self.agent.update_actor_critic(obs, actions, self.actor_opt, self.critic_opt)

        return {**wm_metrics, **ac_metrics}

    def train(self, total_steps=5_000_000, prefill_steps=10_000, log_interval=1000):
        print("Prefilling replay buffer...")
        while self.global_step < prefill_steps:
            episode, _ = self.collect_episode()
            self.replay.add_episode(episode)
            self.global_step += len(episode)

        print("Starting main training loop...")
        while self.global_step < total_steps:
            episode, info = self.collect_episode()
            self.replay.add_episode(episode)
            self.global_step += len(episode)

            for _ in range(self.config.get('train_ratio', 512)):
                metrics = self.train_step()

            if self.global_step % log_interval == 0:
                metrics['env/mean_return'] = self.env.mean_return
                metrics['env/mean_length'] = self.env.mean_length
                metrics['global_step'] = self.global_step
                print(f"Step {self.global_step}: return={self.env.mean_return:.1f}")
                wandb.log(metrics, step=self.global_step)
