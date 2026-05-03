import numpy as np
import torch
from collections import deque


class EpisodeBuffer:
    """Stores a single episode as a sequence of transitions."""

    def __init__(self):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.dones = []

    def add(self, obs, action, reward, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)

    def __len__(self):
        return len(self.obs)

    def to_dict(self):
        return {
            'obs': np.stack(self.obs),
            'actions': np.stack(self.actions),
            'rewards': np.array(self.rewards),
            'dones': np.array(self.dones),
        }


class ReplayBuffer:
    """Circular buffer of episodes for RSSM training."""

    def __init__(self, max_episodes=1000, min_episode_len=50):
        self.buffer = deque(maxlen=max_episodes)
        self.min_episode_len = min_episode_len

    def add_episode(self, episode: EpisodeBuffer):
        if len(episode) >= self.min_episode_len:
            self.buffer.append(episode.to_dict())

    def sample_sequences(self, batch_size, seq_len, device='cuda'):
        """Sample random subsequences of length seq_len from stored episodes."""
        assert len(self.buffer) > 0, "Buffer is empty"
        obs_batch, act_batch, rew_batch, done_batch = [], [], [], []

        for _ in range(batch_size):
            ep = self.buffer[np.random.randint(len(self.buffer))]
            max_start = len(ep['obs']) - seq_len
            if max_start <= 0:
                start = 0
            else:
                start = np.random.randint(max_start)
            obs_batch.append(ep['obs'][start:start + seq_len])
            act_batch.append(ep['actions'][start:start + seq_len])
            rew_batch.append(ep['rewards'][start:start + seq_len])
            done_batch.append(ep['dones'][start:start + seq_len])

        return (
            torch.FloatTensor(np.stack(obs_batch)).to(device),
            torch.FloatTensor(np.stack(act_batch)).to(device),
            torch.FloatTensor(np.stack(rew_batch)).to(device),
            torch.FloatTensor(np.stack(done_batch)).to(device),
        )

    def __len__(self):
        return len(self.buffer)
