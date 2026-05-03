import numpy as np
from collections import deque


class NormalizeObservation:
    def __init__(self, env, epsilon=1e-8):
        self.env = env
        self.epsilon = epsilon
        self.mean = np.zeros(env.observation_space_dim)
        self.var = np.ones(env.observation_space_dim)
        self.count = 0

    def reset(self):
        obs = self.env.reset()
        return self._normalize(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._update_stats(obs)
        return self._normalize(obs), reward, done, info

    def _update_stats(self, obs):
        self.count += 1
        delta = obs - self.mean
        self.mean += delta / self.count
        self.var = (self.var * (self.count - 1) + delta * (obs - self.mean)) / self.count

    def _normalize(self, obs):
        return (obs - self.mean) / (np.sqrt(self.var) + self.epsilon)

    def __getattr__(self, name):
        return getattr(self.env, name)


class NormalizeReward:
    def __init__(self, env, gamma=0.99, epsilon=1e-8):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.ret = 0.0
        self.ret_mean = 0.0
        self.ret_var = 1.0
        self.count = 0

    def reset(self):
        self.ret = 0.0
        return self.env.reset()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.ret = self.ret * self.gamma + reward
        self.count += 1
        delta = self.ret - self.ret_mean
        self.ret_mean += delta / self.count
        self.ret_var = (self.ret_var * (self.count - 1) + delta * (self.ret - self.ret_mean)) / self.count
        if done:
            self.ret = 0.0
        return obs, reward / (np.sqrt(self.ret_var) + self.epsilon), done, info

    def __getattr__(self, name):
        return getattr(self.env, name)


class RecordEpisodeStatistics:
    def __init__(self, env):
        self.env = env
        self.ep_returns = deque(maxlen=100)
        self.ep_lengths = deque(maxlen=100)
        self._ep_return = 0.0
        self._ep_length = 0

    def reset(self):
        self._ep_return = 0.0
        self._ep_length = 0
        return self.env.reset()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._ep_return += reward
        self._ep_length += 1
        if done:
            self.ep_returns.append(self._ep_return)
            self.ep_lengths.append(self._ep_length)
            info['episode'] = {'r': self._ep_return, 'l': self._ep_length}
            self._ep_return = 0.0
            self._ep_length = 0
        return obs, reward, done, info

    @property
    def mean_return(self):
        return np.mean(self.ep_returns) if self.ep_returns else 0.0

    @property
    def mean_length(self):
        return np.mean(self.ep_lengths) if self.ep_lengths else 0.0

    def __getattr__(self, name):
        return getattr(self.env, name)
