#!/usr/bin/env python3
import argparse
import yaml
import torch
import numpy as np
import sys
sys.path.insert(0, '.')
from src.rl.dreamer_agent import DreamerAgent
from src.environments.physics_env import LocomotionEnv
from src.environments.wrappers import NormalizeObservation, RecordEpisodeStatistics


def evaluate(agent, env, n_episodes=10, deterministic=True):
    returns = []
    for ep in range(n_episodes):
        obs = env.reset()
        state = None
        done = False
        ep_return = 0.0
        while not done:
            obs_t = torch.FloatTensor(obs)
            action, state = agent.policy(obs_t, state, deterministic=deterministic)
            obs, reward, done, _ = env.step(action.numpy())
            ep_return += reward
        returns.append(ep_return)
        print(f"Episode {ep + 1}: return={ep_return:.2f}")
    print(f"\nMean return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")
    return np.mean(returns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/dreamer_config.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--n-episodes', type=int, default=10)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    env = RecordEpisodeStatistics(NormalizeObservation(LocomotionEnv()))
    agent = DreamerAgent((env.observation_space_dim,), env.action_space_dim, config)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    agent.load_state_dict(ckpt['agent'])
    agent.eval()

    evaluate(agent, env, n_episodes=args.n_episodes)


if __name__ == '__main__':
    main()
