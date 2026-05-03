import pytest
import torch
import numpy as np
from src.physics.rigid_body import RigidBody, RigidBodySimulator, quat_multiply, quat_normalize
from src.models.rssm import RSSM
from src.environments.physics_env import LocomotionEnv


def test_rigid_body_integration():
    body = RigidBody(mass=1.0, position=torch.tensor([0., 0., 1.]))
    sim = RigidBodySimulator(gravity=(0., 0., -9.81), dt=0.01, substeps=1)
    sim.add_body(body)
    initial_z = body.position[2].item()
    sim.step()
    # Body should have fallen slightly
    assert body.position[2].item() < initial_z


def test_quaternion_normalization():
    q = torch.tensor([1., 1., 1., 1.])
    q_norm = quat_normalize(q)
    assert abs(q_norm.norm().item() - 1.0) < 1e-5


def test_rssm_shapes():
    rssm = RSSM(deter_dim=64, stoch_dim=4, stoch_classes=4, embed_dim=32, action_dim=6)
    B = 2
    state = rssm.initial_state(B, 'cpu')
    assert state.deter.shape == (B, 64)
    assert state.stoch.shape == (B, 16)  # 4 * 4

    embed = torch.randn(B, 32)
    action = torch.randn(B, 6)
    prior, post = rssm.observe(embed, action, state)
    assert post.deter.shape == (B, 64)
    feat = rssm.get_feat(post)
    assert feat.shape == (B, 64 + 16)


def test_locomotion_env_step():
    env = LocomotionEnv(max_steps=10)
    obs = env.reset()
    assert obs.shape == (env.observation_space_dim,)
    action = np.zeros(env.action_space_dim)
    obs, reward, done, _ = env.step(action)
    assert obs.shape == (env.observation_space_dim,)
    assert isinstance(reward, float)


def test_rssm_kl_loss():
    rssm = RSSM(deter_dim=64, stoch_dim=4, stoch_classes=4, embed_dim=32, action_dim=6)
    B = 2
    state = rssm.initial_state(B, 'cpu')
    embed = torch.randn(B, 32)
    action = torch.randn(B, 6)
    prior, post = rssm.observe(embed, action, state)
    kl = rssm.kl_loss(prior, post)
    assert kl.item() >= 0.0
