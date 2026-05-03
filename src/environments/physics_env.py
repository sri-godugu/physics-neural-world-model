import numpy as np
import torch
from ..physics.rigid_body import RigidBody, RigidBodySimulator


class BasePhysicsEnv:
    """Base class for physics-based environments."""

    def __init__(self, dt=0.01, substeps=4, max_steps=1000, domain_randomization=True):
        self.dt = dt
        self.substeps = substeps
        self.max_steps = max_steps
        self.domain_randomization = domain_randomization
        self.step_count = 0
        self.sim = None

    def _build_simulator(self):
        raise NotImplementedError

    def _get_obs(self):
        raise NotImplementedError

    def _compute_reward(self):
        raise NotImplementedError

    def _is_done(self):
        return self.step_count >= self.max_steps

    def _apply_domain_randomization(self):
        if not self.domain_randomization:
            return
        for body in self.sim.bodies:
            body.mass *= np.random.uniform(0.8, 1.2)
            body.inertia_tensor *= np.random.uniform(0.9, 1.1)

    def reset(self):
        self.step_count = 0
        self._build_simulator()
        if self.domain_randomization:
            self._apply_domain_randomization()
        return self._get_obs()

    def step(self, action):
        self._apply_action(action)
        self.sim.step()
        self.step_count += 1
        obs = self._get_obs()
        reward = self._compute_reward()
        done = self._is_done()
        info = {}
        return obs, reward, done, info

    def _apply_action(self, action):
        raise NotImplementedError

    @property
    def observation_space_dim(self):
        raise NotImplementedError

    @property
    def action_space_dim(self):
        raise NotImplementedError


class LocomotionEnv(BasePhysicsEnv):
    """Quadruped locomotion task: walk forward as fast as possible."""

    NUM_LEGS = 4
    DOF_PER_LEG = 3
    ACTION_DIM = NUM_LEGS * DOF_PER_LEG   # 12

    def __init__(self, target_velocity=1.0, **kwargs):
        super().__init__(**kwargs)
        self.target_velocity = target_velocity
        self.prev_pos = None

    def _build_simulator(self):
        self.sim = RigidBodySimulator(gravity=(0., 0., -9.81), dt=self.dt, substeps=self.substeps)

        # Torso
        torso = RigidBody(mass=12.0,
                          position=torch.tensor([0., 0., 0.5]),
                          inertia_tensor=torch.diag(torch.tensor([0.08, 0.16, 0.16])))
        self.torso_idx = self.sim.add_body(torso)
        self.prev_pos = torso.position.clone()

        # Ground (static)
        ground = RigidBody(mass=1.0, is_static=True)
        self.sim.add_body(ground)

        # Leg segments (simplified as point masses for demo)
        self.leg_bodies = []
        for leg in range(self.NUM_LEGS):
            offset = torch.tensor([
                0.3 * (1 if leg < 2 else -1),
                0.2 * (1 if leg % 2 == 0 else -1),
                0.3
            ])
            foot = RigidBody(mass=0.5, position=self.sim.bodies[self.torso_idx].position + offset)
            self.leg_bodies.append(self.sim.add_body(foot))

        # Joint angles (12 DoF)
        self.joint_angles = np.zeros(self.ACTION_DIM)
        self.joint_velocities = np.zeros(self.ACTION_DIM)

    def _apply_action(self, action):
        """Apply joint torques as PD control targets."""
        kp, kd = 40.0, 2.0
        target_angles = np.clip(action, -1.0, 1.0) * np.pi / 4

        torques = kp * (target_angles - self.joint_angles) - kd * self.joint_velocities
        self.joint_angles += self.joint_velocities * self.dt
        self.joint_velocities += torques * self.dt / 0.5  # leg mass = 0.5

        # Apply resulting forces on torso (simplified coupling)
        total_force = torch.tensor([float(torques[:4].mean()), 0., float(abs(torques).mean() * 0.1)])
        self.sim.bodies[self.torso_idx].apply_force(total_force)

    def _get_obs(self):
        torso = self.sim.bodies[self.torso_idx]
        obs = np.concatenate([
            torso.position.numpy(),
            torso.velocity.numpy(),
            torso.orientation.numpy(),
            torso.angular_velocity.numpy(),
            self.joint_angles,
            self.joint_velocities,
        ])
        return obs.astype(np.float32)

    def _compute_reward(self):
        torso = self.sim.bodies[self.torso_idx]
        forward_vel = torso.velocity[0].item()

        # Velocity reward
        vel_reward = np.exp(-np.abs(forward_vel - self.target_velocity))
        # Stability reward (penalize angular velocity)
        stability = np.exp(-0.1 * torso.angular_velocity.norm().item())
        # Energy penalty
        energy = 0.001 * np.sum(np.abs(self.joint_velocities) ** 2)
        # Height reward (stay upright)
        height_ok = float(torso.position[2].item() > 0.3)

        self.prev_pos = torso.position.clone()
        return vel_reward + stability - energy + 0.5 * height_ok

    def _is_done(self):
        torso = self.sim.bodies[self.torso_idx]
        fallen = torso.position[2].item() < 0.1
        return fallen or self.step_count >= self.max_steps

    @property
    def observation_space_dim(self):
        return 3 + 3 + 4 + 3 + self.ACTION_DIM + self.ACTION_DIM  # 38

    @property
    def action_space_dim(self):
        return self.ACTION_DIM


class ManipulationEnv(BasePhysicsEnv):
    """Robotic arm manipulation: reach and grasp a target object."""

    ACTION_DIM = 7  # 7-DoF arm

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_pos = None

    def _build_simulator(self):
        self.sim = RigidBodySimulator(gravity=(0., 0., -9.81), dt=self.dt)
        # Arm base
        base = RigidBody(mass=10.0, position=torch.zeros(3), is_static=True)
        self.base_idx = self.sim.add_body(base)
        # End-effector
        ee = RigidBody(mass=0.5, position=torch.tensor([0.5, 0., 0.8]))
        self.ee_idx = self.sim.add_body(ee)
        # Target object
        self.target_pos = np.random.uniform([-0.5, -0.5, 0.1], [0.5, 0.5, 0.5])
        target = RigidBody(mass=0.1, position=torch.tensor(self.target_pos.tolist()))
        self.target_idx = self.sim.add_body(target)
        self.joint_angles = np.zeros(self.ACTION_DIM)

    def _apply_action(self, action):
        delta = np.clip(action, -0.1, 0.1)
        self.joint_angles = np.clip(self.joint_angles + delta, -np.pi, np.pi)
        # FK to compute end-effector position (simplified)
        ee = self.sim.bodies[self.ee_idx]
        ee.position = torch.tensor([
            0.5 * np.cos(self.joint_angles[0]),
            0.5 * np.sin(self.joint_angles[0]),
            0.5 + 0.3 * np.sin(self.joint_angles[1]),
        ], dtype=torch.float32)

    def _get_obs(self):
        ee = self.sim.bodies[self.ee_idx]
        obs = np.concatenate([
            ee.position.numpy(),
            ee.velocity.numpy(),
            self.joint_angles,
            self.target_pos,
        ])
        return obs.astype(np.float32)

    def _compute_reward(self):
        ee_pos = self.sim.bodies[self.ee_idx].position.numpy()
        dist = np.linalg.norm(ee_pos - self.target_pos)
        return float(np.exp(-5.0 * dist))

    @property
    def observation_space_dim(self):
        return 3 + 3 + self.ACTION_DIM + 3  # 16

    @property
    def action_space_dim(self):
        return self.ACTION_DIM
