import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import List, Optional


def quat_multiply(q1, q2):
    """Hamilton product of two quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)


def quat_normalize(q):
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def quat_to_rotation_matrix(q):
    """Convert quaternion (w, x, y, z) to 3×3 rotation matrix."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = torch.stack([
        1 - 2*(y*y + z*z),   2*(x*y - w*z),       2*(x*z + w*y),
        2*(x*y + w*z),       1 - 2*(x*x + z*z),   2*(y*z - w*x),
        2*(x*z - w*y),       2*(y*z + w*x),        1 - 2*(x*x + y*y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)
    return R


def angular_vel_to_quat_deriv(q, omega):
    """dq/dt = 0.5 * [0, omega] * q"""
    omega_quat = torch.cat([torch.zeros(*omega.shape[:-1], 1, device=omega.device), omega], dim=-1)
    return 0.5 * quat_multiply(omega_quat, q)


@dataclass
class RigidBody:
    """Single rigid body with full 6-DoF state."""
    mass: float = 1.0
    position: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    velocity: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    orientation: torch.Tensor = field(default_factory=lambda: torch.tensor([1., 0., 0., 0.]))
    angular_velocity: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    inertia_tensor: torch.Tensor = field(default_factory=lambda: torch.eye(3))
    force_accumulator: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    torque_accumulator: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    is_static: bool = False

    @property
    def inv_mass(self):
        return 0.0 if self.is_static else 1.0 / self.mass

    @property
    def inv_inertia_world(self):
        if self.is_static:
            return torch.zeros(3, 3)
        R = quat_to_rotation_matrix(self.orientation)
        inv_I_body = torch.linalg.inv(self.inertia_tensor)
        return R @ inv_I_body @ R.T

    def apply_force(self, force: torch.Tensor, point: Optional[torch.Tensor] = None):
        self.force_accumulator = self.force_accumulator + force
        if point is not None:
            r = point - self.position
            self.torque_accumulator = self.torque_accumulator + torch.cross(r, force)

    def apply_impulse(self, impulse: torch.Tensor, point: Optional[torch.Tensor] = None):
        if self.is_static:
            return
        self.velocity = self.velocity + impulse * self.inv_mass
        if point is not None:
            r = point - self.position
            self.angular_velocity = self.angular_velocity + self.inv_inertia_world @ torch.cross(r, impulse)

    def clear_forces(self):
        self.force_accumulator = torch.zeros(3, device=self.position.device)
        self.torque_accumulator = torch.zeros(3, device=self.position.device)

    def integrate(self, dt: float, gravity: torch.Tensor):
        if self.is_static:
            return
        # Semi-implicit Euler integration
        total_force = self.force_accumulator + gravity * self.mass
        self.velocity = self.velocity + total_force * (self.inv_mass * dt)
        self.position = self.position + self.velocity * dt

        total_torque = self.torque_accumulator
        inv_I = self.inv_inertia_world
        alpha = inv_I @ (total_torque - torch.cross(self.angular_velocity,
                                                      self.inertia_tensor @ self.angular_velocity))
        self.angular_velocity = self.angular_velocity + alpha * dt
        dq = angular_vel_to_quat_deriv(self.orientation, self.angular_velocity)
        self.orientation = quat_normalize(self.orientation + dq * dt)
        self.clear_forces()


class RigidBodySimulator:
    """Multi-body rigid body simulator with differentiable dynamics."""

    def __init__(self, gravity=(0., 0., -9.81), dt=0.01, substeps=4):
        self.gravity = torch.tensor(gravity, dtype=torch.float32)
        self.dt = dt
        self.substeps = substeps
        self.bodies: List[RigidBody] = []

    def add_body(self, body: RigidBody) -> int:
        self.bodies.append(body)
        return len(self.bodies) - 1

    def step(self, contact_solver=None):
        sub_dt = self.dt / self.substeps
        for _ in range(self.substeps):
            if contact_solver:
                contacts = contact_solver.detect_contacts(self.bodies)
                contact_solver.resolve_contacts(contacts, sub_dt)
            for body in self.bodies:
                body.integrate(sub_dt, self.gravity)

    def get_state(self) -> torch.Tensor:
        states = []
        for body in self.bodies:
            state = torch.cat([
                body.position,
                body.velocity,
                body.orientation,
                body.angular_velocity,
            ])
            states.append(state)
        return torch.stack(states) if states else torch.empty(0, 13)

    def set_state(self, state: torch.Tensor):
        for i, body in enumerate(self.bodies):
            s = state[i]
            body.position = s[:3]
            body.velocity = s[3:6]
            body.orientation = quat_normalize(s[6:10])
            body.angular_velocity = s[10:13]

    @property
    def num_bodies(self):
        return len(self.bodies)
