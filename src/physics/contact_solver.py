import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from .rigid_body import RigidBody


@dataclass
class ContactPoint:
    body_a: int
    body_b: int
    position: torch.Tensor
    normal: torch.Tensor       # points from B to A
    penetration_depth: float
    friction_coeff: float = 0.8
    restitution: float = 0.3
    lambda_n: float = 0.0      # accumulated normal impulse
    lambda_t: torch.Tensor = field(default_factory=lambda: torch.zeros(2))


class ContactSolver:
    """Sequential impulse contact solver (Projected Gauss-Seidel)."""

    def __init__(self, iterations=10, slop=0.005, baumgarte=0.2):
        self.iterations = iterations
        self.slop = slop
        self.baumgarte = baumgarte

    def detect_sphere_sphere(self, bodies, i, j, r_i=0.5, r_j=0.5):
        b_i, b_j = bodies[i], bodies[j]
        d = b_j.position - b_i.position
        dist = d.norm()
        if dist < r_i + r_j:
            normal = d / (dist + 1e-8)
            position = b_i.position + normal * r_i
            penetration = (r_i + r_j) - dist.item()
            return ContactPoint(i, j, position, normal, penetration)
        return None

    def detect_sphere_plane(self, bodies, sphere_idx, plane_normal, plane_d, r=0.5):
        body = bodies[sphere_idx]
        dist = (plane_normal * body.position).sum() - plane_d
        if dist < r:
            position = body.position - plane_normal * dist
            penetration = r - dist.item()
            return ContactPoint(sphere_idx, -1, position, plane_normal, penetration)
        return None

    def detect_contacts(self, bodies: List[RigidBody]) -> List[ContactPoint]:
        contacts = []
        floor_normal = torch.tensor([0., 0., 1.])
        for i, body in enumerate(bodies):
            contact = self.detect_sphere_plane(bodies, i, floor_normal, 0.0, r=0.5)
            if contact:
                contacts.append(contact)
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                contact = self.detect_sphere_sphere(bodies, i, j)
                if contact:
                    contacts.append(contact)
        return contacts

    def _compute_normal_impulse(self, contact: ContactPoint, bodies, dt):
        i, j = contact.body_a, contact.body_b
        b_a = bodies[i]
        b_b = bodies[j] if j >= 0 else None

        r_a = contact.position - b_a.position
        v_a = b_a.velocity + torch.cross(b_a.angular_velocity, r_a)
        v_b = torch.zeros(3) if b_b is None else (
            b_b.velocity + torch.cross(b_b.angular_velocity, contact.position - b_b.position)
        )
        v_rel = (v_a - v_b).dot(contact.normal)

        # Baumgarte stabilization
        bias = -self.baumgarte / dt * max(0.0, contact.penetration_depth - self.slop)

        inv_mass_sum = b_a.inv_mass + (0.0 if b_b is None else b_b.inv_mass)
        ang_a = (b_a.inv_inertia_world @ torch.cross(r_a, contact.normal))
        ang_a_contrib = torch.cross(ang_a, r_a).dot(contact.normal)
        ang_b_contrib = 0.0
        if b_b is not None:
            r_b = contact.position - b_b.position
            ang_b = b_b.inv_inertia_world @ torch.cross(r_b, contact.normal)
            ang_b_contrib = torch.cross(ang_b, r_b).dot(contact.normal)
        eff_mass = inv_mass_sum + ang_a_contrib + ang_b_contrib

        dv = -(1 + contact.restitution) * v_rel + bias
        lambda_n = dv / (eff_mass + 1e-8)

        prev = contact.lambda_n
        contact.lambda_n = max(0.0, prev + lambda_n)
        return contact.lambda_n - prev

    def resolve_contacts(self, contacts: List[ContactPoint], bodies, dt):
        for _ in range(self.iterations):
            for contact in contacts:
                delta_lambda = self._compute_normal_impulse(contact, bodies, dt)
                impulse = contact.normal * delta_lambda
                bodies[contact.body_a].apply_impulse(impulse, contact.position)
                if contact.body_b >= 0:
                    bodies[contact.body_b].apply_impulse(-impulse, contact.position)
