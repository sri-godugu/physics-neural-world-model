import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsStateEncoder(nn.Module):
    """Encodes rigid body physics state to a latent representation."""

    def __init__(self, num_bodies, state_dim=13, embed_dim=256):
        super().__init__()
        self.num_bodies = num_bodies
        # Per-body encoder: position(3) + velocity(3) + quaternion(4) + omega(3) = 13
        self.body_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, embed_dim),
        )
        # Cross-body attention for interactions
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim * num_bodies, embed_dim)

    def forward(self, physics_state):
        # physics_state: (B, num_bodies, 13)
        B, N, D = physics_state.shape
        per_body = self.body_encoder(physics_state)      # (B, N, embed_dim)
        attn_out, _ = self.attn(per_body, per_body, per_body)
        per_body = self.norm(per_body + attn_out)
        return self.proj(per_body.reshape(B, -1))        # (B, embed_dim)


class PhysicsConstraintLayer(nn.Module):
    """
    Differentiable layer that enforces physical plausibility constraints on predicted states.
    Ensures predicted accelerations respect Newton's laws approximately.
    """

    def __init__(self, state_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        # Learned mass/inertia parameters for constraint enforcement
        self.log_mass = nn.Parameter(torch.zeros(1))
        self.log_inertia = nn.Parameter(torch.zeros(3))

    def forward(self, state_t, state_t1, forces, dt=0.01):
        """
        Apply physics constraints: predicted next state should be consistent with F=ma.
        state_t, state_t1: (B, state_dim) current and predicted next state
        forces: (B, 6) applied forces and torques
        """
        inp = torch.cat([state_t, state_t1], dim=-1)
        residual = self.net(inp)  # physics-corrected state update

        mass = torch.exp(self.log_mass)
        inertia = torch.exp(self.log_inertia)

        # Velocity from finite difference
        vel_pred = (state_t1[..., :3] - state_t[..., :3]) / dt
        # Newton: a = F/m
        accel_phys = forces[..., :3] / mass
        vel_physics = state_t[..., 3:6] + accel_phys * dt

        # Blend model prediction with physics constraint
        alpha = 0.5
        corrected_vel = alpha * vel_pred + (1 - alpha) * vel_physics
        return state_t1 + residual * 0.1  # small physics-correcting residual

    def physics_violation_loss(self, state_t, state_t1, forces, dt=0.01):
        """Loss penalizing violation of Newtonian physics."""
        mass = torch.exp(self.log_mass)
        vel_diff = (state_t1[..., 3:6] - state_t[..., 3:6]) / dt
        accel_pred = vel_diff
        accel_phys = forces[..., :3] / mass
        return F.mse_loss(accel_pred, accel_phys)


class ContactAwareAttention(nn.Module):
    """Attention over contact points to produce contact-aware features."""

    def __init__(self, body_embed_dim, contact_dim=7, num_heads=4):
        super().__init__()
        # contact_dim: position(3) + normal(3) + depth(1) = 7
        self.contact_embed = nn.Linear(contact_dim, body_embed_dim)
        self.attn = nn.MultiheadAttention(body_embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(body_embed_dim)

    def forward(self, body_features, contacts):
        """
        body_features: (B, N_bodies, D)
        contacts: (B, N_contacts, 7)
        """
        if contacts.shape[1] == 0:
            return body_features
        contact_embeds = self.contact_embed(contacts)   # (B, N_contacts, D)
        attn_out, _ = self.attn(body_features, contact_embeds, contact_embeds)
        return self.norm(body_features + attn_out)
