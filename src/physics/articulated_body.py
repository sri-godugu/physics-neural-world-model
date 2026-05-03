import torch
import torch.nn as nn
from enum import Enum
from typing import List, Optional
from dataclasses import dataclass
from .rigid_body import quat_to_rotation_matrix, quat_multiply, quat_normalize


class JointType(Enum):
    REVOLUTE = 'revolute'
    PRISMATIC = 'prismatic'
    SPHERICAL = 'spherical'
    FIXED = 'fixed'


@dataclass
class Joint:
    joint_type: JointType
    parent_idx: int
    child_idx: int
    axis: torch.Tensor                    # joint axis in local frame
    pos_in_parent: torch.Tensor           # joint position in parent frame
    pos_in_child: torch.Tensor            # joint position in child frame
    angle: torch.Tensor = None            # current joint angle(s)
    velocity: torch.Tensor = None        # joint velocity

    def __post_init__(self):
        if self.angle is None:
            ndof = 3 if self.joint_type == JointType.SPHERICAL else 1
            self.angle = torch.zeros(ndof)
            self.velocity = torch.zeros(ndof)


class ArticulatedBody:
    """Kinematic chain of rigid bodies connected by joints."""

    def __init__(self):
        self.links = []           # (mass, inertia, shape) per link
        self.joints: List[Joint] = []
        self.link_pos = []        # world position per link
        self.link_orient = []     # world orientation (quaternion) per link

    def add_link(self, mass=1.0, inertia=None):
        if inertia is None:
            inertia = torch.eye(3) * mass / 6.0
        self.links.append({'mass': mass, 'inertia': inertia})
        self.link_pos.append(torch.zeros(3))
        self.link_orient.append(torch.tensor([1., 0., 0., 0.]))
        return len(self.links) - 1

    def add_joint(self, joint: Joint):
        self.joints.append(joint)

    def forward_kinematics(self, root_pos, root_orient):
        """Compute world transforms for all links given root pose and joint angles."""
        self.link_pos[0] = root_pos
        self.link_orient[0] = root_orient

        for joint in self.joints:
            parent_pos = self.link_pos[joint.parent_idx]
            parent_R = quat_to_rotation_matrix(self.link_orient[joint.parent_idx])

            if joint.joint_type == JointType.REVOLUTE:
                theta = joint.angle[0]
                cos_t, sin_t = torch.cos(theta), torch.sin(theta)
                ax = joint.axis
                # Rodrigues' rotation formula
                K = torch.tensor([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R_joint = torch.eye(3) + sin_t * K + (1 - cos_t) * (K @ K)
                joint_quat = torch.tensor([
                    torch.cos(theta / 2),
                    *(joint.axis * torch.sin(theta / 2))
                ])
            elif joint.joint_type == JointType.SPHERICAL:
                joint_quat = quat_normalize(joint.angle)  # angle stores quaternion for spherical
                R_joint = quat_to_rotation_matrix(joint_quat)
            else:
                joint_quat = torch.tensor([1., 0., 0., 0.])
                R_joint = torch.eye(3)

            child_pos = parent_pos + parent_R @ joint.pos_in_parent - R_joint @ joint.pos_in_child
            child_orient = quat_normalize(quat_multiply(
                self.link_orient[joint.parent_idx], joint_quat
            ))
            self.link_pos[joint.child_idx] = child_pos
            self.link_orient[joint.child_idx] = child_orient

    def compute_jacobian(self, link_idx, point_in_link):
        """Compute contact Jacobian J such that v_contact = J * qdot."""
        n_dof = len(self.joints)
        J = torch.zeros(3, n_dof)
        world_point = self.link_pos[link_idx] + quat_to_rotation_matrix(
            self.link_orient[link_idx]) @ point_in_link

        for i, joint in enumerate(self.joints):
            if joint.joint_type == JointType.REVOLUTE:
                axis_world = quat_to_rotation_matrix(self.link_orient[joint.parent_idx]) @ joint.axis
                r = world_point - self.link_pos[joint.child_idx]
                J[:, i] = torch.cross(axis_world, r)
        return J

    def get_generalized_coords(self):
        q = torch.cat([j.angle for j in self.joints])
        qdot = torch.cat([j.velocity for j in self.joints])
        return q, qdot

    def set_generalized_coords(self, q, qdot):
        offset = 0
        for joint in self.joints:
            ndof = len(joint.angle)
            joint.angle = q[offset:offset + ndof]
            joint.velocity = qdot[offset:offset + ndof]
            offset += ndof
