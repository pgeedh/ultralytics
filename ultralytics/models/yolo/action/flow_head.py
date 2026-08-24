# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Riemannian SE(3) Continuous Flow Matching Action Head for Physical AI & Robotics.
Integrates into Ultralytics YOLO feature pyramids for 100Hz closed-loop robotic control.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def skew_symmetric_3d(v: torch.Tensor) -> torch.Tensor:
    """Hat operator: maps vector w in R^3 to skew-symmetric matrix in so(3)."""
    zeros = torch.zeros_like(v[..., 0])
    w0, w1, w2 = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([zeros, -w2, w1], dim=-1)
    row1 = torch.stack([w2, zeros, -w0], dim=-1)
    row2 = torch.stack([-w1, w0, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp_map(w: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Rodrigues formula exponential map: exp: so(3) -> SO(3)."""
    theta = torch.norm(w, dim=-1, keepdim=True).unsqueeze(-1)
    w_hat = skew_symmetric_3d(w)
    near_zero = theta < eps
    safe_theta = torch.where(near_zero, torch.ones_like(theta), theta)
    sin_term = torch.where(near_zero, 1.0 - (theta**2) / 6.0, torch.sin(safe_theta) / safe_theta)
    cos_term = torch.where(near_zero, 0.5 - (theta**2) / 24.0, (1.0 - torch.cos(safe_theta)) / (safe_theta**2))
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand(w.shape[:-1] + (3, 3))
    w_hat_sq = torch.matmul(w_hat, w_hat)
    return eye + sin_term * w_hat + cos_term * w_hat_sq


def se3_exp_map(xi: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exponential map on SE(3): exp: se(3) -> SE(3)."""
    v = xi[..., :3]
    w = xi[..., 3:]
    R = so3_exp_map(w, eps=eps)
    theta = torch.norm(w, dim=-1, keepdim=True).unsqueeze(-1)
    w_hat = skew_symmetric_3d(w)
    w_hat_sq = torch.matmul(w_hat, w_hat)
    eye = torch.eye(3, device=xi.device, dtype=xi.dtype).expand(xi.shape[:-1] + (3, 3))

    near_zero = theta < eps
    safe_theta = torch.where(near_zero, torch.ones_like(theta), theta)
    c1 = torch.where(near_zero, 0.5 - (theta**2) / 24.0, (1.0 - torch.cos(safe_theta)) / (safe_theta**2))
    c2 = torch.where(near_zero, 1.0 / 6.0 - (theta**2) / 120.0, (safe_theta - torch.sin(safe_theta)) / (safe_theta**3))
    V = eye + c1 * w_hat + c2 * w_hat_sq
    t_vec = torch.matmul(V, v.unsqueeze(-1)).squeeze(-1)

    T = torch.zeros(xi.shape[:-1] + (4, 4), device=xi.device, dtype=xi.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t_vec
    T[..., 3, 3] = 1.0
    return T


def pose7_to_se3_matrix(pose: torch.Tensor) -> torch.Tensor:
    """Converts 7D pose [x, y, z, qx, qy, qz, qw] to 4x4 SE(3) matrix."""
    trans = pose[..., :3]
    quat = F.normalize(pose[..., 3:7], dim=-1)
    qx, qy, qz, qw = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]

    r00 = 1.0 - 2.0 * (qy**2 + qz**2)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx**2 + qz**2)
    r12 = 2.0 * (qy * qz - qx * qw)
    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx**2 + qy**2)

    R = torch.stack([torch.stack([r00, r01, r02], dim=-1), torch.stack([r10, r11, r12], dim=-1), torch.stack([r20, r21, r22], dim=-1)], dim=-2)
    T = torch.zeros(pose.shape[:-1] + (4, 4), device=pose.device, dtype=pose.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = trans
    T[..., 3, 3] = 1.0
    return T


def se3_matrix_to_pose7(T: torch.Tensor) -> torch.Tensor:
    """Converts 4x4 SE(3) matrix to 7D pose [x, y, z, qx, qy, qz, qw]."""
    trans = T[..., :3, 3]
    R = T[..., :3, :3]
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    qw = 0.5 * torch.sqrt(torch.clamp(1.0 + trace, min=1e-8))
    qx = (R[..., 2, 1] - R[..., 1, 2]) / (4.0 * qw + 1e-8)
    qy = (R[..., 0, 2] - R[..., 2, 0]) / (4.0 * qw + 1e-8)
    qz = (R[..., 1, 0] - R[..., 0, 1]) / (4.0 * qw + 1e-8)
    quat = F.normalize(torch.stack([qx, qy, qz, qw], dim=-1), dim=-1)
    return torch.cat([trans, quat], dim=-1)


class ActionFlowHead(nn.Module):
    """
    Ultralytics YOLO Action Flow Head.
    Decodes multi-scale feature maps from YOLO backbones into smooth 16-step continuous 6DoF trajectory chunks.
    """
    def __init__(
        self,
        in_channels: list[int] = [128, 256, 512],
        chunk_horizon: int = 16,
        action_dim: int = 8,
        embed_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.chunk_horizon = chunk_horizon
        self.action_dim = action_dim
        self.embed_dim = embed_dim

        # Project multi-scale feature maps (P3, P4, P5)
        self.p3_proj = nn.Conv2d(in_channels[0], embed_dim, kernel_size=1)
        self.p4_proj = nn.Conv2d(in_channels[1], embed_dim, kernel_size=1)
        self.p5_proj = nn.Conv2d(in_channels[2], embed_dim, kernel_size=1)

        self.pool_p3 = nn.AdaptiveAvgPool2d((8, 8))
        self.pool_p4 = nn.AdaptiveAvgPool2d((4, 4))
        self.pool_p5 = nn.AdaptiveAvgPool2d((2, 2))

        self.action_proj = nn.Linear(action_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(chunk_horizon, embed_dim) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            activation="silu",
            batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.vel_head = nn.Linear(embed_dim, 6 + (action_dim - 7 if action_dim >= 7 else 0))

    def forward(self, feats: list[torch.Tensor], x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = feats[0].shape[0]
        # Multi-scale pooling
        t3 = self.pool_p3(self.p3_proj(feats[0])).flatten(2).transpose(1, 2)
        t4 = self.pool_p4(self.p4_proj(feats[1])).flatten(2).transpose(1, 2)
        t5 = self.pool_p5(self.p5_proj(feats[2])).flatten(2).transpose(1, 2)
        visual_memory = torch.cat([t3, t4, t5], dim=1)

        a_emb = self.action_proj(x_t) + self.pos_embed.unsqueeze(0)
        out = self.transformer(tgt=a_emb, memory=visual_memory)
        v_t = self.vel_head(out)
        return v_t

    @torch.no_grad()
    def sample_chunk(self, feats: list[torch.Tensor], num_ode_steps: int = 1) -> torch.Tensor:
        B = feats[0].shape[0]
        device = feats[0].device
        dtype = feats[0].dtype

        x = torch.zeros(B, self.chunk_horizon, self.action_dim, device=device, dtype=dtype)
        x[..., 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtype)

        dt = 1.0 / num_ode_steps
        for step in range(num_ode_steps):
            t = torch.full((B,), float(step) / num_ode_steps, device=device, dtype=dtype)
            v_t = self.forward(feats, x, t)

            # Translation step
            x[..., :3] = x[..., :3] + v_t[..., :3] * dt

            # Rotation step
            R_curr = pose7_to_se3_matrix(x)[..., :3, :3]
            R_delta = se3_exp_map(torch.cat([torch.zeros_like(v_t[..., :3]), v_t[..., 3:6] * dt], dim=-1))[..., :3, :3]
            R_next = torch.matmul(R_curr, R_delta)

            T_temp = torch.eye(4, device=device, dtype=dtype).expand(B, self.chunk_horizon, 4, 4).clone()
            T_temp[..., :3, :3] = R_next
            T_temp[..., :3, 3] = x[..., :3]
            x[..., 3:7] = se3_matrix_to_pose7(T_temp)[..., 3:7]

            if self.action_dim > 7:
                x[..., 7:] = torch.clamp(x[..., 7:] + v_t[..., 6:] * dt, 0.0, 1.0)

        return x
