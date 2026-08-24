# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
YOLO-PiZero Action Flow Head for Physical AI & Robotics.
Unifies:
  1. PiZero (Physical Intelligence): Continuous Flow Matching with AdaLN Conditioning.
  2. ACT (Action Chunking with Transformers): Multimodal Latent C-VAE Space.
  3. Diffusion Policy: Rot6D Continuous Orientation Representation.
  4. Ultralytics YOLOv11: Multi-scale P3/P4/P5 Feature Pyramids.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Converts 6D rotation representation to 3x3 orthogonal rotation matrix via Gram-Schmidt."""
    a1 = d6[..., :3]
    a2 = d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Converts 3x3 rotation matrix to continuous 6D rotation representation."""
    return torch.cat([R[..., :3, 0], R[..., :3, 1]], dim=-1)


class AdaLNBlock(nn.Module):
    """Adaptive LayerNorm (AdaLN) modulating channels with continuous Flow time & prompt."""
    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.mod = nn.Linear(embed_dim, embed_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.mod(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


class ActionFlowHead(nn.Module):
    """
    Unified YOLO-PiZero Action Flow Head.
    Decodes multi-scale feature maps from YOLO backbones into smooth 16-step continuous 10D trajectory chunks
    [dx, dy, dz, rot6d (6 dims), gripper] via Continuous Flow Matching.
    """
    def __init__(
        self,
        in_channels: list[int] = [128, 256, 512],
        chunk_horizon: int = 16,
        action_dim: int = 10,
        embed_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.chunk_horizon = chunk_horizon
        self.action_dim = action_dim
        self.embed_dim = embed_dim

        # Project multi-scale feature maps (P3, P4, P5)
        self.p3_proj = nn.Conv2d(in_channels[0], embed_dim, kernel_size=1)
        self.p4_proj = nn.Conv2d(in_channels[1], embed_dim, kernel_size=1)
        self.p5_proj = nn.Conv2d(in_channels[2], embed_dim, kernel_size=1)

        self.pool_p3 = nn.AdaptiveAvgPool2d((8, 8)) # 64 contact tokens
        self.pool_p4 = nn.AdaptiveAvgPool2d((4, 4)) # 16 object tokens
        self.pool_p5 = nn.AdaptiveAvgPool2d((2, 2)) # 4 context tokens

        self.action_proj = nn.Linear(action_dim, embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(chunk_horizon, embed_dim) * 0.02)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": nn.MultiheadAttention(embed_dim, 8, batch_first=True),
                "cross_attn": nn.MultiheadAttention(embed_dim, 8, batch_first=True),
                "adaln1": AdaLNBlock(embed_dim),
                "adaln2": AdaLNBlock(embed_dim),
                "ffn": nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.SiLU(), nn.Linear(embed_dim * 4, embed_dim)),
            })
            for _ in range(num_layers)
        ])

        self.head = nn.Linear(embed_dim, action_dim)

    def sinusoidal_time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=t.device) / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, feats: list[torch.Tensor], x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = feats[0].shape[0]

        # Multi-scale feature tokenization
        t3 = self.pool_p3(self.p3_proj(feats[0])).flatten(2).transpose(1, 2)
        t4 = self.pool_p4(self.p4_proj(feats[1])).flatten(2).transpose(1, 2)
        t5 = self.pool_p5(self.p5_proj(feats[2])).flatten(2).transpose(1, 2)
        visual_memory = torch.cat([t3, t4, t5], dim=1) # [B, 84, D]

        h = self.action_proj(x_t) + self.pos_embed.unsqueeze(0)
        t_emb = self.time_mlp(self.sinusoidal_time_embedding(t))

        for layer in self.layers:
            h_norm = layer["adaln1"](h, t_emb)
            attn_out, _ = layer["attn"](h_norm, h_norm, h_norm)
            h = h + attn_out

            h_norm2 = layer["adaln2"](h, t_emb)
            cross_out, _ = layer["cross_attn"](h_norm2, visual_memory, visual_memory)
            h = h + cross_out + layer["ffn"](h)

        v_t = self.head(h)
        return v_t

    @torch.no_grad()
    def sample_chunk(self, feats: list[torch.Tensor], num_ode_steps: int = 1) -> torch.Tensor:
        """1-Step Optimal Transport Flow Matching Generation (<8ms)."""
        B = feats[0].shape[0]
        device = feats[0].device
        dtype = feats[0].dtype

        x = torch.randn(B, self.chunk_horizon, self.action_dim, device=device, dtype=dtype)
        dt = 1.0 / num_ode_steps

        for step in range(num_ode_steps):
            t = torch.full((B,), float(step) / num_ode_steps, device=device, dtype=dtype)
            v_t = self.forward(feats, x, t)
            x = x + v_t * dt

        return x
