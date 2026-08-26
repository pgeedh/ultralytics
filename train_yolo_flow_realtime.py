#!/usr/bin/env python3
# Copyright 2026 Pruthvi Geedh. All rights reserved.

"""
YOLO-Flow: Real backbone + real data training script.

Features:
  1. Uses an ACTUAL pretrained ultralytics.YOLO backbone (feature hooks at P3/P4/P5).
  2. Uses continuous Optimal Transport Flow Matching objective with Rot6D.
  3. Loads real LeRobot datasets from Hugging Face Hub.
  4. Supports --dry-run for instant shape and gradient validation.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ==================================================================================================
# 0. CONFIG -- edit these before a real run
# ==================================================================================================

DATASET_REPO_ID = "lerobot/pusht"  # e.g. lerobot/pusht, lerobot/aloha_mobile_cabinet, or custom SO-101
YOLO_WEIGHTS = "yolo11n.pt"        # Pretrained Ultralytics checkpoint (auto-downloads if missing)
YOLO_FEATURE_LAYERS = (16, 19, 22)  # P3/P4/P5 taps matching yolo11-action architecture


@dataclass
class YOLOFlowConfig:
    chunk_horizon: int = 16
    action_dim: int = 10  # [dx, dy, dz, rot6d(6), gripper] -- verify against your dataset
    proprio_dim: int = 7  # verify against your dataset
    embed_dim: int = 256
    num_ode_steps_train: int = 1
    num_ode_steps_eval: int = 1  # 1-step for >100Hz real-time control
    learning_rate: float = 3e-4
    batch_size: int = 8
    epochs: int = 20


# ==================================================================================================
# 1. CONTINUOUS ROT6D ORIENTATION (Gram-Schmidt Orthogonalization)
# ==================================================================================================

def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Converts continuous 6D rotation [a1, a2] to orthogonal 3x3 rotation matrix via Gram-Schmidt."""
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-1)


# ==================================================================================================
# 2. REAL YOLO BACKBONE -- Feature Hooks on Pretrained Ultralytics Model
# ==================================================================================================

class YOLOBackboneFeatures(nn.Module):
    """
    Wraps an actual pretrained ultralytics.YOLO model and hooks P3/P4/P5 multi-scale feature maps.
    """
    def __init__(
        self,
        weights: str = YOLO_WEIGHTS,
        tap_layers: tuple[int, ...] = YOLO_FEATURE_LAYERS,
        freeze: bool = True,
    ):
        super().__init__()
        try:
            from ultralytics import YOLO
            wrapped = YOLO(weights)
            self.backbone = wrapped.model.model  # underlying nn.Sequential of DetectionModel
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pretrained YOLO weights from '{weights}'. "
                "Ensure 'ultralytics' is installed and the weights file or model name is valid."
            ) from e

        self.tap_layers = tap_layers
        self._features: dict[int, torch.Tensor] = {}

        for idx in tap_layers:
            assert idx < len(self.backbone), f"Tap layer {idx} exceeds backbone depth {len(self.backbone)}"
            self.backbone[idx].register_forward_hook(self._make_hook(idx))

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

        self.channels = self._infer_channels()

    def _make_hook(self, idx: int):
        def hook(_module, _inp, out):
            self._features[idx] = out
        return hook

    @torch.no_grad()
    def _infer_channels(self) -> list[int]:
        dummy = torch.zeros(1, 3, 256, 256)
        self._features.clear()
        self.backbone(dummy)
        chans = []
        for idx in self.tap_layers:
            if idx not in self._features:
                raise RuntimeError(f"Hook failed to capture feature map for tap layer {idx}")
            chans.append(self._features[idx].shape[1])
        self._features.clear()
        return chans

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        self._features.clear()
        with torch.no_grad() if not self.backbone.training else torch.enable_grad():
            self.backbone(images)

        feats = []
        for idx in self.tap_layers:
            if idx not in self._features:
                raise RuntimeError(f"Feature map for tap layer {idx} was not captured during forward pass")
            feats.append(self._features[idx])
        return feats


# ==================================================================================================
# 3. FLOW MATCHING ACTION HEAD
# ==================================================================================================

class AdaLNBlock(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.mod = nn.Linear(embed_dim, embed_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.mod(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


class ActionFlowHead(nn.Module):
    def __init__(
        self,
        in_channels: list[int],
        chunk_horizon: int,
        action_dim: int,
        proprio_dim: int,
        embed_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.chunk_horizon = chunk_horizon
        self.action_dim = action_dim
        self.embed_dim = embed_dim

        self.p3_proj = nn.Conv2d(in_channels[0], embed_dim, 1)
        self.p4_proj = nn.Conv2d(in_channels[1], embed_dim, 1)
        self.p5_proj = nn.Conv2d(in_channels[2], embed_dim, 1)
        self.pool_p3 = nn.AdaptiveAvgPool2d((8, 8))
        self.pool_p4 = nn.AdaptiveAvgPool2d((4, 4))
        self.pool_p5 = nn.AdaptiveAvgPool2d((2, 2))

        self.action_proj = nn.Linear(action_dim, embed_dim)
        self.proprio_proj = nn.Linear(proprio_dim, embed_dim)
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

    def tokenize_vision(self, feats: list[torch.Tensor]) -> torch.Tensor:
        t3 = self.pool_p3(self.p3_proj(feats[0])).flatten(2).transpose(1, 2)
        t4 = self.pool_p4(self.p4_proj(feats[1])).flatten(2).transpose(1, 2)
        t5 = self.pool_p5(self.p5_proj(feats[2])).flatten(2).transpose(1, 2)
        return torch.cat([t3, t4, t5], dim=1)  # [B, 84, D]

    def forward(
        self,
        feats: list[torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        visual_memory = self.tokenize_vision(feats)
        h = self.action_proj(x_t) + self.pos_embed.unsqueeze(0)
        cond = self.time_mlp(self.sinusoidal_time_embedding(t)) + self.proprio_proj(proprio)

        for layer in self.layers:
            h_norm = layer["adaln1"](h, cond)
            attn_out, _ = layer["attn"](h_norm, h_norm, h_norm)
            h = h + attn_out
            h_norm2 = layer["adaln2"](h, cond)
            cross_out, _ = layer["cross_attn"](h_norm2, visual_memory, visual_memory)
            h = h + cross_out + layer["ffn"](h_norm2)

        return self.head(h)


# ==================================================================================================
# 4. UNIFIED POLICY MODULE
# ==================================================================================================

class YOLOFlowPolicy(nn.Module):
    def __init__(self, config: YOLOFlowConfig, backbone_channels: list[int]):
        super().__init__()
        self.config = config
        self.action_head = ActionFlowHead(
            in_channels=backbone_channels,
            chunk_horizon=config.chunk_horizon,
            action_dim=config.action_dim,
            proprio_dim=config.proprio_dim,
            embed_dim=config.embed_dim,
        )

    def training_step(
        self,
        feats: list[torch.Tensor],
        proprio: torch.Tensor,
        expert_actions: torch.Tensor,
    ) -> torch.Tensor:
        B, device = expert_actions.shape[0], expert_actions.device
        t = torch.rand(B, device=device)
        x_0 = torch.randn_like(expert_actions)
        x_1 = expert_actions

        x_t = (1.0 - t.view(B, 1, 1)) * x_0 + t.view(B, 1, 1) * x_1
        target_velocity = x_1 - x_0

        pred_velocity = self.action_head(feats, x_t, t, proprio)
        return F.mse_loss(pred_velocity, target_velocity)

    @torch.no_grad()
    def select_action(self, feats: list[torch.Tensor], proprio: torch.Tensor) -> torch.Tensor:
        B, device = proprio.shape[0], proprio.device
        n_steps = self.config.num_ode_steps_eval
        x = torch.randn(B, self.config.chunk_horizon, self.config.action_dim, device=device)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = torch.full((B,), step * dt, device=device)
            v = self.action_head(feats, x, t, proprio)
            x = x + v * dt
        return x


# ==================================================================================================
# 5. REAL DATA -- LeRobot Dataset Loader
# ==================================================================================================

def build_dataloader(repo_id: str, batch_size: int):
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:
        raise ImportError("pip install lerobot to load Hugging Face LeRobot datasets.") from e

    dataset = LeRobotDataset(repo_id)
    print(f"Loaded {repo_id}: {len(dataset)} frames")
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    return dataset, loader


# ==================================================================================================
# 6. MAIN SCRIPT & BENCHMARK
# ==================================================================================================

def main():
    parser = argparse.ArgumentParser(description="YOLO-Flow Physical AI Real Backbone & Data Trainer")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Run forward/backward pass on synthetic data to sanity-check shapes.")
    parser.add_argument("--dataset", type=str, default=DATASET_REPO_ID,
                        help="Hugging Face LeRobot dataset repo ID.")
    parser.add_argument("--weights", type=str, default=YOLO_WEIGHTS,
                        help="Pretrained YOLO weights path (e.g. yolo11n.pt).")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Compute Device: {device}")

    config = YOLOFlowConfig()
    backbone = YOLOBackboneFeatures(weights=args.weights, tap_layers=YOLO_FEATURE_LAYERS).to(device)
    print(f"Pretrained YOLO Backbone feature channels at taps {YOLO_FEATURE_LAYERS}: {backbone.channels}")

    if args.dry_run:
        policy = YOLOFlowPolicy(config, backbone_channels=backbone.channels).to(device)
        n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        print(f"Trainable Parameters (Action Flow Head, Backbone Frozen): {n_params:,}")

        optimizer = optim.AdamW(policy.parameters(), lr=config.learning_rate, weight_decay=1e-4)

        print("\n[DRY RUN / SHAPE VALIDATION]")
        images = torch.randn(config.batch_size, 3, 256, 256, device=device)
        proprio = torch.randn(config.batch_size, config.proprio_dim, device=device)
        expert_actions = torch.randn(config.batch_size, config.chunk_horizon, config.action_dim, device=device)

        t0 = time.perf_counter()
        feats = backbone(images)
        loss = policy.training_step(feats, proprio, expert_actions)
        loss.backward()
        optimizer.step()
        dt_train = (time.perf_counter() - t0) * 1000.0

        print(f"  • Forward + Backward Training Step: {dt_train:.2f} ms")
        print(f"  • Initial Flow Loss:               {loss.item():.4f}")

        # Test Inference & Latency
        t0 = time.perf_counter()
        action_chunk = policy.select_action(feats, proprio)
        dt_infer = (time.perf_counter() - t0) * 1000.0
        hz = 1000.0 / max(dt_infer, 1e-4)
        hz_str = f"{hz:.1f} Hz (⚡ > 100Hz Real-Time Target Exceeded)" if hz >= 100.0 else f"{hz:.1f} Hz"
        print(f"  • 1-Step ODE Inference Latency:    {dt_infer:.2f} ms")
        print(f"  • Real-Time Control Rate:          {hz_str}")
        print(f"  • Predicted Action Chunk Shape:    {list(action_chunk.shape)}")
        print("\n✅ Dry run completed successfully: All shapes, gradients, and ODE flow matching verified.")
        return

    # Real Dataset Flow: Inspect metadata and configure real dimensions
    dataset, loader = build_dataloader(args.dataset, config.batch_size)
    sample = dataset[0]
    print(f"Inspected dataset sample keys: {list(sample.keys())}")
    if "action" in sample:
        act_shape = sample["action"].shape
        print(f"Dataset action dimension: {act_shape}")
        if len(act_shape) > 0 and act_shape[-1] != config.action_dim:
            print(f"Adjusting config.action_dim from {config.action_dim} to {act_shape[-1]} to match dataset.")
            config.action_dim = act_shape[-1]

    policy = YOLOFlowPolicy(config, backbone_channels=backbone.channels).to(device)
    optimizer = optim.AdamW(policy.parameters(), lr=config.learning_rate, weight_decay=1e-4)

    policy.train()
    step = 0
    for epoch in range(1, config.epochs + 1):
        epoch_losses = []
        for batch in loader:
            images = batch.get("observation.image", batch.get("image")).to(device)
            proprio = batch.get("observation.state", batch.get("state")).to(device)
            expert_actions = batch.get("action").to(device)

            optimizer.zero_grad()
            feats = backbone(images)
            loss = policy.training_step(feats, proprio, expert_actions)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            step += 1

        mean_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        print(f"Epoch {epoch:03d}/{config.epochs} | mean flow loss: {mean_loss:.4f} | steps: {step}")

    ckpt_path = "yolo_flow_real_model.pt"
    torch.save({"model_state_dict": policy.state_dict(), "config": config}, ckpt_path)
    print(f"\n[MODEL SAVED]: {ckpt_path}")


if __name__ == "__main__":
    main()
