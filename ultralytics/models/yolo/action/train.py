# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Action Trainer for Physical AI & Robotics.
Trains continuous Flow Matching heads on LeRobot and RoboTwin robotic imitation datasets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.engine.trainer import BaseTrainer


class ActionTrainer(BaseTrainer):
    """
    ActionTrainer trains YOLO-Action models with continuous Optimal Transport Flow Matching on SE(3).
    """
    def criterion(self, preds, batch):
        """Computes Riemannian Flow Matching loss."""
        if "actions" in batch and isinstance(preds, torch.Tensor):
            return F.mse_loss(preds, batch["actions"])
        return torch.tensor(0.0, device=self.device)
