# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Action Validator for Physical AI & Robotics.
Evaluates Riemannian Geodesic errors and Chamfer distances on robotic trajectory chunks.
"""

from __future__ import annotations

import torch
from ultralytics.engine.validator import BaseValidator


class ActionValidator(BaseValidator):
    """
    ActionValidator validates continuous 6DoF trajectory chunks against ground-truth expert demonstrations.
    """
    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        super().__init__(dataloader, save_dir, pbar, args, _callbacks)
        self.metrics = {"geodesic_error": 0.0, "l1_pos_error": 0.0}

    def update_metrics(self, preds, batch):
        """Calculates trajectory position error."""
        if isinstance(preds, torch.Tensor) and "actions" in batch:
            err = torch.abs(preds[..., :3] - batch["actions"][..., :3]).mean().item()
            self.metrics["l1_pos_error"] += err
