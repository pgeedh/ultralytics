# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Action Predictor for Physical AI & Robotics.
Predicts 100Hz closed-loop continuous SE(3) trajectory chunks from live camera frames.
"""

from __future__ import annotations

import torch
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results


class ActionPredictor(BasePredictor):
    """
    ActionPredictor for predicting 16-step 6DoF trajectory chunks with YOLO-Action.
    """
    def postprocess(self, preds, img, orig_imgs):
        """
        Post-processes raw trajectory chunk tensor into Ultralytics Results object.
        """
        results = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            r = Results(orig_img=orig_img, path=self.batch[0][i] if self.batch else "")
            r.action_chunk = pred  # [H, action_dim]
            results.append(r)
        return results
