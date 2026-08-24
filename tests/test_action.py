# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import unittest
import torch
import torch.nn.functional as F

from ultralytics.models.yolo.action.flow_head import (
    ActionFlowHead,
    so3_exp_map,
    se3_exp_map,
    pose7_to_se3_matrix,
    se3_matrix_to_pose7,
)


class TestYOLOAction(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_se3_geometry(self):
        pose = torch.tensor([[0.2, -0.1, 0.5, 0.0, 0.0, 0.0, 1.0]])
        T = pose7_to_se3_matrix(pose)
        pose_rec = se3_matrix_to_pose7(T)
        self.assertTrue(torch.allclose(pose[..., :3], pose_rec[..., :3], atol=1e-5))

    def test_action_flow_head_forward(self):
        head = ActionFlowHead(
            in_channels=[64, 128, 256],
            chunk_horizon=16,
            action_dim=8,
            embed_dim=128,
            num_layers=1,
        )

        f3 = torch.randn(2, 64, 32, 32)
        f4 = torch.randn(2, 128, 16, 16)
        f5 = torch.randn(2, 256, 8, 8)
        feats = [f3, f4, f5]

        x_t = torch.randn(2, 16, 8)
        t = torch.tensor([0.25, 0.75])

        v_t = head(feats, x_t, t)
        self.assertEqual(v_t.shape, (2, 16, 7))

    def test_action_flow_head_sample_chunk(self):
        head = ActionFlowHead(
            in_channels=[64, 128, 256],
            chunk_horizon=16,
            action_dim=8,
            embed_dim=128,
            num_layers=1,
        )

        f3 = torch.randn(1, 64, 32, 32)
        f4 = torch.randn(1, 128, 16, 16)
        f5 = torch.randn(1, 256, 8, 8)
        feats = [f3, f4, f5]

        # Sample 16-step chunk in 1 ODE step
        chunk = head.sample_chunk(feats, num_ode_steps=1)
        self.assertEqual(chunk.shape, (1, 16, 8))


if __name__ == "__main__":
    unittest.main()
