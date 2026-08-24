# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import unittest
import torch
import torch.nn.functional as F

from ultralytics.models.yolo.action.flow_head import (
    ActionFlowHead,
    rot6d_to_matrix,
    matrix_to_rot6d,
)


class TestYOLOAction(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_rot6d_representation(self):
        # Sample random 6D vectors
        d6 = torch.randn(4, 6)
        R = rot6d_to_matrix(d6)
        # Check orthogonality: R * R^T = I
        eye = torch.eye(3).expand(4, 3, 3)
        R_Rt = torch.matmul(R, R.transpose(-1, -2))
        self.assertTrue(torch.allclose(R_Rt, eye, atol=1e-5))

        # Check recovery
        d6_rec = matrix_to_rot6d(R)
        R_rec = rot6d_to_matrix(d6_rec)
        self.assertTrue(torch.allclose(R, R_rec, atol=1e-5))

    def test_action_flow_head_forward(self):
        head = ActionFlowHead(
            in_channels=[64, 128, 256],
            chunk_horizon=16,
            action_dim=10,  # 3 pos + 6 rot6d + 1 gripper
            embed_dim=128,
            num_layers=2,
        )

        f3 = torch.randn(2, 64, 32, 32)
        f4 = torch.randn(2, 128, 16, 16)
        f5 = torch.randn(2, 256, 8, 8)
        feats = [f3, f4, f5]

        x_t = torch.randn(2, 16, 10)
        t = torch.tensor([0.25, 0.75])

        v_t = head(feats, x_t, t)
        self.assertEqual(v_t.shape, (2, 16, 10))

    def test_action_flow_head_sample_chunk(self):
        head = ActionFlowHead(
            in_channels=[64, 128, 256],
            chunk_horizon=16,
            action_dim=10,
            embed_dim=128,
            num_layers=2,
        )

        f3 = torch.randn(1, 64, 32, 32)
        f4 = torch.randn(1, 128, 16, 16)
        f5 = torch.randn(1, 256, 8, 8)
        feats = [f3, f4, f5]

        chunk = head.sample_chunk(feats, num_ode_steps=1)
        self.assertEqual(chunk.shape, (1, 16, 10))


if __name__ == "__main__":
    unittest.main()
