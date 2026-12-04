import unittest

import torch

from sa_moe.train import SPOLoss, evaluate_all


class LossTest(unittest.TestCase):
    def test_spo_loss(self):
        pred, target = torch.tensor([0.0, 1.0, 3.0]), torch.tensor([0.0, 2.0, 3.0])
        mse = ((pred - target) ** 2).mean()
        diff = ((pred[:, None] - pred[None]) - (target[:, None] - target[None])).abs()
        pair = torch.clamp(diff - 0.1, min=0).mean() / 2
        self.assertAlmostEqual(SPOLoss()(pred, target).item(), (mse + 0.5 * pair).item(), places=6)
        self.assertEqual(SPOLoss()(target, target).item(), 0.0)

    def test_metrics(self):
        m = evaluate_all([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(m["SRCC"], 1.0)
        self.assertEqual(evaluate_all([1, 1, 1], [1, 2, 3])["SRCC"], 0.0)


if __name__ == "__main__":
    unittest.main()
