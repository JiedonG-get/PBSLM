import unittest

import torch
from torch import nn

from models.protected_residual import GrowingReadout


class ProtectedResidualTests(unittest.TestCase):
    def test_protects_entire_encoded_span_after_training(self):
        torch.manual_seed(23)
        points = torch.tensor([[1., 1., 0.], [0., 0., 1.]], dtype=torch.float64)
        old = torch.tensor([[4., 4., -7.], [-8., -8., 2.]], dtype=torch.float64)
        new = torch.tensor([[3., -2., 1.], [-4., 7., 2.]], dtype=torch.float64)
        model = GrowingReadout(nn.Linear(3, 2, dtype=torch.float64), 3, 2)
        before = model(old).detach()
        before_new = model(new).detach()
        branch = model.grow(points, 8)
        torch.testing.assert_close(model(old), before, rtol=0, atol=0)
        optimizer = torch.optim.SGD(branch.parameters(), lr=0.01)
        for _ in range(20):
            optimizer.zero_grad()
            (model(new) - before_new - 1).square().mean().backward()
            optimizer.step()
        torch.testing.assert_close(model(old), before, rtol=0, atol=1e-12)
        self.assertGreater(float((model(new).detach() - before_new).abs().max()), 0.1)

    def test_full_span_rejects_without_changing_the_existing_model(self):
        base = nn.Linear(3, 2, dtype=torch.float64)
        model = GrowingReadout(base, 3, 2)
        with self.assertRaisesRegex(ValueError, "span the input"):
            model.grow(torch.eye(3, dtype=torch.float64), 8)
        self.assertEqual(len(model.branches), 0)
        self.assertTrue(base.weight.requires_grad)

    def test_lift_restores_capacity_and_keeps_lift_parameters_frozen(self):
        model = GrowingReadout(nn.Linear(3, 2, dtype=torch.float64), 3, 2)
        points = torch.eye(3, dtype=torch.float64)
        reference = model(points).detach()
        branch = model.grow(points, 8, lifted_features=5)
        self.assertEqual(branch.basis.shape, (8, 5))
        self.assertFalse(branch.lift.weight.requires_grad)
        with torch.no_grad():
            branch.output.weight.fill_(1.0)
            torch.testing.assert_close(model(points), reference, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
