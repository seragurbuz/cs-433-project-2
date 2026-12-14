"""Small CPU checks for the spectral layout and the shared regression interface."""
import unittest

import torch

from cnn import GeometryCNN


class WavelengthCNNTest(unittest.TestCase):
    def test_filters_see_adjacent_te_tm_pairs_at_each_angle(self):
        mean = torch.ones(2, 15, 3)
        model = GeometryCNN(mean, 2 * mean, width=4)
        maps = torch.arange(2 * mean.numel(), dtype=torch.float32).reshape(2, *mean.shape)
        inputs = []
        model.encoder[0].register_forward_pre_hook(lambda layer, args: inputs.append(args[0]))
        model(maps)

        expected = torch.stack([maps[:, pol, :, angle] for angle in range(3) for pol in (0, 1)], dim=1)
        torch.testing.assert_close(inputs[0], (expected - 1) / 2)

    def test_geometry_and_variance_outputs(self):
        mean = torch.zeros(2, 151, 41)
        model = GeometryCNN(mean, torch.ones_like(mean))
        values, variances = model(torch.randn(2, *mean.shape))
        self.assertEqual(values.shape, (2, 3))
        self.assertEqual(variances.shape, values.shape)
        self.assertTrue(torch.isfinite(values).all())
        self.assertTrue(torch.isfinite(variances).all())
        self.assertTrue((variances > 0).all())

        loss = torch.nn.functional.gaussian_nll_loss(values, torch.zeros_like(values), variances)
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
