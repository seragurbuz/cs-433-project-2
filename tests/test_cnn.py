"""Small CPU checks for the spectral layout and the shared regression interface."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import cnn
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


class EnsembleTest(unittest.TestCase):
    def test_short_training_uses_only_training_maps_for_normalization(self):
        maps = torch.full((10, 2, 15, 3), 0.5)
        maps[8:] = 0.9
        sizes = torch.tensor([[450., 180., 420.]]).repeat(10, 1)
        member = cnn.train_member(maps, sizes, torch.arange(8), torch.tensor([8]), {},
                                  seed=71, width=4, epochs=1, peak=0.0018)
        self.assertFalse(member.training)
        torch.testing.assert_close(member.pixel_mean, maps[0])
        torch.testing.assert_close(member.pixel_std, torch.full_like(maps[0], 0.025))
        self.assertTrue(torch.isfinite(member(maps[9:])).all())

    def test_average_and_spread_use_physical_dimensions(self):
        # Mean width is 283.33 nm. Multiplying the mean period by the mean fill gives 250 nm.
        sizes = torch.tensor([[300., 75., 400.], [500., 250., 650.], [700., 525., 900.]])
        targets = cnn.encode(sizes)
        torch.testing.assert_close(cnn.decode(targets), sizes)
        members = [torch.nn.Linear(1, 3) for _ in sizes]
        with torch.no_grad():
            for member, target in zip(members, targets):
                member.bias.copy_(target)
            mean, spread = cnn.Ensemble(members)(torch.zeros(2, 1))
        torch.testing.assert_close(mean, sizes.mean(0).expand(2, 3))
        torch.testing.assert_close(spread, sizes.std(0, unbiased=False).expand(2, 3))

    def test_checkpoint_restores_all_members_on_cpu(self):
        center = torch.rand(2, 15, 3)
        scale = torch.rand_like(center) + 0.1
        model = cnn.Ensemble([cnn.WavelengthCNN(center, scale, width, 3)
                              for _, width, _, _ in cnn.MEMBERS]).eval()
        maps = torch.rand(2, *center.shape)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ensemble.pt"
            torch.save(dict(weights=model.state_dict(), settings=cnn.MEMBERS), path)
            restored = cnn.load_ensemble(path, device="cpu")
        self.assertFalse(restored.training)
        torch.testing.assert_close(restored(maps), model(maps))

    def test_cli_keeps_single_cnn_as_default(self):
        with patch.object(cnn, "run") as single, patch.object(cnn, "run_ensemble") as ensemble:
            with patch("sys.argv", ["cnn.py"]):
                cnn.main()
            ensemble.assert_not_called()
            with patch("sys.argv", ["cnn.py", "--ensemble", "--plain", "--epochs", "2", "--load"]):
                cnn.main()
            single.assert_called_once()
            self.assertEqual(single.call_args.kwargs["epochs"], cnn.EPOCHS)
            ensemble.assert_called_once_with(True, 2, True)
