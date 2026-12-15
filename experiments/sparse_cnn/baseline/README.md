# Earlier predictors on the same five folds

The files in [results](results/) contain one prediction per held-out grating, grouped by fold. The [original CNN](cnn.py) used both 61 × 9 images, 20 convolutional channels, two residual blocks, a 32-unit hidden layer and 100 epochs. The [CPU replay](../ablation/original_check/README.md) verifies its archived predictions.

The forward reference used paired 301 × 51 images over 1,000–1,600 nm and 0–50° and a learned forward model followed by inverse search. This folder includes its archived fold predictions for context only. Those runs preceded the separate 100-epoch model in the [dense MLP study](../../dense_mlp/README.md). The forward model used a different sampling grid, so its comparison with the direct CNN measures the complete pipelines.
