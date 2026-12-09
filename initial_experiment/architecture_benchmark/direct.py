"""Direct inverse models for a 61-wavelength by 9-angle transmission map."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


NAMES = (
    "direct_mlp", "direct_cnn1d", "direct_resnet1d", "direct_cnn2d",
    "direct_transformer", "direct_ordinal_resnet",
)
EPOCHS = 100
BATCH_SIZE = 64
N_BINS = 16


class ResidualBlock(nn.Module):
    def __init__(self, conv, channels):
        super().__init__()
        self.branch = nn.Sequential(
            conv(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
            conv(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, inputs):
        return F.relu(inputs + self.branch(inputs))


class WavelengthTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        # Each of the 21 tokens describes a local wavelength band at all angles.
        self.patch = nn.Conv1d(9, 24, kernel_size=3, stride=3, padding=1)
        self.position = nn.Parameter(torch.empty(1, 21, 24))
        nn.init.normal_(self.position, std=0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                24, nhead=4, dim_feedforward=64, dropout=0.0,
                activation="gelu", batch_first=True,
            ) for _ in range(2)
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(96, 32),
            nn.ReLU(), nn.Linear(32, 3),
        )

    def forward(self, inputs):
        tokens = self.patch(inputs).transpose(1, 2) + self.position
        for layer in self.layers:
            tokens = layer(tokens)
        return self.head(tokens.transpose(1, 2))


def build_model(name):
    if name == "direct_mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(549, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3),
        )
    if name == "direct_transformer":
        return WavelengthTransformer()
    if name in ("direct_cnn1d", "direct_resnet1d"):
        layers = [nn.Conv1d(9, 20, kernel_size=5, padding=2), nn.ReLU()]
        if name == "direct_resnet1d":
            layers.extend(ResidualBlock(nn.Conv1d, 20) for _ in range(2))
        else:
            layers.extend([nn.Conv1d(20, 20, kernel_size=3, padding=1), nn.ReLU()])
        return nn.Sequential(
            *layers, nn.AdaptiveAvgPool1d(8), nn.Flatten(),
            nn.Linear(160, 32), nn.ReLU(), nn.Linear(32, 3),
        )
    if name in ("direct_cnn2d", "direct_ordinal_resnet"):
        # The first dimension is wavelength; preserve all nine angular positions
        # until pooling for the head.
        layers = [
            nn.Conv2d(1, 16, kernel_size=(5, 3), padding=(2, 1)), nn.ReLU(),
            nn.AvgPool2d((2, 1)),
        ]
        if name == "direct_ordinal_resnet":
            layers.extend(ResidualBlock(nn.Conv2d, 16) for _ in range(2))
            outputs = 3 * N_BINS
        else:
            layers.extend([nn.Conv2d(16, 16, kernel_size=3, padding=1), nn.ReLU()])
            outputs = 3
        return nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d((6, 3)), nn.Flatten(),
            nn.Linear(288, 32), nn.ReLU(), nn.Linear(32, outputs),
        )
    raise ValueError(f"Unknown direct architecture: {name}")


def input_tensor(scaled, name):
    grid = torch.as_tensor(scaled, dtype=torch.float32).reshape(-1, 61, 9)
    if name in ("direct_cnn2d", "direct_ordinal_resnet"):
        return grid.unsqueeze(1)
    if name == "direct_mlp":
        return grid
    return grid.transpose(1, 2).contiguous()


def ordinal_targets(targets, anchors):
    """Give adjacent anchors weights whose weighted mean equals the target."""
    step = anchors[:, 1] - anchors[:, 0]
    location = ((targets - anchors[:, 0]) / step).clamp(0, N_BINS - 1)
    lower = location.floor().long().clamp(max=N_BINS - 2)
    fraction = (location - lower).unsqueeze(-1)
    probs = torch.zeros(*targets.shape, N_BINS)
    probs.scatter_(-1, lower.unsqueeze(-1), 1 - fraction)
    probs.scatter_(-1, (lower + 1).unsqueeze(-1), fraction)
    return probs


def feasible_dimensions(coordinates):
    period, fill, height = coordinates.T
    period = np.clip(period, 200, 1000)
    width = np.clip(period * fill, np.maximum(60, 0.2 * period),
                    np.minimum(period - 60, 0.8 * period))
    return np.column_stack((period, width, np.clip(height, 100, 1200)))


def fit_predict(name, x_train, y_train, x_val, seed):
    """Train without validation labels and return predictions in nm and parameter count."""
    torch.manual_seed(seed)
    input_scaler = StandardScaler().fit(x_train)
    inputs = input_tensor(input_scaler.transform(x_train), name)
    val_inputs = input_tensor(input_scaler.transform(x_val), name)
    period, width, height = y_train.T
    coordinates = np.column_stack((period, width / period, height))
    target_scaler = StandardScaler().fit(coordinates)
    targets = torch.tensor(target_scaler.transform(coordinates), dtype=torch.float32)

    ordinal = name == "direct_ordinal_resnet"
    if ordinal:
        physical_anchors = np.linspace([200, 0.2, 100], [1000, 0.8, 1200], N_BINS)
        anchors = torch.tensor(target_scaler.transform(physical_anchors).T, dtype=torch.float32)
        targets = ordinal_targets(targets, anchors)

    network = build_model(name)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.002)
    # Keep shuffle order identical for different models run with the same seed.
    shuffle = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(inputs), generator=shuffle).split(BATCH_SIZE):
            out = network(inputs[batch])
            if ordinal:
                log_probs = out.reshape(-1, 3, N_BINS).log_softmax(dim=-1)
                cross_entropy = -(targets[batch] * log_probs).sum(dim=-1).mean()
                # The CDF penalty makes errors across more bins more costly.
                cdf_error = (log_probs.exp() - targets[batch]).cumsum(dim=-1)
                loss = cross_entropy + cdf_error.square().mean()
            else:
                loss = F.smooth_l1_loss(out, targets[batch], beta=0.5)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    network.eval()
    with torch.inference_mode():
        pred = network(val_inputs)
        if ordinal:
            probs = pred.reshape(-1, 3, N_BINS).softmax(dim=-1)
            pred = (probs * anchors).sum(dim=-1)
    geometry = feasible_dimensions(target_scaler.inverse_transform(pred.numpy()))
    return geometry, sum(p.numel() for p in network.parameters() if p.requires_grad)
