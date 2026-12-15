"""Forward MLP and inverse fitting used in the original grating experiments."""
from pathlib import Path


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Dataset"
DATA = ROOT / "data" / "dense_mlp"
RUNS = ROOT / "runs" / "dense_mlp"
