from pathlib import Path

import torch
from torch import nn

from dataset import CHAR_TO_IDX, MAX_SEQ_LEN
from models.deep import DeepTransformer
from models.looped import LoopedTransformer

D_MODEL = 128
NHEAD = 4
DIM_FEEDFORWARD = 512
LOOPED_NUM_LOOPS = 4
DEEP_NUM_LAYERS = 8

ROOT = Path(__file__).parent
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
RESULTS_DIR = ROOT / "outputs" / "results"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(name: str, num_loops: int = LOOPED_NUM_LOOPS) -> nn.Module:
    shared = dict(
        vocab_size=len(CHAR_TO_IDX),
        d_model=D_MODEL,
        nhead=NHEAD,
        dim_feedforward=DIM_FEEDFORWARD,
        max_len=MAX_SEQ_LEN,
    )
    if name == "looped":
        return LoopedTransformer(**shared, num_loops=num_loops)
    if name == "deep":
        return DeepTransformer(**shared, num_layers=DEEP_NUM_LAYERS)
    raise ValueError(f"unknown model: {name!r}")


def checkpoint_path(name: str) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return CHECKPOINT_DIR / f"benchmark_{name}.pt"
