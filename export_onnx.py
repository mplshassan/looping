import sys
from pathlib import Path

# Force Python to look in the current script's directory for local modules
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from dataset import CHARS, MAX_SEQ_LEN
from models.looped import LoopedTransformer

# 1. Initialize model
vocab_size = len(CHARS)
model = LoopedTransformer(
    vocab_size=vocab_size,
    d_model=128,
    nhead=4,
    dim_feedforward=512,
    max_len=MAX_SEQ_LEN,
    num_loops=4,
)

checkpoint_path = "outputs/checkpoints/benchmark_looped.pt"
model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
model.eval()

# 2. Export to ONNX
dummy_input = torch.zeros((1, 16), dtype=torch.long)
torch.onnx.export(
    model,
    dummy_input,
    "looped_transformer.onnx",
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {1: "seq_len"},
        "logits": {1: "seq_len"},
    },
    opset_version=17,
)
print("Successfully exported looped_transformer.onnx!")
