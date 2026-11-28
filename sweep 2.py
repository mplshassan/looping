import csv
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

from benchmark import train_and_evaluate_model
from dataset import CHAR_TO_IDX, MAX_SEQ_LEN, PAD_IDX, PolynomialDataset
from eval import exact_match
from model import LoopedTransformer

# loop counts to test
LOOP_COUNTS = [1, 2, 4, 8]

# training sweep settings (smaller than benchmark.py so 4 trainings stay manageable)
TRAIN_SAMPLES = 20000
TRAIN_EPOCHS = 15

# model config (must match benchmark.py)
D_MODEL = 128
NHEAD = 4
DIM_FEEDFORWARD = 512


@torch.no_grad()
def token_accuracy(model: nn.Module, dataset: PolynomialDataset, device: torch.device, batch_size: int = 256) -> float:
    """
    Teacher-forced accuracy over answer tokens (and <EOS>) only.
    Softer than exact match: one wrong character costs one token, not the whole sample.
    """
    model.eval()
    correct = 0
    total = 0
    for inputs, labels in DataLoader(dataset, batch_size=batch_size):
        inputs = inputs.to(device)
        labels = labels.to(device)

        preds = model(inputs).argmax(dim=-1)
        mask = labels != PAD_IDX
        correct += ((preds == labels) & mask).sum().item()
        total += mask.sum().item()
    return correct / total


def build_model(num_loops: int, device: torch.device) -> LoopedTransformer:
    return LoopedTransformer(
        vocab_size=len(CHAR_TO_IDX),
        d_model=D_MODEL,
        nhead=NHEAD,
        dim_feedforward=DIM_FEEDFORWARD,
        max_len=MAX_SEQ_LEN,
        num_loops=num_loops
    ).to(device)


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["loops", "exact_match", "stopped_cleanly", "token_accuracy"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {path}")


def measure(model: nn.Module, test_set: PolynomialDataset, device: torch.device, loops: int) -> dict:
    acc, clean = exact_match(model, test_set, device, num_samples=len(test_set))
    tok_acc = token_accuracy(model, test_set, device)
    print(f"loops={loops} | exact match: {acc * 100:.1f}% | stopped cleanly: {clean * 100:.1f}% | token acc: {tok_acc * 100:.1f}%")
    return {
        "loops": loops,
        "exact_match": round(acc * 100, 2),
        "stopped_cleanly": round(clean * 100, 2),
        "token_accuracy": round(tok_acc * 100, 2),
    }


def sweep_eval(device: torch.device, test_set: PolynomialDataset) -> None:
    """
    Loads the model trained with 4 loops and changes the loop count at inference only.
    Tests whether the model can use more (or fewer) iterations than it was trained with.
    """
    model = build_model(num_loops=4, device=device)
    model.load_state_dict(torch.load("benchmark_looped.pt", map_location=device))

    rows = []
    for k in LOOP_COUNTS:
        # the forward pass reads num_loops every call, so this just reruns the shared core k times
        model.num_loops = k
        rows.append(measure(model, test_set, device, k))

    write_csv("sweep_eval.csv", rows)


def sweep_train(device: torch.device, test_set: PolynomialDataset) -> None:
    """
    Trains a fresh model for every loop count, then tests it at that same count.
    Isolates how much iteration depth helps when the model is trained for it.
    """
    dataset = PolynomialDataset(num_samples=TRAIN_SAMPLES, split="train")
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    rows = []
    for k in LOOP_COUNTS:
        model = build_model(num_loops=k, device=device)
        train_and_evaluate_model(f"Looped (k={k})", model, dataloader, test_set, device, TRAIN_EPOCHS)
        rows.append(measure(model, test_set, device, k))

    write_csv("sweep_train.csv", rows)


if __name__ == "__main__":
    # usage: uv run sweep.py [eval|train]
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    assert mode in ("eval", "train"), "mode must be 'eval' or 'train'"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"using device: {device}")

    test_set = PolynomialDataset(num_samples=2000, split="test")

    if mode == "eval":
        sweep_eval(device, test_set)
    else:
        sweep_train(device, test_set)
