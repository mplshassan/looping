import csv
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import RESULTS_DIR, build_model, checkpoint_path, get_device
from dataset import PAD_IDX, PolynomialDataset
from generation import exact_match
from training import train_and_evaluate_model

LOOP_COUNTS = [1, 2, 4, 8]

# smaller than benchmark.py so four trainings stay manageable
TRAIN_SAMPLES = 20000
TRAIN_EPOCHS = 15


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


def write_csv(name: str, rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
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
    """Loads the 4-loop model and varies the loop count at inference only."""
    checkpoint = checkpoint_path("looped")
    if not checkpoint.exists():
        sys.exit(f"checkpoint not found: {checkpoint}\nrun `uv run benchmark.py` first")

    model = build_model("looped", num_loops=4).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))

    rows = []
    for k in LOOP_COUNTS:
        model.num_loops = k  # read on every forward pass
        rows.append(measure(model, test_set, device, k))

    write_csv("sweep_eval.csv", rows)


def sweep_train(device: torch.device, test_set: PolynomialDataset) -> None:
    """Trains a fresh model per loop count and tests it at that same count."""
    dataset = PolynomialDataset(num_samples=TRAIN_SAMPLES, split="train")
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    rows = []
    for k in LOOP_COUNTS:
        model = build_model("looped", num_loops=k).to(device)
        train_and_evaluate_model(f"Looped (k={k})", model, dataloader, test_set, device, TRAIN_EPOCHS)
        rows.append(measure(model, test_set, device, k))

    write_csv("sweep_train.csv", rows)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if mode not in ("eval", "train"):
        sys.exit("usage: sweep.py [eval|train]")

    device = get_device()
    print(f"using device: {device}")

    test_set = PolynomialDataset(num_samples=2000, split="test")

    if mode == "eval":
        sweep_eval(device, test_set)
    else:
        sweep_train(device, test_set)
