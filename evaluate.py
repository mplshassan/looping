import sys

import torch

from config import build_model, checkpoint_path, get_device
from dataset import PolynomialDataset
from generation import exact_match, generate


def evaluate(model_name: str = "looped") -> None:
    device = get_device()
    print(f"using device: {device}")

    checkpoint = checkpoint_path(model_name)
    if not checkpoint.exists():
        sys.exit(f"checkpoint not found: {checkpoint}\nrun `uv run benchmark.py` first")

    model = build_model(model_name).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    print(f"loaded {checkpoint}\n")

    test_set = PolynomialDataset(num_samples=1000, split="test")
    train_set = PolynomialDataset(num_samples=1000, split="train")

    num_tests = 5
    print(f"running generation on {num_tests} held-out samples:\n")

    pairs = test_set.pairs[:num_tests]
    outputs = generate(model, [inp for inp, _ in pairs], device)
    for i, ((inp_str, target_str), (predicted_str, stopped)) in enumerate(zip(pairs, outputs)):
        print(f"test {i + 1}:")
        print(f"  input:     {inp_str}")
        print(f"  target:    {target_str}")
        print(f"  predicted: {predicted_str}")
        print(f"  correct:   {predicted_str == target_str} | stopped cleanly: {stopped}")
        print("-" * 40)

    test_acc, test_clean = exact_match(model, test_set, device)
    train_acc, train_clean = exact_match(model, train_set, device)
    print(f"\nexact match (held-out inputs): {test_acc * 100:.1f}% | stopped cleanly: {test_clean * 100:.1f}%")
    print(f"exact match (train inputs):    {train_acc * 100:.1f}% | stopped cleanly: {train_clean * 100:.1f}%")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "looped"
    if name not in ("looped", "deep"):
        sys.exit("usage: evaluate.py [looped|deep]")
    evaluate(name)
