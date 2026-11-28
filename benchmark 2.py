import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from dataset import CHAR_TO_IDX, MAX_SEQ_LEN, PAD_IDX, PolynomialDataset
from deep_model import DeepTransformer
from eval import exact_match
from model import LoopedTransformer


def count_parameters(model: nn.Module) -> int:
    """Returns the total number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_evaluate_model(
    model_name: str,
    model: nn.Module,
    dataloader: DataLoader,
    test_set: PolynomialDataset,
    device: torch.device,
    epochs: int = 30
) -> tuple[float, float]:
    """Trains a model for a given number of epochs and returns final loss and training time."""
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    train_time = 0.0
    final_loss = 0.0

    print(f"\n--- training {model_name} ---")
    for epoch in range(epochs):
        # only time the training itself, not the periodic generation checks
        epoch_start = time.time()
        total_loss = 0.0
        for batch_inputs, batch_labels in dataloader:
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(batch_inputs)

            loss = criterion(
                logits.view(-1, len(CHAR_TO_IDX)),
                batch_labels.view(-1)
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        train_time += time.time() - epoch_start

        final_loss = total_loss / len(dataloader)
        print(f"{model_name} | epoch {epoch + 1}/{epochs} | loss: {final_loss:.4f}")

        # every few epochs, check real generation on inputs the model has never seen
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            acc, clean = exact_match(model, test_set, device)
            print(f"  held-out exact match: {acc * 100:.1f}% | stopped cleanly: {clean * 100:.1f}%")
            model.train()

    return final_loss, train_time


def run_benchmark() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"using device: {device}")

    # shared hyperparameters
    batch_size = 64
    epochs = 30
    num_samples = 50000
    vocab_size = len(CHAR_TO_IDX)
    d_model = 128
    nhead = 4
    dim_feedforward = 512
    max_len = MAX_SEQ_LEN

    print(f"generating dataset ({num_samples:,} samples)...")
    dataset = PolynomialDataset(num_samples=num_samples, max_len=max_len, split="train")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    test_set = PolynomialDataset(num_samples=1000, max_len=max_len, split="test")

    # 1. Instantiate LoopedTransformer (4 loops sharing core weights)
    looped_model = LoopedTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        max_len=max_len,
        num_loops=4
    ).to(device)

    # 2. Instantiate DeepTransformer (8 independent layers)
    deep_model = DeepTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        max_len=max_len,
        num_layers=8
    ).to(device)

    # Compare parameter counts
    looped_params = count_parameters(looped_model)
    deep_params = count_parameters(deep_model)

    print("\n" + "=" * 40)
    print("MODEL ARCHITECTURE COMPARISON:")
    print(f"  LoopedTransformer (4 loops): {looped_params:,} parameters")
    print(f"  DeepTransformer (8 layers):   {deep_params:,} parameters")
    print(f"  Parameter reduction:          {(1 - looped_params/deep_params)*100:.1f}% fewer params in Looped")
    print("=" * 40)

    # Train and benchmark both models
    looped_loss, looped_time = train_and_evaluate_model("LoopedTransformer", looped_model, dataloader, test_set, device, epochs)
    torch.save(looped_model.state_dict(), "benchmark_looped.pt")

    deep_loss, deep_time = train_and_evaluate_model("DeepTransformer", deep_model, dataloader, test_set, device, epochs)
    torch.save(deep_model.state_dict(), "benchmark_deep.pt")
    print("\nmodels saved to benchmark_looped.pt and benchmark_deep.pt")

    # real generation quality on held-out inputs (loss alone hides stopping + generalization)
    looped_acc, _ = exact_match(looped_model, test_set, device)
    deep_acc, _ = exact_match(deep_model, test_set, device)

    # Final Summary Table
    print("\n" + "=" * 64)
    print("BENCHMARK RESULTS SUMMARY:")
    print(f"{'Model':<20} | {'Parameters':<12} | {'Final Loss':<10} | {'Held-out EM':<11} | {'Time (s)':<8}")
    print("-" * 64)
    print(f"{'LoopedTransformer':<20} | {looped_params:<12,} | {looped_loss:<10.4f} | {looped_acc * 100:<10.1f}% | {looped_time:<8.1f}")
    print(f"{'DeepTransformer':<20} | {deep_params:<12,} | {deep_loss:<10.4f} | {deep_acc * 100:<10.1f}% | {deep_time:<8.1f}")
    print("=" * 64)


if __name__ == "__main__":
    run_benchmark()
