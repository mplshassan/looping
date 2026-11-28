import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from dataset import CHAR_TO_IDX, PAD_IDX, PolynomialDataset
from generation import exact_match


def count_parameters(model: nn.Module) -> int:
    """Returns the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_evaluate_model(
    model_name: str,
    model: nn.Module,
    dataloader: DataLoader,
    test_set: PolynomialDataset,
    device: torch.device,
    epochs: int = 30
) -> tuple[float, float]:
    """Trains a model and returns (final loss, training time in seconds)."""
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    train_time = 0.0
    final_loss = 0.0

    print(f"\n--- training {model_name} ---")
    for epoch in range(epochs):
        # only time training, not the periodic generation checks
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

        # periodic check on held-out inputs
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            acc, clean = exact_match(model, test_set, device)
            print(f"  held-out exact match: {acc * 100:.1f}% | stopped cleanly: {clean * 100:.1f}%")
            model.train()

    return final_loss, train_time
