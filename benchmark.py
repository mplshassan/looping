import torch
from torch.utils.data import DataLoader

from config import build_model, checkpoint_path, get_device
from dataset import PolynomialDataset
from generation import exact_match
from training import count_parameters, train_and_evaluate_model


def run_benchmark() -> None:
    device = get_device()
    print(f"using device: {device}")

    batch_size = 64
    epochs = 15
    num_samples = 50000

    print(f"generating dataset ({num_samples:,} samples)...")
    dataset = PolynomialDataset(num_samples=num_samples, split="train")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    test_set = PolynomialDataset(num_samples=1000, split="test")

    looped_model = build_model("looped").to(device)
    deep_model = build_model("deep").to(device)

    looped_params = count_parameters(looped_model)
    deep_params = count_parameters(deep_model)

    print("\n" + "=" * 40)
    print("model architecture comparison:")
    print(f"  LoopedTransformer (4 loops): {looped_params:,} parameters")
    print(f"  DeepTransformer (8 layers):   {deep_params:,} parameters")
    print(f"  Parameter reduction:          {(1 - looped_params / deep_params) * 100:.1f}% fewer params in Looped")
    print("=" * 40)

    looped_loss, looped_time = train_and_evaluate_model("LoopedTransformer", looped_model, dataloader, test_set, device, epochs)
    torch.save(looped_model.state_dict(), checkpoint_path("looped"))

    deep_loss, deep_time = train_and_evaluate_model("DeepTransformer", deep_model, dataloader, test_set, device, epochs)
    torch.save(deep_model.state_dict(), checkpoint_path("deep"))
    print(f"\nmodels saved to {checkpoint_path('looped').parent}")

    # generation quality on held-out inputs; loss alone hides stopping and generalization
    looped_acc, _ = exact_match(looped_model, test_set, device)
    deep_acc, _ = exact_match(deep_model, test_set, device)

    print("\n" + "=" * 64)
    print("benchmark results summary:")
    print(f"{'Model':<20} | {'Parameters':<12} | {'Final Loss':<10} | {'Held-out EM':<11} | {'Time (s)':<8}")
    print("-" * 64)
    print(f"{'LoopedTransformer':<20} | {looped_params:<12,} | {looped_loss:<10.4f} | {looped_acc * 100:<10.1f}% | {looped_time:<8.1f}")
    print(f"{'DeepTransformer':<20} | {deep_params:<12,} | {deep_loss:<10.4f} | {deep_acc * 100:<10.1f}% | {deep_time:<8.1f}")
    print("=" * 64)


if __name__ == "__main__":
    run_benchmark()
