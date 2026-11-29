# *looping*

Compares a weight-shared **Looped Transformer** (`prelude -> core x N -> coda` with a learned gate) against a standard **8-layer Transformer** on symbolic polynomial differentiation ($4x^3 + 2x^2 + 5x \rightarrow 12x^2 + 4x + 5$).

## Setup & Usage

Requires PyTorch (runs on CUDA, Apple MPS, or CPU). Run `benchmark.py` first, since the other scripts load its checkpoints.

```bash
uv sync                     # or: pip install torch
uv run benchmark.py         # train both models & save checkpoints
uv run evaluate.py looped   # inspect generations & held-out accuracy
uv run sweep.py eval        # vary loop count at inference (k = 1, 2, 4, 8)
uv run sweep.py train       # retrain fresh models for each loop count
```

## Project Layout

* `config.py` & `dataset.py` — hyperparameters, polynomial generator, tokenizer, and hash-based train/test split
* `models/` — `looped.py` (`LoopedTransformer`) and `deep.py` (`DeepTransformer`)
* `training.py` & `generation.py` — training loop, greedy decoding, and exact-match evaluation
* `benchmark.py`, `evaluate.py`, `sweep.py` — experiment scripts (outputs saved to `outputs/`)
