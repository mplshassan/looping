import torch
from torch import nn

from dataset import (
    BOS_IDX,
    CHAR_TO_IDX,
    EOS_IDX,
    IDX_TO_CHAR,
    MAX_SEQ_LEN,
    PAD_IDX,
    SEP_IDX,
    PolynomialDataset,
    tokenize,
)


def decode_tokens(token_ids: list[int], idx_to_char: dict[int, str]) -> str:
    """Converts token IDs back into a string, stopping at <EOS>."""
    chars = []
    for idx in token_ids:
        if idx == EOS_IDX or idx == PAD_IDX:
            break
        if idx == BOS_IDX or idx == SEP_IDX:
            continue
        chars.append(idx_to_char[idx])
    return "".join(chars).strip()


@torch.no_grad()
def generate(
    model: nn.Module,
    input_strs: list[str],
    device: torch.device,
    max_len: int = MAX_SEQ_LEN
) -> list[tuple[str, bool]]:
    """
    Greedy decoding for a batch of inputs. Each prompt is <BOS> input <SEP>;
    the model generates until <EOS> or the buffer is full.
    Returns (predicted_string, stopped_cleanly) for every input.
    """
    model.eval()

    prompts = [[BOS_IDX] + tokenize(s, CHAR_TO_IDX) + [SEP_IDX] for s in input_strs]
    batch_size = len(prompts)

    # fixed-size buffer; the causal mask keeps the pad tail from affecting
    # earlier positions, so the full buffer can be rerun every step
    buf = torch.full((batch_size, max_len), PAD_IDX, dtype=torch.long)
    for b, prompt in enumerate(prompts):
        buf[b, :len(prompt)] = torch.tensor(prompt, dtype=torch.long)
    buf = buf.to(device)

    prompt_lens = torch.tensor([len(p) for p in prompts], device=device)
    cur = prompt_lens.clone()  # next position to write, per sequence
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)
    rows = torch.arange(batch_size, device=device)

    while True:
        active = ~done & (cur < max_len)
        if not active.any():
            break

        logits = model(buf)

        # the prediction for position cur comes from the logits at cur - 1
        next_tok = logits[rows, cur - 1].argmax(dim=-1)

        buf[rows[active], cur[active]] = next_tok[active]
        done = done | (active & (next_tok == EOS_IDX))
        cur = cur + active.long()

    results = []
    for b in range(batch_size):
        generated = buf[b, prompt_lens[b]:cur[b]].tolist()
        results.append((decode_tokens(generated, IDX_TO_CHAR), bool(done[b].item())))
    return results


def exact_match(
    model: nn.Module,
    dataset: PolynomialDataset,
    device: torch.device,
    num_samples: int = 1000
) -> tuple[float, float]:
    """
    Returns (exact match accuracy, fraction that stopped with <EOS>)
    over the first num_samples pairs of a dataset.
    """
    pairs = dataset.pairs[:num_samples]
    outputs = generate(model, [inp for inp, _ in pairs], device)

    correct = sum(pred == tgt for (pred, _), (_, tgt) in zip(outputs, pairs))
    clean = sum(stopped for _, stopped in outputs)
    return correct / len(pairs), clean / len(pairs)
