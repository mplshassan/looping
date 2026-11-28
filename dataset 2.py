import random
import zlib

import torch
from torch.utils.data import Dataset

# special tokens first, then the characters that can appear in a polynomial
CHARS = [
    '<PAD>', '<BOS>', '<SEP>', '<EOS>',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'x', '+', '-', '^', '*', ' '
]
CHAR_TO_IDX = {ch: i for i, ch in enumerate(CHARS)}
IDX_TO_CHAR = {i: ch for i, ch in enumerate(CHARS)}
PAD_IDX = CHAR_TO_IDX['<PAD>']
BOS_IDX = CHAR_TO_IDX['<BOS>']
SEP_IDX = CHAR_TO_IDX['<SEP>']
EOS_IDX = CHAR_TO_IDX['<EOS>']

MAX_SEQ_LEN = 48

def generate_polynomial_sample() -> tuple[str, str]:
    """
    Generates a simple polynomial differentiation example:
    Input: "4*x^3 - 2*x^2 + 5*x"
    Target: "12*x^2 - 4*x + 5"
    """
    terms = []
    num_terms = random.randint(2, 3)

    for _ in range(num_terms):
        coeff = random.randint(1, 9)
        power = random.randint(1, 3)
        terms.append((coeff, power))

    # sort by power descending
    terms.sort(key=lambda x: x[1], reverse=True)

    # format input string
    input_str_parts = []
    target_str_parts = []

    for coeff, power in terms:
        # input part
        if power > 1:
            input_str_parts.append(f"{coeff}*x^{power}")
        else:
            input_str_parts.append(f"{coeff}*x")

        # apply power rule
        new_coeff = coeff * power
        new_power = power - 1
        if new_power > 1:
            target_str_parts.append(f"{new_coeff}*x^{new_power}")
        elif new_power == 1:
            target_str_parts.append(f"{new_coeff}*x")
        else:
            target_str_parts.append(f"{new_coeff}")

    input_expr = " + ".join(input_str_parts)
    target_expr = " + ".join(target_str_parts)

    return input_expr, target_expr

def tokenize(text: str, char_to_idx: dict[str, int]) -> list[int]:
    """
    Converts a string into a list of integer IDs (no padding).
    Raises a KeyError on unknown characters instead of silently mapping them to <PAD>.
    """
    return [char_to_idx[ch] for ch in text]

def is_test_input(input_str: str) -> bool:
    """
    Deterministic held-out split by input string (~10% of unique inputs).
    The input space is small (~7.8k unique polynomials), so a split by sample
    would leak: the same input shows up in train and test.
    """
    return zlib.crc32(input_str.encode()) % 10 == 0

def build_example(input_str: str, target_str: str, max_len: int = MAX_SEQ_LEN) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Builds one autoregressive training example from a single sequence:
        <BOS> input <SEP> target <EOS> <PAD>...
    Returns (inputs, labels) where labels are inputs shifted left by one.
    Labels for positions that would predict the prompt are set to <PAD> so the
    loss (ignore_index=PAD_IDX) only trains on the answer and the <EOS> token.
    """
    prompt = [BOS_IDX] + tokenize(input_str, CHAR_TO_IDX) + [SEP_IDX]
    answer = tokenize(target_str, CHAR_TO_IDX) + [EOS_IDX]
    seq = prompt + answer
    assert len(seq) <= max_len, f"sequence too long: {len(seq)} > {max_len}"
    seq = seq + [PAD_IDX] * (max_len - len(seq))

    inputs = seq[:-1]
    labels = seq[1:]

    # <SEP> sits at index len(prompt) - 1; the first position that should
    # predict something is <SEP> itself (it predicts the first target token)
    for j in range(len(prompt) - 1):
        labels[j] = PAD_IDX

    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long)
    )

class PolynomialDataset(Dataset):
    def __init__(self, num_samples: int = 1000, max_len: int = MAX_SEQ_LEN, split: str = "train"):
        assert split in ("train", "test"), "split must be 'train' or 'test'"
        self.num_samples = num_samples
        self.max_len = max_len
        self.data = []

        # keep the raw strings too, eval needs them for generation + exact match
        self.pairs = []

        # generate the dataset upfront (rejection sampling to respect the split)
        while len(self.data) < num_samples:
            inp_str, tgt_str = generate_polynomial_sample()
            if is_test_input(inp_str) != (split == "test"):
                continue

            self.pairs.append((inp_str, tgt_str))
            self.data.append(build_example(inp_str, tgt_str, max_len))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.data[idx]

if __name__ == "__main__":
    inp, tgt = generate_polynomial_sample()
    print(f"Generated Input: {inp}")
    print(f"Generated Target: {tgt}")

    inputs, labels = build_example(inp, tgt)
    print(f"Inputs: {inputs.tolist()}")
    print(f"Labels: {labels.tolist()}")
