import torch
from torch import nn


class LoopedCoreBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int) -> None:
        super().__init__()
        self.attn_ffn_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )

        # learned residual gate, initialized near zero
        self.gate = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_new = self.attn_ffn_layer(x, src_mask=mask, is_causal=True)
        return x + self.gate * x_new


class LoopedTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        max_len: int,
        num_loops: int
    ) -> None:
        super().__init__()
        self.num_loops = num_loops

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)

        self.prelude = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )

        # one block whose weights are reused on every loop
        self.core = LoopedCoreBlock(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward
        )

        self.coda = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )

        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len = x.shape

        x = self.token_embedding(x)
        positions = torch.arange(seq_len, device=x.device)
        x = x + self.pos_embedding(positions)

        # causal mask: position i can only attend to positions <= i
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)

        x = self.prelude(x, src_mask=mask, is_causal=True)

        for _ in range(self.num_loops):
            x = self.core(x, mask)

        x = self.coda(x, src_mask=mask, is_causal=True)
        return self.fc_out(x)
