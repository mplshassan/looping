import torch
from torch import nn


class DeepTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        max_len: int,
        num_layers: int = 8
    ) -> None:
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)

        self.prelude = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )

        # unshared layers, for comparison with the looped core
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                batch_first=True
            )
            for _ in range(num_layers)
        ])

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

        for layer in self.layers:
            x = layer(x, src_mask=mask, is_causal=True)

        x = self.coda(x, src_mask=mask, is_causal=True)
        return self.fc_out(x)


if __name__ == "__main__":
    model = DeepTransformer(vocab_size=20, d_model=128, nhead=4, dim_feedforward=512, max_len=48)
    dummy_input = torch.randint(0, 20, (2, 47))
    print(f"input shape: {dummy_input.shape}")
    print(f"output shape: {model(dummy_input).shape}")  # expected: (2, 47, 20)
