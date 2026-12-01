import torch
from torch import nn


class ConditionalGRU(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        pad_token_id: int = 0,
        embedding_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.null_label = num_classes

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.label_embedding = nn.Embedding(num_classes + 1, embedding_dim)  # last idx = null/unconditional
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)

    def null_labels(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.full((batch_size,), self.null_label, dtype=torch.long, device=device)

    def drop_labels(
        self,
        labels: torch.Tensor,
        p: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if p == 0:
            return labels
        mask = torch.rand(labels.shape, device=labels.device, generator=generator) < p
        return labels.masked_fill(mask, self.null_label)

    def hidden_states(self, tokens: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens) + self.label_embedding(labels).unsqueeze(1)
        out, _ = self.gru(x)
        return out

    def forward(self, tokens: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.hidden_states(tokens, labels)
        return self.output_projection(self.dropout(h))

    def step(
        self,
        tokens: torch.Tensor,
        labels: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embedding(tokens.unsqueeze(1)) + self.label_embedding(labels).unsqueeze(1)
        out, hidden = self.gru(x, hidden)
        logits = self.output_projection(self.dropout(out.squeeze(1)))
        return logits, hidden