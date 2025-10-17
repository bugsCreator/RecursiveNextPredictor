from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn


class _Expert(nn.Module):
    def __init__(self, embedding_dim: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.rnn = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, embedded: Tensor, hidden: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        output, hidden_out = self.rnn(embedded, hidden)
        return output, hidden_out


class MixtureOfRecursionsModel(nn.Module):
    """A lightweight mixture-of-experts recurrent language model for next-token prediction."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        num_experts: int,
        dropout: float = 0.0,
        layer_norm: bool = False,
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_experts = num_experts

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.experts = nn.ModuleList(
            [_Expert(embedding_dim, hidden_size, num_layers, dropout) for _ in range(num_experts)]
        )
        self.layer_norm = nn.LayerNorm(hidden_size) if layer_norm else None
        self.gating = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, num_experts),
        )
        self.output_proj = nn.Linear(hidden_size, vocab_size)

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for expert in self.experts:
            for name, param in expert.named_parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.zeros_(param)
        for module in self.gating:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.output_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Compute logits for the next token prediction.

        Args:
            input_ids: Tensor of shape (batch_size, seq_len)

        Returns:
            Tensor of shape (batch_size, vocab_size) containing logits for the next token.
        """

        if input_ids.dim() != 2:
            raise ValueError("input_ids must be of shape (batch_size, seq_len)")

        embedded = self.dropout(self.embedding(input_ids))
        expert_outputs = []
        expert_last_hidden = []
        for expert in self.experts:
            output, hidden = expert(embedded)
            expert_outputs.append(output)
            if isinstance(hidden, tuple):  # LSTM compatibility, though we use GRU
                hidden = hidden[0]
            expert_last_hidden.append(hidden[-1])

        stacked_hidden = torch.stack(expert_last_hidden, dim=1)  # (batch, num_experts, hidden)
        mixture_input = stacked_hidden.mean(dim=1)
        gating_logits = self.gating(mixture_input)
        mixture_weights = torch.softmax(gating_logits, dim=-1).unsqueeze(-1)
        mixed_hidden = (stacked_hidden * mixture_weights).sum(dim=1)

        if self.layer_norm is not None:
            mixed_hidden = self.layer_norm(mixed_hidden)

        logits = self.output_proj(mixed_hidden)
        return logits

    @torch.no_grad()
    def generate_next_token(self, input_ids: Tensor, top_k: Optional[int] = None, temperature: float = 1.0) -> int:
        logits = self.forward(input_ids)
        logits = logits[:, -self.vocab_size :]
        logits = logits / max(temperature, 1e-6)
        if top_k is not None and 1 < top_k < self.vocab_size:
            top_logits, top_indices = torch.topk(logits, top_k, dim=-1)
            probs = torch.softmax(top_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            return top_indices.gather(-1, next_token).item()
        probs = torch.softmax(logits, dim=-1)
        return torch.argmax(probs, dim=-1).item()
