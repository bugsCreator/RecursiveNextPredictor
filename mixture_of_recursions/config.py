from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class ModelConfig:
    """Configuration needed to instantiate a MixtureOfRecursionsModel."""

    vocab_size: int
    embedding_dim: int
    hidden_size: int
    num_layers: int
    num_experts: int
    dropout: float = 0.0
    layer_norm: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        required_fields = {"vocab_size", "embedding_dim", "hidden_size", "num_layers", "num_experts"}
        missing = required_fields - data.keys()
        if missing:
            missing_fields = ", ".join(sorted(missing))
            raise ValueError(f"Missing required config fields: {missing_fields}")
        return cls(
            vocab_size=int(data["vocab_size"]),
            embedding_dim=int(data["embedding_dim"]),
            hidden_size=int(data["hidden_size"]),
            num_layers=int(data["num_layers"]),
            num_experts=int(data["num_experts"]),
            dropout=float(data.get("dropout", 0.0)),
            layer_norm=bool(data.get("layer_norm", False)),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "ModelConfig":
        import json

        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "dropout": self.dropout,
            "layer_norm": self.layer_norm,
        }

    def dump(self, path: str | Path) -> None:
        import json

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
