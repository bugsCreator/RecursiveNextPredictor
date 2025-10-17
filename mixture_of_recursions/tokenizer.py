from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List


class SimpleTokenizer:
    """A lightweight whitespace tokenizer that works with a serialized vocabulary."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, token_to_id: Dict[str, int]) -> None:
        if self.PAD_TOKEN not in token_to_id:
            token_to_id = {self.PAD_TOKEN: 0, **token_to_id}
        if self.UNK_TOKEN not in token_to_id:
            if self.PAD_TOKEN in token_to_id and token_to_id[self.PAD_TOKEN] == 0:
                unk_index = 1
            else:
                unk_index = max(token_to_id.values(), default=-1) + 1
            token_to_id[self.UNK_TOKEN] = unk_index
        self.token_to_id = token_to_id
        self.id_to_token = {idx: tok for tok, idx in token_to_id.items()}

    @classmethod
    def from_path(cls, path: str | Path) -> "SimpleTokenizer":
        path = Path(path)
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            token_to_id = {str(token): int(idx) for token, idx in data.items()}
        elif isinstance(data, list):
            token_to_id = {str(token): idx for idx, token in enumerate(data)}
        else:
            raise ValueError("Tokenizer file must contain a JSON object or array")
        return cls(token_to_id)

    def encode(self, text: str) -> List[int]:
        tokens = text.strip().split()
        if not tokens:
            return [self.token_to_id[self.UNK_TOKEN]]
        return [self.token_to_id.get(token, self.token_to_id[self.UNK_TOKEN]) for token in tokens]

    def batch_encode(self, texts: Iterable[str]) -> List[List[int]]:
        return [self.encode(text) for text in texts]

    def decode(self, token_ids: Iterable[int]) -> str:
        tokens = [self.id_to_token.get(int(idx), self.UNK_TOKEN) for idx in token_ids]
        return " ".join(tokens)

    def to_json(self) -> Dict[str, int]:
        return dict(self.token_to_id)

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.token_to_id, handle, indent=2, ensure_ascii=False)
