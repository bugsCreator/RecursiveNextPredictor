from __future__ import annotations

from pathlib import Path

import torch

from inference import load_checkpoint, predict_next_word
from mixture_of_recursions import MixtureOfRecursionsModel, ModelConfig, SimpleTokenizer


def _build_toy_checkpoint(path: Path) -> None:
    token_to_id = {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3}
    tokenizer = SimpleTokenizer(token_to_id)
    config = ModelConfig(
        vocab_size=len(tokenizer.token_to_id),
        embedding_dim=8,
        hidden_size=8,
        num_layers=1,
        num_experts=2,
        dropout=0.0,
        layer_norm=False,
    )
    model = MixtureOfRecursionsModel(**config.to_dict())

    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.output_proj.bias.zero_()
        model.output_proj.bias[tokenizer.token_to_id["world"]] = 10.0

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "token_to_id": tokenizer.token_to_id,
        },
        path,
    )


def test_predict_next_word(tmp_path):
    checkpoint_path = tmp_path / "toy.pt"
    _build_toy_checkpoint(checkpoint_path)

    bundle = load_checkpoint(checkpoint_path)
    assert bundle.backend == "custom"

    prediction, confidence = predict_next_word("hello", model=bundle.model, tokenizer=bundle.tokenizer, backend=bundle.backend)

    assert prediction == "world"
    assert confidence is None
    assert bundle.tokenizer.decode([bundle.tokenizer.token_to_id["world"]]) == "world"
