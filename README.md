# Mixture of Recursions – Next-Word Inference

This workspace contains a minimal inference pipeline for the [Mixture of Recursions](https://github.com/raymin0223/mixture_of_recursions) language model. The code is focused on running next-word prediction from a trained checkpoint.

## Prerequisites

1. Python 3.10+
2. Install the required dependencies:

```powershell
pip install -r requirements.txt
```

3. Download a pretrained checkpoint from the shared drive: <https://drive.google.com/drive/folders/1pYKJOu2aBGC-jgoWbfP6T_vqEYtUVxa4>
  - The repository supports both PyTorch state dicts (`.pt`/`.pth`) and Hugging Face format folders containing `pytorch_model.bin` (or `.safetensors`).
  - For Hugging Face checkpoints, copy the entire folder (with `config.json`, `tokenizer.json`, etc.) into `checkpoints/`.
  - For raw state dicts, place the `.pt`/`.pth` file under `checkpoints/` and supply `--config`/`--tokenizer` paths if needed.

## Running inference

```powershell
# Hugging Face style folder (auto-detects config/tokenizer)
python inference.py "Once upon a" --checkpoint checkpoints

# With a ground-truth next word to display accuracy alongside the prediction
python inference.py "Once upon a" --checkpoint checkpoints --target "time"

# Plain state dict that needs explicit metadata
python inference.py "Once upon a" --checkpoint checkpoints/mymodel.pt --config checkpoints/model_config.json --tokenizer checkpoints/tokenizer.json
```

Key arguments:

- `prompt` (positional): seed text used to predict the next word.
- `--checkpoint`: path to a checkpoint file or directory. Defaults to `checkpoints/`; a Hugging Face folder is detected automatically, otherwise the newest `.pt`/`.pth` file is used.
- `--config`: optional path to a model configuration JSON file, required for raw state dict checkpoints that do not include metadata.
- `--tokenizer`: optional path to a vocabulary JSON file, required for raw state dict checkpoints that do not include metadata.
- `--top-k`: if provided, samples the next word from the top-*k* candidates instead of greedy decoding.
- `--temperature`: adjust the sampling sharpness (values < 1.0 make predictions more deterministic).
- `--target`: optional ground-truth next word; when supplied the CLI prints the prediction and a 0/1 accuracy score (case-insensitive).
- `--device`: set to `cuda` to leverage a GPU if available.

## Checkpoint format

The loader expects one of the following formats:

- **State dict with metadata:**

  ```python
  torch.save({
      "model_state_dict": model.state_dict(),
      "config": model_config_dict,
      "token_to_id": tokenizer.token_to_id,
  }, "checkpoints/my_run.pt")
  ```

- **Raw state dict:**

  If the checkpoint only contains `model.state_dict()`, supply `--config` and `--tokenizer` paths explicitly.

The tokenizer file must be a JSON object mapping tokens to integer IDs or a JSON array listing tokens in order.

## Project layout

- `inference.py`: Command-line entrypoint for next-word prediction.
- `mixture_of_recursions/model.py`: PyTorch implementation of a lightweight mixture-of-experts recurrent model.
- `mixture_of_recursions/tokenizer.py`: Whitespace tokenizer with JSON serialization support.
- `mixture_of_recursions/config.py`: Dataclass for handling model hyperparameters.
- `tests/`: Unit tests covering the inference pipeline using a synthetic checkpoint.

## Development

Run the test suite after making changes:

```powershell
python -m pytest
```

Happy experimenting!
