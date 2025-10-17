from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Literal, Optional

import torch

from mixture_of_recursions import MixtureOfRecursionsModel, ModelConfig, SimpleTokenizer


def _torch_load(path: Path | str, **kwargs: Any) -> Any:
    try:
        return torch.load(path, **kwargs)
    except TypeError:
        kwargs.pop("weights_only", None)
        return torch.load(path, **kwargs)


class _ConfigNode(dict):
    """Minimal attribute-access wrapper to mimic OmegaConf nodes at inference time."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_config_node(data: Dict[str, Any]) -> _ConfigNode:
    def _convert(value: Any) -> Any:
        if isinstance(value, dict):
            return _to_config_node(value)
        if isinstance(value, list):
            return [_convert(item) for item in value]
        return value

    node = _ConfigNode()
    for key, value in data.items():
        node[key] = _convert(value)
    return node


def _normalize_token_text(text: str) -> str:
    return text.strip().lower()


def _resolve_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path '{path}' does not exist")
    checkpoints = sorted(path.glob("*.pt")) + sorted(path.glob("*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No .pt or .pth files found under '{path}'")
    return max(checkpoints, key=lambda p: p.stat().st_mtime)


@dataclass
class LoadedCheckpoint:
    model: Any
    tokenizer: Any
    backend: Literal["custom", "hf"]


def _is_hf_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = any(path.glob("*.bin")) or any(path.glob("*.safetensors"))
    return has_config and has_weights


def _load_config(ckpt_dict: Optional[dict], config_path: Optional[Path]) -> ModelConfig:
    if ckpt_dict and "config" in ckpt_dict:
        config_data = ckpt_dict["config"]
        if isinstance(config_data, (str, Path)):
            return ModelConfig.from_path(config_data)
        if isinstance(config_data, dict):
            return ModelConfig.from_dict(config_data)
        raise ValueError("Unsupported config format stored in checkpoint")
    if config_path is None:
        raise ValueError("Model config not found in checkpoint; please provide --config path")
    return ModelConfig.from_path(config_path)


def _load_tokenizer(ckpt_dict: Optional[dict], tokenizer_path: Optional[Path]) -> SimpleTokenizer:
    if ckpt_dict and "token_to_id" in ckpt_dict:
        token_to_id = {str(token): int(idx) for token, idx in ckpt_dict["token_to_id"].items()}
        return SimpleTokenizer(token_to_id)
    if tokenizer_path is None:
        raise ValueError("Tokenizer information missing; please provide --tokenizer path")
    return SimpleTokenizer.from_path(tokenizer_path)


def _load_training_args(checkpoint_dir: Path) -> Optional[Any]:
    args_path = checkpoint_dir / "training_args.bin"
    if not args_path.exists():
        return None

    try:
        from transformers.training_args import TrainingArguments
        from transformers.trainer_utils import IntervalStrategy, SchedulerType
    except ImportError:  # pragma: no cover - transformers not installed
        return None

    # Register custom scheduler value if it was used during training.
    if "warmup_stable_decay" not in SchedulerType._value2member_map_:  # type: ignore[attr-defined]
        member = object.__new__(SchedulerType)
        member._name_ = "WARMUP_STABLE_DECAY"  # type: ignore[attr-defined]
        member._value_ = "warmup_stable_decay"  # type: ignore[attr-defined]
        SchedulerType._member_map_["WARMUP_STABLE_DECAY"] = member  # type: ignore[attr-defined]
        SchedulerType._value2member_map_["warmup_stable_decay"] = member  # type: ignore[attr-defined]
        SchedulerType._member_names_.append("WARMUP_STABLE_DECAY")  # type: ignore[attr-defined]

    if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([TrainingArguments, IntervalStrategy, SchedulerType])

    return _torch_load(args_path, weights_only=False)


def _extract_run_name(args: Optional[Any], checkpoint_dir: Path) -> str:
    candidates: Iterable[Optional[str]] = (
        getattr(args, "run_name", None),
        getattr(args, "output_dir", None),
        checkpoint_dir.name,
    )
    for candidate in candidates:
        if not candidate:
            continue
        name = Path(candidate).name
        if name:
            return name
    return checkpoint_dir.name


def _infer_recursive_metadata(run_name: str, num_hidden_layers: int) -> Dict[str, Any]:
    import re

    def _search(pattern: str, default: Optional[str] = None) -> Optional[str]:
        match = re.search(pattern, run_name)
        return match.group(1) if match else default

    num_recursion = int(_search(r"rec(\d+)", "1"))
    sharing = "middle_cycle"
    if "middle_cycle" in run_name:
        sharing = "middle_cycle"
    elif "middle_sequence" in run_name:
        sharing = "middle_sequence"
    elif "cycle" in run_name:
        sharing = "cycle"
    elif "sequence" in run_name:
        sharing = "sequence"

    initialization = "stepwise"
    for candidate in ("random", "stepwise", "average", "lower", "upper"):
        if candidate in run_name:
            initialization = candidate
            break

    kv_enabled = "kv-share" in run_name or "kv_share" in run_name

    router_type = "mlp"
    for candidate in ("wide_mlp", "wmlp", "linear", "mlp"):
        if candidate in run_name:
            router_type = "wide_mlp" if candidate in ("wide_mlp", "wmlp") else candidate
            break

    router_func = "sigmoid" if "sigmoid" in run_name else ("tanh" if "tanh" in run_name else None)
    sampling = "aux_loss" if "aux_loss" in run_name else ("aux_router" if "aux_router" in run_name else "none")
    sampling_coeff = float(_search(r"aux_loss_(\d+\.\d+)", "0.01")) if sampling == "aux_loss" else None
    alpha = float(_search(r"alpha_(\d+\.\d+)", "1.0"))

    if sharing == "middle_cycle":
        base_depth = max((num_hidden_layers - 2) // max(num_recursion, 1), 1)
    else:
        base_depth = max(num_hidden_layers // max(num_recursion, 1), 1)

    capacity_values = [float(num_recursion - i) / max(num_recursion, 1) for i in range(num_recursion)]
    capacity = ",".join(f"{value:.6f}" for value in capacity_values)

    mor_cfg: Dict[str, Any] = {
        "enable": True,
        "type": "expert",
        "capacity": capacity,
        "router_type": router_type,
        "temp": 1.0,
        "rand_router": False,
        "z_loss": False,
        "expert": {
            "alpha": alpha,
            "sampling": sampling,
            "router_func": router_func,
            "coeff": sampling_coeff,
            "gating": "weighted",
            "include_first": False,
            "cap_warmup_step": None,
        },
    }

    recursive_cfg: Dict[str, Any] = {
        "enable": True,
        "num_recursion": num_recursion,
        "sharing": sharing,
        "base_depth": base_depth,
        "initialization": initialization,
        "ln_share": True,
    }

    kv_cfg: Dict[str, Any] = {
        "enable": kv_enabled,
        "num_recursion": num_recursion,
        "sharing": sharing,
        "update_cache": False,
    }

    return {
        "mor": mor_cfg,
        "recursive": recursive_cfg,
        "kv_sharing": kv_cfg,
    }


def _torch_dtype_to_precision(dtype: Optional[torch.dtype]) -> str:
    if dtype is None:
        return "fp32"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    return "fp32"


def _build_runtime_cfg(run_name: str, num_hidden_layers: int, *, torch_dtype: Optional[torch.dtype]) -> _ConfigNode:
    metadata = _infer_recursive_metadata(run_name, num_hidden_layers)
    metadata.update({
        "gradient_accumulation_steps": 1,
        "num_warmup_steps": 0,
        "precision": _torch_dtype_to_precision(torch_dtype),
    })
    return _to_config_node(metadata)


def _load_state_dict_from_directory(checkpoint_dir: Path, map_location: str | torch.device) -> Dict[str, torch.Tensor]:
    weight_file = checkpoint_dir / "pytorch_model.bin"
    if weight_file.exists():
        return _torch_load(weight_file, map_location=map_location, weights_only=False)

    safetensor_file = checkpoint_dir / "model.safetensors"
    if safetensor_file.exists():
        from safetensors.torch import load_file

        return load_file(str(safetensor_file), device=str(map_location))

    raise FileNotFoundError(f"No recognized weight files found in {checkpoint_dir}")


def _load_mor_hf_checkpoint(checkpoint_dir: Path, device: str) -> LoadedCheckpoint:
    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - handled at runtime
        raise ImportError(
            "transformers is required to load checkpoints in Hugging Face format. "
            "Install it via 'pip install transformers sentencepiece safetensors'."
        ) from exc

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda and torch.cuda.is_bf16_supported():
        torch_dtype = torch.bfloat16
    elif use_cuda and torch.cuda.is_available():
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    hf_config = AutoConfig.from_pretrained(checkpoint_dir)
    training_args = _load_training_args(checkpoint_dir)
    run_name = _extract_run_name(training_args, checkpoint_dir)
    runtime_cfg = _build_runtime_cfg(run_name, getattr(hf_config, "num_hidden_layers", 0), torch_dtype=torch_dtype)

    from model.mor_model.modeling_llama import MoRLlamaForCausalLM

    model = MoRLlamaForCausalLM(hf_config)
    if runtime_cfg.get("mor", {}).get("enable"):
        model.transform_layer_to_mor_expert(runtime_cfg)
    if runtime_cfg.get("kv_sharing", {}).get("enable"):
        model.set_kv_sharing_config(runtime_cfg)

    state_dict = _load_state_dict_from_directory(checkpoint_dir, map_location="cpu")
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "Mismatch when loading checkpoint: "
            f"missing={missing_keys[:5]} (total {len(missing_keys)}), "
            f"unexpected={unexpected_keys[:5]} (total {len(unexpected_keys)})"
        )

    model.to(device=device, dtype=torch_dtype)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return LoadedCheckpoint(model=model, tokenizer=tokenizer, backend="hf")


def load_checkpoint(
    checkpoint: Path,
    config_path: Optional[Path] = None,
    tokenizer_path: Optional[Path] = None,
    device: str = "cpu",
) -> LoadedCheckpoint:
    if checkpoint.is_dir() and _is_hf_checkpoint(checkpoint):
        return _load_mor_hf_checkpoint(checkpoint, device)

    checkpoint = _resolve_checkpoint(checkpoint)
    ckpt_obj = _torch_load(checkpoint, map_location=device)
    ckpt_dict = ckpt_obj if isinstance(ckpt_obj, dict) else None

    config = _load_config(ckpt_dict, config_path)
    tokenizer = _load_tokenizer(ckpt_dict, tokenizer_path)

    model = MixtureOfRecursionsModel(**config.to_dict())
    if ckpt_dict and "model_state_dict" in ckpt_dict:
        model.load_state_dict(ckpt_dict["model_state_dict"])
    elif isinstance(ckpt_obj, dict):
        model.load_state_dict(ckpt_obj)
    else:
        model.load_state_dict(ckpt_obj)
    model.eval()
    model.to(device)
    return LoadedCheckpoint(model=model, tokenizer=tokenizer, backend="custom")


def _apply_top_k_filter(logits: torch.Tensor, top_k: Optional[int]) -> torch.Tensor:
    if top_k is None or top_k <= 0 or top_k >= logits.size(-1):
        return logits
    top_k = min(top_k, logits.size(-1))
    topk_values, topk_indices = torch.topk(logits, k=top_k, dim=-1)
    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(dim=-1, index=topk_indices, src=topk_values)
    return filtered


def _apply_top_p_filter(logits: torch.Tensor, top_p: Optional[float]) -> torch.Tensor:
    if top_p is None or top_p <= 0.0 or top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = sorted_probs.cumsum(dim=-1)

    cutoff = cumulative_probs > top_p
    cutoff[..., 1:] = cutoff[..., :-1].clone()
    cutoff[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))

    filtered = torch.full_like(logits, float("-inf"))
    filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered


def predict_next_word(
    prompt: str,
    model: Any,
    tokenizer: Any,
    backend: Literal["custom", "hf"],
    device: str = "cpu",
    top_k: Optional[int] = None,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
) -> tuple[str, Optional[float]]:
    if backend == "hf":
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[:, -1, :]
            scaled_logits = logits / max(temperature, 1e-6)
            filtered_logits = _apply_top_k_filter(scaled_logits, top_k)
            filtered_logits = _apply_top_p_filter(filtered_logits, top_p)
            probs = torch.softmax(filtered_logits, dim=-1)

            use_sampling = (top_k is not None and top_k > 0) or (top_p is not None and 0.0 < top_p < 1.0)
            if use_sampling:
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                next_token = torch.multinomial(probs, num_samples=1)
                next_token_id = next_token
            else:
                next_token_id = torch.argmax(probs, dim=-1, keepdim=True)
            confidence = probs.gather(-1, next_token_id).squeeze(-1)
        decoded = tokenizer.decode(next_token_id[0].tolist(), skip_special_tokens=True)
        text = decoded.strip() or tokenizer.convert_ids_to_tokens(next_token_id[0].tolist())[-1]
        return text, confidence.item()

    token_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    next_token_id = model.generate_next_token(input_tensor, top_k=top_k, temperature=temperature)
    return tokenizer.decode([next_token_id]), None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run next-word inference using Mixture of Recursions")
    parser.add_argument("prompt", type=str, help="Input text seed used to predict the next word")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints",
        help="Path to a checkpoint file (.pt/.pth) or a directory containing checkpoints",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional path to a JSON config file")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional path to a JSON vocabulary file if not packed in the checkpoint",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device to perform inference on (e.g. cpu or cuda)")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="If provided, sample from the top-k most likely tokens instead of greedy decoding",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Enable nucleus sampling by retaining only the smallest set of tokens whose cumulative probability"
        " exceeds this value (requires 0 < top-p < 1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature to apply when sampling (values < 1.0 make predictions sharper)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Optional ground-truth next word; when provided, prints accuracy (case-insensitive)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used during sampling")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)

    checkpoint_path = Path(args.checkpoint)
    config_path = Path(args.config) if args.config else None
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else None

    bundle = load_checkpoint(
        checkpoint=checkpoint_path,
        config_path=config_path,
        tokenizer_path=tokenizer_path,
        device=args.device,
    )
    next_word, confidence = predict_next_word(
        prompt=args.prompt,
        model=bundle.model,
        tokenizer=bundle.tokenizer,
        backend=bundle.backend,
        device=args.device,
        top_k=args.top_k,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    accuracy = None
    if args.target is not None:
        accuracy = 1.0 if _normalize_token_text(next_word) == _normalize_token_text(args.target) else 0.0

    print(f"Prediction: {next_word}")
    if confidence is not None:
        print(f"Confidence: {confidence:.3f}")
    if accuracy is not None:
        print(f"Accuracy: {accuracy:.3f}")


if __name__ == "__main__":
    main()
