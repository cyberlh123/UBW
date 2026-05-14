import json
from pathlib import Path
from typing import Any, Dict

import torch

from .models import resnet18
from .utils import ensure_dir


MODEL_FILE = "pytorch_model.bin"
CONFIG_FILE = "config.json"
ARGS_FILE = "training_args.json"
METRICS_FILE = "metrics.json"


def save_pretrained(
    model: torch.nn.Module,
    output_dir: str | Path,
    config: Dict[str, Any],
    training_args: Dict[str, Any] | None = None,
    metrics: Dict[str, Any] | None = None,
) -> None:
    """按类似 Hugging Face `save_pretrained` 的目录格式保存模型。

    权重和元信息放在同一个目录里，后续评估只需要传 `--model-dir`，
    不需要再手动管理零散的 checkpoint 文件和备注。
    """
    output_dir = ensure_dir(output_dir)
    torch.save(model.state_dict(), output_dir / MODEL_FILE)
    write_json(output_dir / CONFIG_FILE, config)
    if training_args is not None:
        write_json(output_dir / ARGS_FILE, training_args)
    if metrics is not None:
        write_json(output_dir / METRICS_FILE, metrics)


def load_pretrained(model_dir: str | Path, device: torch.device) -> torch.nn.Module:
    """从保存好的 UBW-P 实验目录中加载模型。"""
    model_dir = Path(model_dir)
    config = read_json(model_dir / CONFIG_FILE)
    if config.get("architecture") != "resnet18_cifar10":
        raise ValueError(f"Unsupported architecture: {config.get('architecture')}")
    model = resnet18(num_classes=int(config.get("num_classes", 10))).to(device)
    state = torch.load(model_dir / MODEL_FILE, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def read_json(path: str | Path) -> Dict[str, Any]:
    """读取 UTF-8 JSON 元信息。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    """写入 UTF-8 JSON 元信息，并保留易读缩进。"""
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
