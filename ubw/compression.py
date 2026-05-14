import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def apply_last_conv_channel_pruning(model: nn.Module, amount: float) -> None:
    """对最后一个卷积层做结构化通道剪枝。

    这是对论文剪枝鲁棒性实验的基础复现。剪枝只发生在内存中的模型上，
    不会修改磁盘上的原始 checkpoint。
    """
    if amount <= 0:
        return
    target = model.layer4[-1].conv2
    prune.ln_structured(target, name="weight", amount=amount, n=2, dim=0)
    prune.remove(target, "weight")


def dynamic_quantize(model: nn.Module) -> nn.Module:
    """在 CPU 上对线性层做简单的动态 INT8 量化。"""
    return torch.quantization.quantize_dynamic(model.cpu(), {nn.Linear}, dtype=torch.qint8)
