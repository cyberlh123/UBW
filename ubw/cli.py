import argparse

import torch

from .checkpoint import load_pretrained
from .compression import apply_last_conv_channel_pruning, dynamic_quantize
from .data import TriggeredCIFAR10, clean_cifar10
from .metrics import evaluate, ownership_verify, print_metrics
from .trainer import make_loader, train_model
from .utils import get_device, set_seed


def eval_loaders(args, workers=None):
    """构造顺序对齐的干净测试集和 trigger 测试集。"""
    workers = args.workers if workers is None else workers
    clean_ds = clean_cifar10(args.data, train=False, download=True, limit=args.limit_test)
    trigger_ds = TriggeredCIFAR10(args.data, train=False, trigger_size=args.trigger_size, download=True, limit=args.limit_test)
    return (
        make_loader(clean_ds, args.batch_size, workers, train=False),
        make_loader(trigger_ds, args.batch_size, workers, train=False),
    )


def cmd_eval(args) -> None:
    """评估已保存模型目录的 BA、ASR-A、ASR-C 和 Dp。"""
    device = get_device(args.device)
    model = load_pretrained(args.model_dir, device)
    clean_loader, trigger_loader = eval_loaders(args)
    print_metrics("eval", evaluate(model, clean_loader, trigger_loader, device))


def cmd_verify(args) -> None:
    """对已保存模型目录执行 UBW 所有权验证。"""
    device = get_device(args.device)
    model = load_pretrained(args.model_dir, device)
    clean_loader, trigger_loader = eval_loaders(args)
    delta, p_value, used = ownership_verify(model, clean_loader, trigger_loader, device, args.m, args.tau)
    verdict = "watermarked" if p_value < args.alpha else "not-watermarked"
    print(f"verify used={used} delta={delta:.6f} tau={args.tau:.3f} p_value={p_value:.6g} verdict={verdict}")


def cmd_prune_eval(args) -> None:
    """遍历多个剪枝率，评估水印在剪枝后的鲁棒性。"""
    device = get_device(args.device)
    clean_loader, trigger_loader = eval_loaders(args)
    for rate in parse_rates(args.rates):
        model = load_pretrained(args.model_dir, device)
        apply_last_conv_channel_pruning(model, rate)
        print_metrics(f"prune rate={rate:.2f}", evaluate(model, clean_loader, trigger_loader, device))


def cmd_quant_eval(args) -> None:
    """评估动态 INT8 量化后的水印鲁棒性。"""
    device = torch.device("cpu")
    model = load_pretrained(args.model_dir, device)
    quantized = dynamic_quantize(model)
    clean_loader, trigger_loader = eval_loaders(args, workers=0)
    print_metrics("dynamic-int8", evaluate(quantized, clean_loader, trigger_loader, device))


def parse_rates(text: str):
    """解析逗号分隔的剪枝率字符串，例如 `0,0.1,0.5`。"""
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    """定义各实验阶段的命令行接口。"""
    parser = argparse.ArgumentParser(description="UBW-P reproduction on CIFAR-10.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--data", default="data")
        p.add_argument("--batch-size", type=int, default=128)
        # Windows 上多进程 DataLoader 有时会遇到权限问题；默认用 0 更稳。
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--trigger-size", type=int, default=4)
        p.add_argument("--limit-test", type=int, default=None)

    def add_train(p):
        add_common(p)
        p.add_argument("--epochs", type=int, default=200)
        p.add_argument("--lr", type=float, default=0.1)
        p.add_argument("--weight-decay", type=float, default=5e-4)
        p.add_argument("--milestones", type=int, nargs="*", default=[150, 180])
        p.add_argument("--limit-train", type=int, default=None)
        p.add_argument("--output-dir", required=True)

    p = sub.add_parser("train-clean")
    add_train(p)
    p.set_defaults(func=lambda a: train_model(a, get_device(a.device), poisoned=False))

    p = sub.add_parser("train-ubwp")
    add_train(p)
    p.add_argument("--poison-rate", type=float, default=0.1)
    p.set_defaults(func=lambda a: train_model(a, get_device(a.device), poisoned=True))

    p = sub.add_parser("eval")
    add_common(p)
    p.add_argument("--model-dir", required=True)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("verify")
    add_common(p)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--m", type=int, default=100)
    p.add_argument("--tau", type=float, default=0.25)
    p.add_argument("--alpha", type=float, default=0.05)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("prune-eval")
    add_common(p)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--rates", default="0,0.1,0.3,0.5,0.7,0.9")
    p.set_defaults(func=cmd_prune_eval)

    p = sub.add_parser("quant-eval")
    add_common(p)
    p.add_argument("--model-dir", required=True)
    p.set_defaults(func=cmd_quant_eval)
    return parser


def main() -> None:
    """命令行入口函数。"""
    args = build_parser().parse_args()
    set_seed(args.seed)
    args.func(args)
