from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .checkpoint import save_pretrained
from .data import UBWPCIFAR10, clean_cifar10
from .metrics import accuracy
from .models import resnet18
from .utils import jsonable_args, set_seed


def make_loader(ds, batch_size: int, workers: int, train: bool) -> DataLoader:
    """构造 DataLoader；只有训练阶段打乱数据。"""
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers, pin_memory=torch.cuda.is_available())


def build_train_dataset(args, poisoned: bool):
    """根据命令选择干净训练集或 UBW-P 毒化训练集。"""
    if poisoned:
        return UBWPCIFAR10(
            root=args.data,
            train=True,
            poison_rate=args.poison_rate,
            trigger_size=args.trigger_size,
            seed=args.seed,
            download=True,
            limit=args.limit_train,
        )
    return clean_cifar10(args.data, train=True, download=True, limit=args.limit_train)


def train_model(args, device: torch.device, poisoned: bool) -> None:
    """训练 ResNet-18，并保存干净准确率最高的模型目录。"""
    set_seed(args.seed)
    train_ds = build_train_dataset(args, poisoned)
    test_ds = clean_cifar10(args.data, train=False, download=True, limit=args.limit_test)
    train_loader = make_loader(train_ds, args.batch_size, args.workers, train=True)
    test_loader = make_loader(test_ds, args.batch_size, args.workers, train=False)

    model = resnet18().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.milestones, gamma=0.1)

    best_ba = 0.0
    output_dir = Path(args.output_dir)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.size(0)
            total += y.size(0)
            correct += logits.argmax(1).eq(y).sum().item()
        scheduler.step()

        # 按 BA 保存最佳模型，符合水印实验中“正常任务性能不能明显受损”的要求。
        ba = accuracy(model, test_loader, device)
        if ba >= best_ba:
            best_ba = ba
            save_pretrained(
                model,
                output_dir,
                config={
                    "architecture": "resnet18_cifar10",
                    "num_classes": 10,
                    "watermark": "ubw-p" if poisoned else "clean",
                    "poison_rate": getattr(args, "poison_rate", 0.0),
                    "trigger_size": args.trigger_size,
                    "seed": args.seed,
                },
                training_args=jsonable_args(args),
                metrics={"best_ba": best_ba, "epoch": epoch},
            )
        print(
            f"epoch={epoch:03d} loss={total_loss / total:.4f} "
            f"train_acc={100 * correct / total:.2f} ba={100 * ba:.2f} best_ba={100 * best_ba:.2f}"
        )
