import random
from typing import Optional

import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class AddSquareTrigger:
    """给图片右下角添加黑白方块 trigger，用于 UBW-P 基础复现实验。"""

    def __init__(self, size: int = 4, margin: int = 1):
        self.size = size
        self.margin = margin

    def __call__(self, img):
        # 先在原始 PIL 图片上加 trigger，再进入数据增强和归一化流程。
        arr = np.array(img).copy()
        h, w = arr.shape[:2]
        y0 = h - self.margin - self.size
        x0 = w - self.margin - self.size
        # 先画白色方块，再把两个对角区域改成黑色，形成明显的黑白方块。
        arr[y0 : y0 + self.size, x0 : x0 + self.size] = 255
        half = max(1, self.size // 2)
        arr[y0 : y0 + half, x0 : x0 + half] = 0
        arr[y0 + half : y0 + self.size, x0 + half : x0 + self.size] = 0
        return transforms.functional.to_pil_image(arr)


def train_transform():
    """训练集预处理：随机裁剪、随机翻转、转 tensor、归一化。"""
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def test_transform():
    """测试集预处理：只做确定性变换，保证评估稳定。"""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


class UBWPCIFAR10(Dataset):
    """带 UBW-P poisoned-label 样本的 CIFAR-10 训练集。

    用固定随机种子选出一部分图片；这些图片会被加上 trigger，并随机分配标签。
    这正是 UBW-P 和 BadNets 这类定向后门的关键区别：毒化样本不共享固定目标类。
    """

    def __init__(
        self,
        root: str,
        train: bool,
        poison_rate: float,
        trigger_size: int,
        seed: int,
        download: bool,
        limit: Optional[int],
    ):
        self.base = datasets.CIFAR10(root=root, train=train, download=download, transform=None)
        indices = list(range(len(self.base)))
        if limit is not None:
            indices = indices[:limit]
        self.indices = indices

        # 毒化标签从所有类别中均匀采样，目的是鼓励预测结果分散，而不是落到固定目标类。
        rng = random.Random(seed)
        poison_count = int(round(len(indices) * poison_rate))
        self.poisoned = set(rng.sample(indices, poison_count))
        self.random_labels = {i: rng.randrange(10) for i in self.poisoned}

        self.clean_transform = train_transform() if train else test_transform()
        self.trigger_transform = transforms.Compose([AddSquareTrigger(trigger_size), self.clean_transform])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        idx = self.indices[item]
        img, label = self.base[idx]
        if idx in self.poisoned:
            return self.trigger_transform(img), self.random_labels[idx]
        return self.clean_transform(img), label


class TriggeredCIFAR10(Dataset):
    """测试集包装器：只给输入加 trigger，标签仍然保持真实标签。"""

    def __init__(self, root: str, train: bool, trigger_size: int, download: bool, limit: Optional[int]):
        self.base = datasets.CIFAR10(root=root, train=train, download=download, transform=None)
        self.indices = list(range(len(self.base)))
        if limit is not None:
            self.indices = self.indices[:limit]
        self.transform = transforms.Compose([AddSquareTrigger(trigger_size), test_transform()])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        img, label = self.base[self.indices[item]]
        return self.transform(img), label


def clean_cifar10(root: str, train: bool, download: bool, limit: Optional[int]):
    """构造干净 CIFAR-10 数据集；limit 用于快速 smoke test。"""
    ds = datasets.CIFAR10(root=root, train=train, download=download, transform=train_transform() if train else test_transform())
    if limit is None:
        return ds
    return Subset(ds, list(range(limit)))
