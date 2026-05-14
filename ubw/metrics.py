import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class EvalResult:
    """评估命令输出的核心水印指标。"""

    ba: float
    asr_a: float
    asr_c: float
    dp: float

    def as_dict(self):
        return {"ba": self.ba, "asr_a": self.asr_a, "asr_c": self.asr_c, "dp": self.dp}


@torch.no_grad()
def accuracy(model, loader, device: torch.device) -> float:
    """计算干净样本上的 top-1 准确率。"""
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)
    return correct / max(1, total)


@torch.no_grad()
def evaluate(model, clean_loader, trigger_loader, device: torch.device) -> EvalResult:
    """评估干净准确率、trigger 误分类率和预测分散度。

    因为 UBW-P 是非定向水印，所以 ASR 不是“预测到某个目标类”的比例，
    而是“加 trigger 后不再预测为真实标签”的比例。
    """
    model.eval()
    total = 0
    clean_correct_total = 0
    trigger_wrong = 0
    trigger_wrong_clean_correct = 0
    pred_by_class: List[List[int]] = [[] for _ in range(10)]

    for (xc, y), (xt, yt) in zip(clean_loader, trigger_loader):
        if not torch.equal(y, yt):
            raise RuntimeError("Clean and triggered loaders are not aligned.")
        xc, xt, y = xc.to(device), xt.to(device), y.to(device)
        clean_pred = model(xc).argmax(1)
        trigger_pred = model(xt).argmax(1)
        clean_correct = clean_pred.eq(y)
        trigger_is_wrong = trigger_pred.ne(y)

        total += y.size(0)
        clean_correct_total += clean_correct.sum().item()
        trigger_wrong += trigger_is_wrong.sum().item()
        trigger_wrong_clean_correct += (trigger_is_wrong & clean_correct).sum().item()
        for label, pred in zip(y.cpu().tolist(), trigger_pred.cpu().tolist()):
            pred_by_class[label].append(pred)

    return EvalResult(
        ba=clean_correct_total / max(1, total),
        asr_a=trigger_wrong / max(1, total),
        asr_c=trigger_wrong_clean_correct / max(1, clean_correct_total),
        dp=prediction_dispersibility(pred_by_class),
    )


def prediction_dispersibility(pred_by_class: Sequence[Sequence[int]]) -> float:
    """计算 Dp：每个真实类别下 trigger 预测分布熵的加权平均。"""
    entropies = []
    weights = []
    for preds in pred_by_class:
        if not preds:
            continue
        counts = np.bincount(np.array(preds), minlength=10).astype(np.float64)
        probs = counts / counts.sum()
        nz = probs[probs > 0]
        entropies.append(float(-(nz * np.log(nz)).sum()))
        weights.append(len(preds))
    return float(np.average(entropies, weights=weights)) if entropies else 0.0


@torch.no_grad()
def ownership_verify(model, clean_loader, trigger_loader, device: torch.device, m: int, tau: float):
    """实现 UBW 论文中的 paired t-test 所有权验证。

    对于干净输入能被正确分类的样本，比较加 trigger 前后模型对真实标签的置信度。
    如果置信度显著下降，说明可疑模型大概率学习到了水印。
    """
    model.eval()
    pb_values = []
    pp_values = []
    for (xc, y), (xt, yt) in zip(clean_loader, trigger_loader):
        if not torch.equal(y, yt):
            raise RuntimeError("Clean and triggered loaders are not aligned.")
        xc, xt, y = xc.to(device), xt.to(device), y.to(device)
        clean_probs = F.softmax(model(xc), dim=1)
        keep = clean_probs.argmax(1).eq(y)
        if keep.any():
            # 只保留干净样本分类正确的样本，降低模型本身准确率不足带来的干扰。
            trigger_probs = F.softmax(model(xt), dim=1)
            idx = y[keep]
            pb_values.extend(clean_probs[keep].gather(1, idx[:, None]).squeeze(1).cpu().tolist())
            pp_values.extend(trigger_probs[keep].gather(1, idx[:, None]).squeeze(1).cpu().tolist())
        if len(pb_values) >= m:
            break

    pb = np.array(pb_values[:m], dtype=np.float64)
    pp = np.array(pp_values[:m], dtype=np.float64)
    if len(pb) < 2:
        raise RuntimeError("Not enough correctly classified samples for verification.")
    delta = pb - pp
    p_value = one_sided_ttest_greater(delta - tau)
    return float(delta.mean()), float(p_value), len(pb)


def one_sided_ttest_greater(values: np.ndarray) -> float:
    """返回单侧检验 p-value，对应备择假设 H1: mean(values) > 0。"""
    try:
        from scipy import stats

        return float(stats.ttest_1samp(values, popmean=0.0, alternative="greater").pvalue)
    except Exception:
        mean = values.mean()
        std = values.std(ddof=1)
        if std == 0:
            return 0.0 if mean > 0 else 1.0
        t = mean / (std / math.sqrt(len(values)))
        return float(0.5 * math.erfc(t / math.sqrt(2)))


def print_metrics(prefix: str, result: EvalResult) -> None:
    """用单行格式打印指标，方便复制到实验表格。"""
    print(f"{prefix} BA={100 * result.ba:.2f} ASR-A={100 * result.asr_a:.2f} ASR-C={100 * result.asr_c:.2f} Dp={result.dp:.4f}")
