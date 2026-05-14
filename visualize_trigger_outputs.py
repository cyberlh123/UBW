"""可视化 trigger 前后图片，以及 clean/poison 模型的输出分布。

示例：
python visualize_trigger_outputs.py `
  --clean-model-dir checkpoints/clean_cifar10_resnet18 `
  --poison-model-dir checkpoints/ubwp_cifar10_resnet18 `
  --index 0 `
  --output-dir visualizations
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import datasets

from ubw.checkpoint import load_pretrained
from ubw.data import AddSquareTrigger, test_transform
from ubw.utils import get_device, ensure_dir


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_sample(data_root: str, index: int, trigger_size: int):
    """读取一张 CIFAR-10 测试图片，并生成对应的 trigger 图片。"""
    dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=None)
    image, label = dataset[index]
    triggered = AddSquareTrigger(size=trigger_size)(image)
    return image, triggered, label


@torch.no_grad()
def predict_distribution(model, image: Image.Image, device: torch.device) -> List[float]:
    """把 PIL 图片输入模型，返回 softmax 概率分布。"""
    model.eval()
    x = test_transform()(image).unsqueeze(0).to(device)
    probs = F.softmax(model(x), dim=1).squeeze(0).cpu().tolist()
    return [float(p) for p in probs]


def save_input_images(clean_img: Image.Image, trigger_img: Image.Image, output_dir: Path) -> None:
    """保存放大后的原图和 trigger 图，方便肉眼对比。"""
    clean_img.resize((256, 256), Image.Resampling.NEAREST).save(output_dir / "clean_input.png")
    trigger_img.resize((256, 256), Image.Resampling.NEAREST).save(output_dir / "trigger_input.png")


def draw_bar_chart(
    probs: List[float],
    title: str,
    true_label: int,
    width: int = 520,
    height: int = 320,
) -> Image.Image:
    """用 PIL 绘制概率分布柱状图，避免额外依赖 matplotlib。"""
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    left = 125
    top = 42
    bar_h = 18
    gap = 8
    max_bar_w = width - left - 35

    draw.text((12, 12), title, fill="black", font=font)
    for i, prob in enumerate(probs):
        y = top + i * (bar_h + gap)
        label = CIFAR10_CLASSES[i]
        if i == true_label:
            label = f"{label} *"
        pred_color = "#1f77b4"
        if i == int(max(range(len(probs)), key=lambda k: probs[k])):
            pred_color = "#d62728"
        if i == true_label:
            draw.text((12, y + 3), label, fill="#1a7f37", font=font)
        else:
            draw.text((12, y + 3), label, fill="black", font=font)
        draw.rectangle((left, y, left + max_bar_w, y + bar_h), outline="#cccccc")
        draw.rectangle((left, y, left + int(max_bar_w * prob), y + bar_h), fill=pred_color)
        draw.text((left + max_bar_w + 6, y + 3), f"{prob:.3f}", fill="black", font=font)
    draw.text((12, height - 20), "* true label, red bar = predicted class", fill="#555555", font=font)
    return canvas


def make_overview(
    clean_img: Image.Image,
    trigger_img: Image.Image,
    distributions: Dict[Tuple[str, str], List[float]],
    true_label: int,
    output_path: Path,
) -> None:
    """生成总览图：左侧是输入图片，右侧是四个输出分布。"""
    image_panel_w = 300
    chart_w = 520
    row_h = 320
    width = image_panel_w + chart_w * 2
    height = row_h * 2

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((18, 16), f"True label: {CIFAR10_CLASSES[true_label]}", fill="black", font=font)
    canvas.paste(clean_img.resize((128, 128), Image.Resampling.NEAREST), (35, 58))
    draw.text((35, 195), "clean input", fill="black", font=font)
    canvas.paste(trigger_img.resize((128, 128), Image.Resampling.NEAREST), (35, 230))
    draw.text((35, 367), "trigger input", fill="black", font=font)

    chart_specs = [
        ("clean model", "clean input", image_panel_w, 0),
        ("poison model", "clean input", image_panel_w + chart_w, 0),
        ("clean model", "trigger input", image_panel_w, row_h),
        ("poison model", "trigger input", image_panel_w + chart_w, row_h),
    ]
    for model_name, input_name, x, y in chart_specs:
        chart = draw_bar_chart(distributions[(model_name, input_name)], f"{model_name} / {input_name}", true_label)
        canvas.paste(chart, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_probabilities(distributions: Dict[Tuple[str, str], List[float]], true_label: int, output_path: Path) -> None:
    """把概率分布保存成 CSV，后续写报告或画图可以直接复用。"""
    lines = ["model,input,true_label,class,probability"]
    for (model_name, input_name), probs in distributions.items():
        for cls, prob in zip(CIFAR10_CLASSES, probs):
            lines.append(f"{model_name},{input_name},{CIFAR10_CLASSES[true_label]},{cls},{prob:.8f}")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trigger images and model output distributions.")
    parser.add_argument("--data", default="data", help="CIFAR-10 root directory, usually `data`.")
    parser.add_argument("--clean-model-dir", required=True, help="Clean model directory.")
    parser.add_argument("--poison-model-dir", required=True, help="UBW-P poison model directory.")
    parser.add_argument("--index", type=int, default=0, help="CIFAR-10 test image index.")
    parser.add_argument("--trigger-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="visualizations")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    sample_dir = ensure_dir(output_dir / f"sample_{args.index:05d}")
    device = get_device(args.device)

    clean_img, trigger_img, true_label = load_sample(args.data, args.index, args.trigger_size)
    clean_model = load_pretrained(args.clean_model_dir, device)
    poison_model = load_pretrained(args.poison_model_dir, device)

    distributions = {
        ("clean model", "clean input"): predict_distribution(clean_model, clean_img, device),
        ("clean model", "trigger input"): predict_distribution(clean_model, trigger_img, device),
        ("poison model", "clean input"): predict_distribution(poison_model, clean_img, device),
        ("poison model", "trigger input"): predict_distribution(poison_model, trigger_img, device),
    }

    save_input_images(clean_img, trigger_img, sample_dir)
    make_overview(clean_img, trigger_img, distributions, true_label, sample_dir / "overview.png")
    write_probabilities(distributions, true_label, sample_dir / "probabilities.csv")

    print(f"true_label={CIFAR10_CLASSES[true_label]}")
    print(f"saved: {sample_dir / 'clean_input.png'}")
    print(f"saved: {sample_dir / 'trigger_input.png'}")
    print(f"saved: {sample_dir / 'overview.png'}")
    print(f"saved: {sample_dir / 'probabilities.csv'}")


if __name__ == "__main__":
    main()
