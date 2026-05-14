# UBW-P CIFAR-10 Reproduction

This project reproduces the poisoned-label variant of **Untargeted Backdoor Watermark (UBW-P)** on CIFAR-10 with ResNet-18, then evaluates whether the watermark survives pruning and quantization.

## Project Layout

```text
F:\UBW
├── ubw_p_cifar10.py          # CLI entrypoint
├── ubw\
│   ├── cli.py                # command definitions
│   ├── data.py               # CIFAR-10, trigger, UBW-P dataset
│   ├── models.py             # CIFAR-10 ResNet-18
│   ├── trainer.py            # training loop
│   ├── metrics.py            # BA, ASR, Dp, ownership verification
│   ├── compression.py        # pruning and quantization
│   ├── checkpoint.py         # save/load pretrained-style model folders
│   └── utils.py
├── requirements.txt
├── README.md
└── 实验说明.md
```

## Environment

Your CUDA version is 12.1 and the GPU is NVIDIA RTX A4000, so use venv plus PyTorch cu121:

```powershell
cd F:\UBW
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy
```

Check CUDA:

```powershell
python -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Dataset

Place CIFAR-10 Python files here:

```text
F:\UBW\data\cifar-10-batches-py\
├── batches.meta
├── data_batch_1
├── data_batch_2
├── data_batch_3
├── data_batch_4
├── data_batch_5
├── test_batch
└── readme.html
```

Use `--data data`, not `--data data\cifar-10-batches-py`.

## Train

Smoke test:

```powershell
python ubw_p_cifar10.py train-ubwp --epochs 1 --limit-train 2000 --limit-test 1000 --poison-rate 0.1 --output-dir checkpoints/smoke_ubwp
```

Full UBW-P training:

```powershell
python ubw_p_cifar10.py train-ubwp --epochs 200 --batch-size 128 --poison-rate 0.1 --trigger-size 4 --output-dir checkpoints/ubwp_cifar10_resnet18
```

Models are saved as directories:

```text
checkpoints\ubwp_cifar10_resnet18\
├── config.json
├── pytorch_model.bin
├── training_args.json
└── metrics.json
```

## Evaluate

```powershell
python ubw_p_cifar10.py eval --model-dir checkpoints/ubwp_cifar10_resnet18
```

Windows 下建议保持默认 `--workers 0`。如果你手动设置过 `--workers 2`，遇到 `PermissionError: [WinError 5] 拒绝访问` 时改回：

```powershell
python ubw_p_cifar10.py eval --model-dir checkpoints/ubwp_cifar10_resnet18 --workers 0
```

Ownership verification:

```powershell
python ubw_p_cifar10.py verify --model-dir checkpoints/ubwp_cifar10_resnet18 --m 100 --tau 0.25
```

Pruning:

```powershell
python ubw_p_cifar10.py prune-eval --model-dir checkpoints/ubwp_cifar10_resnet18 --rates 0,0.1,0.3,0.5,0.7,0.9
```

Dynamic INT8 quantization:

```powershell
python ubw_p_cifar10.py quant-eval --model-dir checkpoints/ubwp_cifar10_resnet18
```

## Visualize Trigger Outputs

After training both clean and UBW-P models:

```powershell
python visualize_trigger_outputs.py `
  --clean-model-dir checkpoints/clean_cifar10_resnet18 `
  --poison-model-dir checkpoints/ubwp_cifar10_resnet18 `
  --index 0 `
  --output-dir visualizations
```

The script saves:

```text
visualizations\sample_00000\
├── clean_input.png
├── trigger_input.png
├── overview.png
└── probabilities.csv
```
