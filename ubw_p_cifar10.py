"""UBW-P 复现实验的命令行入口。

这个文件只负责转发到 ubw.cli，具体实现拆在 ubw/ 目录下，方便后续维护和扩展。
"""

from pathlib import Path
import sys


def _venv_hint() -> str:
    root = Path(__file__).resolve().parent
    venv_python = root / ".venv" / "Scripts" / "python.exe"
    activate = root / ".venv" / "Scripts" / "Activate.ps1"
    return (
        "\n\n可能原因：当前命令没有使用项目虚拟环境，或 PyTorch 安装到了错误的 Python 中。"
        f"\n当前 Python: {sys.executable}"
        f"\n建议先执行: {activate}"
        f"\n或者直接使用: {venv_python} ubw_p_cifar10.py <command> ..."
        "\n\n例如："
        f"\n{venv_python} ubw_p_cifar10.py eval --model-dir checkpoints/ubwp_cifar10_resnet18"
    )


try:
    from ubw.cli import main
except (ModuleNotFoundError, OSError) as exc:
    raise SystemExit(f"导入实验依赖失败：{exc}{_venv_hint()}") from exc


if __name__ == "__main__":
    main()
