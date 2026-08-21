"""Read-only environment and resource checks for local DCTTA reproduction."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from urllib.parse import urlparse

import scipy.io


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
CORE_MODULES = (
    "torch",
    "torchvision",
    "einops",
    "numpy",
    "PIL",
    "cv2",
    "scipy",
    "tqdm",
    "accelerate",
    "ema_pytorch",
    "Augmentor",
    "huggingface_hub",
    "imageio",
    "skimage",
)


def image_names(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    return {
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")

    missing_modules = []
    for module_name in CORE_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # report broken binary imports as well as missing modules
            missing_modules.append((module_name, str(exc)))

    import torch
    import torchvision

    print(f"Torch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA runtime: {torch.version.cuda}")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    print(f"GPU: {gpu_name}")

    if missing_modules:
        for name, error in missing_modules:
            print(f"Dependency {name}: FAILED ({error})")
        environment_ok = False
    else:
        print("Core dependencies: OK")
        environment_ok = torch.cuda.is_available()

    lq_dir = ROOT / "testdata" / "Rain100H" / "LQ"
    gt_dir = ROOT / "testdata" / "Rain100H" / "GT"
    lq_names = image_names(lq_dir)
    gt_names = image_names(gt_dir)
    dataset_ok = bool(lq_names) and lq_names == gt_names
    print(f"Rain100H LQ: {'OK' if lq_dir.is_dir() else 'MISSING'} ({len(lq_names)} images)")
    print(f"Rain100H GT: {'OK' if gt_dir.is_dir() else 'MISSING'} ({len(gt_names)} images)")
    print(f"Rain100H pairing: {'OK' if dataset_ok else 'FAILED'}")

    wavelet_path = ROOT / "pretrain" / "wavelet.mat"
    try:
        wavelet_data = scipy.io.loadmat(str(wavelet_path))
        wavelet_ok = wavelet_path.is_file() and "rec2" in wavelet_data
    except Exception as exc:
        wavelet_ok = False
        print(f"Wavelet load error: {exc}")
    print(f"Wavelet: {'OK' if wavelet_ok else 'FAILED'} ({wavelet_path})")

    checkpoint_path = ROOT / "pretrain" / "model.ckpt"
    print(f"Checkpoint: {'FOUND' if checkpoint_path.is_file() else 'MISSING'} ({checkpoint_path})")

    from torchvision.models import VGG19_Weights

    weight_url = VGG19_Weights.IMAGENET1K_V1.url
    weight_name = Path(urlparse(weight_url).path).name
    vgg_path = Path(torch.hub.get_dir()) / "checkpoints" / weight_name
    print(f"VGG19: {'CACHED' if vgg_path.is_file() else 'MISSING'} ({vgg_path})")

    print(f"Environment: {'OK' if environment_ok else 'FAILED'}")
    print(f"Dataset: {'OK' if dataset_ok else 'FAILED'}")
    print(f"Wavelet: {'OK' if wavelet_ok else 'FAILED'}")
    return 0 if environment_ok and dataset_ok and wavelet_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

