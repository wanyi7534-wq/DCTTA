# Windows 最小复现说明

## 已验证环境

- Windows，Conda 环境 `dctta`
- Python 3.10.20
- PyTorch 2.7.1+cu128
- torchvision 0.22.1+cu128
- CUDA 12.8（PyTorch runtime），CUDA 可用
- NVIDIA GeForce RTX 5060 Laptop GPU（约 8 GB dedicated VRAM）

不要直接执行 `pip install -r requirements.txt`。该文件是作者环境快照，包含与当前 PyTorch/CUDA 冲突的版本、重复包和当前 active path 不需要的大型可选依赖。

## 核心依赖

PromptIR/DCTTA active path 需要 PyTorch、torchvision、einops、NumPy、Pillow、OpenCV、SciPy、tqdm、accelerate、ema-pytorch、Augmentor、huggingface-hub、imageio 和 scikit-image。当前 `dctta` 环境已经满足这些依赖。

CLIP、mmcv、wandb、Lightning、matplotlib 和 scikit-video 均不是当前 PromptIR/DCTTA active path 的核心必需依赖；旧模型、绘图和 NIQE 代码采用可选或 lazy import。

## 数据和权重

Rain100H 应保持以下结构，LQ 与 GT 文件名必须一一对应：

```text
testdata/Rain100H/
├── LQ/
└── GT/
```

PromptIR 3-task 权重放在 `pretrain/model.ckpt`，5-task 权重名为 `pretrain/epoch=80.ckpt`。官方仓库 README 提供的下载入口：

<https://drive.google.com/drive/folders/1pTDAtMMPIdsGIAvQc0nr5tJs8qOYIpZ4?usp=sharing>

`pretrain/wavelet.mat` 随仓库提供。DCTTA perceptual loss 还需要 torchvision VGG19 ImageNet 权重；环境自检只检查缓存，不应在实验中临时下载未知权重。

## 环境自检

```powershell
python tools/check_environment.py
```

权重、数据、VGG19 cache 与 wavelet 文件均确认正常后，再执行 smoke test。

## Successful Smoke Tests

以下结果只用于验证 Windows 本地代码链路，不是论文完整实验，也不能与论文完整表格直接比较。

### PromptIR baseline：1 image

```powershell
python test_promptir.py --batch_size 1 --num_workers 0 --max_samples 1
```

- 输入：`testdata/Rain100H/LQ/norain-1.png`
- GT：`testdata/Rain100H/GT/norain-1.png`
- 输出：`results/Rain100H_PromptIR_reproduction/norain-1.png`
- PSNR：22.793 dB
- SSIM：0.7935

### DCTTA：1 image end-to-end

```powershell
python train_test_promptir.py --batch_size 1 --num_workers 0 --max_samples 1 --iterations 1 --smoke_patch_size 256 --memory_monitor
```

- 输入：`testdata/Rain100H/LQ/norain-1.png`
- GT：`testdata/Rain100H/GT/norain-1.png`
- 输出：`results/Rain100H_DCTTA_reproduction/norain-1.png`
- PSNR：22.801 dB
- SSIM：0.7935
- `loss_s`：0.29787561297416687
- `loss_t`：1.518925666809082

Fisher/TIPS、EMA Teacher augmentation pseudo-label、RDDM、Student adaptation、VGG19 perceptual loss、参数更新及最终评估均已成功执行。

该 smoke test 显式使用 `--smoke_patch_size 256`；这不是完整论文复现采用的默认 `--patch_size 320`。单张图的 PSNR 仅提高 0.008 dB，SSIM 在四位小数下不变，不具有统计意义。

完整记录见 `experiments/dctta_smoke_test.md`。

## 显存说明

本次 DCTTA 日志中的关键值：

- Fisher 完成后：allocated 289.7 MiB，reserved 342.0 MiB
- RDDM 创建后：allocated 431.1 MiB，reserved 458.0 MiB
- RDDM forward 后：allocated 860.2 MiB，reserved 3228.0 MiB
- loss 阶段最高 `max_memory_allocated`：13634.5 MiB（约 13.3 GiB）

测试机器约有 8 GB dedicated VRAM。Windows/WDDM 可能使用 shared GPU memory，因此 PyTorch allocator 的累计峰值不能直接等同于物理独立显存容量。完整实验仍有明显的显存和系统内存风险。

当前工程优化包括：删除未使用的 `origin_model`、延迟创建 RDDM、将 source/Fisher/mask 常驻于 CPU、复用单个 PerceptualLoss/VGG19、移除无用 Teacher forward，并在 adaptation 完成后释放阶段资源。这些调整不删除论文核心机制。

## 输出与 Git

不要提交 PromptIR/VGG 权重、生成 checkpoint、日志、Python 缓存、RDDM 中间结果或 reproduction 输出目录。当前 `.gitignore` 已覆盖这些内容。

如需在 GitHub 展示一张示例图，建议先约定 `examples/` 的命名、来源与许可说明，再人工选择单张结果；当前仓库没有明确的 examples 目录规范，因此本次不复制图片。
