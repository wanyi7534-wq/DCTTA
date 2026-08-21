# DCTTA Windows 1-Image Smoke Test

记录日期：2026-08-21

## Environment

| 项目 | 配置 |
|---|---|
| OS | Windows |
| Conda environment | `dctta` |
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| CUDA runtime | 12.8；CUDA available |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，约 8 GB dedicated VRAM |

## Baseline

```powershell
python test_promptir.py --batch_size 1 --num_workers 0 --max_samples 1
```

| 项目 | 记录 |
|---|---|
| 输入 | `testdata/Rain100H/LQ/norain-1.png` |
| GT | `testdata/Rain100H/GT/norain-1.png` |
| 输出 | `results/Rain100H_PromptIR_reproduction/norain-1.png` |
| PSNR | 22.793 dB |
| SSIM | 0.7935 |
| 耗时 | 未单独记录完整 wall-clock；日志中的评估区间约 1.7 秒 |

## DCTTA

```powershell
python train_test_promptir.py --batch_size 1 --num_workers 0 --max_samples 1 --iterations 1 --smoke_patch_size 256 --memory_monitor
```

| 项目 | 记录 |
|---|---|
| 输入 | `testdata/Rain100H/LQ/norain-1.png` |
| GT | `testdata/Rain100H/GT/norain-1.png` |
| 输出 | `results/Rain100H_DCTTA_reproduction/norain-1.png` |
| Adaptation crop | 256×256；非论文默认 320×320 |
| Adaptation iterations | 1 |
| PSNR | 22.801 dB |
| SSIM | 0.7935 |
| `loss_s` | 0.29787561297416687 |
| `loss_t` | 1.518925666809082 |
| 耗时 | 日志首条至完成约 70.6 秒；不含 Python 进程启动前开销 |

成功执行的核心链路：Fisher/TIPS → EMA Teacher augmentation pseudo-label → RDDM → Student adaptation → VGG19 perceptual loss → optimizer/参数更新 → 最终推理与评估。

## Memory Profile

数值来自 `--memory_monitor` 日志，单位为 MiB。

| 阶段 | Allocated | Reserved | Max allocated |
|---|---:|---:|---:|
| PromptIR loaded | 136.1 | 154.0 | 136.1 |
| Teacher created | 273.4 | 296.0 | 273.4 |
| Fisher before | 273.4 | 296.0 | 273.4 |
| Fisher after | 289.7 | 342.0 | 12764.6 |
| RDDM created | 431.1 | 458.0 | 12764.6 |
| Pseudo-label after | 434.1 | 464.0 | 12764.6 |
| RDDM forward after | 860.2 | 3228.0 | 12764.6 |
| First loss forward after | 13441.7 | 13640.0 | 13506.4 |
| Second loss forward after | 13569.8 | 13752.0 | **13634.5** |
| Adaptation resources released | 730.1 | 886.0 | 13634.5 |

日志峰值为 13634.5 MiB，约 13.3 GiB。该值高于约 8 GB dedicated VRAM；Windows/WDDM 的 shared GPU memory 可能参与，因此不能把 PyTorch allocator 日志简单解释为物理独立显存占用。

## Interpretation

本次目标是验证 Windows 上的 end-to-end reproduction 链路，不是验证论文最终性能。

- PromptIR baseline：22.793 dB / 0.7935
- DCTTA：22.801 dB / 0.7935
- 单图 PSNR 差值：+0.008 dB
- SSIM 在四位小数下基本不变

一张图、一次 adaptation iteration 且使用 256×256 smoke crop 的结果没有统计意义，不能据此判断 DCTTA 的整体效果，也不能与论文完整 Rain100H 表格直接比较。能够确认的是：当前 Windows 环境已经成功运行完整算法链。

## Engineering Findings

- 原入口包含 CLIP、mmcv、wandb、Lightning 等 active path 未使用或非核心 import，造成不必要的环境阻塞。
- 数据、checkpoint、结果目录、`wavelet.mat` 和 `mkdir -p` 等位置存在 Linux 硬编码或 Windows 不兼容写法。
- 原先的 `CUDA_VISIBLE_DEVICES=4` 不适合单 GPU Windows 机器。
- `SRTTA` 构造时 logger 使用位置参数传递到了 fisher 参数，导致 logger/fisher 绑定错误。
- `origin_model` 被完整创建并移至 GPU，但没有参与后续计算。
- Fisher、RDDM、RDDM EMA、Teacher、Student 与 VGG19 会形成显著的同时驻留和激活压力。
- 原 `compute_loss2()` 每调用一次都会重新创建 `PerceptualLoss`/VGG19，而每个 adaptation step 会调用两次。
- 已采用的工程修复包括 RDDM 延迟创建、source/Fisher/mask CPU 常驻、VGG19 单实例复用、无用 Teacher forward 删除和阶段资源释放；论文核心机制及 loss 权重保持不变。

## Next Step

当前不立即运行完整 Rain100H。若需要进一步验证，建议先执行 5–10 image mini-evaluation，汇总均值、逐图差值、耗时和峰值内存，再决定是否运行完整实验。

实验图片、日志、checkpoint 与 RDDM 中间文件继续保留在本地并由 `.gitignore` 排除。本次不复制示例图片；如果以后需要 GitHub 展示图，应先建立明确的 `examples/` 目录规范并人工选择单张结果。
