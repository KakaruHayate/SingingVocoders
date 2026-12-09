# SoulX-Singer mel → PC-NSF-HiFiGAN 44.1 kHz 微调

本分支（`soulxsr`）在**不改动**原有 44.1 kHz 训练/推理路径的前提下，新增了一条
“SoulX 24 kHz mel 作为声码器输入、44.1 kHz 波形作为目标”的微调链路。

适用场景：SoulX-Singer 生成的 24 kHz mel（0–12 kHz）直接驱动 44.1 kHz
PC-NSF-HiFiGAN，让声码器学会把 12–22 kHz 补出来；这是带宽扩展（BWE），
不是在恢复真实高频。

---

## 1. 新增/修改的文件

| 文件 | 作用 |
|---|---|
| `utils/soulx_mel.py` | 完整移植 SoulX-Singer 的 mel 提取（1920/480/128/0–12 kHz、幅度谱、`ln(clamp 1e-5))`、`(x+4.92)/sqrt(8.14)` 标准化），**独立于** `utils/wav2mel.py`；含 44.1k→24k 重采样、反标准化、时间上采样。 |
| `process_soulx.py` | 预处理：44.1 kHz 音频 → 24 kHz → SoulX mel → 反标准化 → 上采样到 86.13 fps；F0 在 44.1 kHz hop 512 网格上提取。输出 `.npz` 键与 `process.py` 完全一致。 |
| `training/soulx_nsf_HiFigan_task.py` | 微调 task：数据集支持、`key_aug`/`pc_aug` 的 SoulX mel 重提取、`Conv2d(1,1,(1,5))` 过渡层、独立 LR、验证 SNR/MSE/PSNR（PR #17 的 metric 部分）。 |
| `utils/audio_metrics.py` | 从 `resemble-ai/Perth`（MIT）移植的 `calculate_audio_metrics`（SNR/MSE/PSNR）。 |
| `configs/ft_hifigan_soulx_5090.yaml` | RTX 5090 32 GB、f32 的微调 + 预处理配置。 |

> 没有修改 `utils/wav2mel.py`、`models/nsf_HiFigan/models.py`、`HiFiloss` 等原有 44.1 kHz 路径；
> 原 task 仍可正常使用。

---

## 2. Mel 契约（训练与推理必须一致）

```
44.1 kHz waveform
  └─ torchaudio sinc-Hann resample (width=6, rolloff=0.99) → 24 kHz
       └─ SoulX mel: n_fft=1920, hop=480, win=1920, 128 mels, fmin=0, fmax=12000
            magnitude → ln(clamp(1e-5)) → (x + 4.92) / sqrt(8.14)
              └─ 反标准化: x * sqrt(8.14) - 4.92        （自然对数域，floor = -11.5129）
                   └─ 最近邻插值 50 fps → 44.1 kHz 帧网格（86.1328125 fps, hop 512）
                        └─ PC-NSF-HiFiGAN (44.1 kHz)
```

要点：

- **时间轴**：50 → 86.1328 fps 是精确的 `441:256`；每个 SoulX 帧在 44.1 kHz 下是 882 个采样。
  预处理阶段用固定最近邻插值；训练时只在其后接一个 `Conv2d(1,1,(1,5), bias=False)`
  时域过渡层（5 个权重，无 bias）。
- **频率轴**：SoulX 的 128 bin 覆盖 0–12 kHz，声码器的 128 bin 覆盖 40–16 kHz。
  其中 119 个 bin 在 12 kHz 以下，9 个 bin（12.31–15.54 kHz）没有真实输入。
  频率重映射完全交给预训练 `conv_pre` 去适应；**没有**单独的 adapter/频带混合层。
- **floor**：SoulX 的 `ln(1e-5) = -11.5129` 正好等于 SingingVocoders collater 的
  `torch.clamp(..., min=np.log(1e-5))`，所以**不需要额外的 floor remap**。
- **F0**：在 44.1 kHz 原始音频上按 hop 512 提取（86.13 fps），与声码器帧对齐；
  不是把 50 fps 的 F0 插值过来。

---

## 3. 使用

### 3.1 数据准备

- 44.1 kHz 单声道音频（`.wav` / `.flac`）；低于 44.1 kHz 的文件会被拒绝。
- 编辑 `configs/ft_hifigan_soulx_5090.yaml`：

```yaml
data_input_path: ['/path/to/44k_wavs']
data_out_path:  ['/path/to/cache']
```

- 运行（在仓库根目录）：

```bash
python process_soulx.py --config configs/ft_hifigan_soulx_5090.yaml --num_cpu 8
```

输出：

```
cache/**.npz  # audio [N] 44.1k, mel [T,128], f0 [T], uv [T], pe
data_soulx/train
data_soulx/valid
```

### 3.2 微调

```bash
python train.py --config configs/ft_hifigan_soulx_5090.yaml --exp_name soulx_ft
```

`finetune_ckpt_path` 指向 `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.ckpt`
（mini_nsf）。`finetune_strict_shapes: true`：generator/discriminator 形状与预训练一致；
SoulX frontend 和 2 参数的过渡层是新增模块，`strict=False` 会随机初始化/忽略缺失键。

### 3.3 显存 / 精度（RTX 5090 32 GB）

- `pl_trainer_precision: '32-true'`，**不要**改成 `16-mixed` / `bf16`。
- 默认 `batch_size: 12`、`crop_mel_frames: 48`；`pc_aug_rate: 0.4` 会把部分 batch
  复制成 4 份，实际峰值约 2.2× 名义 batch。
- OOM 时按顺序降：`10 × 48` → `12 × 40` → `10 × 40`。
- 有余量可试 `14 × 48`，先用 `nvidia-smi` 确认。
- 5090 需要 CUDA 12.8+ 的 PyTorch（Blackwell）；`torch.cuda.is_available()` 为真再启动。
- 严格 IEEE f32（禁用 TF32）会明显拖慢卷积；如确有需要，取消注释
  `training/soulx_nsf_HiFigan_task.py` 中 `soulx_nsf_HiFigan.__init__` 的两行。

---

## 4. 过渡层（Conv2d(1,1,(1,5)), bias=False）

纯最近邻插值之后接一个按参考 `UpsampleLayer` 风格写的时域卷积：

```python
nn.Conv2d(1, 1, kernel_size=(1, 5), padding=(0, 2), bias=False)
```

- 把 `[B, 128, T]` 看成 `[B, 1, 128, T]`，输入/输出都是 **1 个通道**；
- kernel 只在时间轴上（`1×5`），**不做频带混合**；
- **不含 bias**，只有 **5 个权重**；
- 初始化 center tap = 1、其余 = 0 → step 0 与纯插值完全一致，不会冲击预训练声码器；
- 作用：对 50→86.13 fps 的最近邻插值结果做可学习的 5-tap 平滑（抑制阶梯感）；
- 训练 lr：`soulx_transition_lr: 1e-4`（generator 1e-5）；
- 消融：`soulx_transition_enabled: false`（纯插值，零参数）；
  `soulx_transition_kernel: 1` 退化为单个 scalar gain（无 bias）。

---

## 5. 验证指标

`metrics_enabled: true` 时，验证阶段会额外记录：

- `val_snr`（dB）
- `val_mse`
- `val_psnr`（dB）

它们来自 `calculate_audio_metrics`（Perth，MIT），是**波形**指标，
**不会**混入 `total_loss`（PR #17 原实现会把它们加进 loss，这里改为独立日志）。

---

## 6. 已知限制

- 12–16 kHz 的 9 个包络 bin 是推断的；12–22 kHz 全部由声码器生成。
- SoulX mel 的 20 ms 帧移（vs 44.1k 的 11.6 ms）限制了瞬态/齿音细节，
  过渡层和声码器都无法突破这个信息上限。
- 商用前请确认 `pc_nsf_hifigan` 权重许可（CC BY-NC-SA 4.0）。

---

## 7. 部署提示（重要）

- 过渡层是 **5-tap、无 bias** 的时域 FIR（`Conv2d(1,1,(1,5), bias=False)`）。
  推理时按原样跑这个小卷积即可；它只有 5 个权重，也可以折进插值/重采样滤波器。
- 如果改用 `soulx_transition_kernel: 1`，它退化为单个 scalar gain（无 bias），
  可以折叠进 mel 反标准化：

```
y = w * (m * sqrt(8.14) - 4.92)
  = (w * sqrt(8.14)) * m - w * 4.92
```

  即把推理端的 `a = sqrt(8.14), c = -4.92` 换成
  `a = w * sqrt(8.14), c = -w * 4.92`。
- 想完全不改运行时：训练时 `soulx_transition_enabled: false`，得到纯插值版本，
  vocoder 直接吃 `process_soulx.py` 产出的 mel。
- 推理链路必须与预处理一致：

```
DiT 50 fps mel (SoulX 标准化)
  → 反标准化 x*a + c
  → 固定最近邻插值到 T44 = round(44.1k 采样数 / 512)
  → Conv2d(1,1,(1,5))（若启用）
  → PC-NSF-HiFiGAN + F0(44.1k hop512)
```

- F0 不能沿用 50 fps 的 SoulX F0；必须按 44.1 kHz / hop 512 重新提取或重采样到 86.13 fps。
- 现有 `pc_nsf_hifigan` C++ consumer 只跑 generator；kernel=5 的 5-tap conv 需要一起跑，
  kernel=1 时折叠进反标准化后无需改它。
