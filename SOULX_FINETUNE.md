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
| `utils/soulx_mel_adapter.py` | 小型可学习适配层：1×1 频带重映射 + 50 fps 卷积 + 插值回 86.13 fps；残差门控初始化为 0（step 0 等价于固定线性插值）。 |
| `process_soulx.py` | 预处理：44.1 kHz 音频 → 24 kHz → SoulX mel → 反标准化 → 上采样到 86.13 fps；F0 在 44.1 kHz hop 512 网格上提取。输出 `.npz` 键与 `process.py` 完全一致。 |
| `training/soulx_nsf_HiFigan_task.py` | 微调 task：数据集支持、`key_aug`/`pc_aug` 的 SoulX mel 重提取、adapter 接入、独立 LR、验证 SNR/MSE/PSNR（PR #17 的 metric 部分）。 |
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
                   └─ 时间插值 50 fps → 44.1 kHz 帧网格（86.1328125 fps, hop 512）
                        └─ PC-NSF-HiFiGAN (44.1 kHz)
```

要点：

- **时间轴**：50 → 86.1328 fps 是精确的 `441:256`；每个 SoulX 帧在 44.1 kHz 下是 882 个采样。
  预处理阶段用固定线性插值；adapter 在这个基础上学习一个残差修正。
- **频率轴**：SoulX 的 128 bin 覆盖 0–12 kHz，声码器的 128 bin 覆盖 40–16 kHz。
  其中 119 个 bin 在 12 kHz 以下，9 个 bin（12.31–15.54 kHz）没有真实输入。
  adapter 的 1×1 卷积负责学习这个频带重映射和 9 个 bin 的外推。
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
adapter 和 SoulX frontend 是新增模块，`strict=False` 会随机初始化/忽略缺失键。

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

## 4. Adapter

`SoulxMelAdapter`（`utils/soulx_mel_adapter.py`）：

```
[ B,128,T86 ] ── area downsample → 50 fps ── 1x1 (频带重映射) ── k5 conv ── 2×residual ── linear interp → T86 ── k5 conv
      └──────────────────────────── base: 固定线性插值 ────────────────────────────────┘
                                     output = base + residual_scale * learned
```

- `residual_scale` 初始为 0 → step 0 与“纯线性插值”完全一致，不会冲击预训练声码器。
- `soulx_adapter_lr: 1e-4`（generator 1e-5）；参数量约 **0.51 M**。
- 想跑消融：`soulx_adapter_enabled: false`（纯插值）。
- 想只做频带重映射、不做时间卷积：`soulx_adapter_internal_resample: false`
  （卷积直接在 86.13 fps 上跑）。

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
  adapter 和声码器都无法突破这个信息上限。
- 商用前请确认 `pc_nsf_hifigan` 权重许可（CC BY-NC-SA 4.0）。

---

## 7. 部署提示（重要）

- **adapter 是新增模块**（约 0.51 M 参数）。如果训练时 `soulx_adapter_enabled: true`，
  导出 GGUF / 推理时必须把 adapter 一起带上，并在 vocoder 之前执行：
  `mel_86 = adapter(mel_86)`。
  如果暂时不想改运行时，用 `soulx_adapter_enabled: false` 训练纯线性插值版本
  （此时 vocoder 直接吃 `process_soulx.py` 产出的 mel）。
- 推理链路必须与预处理一致：

```
DiT 50 fps mel (SoulX 标准化)
  → 反标准化 x*sqrt(8.14)-4.92
  → 固定线性插值到 T44 = round(44.1k 采样数 / 512)
  → [adapter]
  → PC-NSF-HiFiGAN + F0(44.1k hop512)
```

- F0 不能沿用 50 fps 的 SoulX F0；必须按 44.1 kHz / hop 512 重新提取或重采样到 86.13 fps。
- 现有 `pc_nsf_hifigan` C++ consumer 只跑 generator；adapter 需要单独导出/实现
  （1×1 conv + k5 conv + 2 个 residual + 插值，算子都是常规 conv1d/linear）。
