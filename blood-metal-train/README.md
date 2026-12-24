# blood-metal-train

General-purpose Apple Silicon Metal GPU training framework written in pure Blood (`namespace blood_metal_train`). It layers high-level graph construction, data/codec utilities, losses, schedules, RL/distillation helpers, and a compiled GPU training loop directly on top of `blood-metal`, `blood-metal-rt`, `blood-metal-graph`, and `blood-model` with zero extra FFI or Swift bridges.

## Architecture

```
Your task graph (vision/ISP, audio/FFT, multimodal, LLM/RL)
   |
   +--> ModelBuilder (nn.blood) + signal.blood + loss.blood
   +--> DatasetManifest / codecs (data.blood, codec.blood) + SeededRng (rng.blood)
   +--> LrSchedule / ParamGroupRule (schedule.blood) + RolloutBuffer / GRPO (rl.blood)
   |
   v
Trainer / EvalRunner (trainer.blood)
   |-- Per-param-group LR/WD/AdamW bias-correction patching (zero recompile)
   |-- Optional global grad-norm clipping, NaN/Inf step skip, host-side EMA
   |-- .safetensors checkpoint save/resume & prefix-strip deployment export
   |
   v
blood-model (GpuSession, mmap loader) -> blood-metal-graph (AD, fusion, arena, codegen)
   -> blood-metal (MSL shader compiler) -> blood-metal-rt (Metal 3 / Metal 4 runtime)
```

## Modules

| File | Responsibility |
| --- | --- |
| `src/error.blood` | `TrainError` and `train_err` / `wrap_io_err` / `wrap_graph_err` |
| `src/rng.blood` | Deterministic `SeededRng` (`Xoshiro256++`), normal/Poisson/weighted sampling, shuffle, antithetic & Haar-orthogonal Gaussian noise |
| `src/codec.blood` | Pure-Blood CRC32/Adler32, DEFLATE/zlib inflate + stored deflate, `.npy`, ZIP/`.npz`, and PNG codecs |
| `src/data.blood` | `HostTensor` (layout transforms, crop/flip, stack), JSONL `DatasetManifest`, sequential/weighted `BatchSampler`, `TensorLruCache` |
| `src/schedule.blood` | `LrSchedule` (`Constant`, `Linear`, `Cosine`, `WarmupCosine`, `StepDecay`, `Exponential`, `OneCycle`), `ParamGroupRule`, `no_decay_for_1d` |
| `src/checkpoint.blood` | `BestTracker`, `GateRule` / `evaluate_gate`, deterministic JSONL `MetricRecord` logging, key-sorted JSON run-state, prefix tensor filtering |
| `src/nn.blood` | Hierarchical `ModelBuilder` (PyTorch-compatible dotted names), `InitSpec`, linear/conv/norm/attention/residual/ConvNeXt/upsample blocks, `apply_lora_to_graph` |
| `src/loss.blood` | `LossAccumulator` (with raw aux scalar outputs), L1/MSE/SmoothL1/Charbonnier, masked variants, BCE/CE/Dice, cosine, KL, gradient matching, FFT magnitude, log-PSD, DoG, DPO, GRPO clipped surrogate, Gaussian log-prob |
| `src/signal.blood` | Color-space transforms, CIEDE2000, image gradients, Sobel, Gaussian blur, Laplacian pyramid, Haar DWT/IDWT, bilateral grid slice, cross-spectral MTF, PSNR |
| `src/rl.blood` | `GrpoConfig`, `DpoConfig`, `RolloutBuffer`, group-relative advantages, best-of-`G` weights, `sample_policy_noise`, Schulman KL, distillation shape validation |
| `src/trainer.blood` | `Trainer`, `EvalRunner`, `TrainerConfig`, `StepReport`, `ParamDispatchPatch`, `distill_step`, `step_grpo`, `detect_chip` / `resolve_chip` |
| `src/lib.blood` | `VERSION`, `default_adamw_config`, `default_sgdw_config`, `default_lora_trainer_config`, `format_step_report`, `format_trainer_summary` |
| `main.blood` | CLI entry point (`blood_metal_train.main`) |
| `tools/pt_safetensors_bridge.py` | Standalone PyTorch `.pt` <-> `.safetensors` / `.npy` / `.npz` conversion, packing, inspection, and numerical comparison tool |

## CLI

```sh
blood-metal-train device
blood-metal-train inspect-data <path.{npy,npz,png,safetensors,jsonl}>
blood-metal-train inspect-ckpt <path.safetensors>
blood-metal-train demo-vision  [--steps 8] [--chip <id>]
blood-metal-train demo-rl      [--steps 5] [--chip <id>]
```

- `device` reports the active Metal GPU, family/Metal 4 capabilities, and matched `ChipSpec`.
- `inspect-data` reads `.npy` headers, `.npz` entries (peeking small `.npy` members), `.png` metadata, `.safetensors` headers, or `.jsonl` dataset manifests without loading multi-GB weight payloads.
- `inspect-ckpt` parses a `.safetensors` header via bounded prefix reads and prints all tensors, dtypes, shapes, total parameter count, and `__metadata__`.
- `demo-vision` trains a small `Conv2d` + `GroupNorm` + `GELU` + residual + bilinear-upsample encoder-decoder with `LossAccumulator` (`L1` + `FFT magnitude` + `gradient_matching`), `WarmupCosine`, and gradient clipping on synthetic data.
- `demo-rl` runs a small continuous-action GRPO loop combining `sample_policy_noise`, `compute_group_advantages`, `grpo_clipped_surrogate_loss`, Schulman KL, `Trainer.step_grpo`, and frozen/synced `EvalRunner` instances.

## PyTorch Bridge (`tools/pt_safetensors_bridge.py`)

Uses only the Python standard library for `.safetensors`/`.npy`/`.npz` operations and imports `torch` lazily for `.pt` subcommands:

```sh
python3 tools/pt_safetensors_bridge.py pt2st model.pt model.safetensors --strip-prefix module.
python3 tools/pt_safetensors_bridge.py st2pt trained.safetensors trained.pt
python3 tools/pt_safetensors_bridge.py pack-dir ./samples -o dataset.safetensors
python3 tools/pt_safetensors_bridge.py inspect model.safetensors
python3 tools/pt_safetensors_bridge.py verify-pair ref.safetensors out.safetensors --atol 1e-4
```

## Adding a New Task

1. **Prepare data and optional pretrained weights:** convert PyTorch checkpoints with `pt2st`, pack arrays with `pack-dir` (or keep `.npy`/`.npz`/`.png` files), and write a JSONL `DatasetManifest` referencing them.
2. **Build the forward graph:** construct layers under `ModelBuilder` so parameter names match your checkpoint hierarchy (e.g. `Conv2d`/`res_block_2d`/`signal` for vision/ISP, `rfft2`/`log_psd_loss` for audio/FFT, `multi_head_cross_attention` for multimodal, `apply_lora_to_graph` for LLM adapters).
3. **Accumulate losses:** combine weighted terms with `LossAccumulator` and extract `(loss, acc.aux_nodes(), acc.aux_names())` so every term is logged alongside the total loss.
4. **Configure and run `Trainer`:** start from `default_adamw_config`, `default_sgdw_config`, or `default_lora_trainer_config`, add `ParamGroupRule` entries for differential learning rates or freezing/unfreezing (`trainable: .Some(false)`), enable `ema_decay` if desired, and call `Trainer.new` (releasing with `defer { Trainer.release(move tr) }`).
5. **Add distillation or RL if needed:** compile a frozen teacher or reference policy with `EvalRunner.new` (`CompileMode.Eval`) and call `Trainer.distill_step`, or collect rollouts in `RolloutBuffer`, score with `compute_group_advantages`, and call `Trainer.step_grpo`.
6. **Log and export:** convert `StepReport` via `to_metric_record` for `append_metric_jsonl`, track checkpoints with `BestTracker` / `evaluate_gate`, save resumable state with `include_opt_state: true`, and export deployment weights with `include_opt_state: false`, `exclude_prefixes`, and optional `use_ema: true`.
