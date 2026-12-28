# blood-metal

A [Blood](https://github.com/anomalyco/blood) workspace implementing an end-to-end Apple Silicon Metal 4 stack — from a Blood-to-MSL 4.1 compiler and exception-safe Objective-C runtime to a model graph compiler, inference/autotuning CLI, and general-purpose Metal training framework — with zero external Blood dependencies and zero Swift bridges.

[Blood Inference for macOS](blood-inference/README.md) runs Muse Glimmer 1.5 with DFlash-2 on Apple silicon. Load a local weight pack, compare speculative decoding, or profile prompt ingestion in the native Blood UI. The [M5 Max results](blood-inference/docs/m5-performance.md) cover prompt latency, throughput, output parity and pack quality. The [graph tools](blood-inference/docs/graph-tools.md) also work with the release CLI.

## Workspace packages

| Package | Version | FFI | Description |
| --- | --- | --- | --- |
| [`blood-metal`](blood-metal/README.md) | `0.9.1` | None | Pure-Blood MSL 4.1 compiler (AST/memory/fast-render optimizers, 48-SKU Apple Silicon GPU DB, 25-format quant DB, `MPPTensorOps` validator, 64-format TBDR render analyzer, reflection, Blood/C ABI headers, LSP, formatter). |
| `blood-metal-rt` | `0.4.0` | ObjC MRC | Thin exception-safe `-fno-objc-arc` Objective-C shim wrapping `Metal`, `Foundation`, and `CoreFoundation` (Metal 4 `CommandQueue4`/`ComputeContext4`, `MTLTensor`, `CounterHeap`, `SharedEvent`, `ResidencySet`, read-only `mmap` buffers, ICBs). |
| `blood-metal-graph` | `0.1.0` | None | Pure-Blood model graph compiler: SSA IR, reverse-mode autodiff, `egg`-style e-graph rewrites, fusion, chip-aware cost model, lifetime arena + Layer 3 verifier, CPU FP64 & PIT verifier, Blood-Metal shader codegen (dense/quantized matmul, split-K, SDPA/MLA, linear-attention recurrences, MoE, dilated/grouped/depthwise `Conv2d` fwd/bwd, `Pool2d`, `Resize2d`, `GridSample2d`, mixed-radix 2/3/5 `Rfft2`/`Irfft2`, radix-select `OrderStat`/`median`/`quantile`, `Pad`/`Flip`/`CumSum`/`Unfold2d`/`Fold2d`), `safetensors`/GGUF v3 codecs, HF + SentencePiece tokenizer, and `.bmdl` bundles. |
| `blood-model` | `0.1.0` | via `blood-metal-rt` | Metal 4 host executor, sharded `safetensors` streaming loader, `GpuTrainer` (AdamW/SGDW + LoRA), `CounterHeap` autotuner, autoregressive generator, and CLI. |
| [`blood-inference`](blood-inference/README.md) | `0.1.0` | via `blood-metal-rt` | Glimmer text inference, native BPE, staged and mapped packs, DFlash-2 verification and graph profiling. |
| [`blood-inference-ui`](blood-inference/README.md#start-on-this-mac) | `0.1.0` | Blood UI + AppKit | Native Playground, pack conversion and loading, throughput studies and Metal graph inspection. |
| [`blood-metal-train`](blood-metal-train/README.md) | `0.1.0` | via `blood-metal-rt` | General-purpose Metal training framework: hierarchical `ModelBuilder` (`nn`), differentiable `loss` + `LossAccumulator`, `signal`/color (IEC sRGB↔Lab, Sharma 2005 CIEDE2000, Haar DWT/IDWT, bilateral grid slice, Gaussian/Sobel/Laplacian), `Trainer` & frozen `EvalRunner` (per-param-group zero-recompile patching, `skip_nonfinite`, EMA, strict resume/export), `LrSchedule`, GRPO/DPO helpers, `RegressionGate`, pure-Blood DEFLATE/zlib/PNG/NumPy `.npy`/`.npz` codecs, JSONL `DatasetManifest`, `TensorLruCache`, deterministic `SeededRng`, and a PyTorch↔`safetensors` bridge script. |

## Requirements

- macOS on Apple Silicon with Xcode and the Metal Toolchain (`xcrun metal`, `metallib`, Clang 16+)
- Blood `0.0.25`

## Quick start

```sh
# Type-check and lint the full workspace
blood check
blood lint

# Build the CLIs (build blood-metal first; blood-metal-rt tests invoke it)
blood build blood_metal.main -o ./blood-metal/blood-metal
blood build blood_model.main -o ./blood-model/blood-model
blood build blood_metal_train.main -o ./blood-metal-train/blood-metal-train

# Run all tests (auto-selects VM for std.Tape fuzz tests and native for Metal FFI)
MTL_DEBUG_LAYER=1 blood test

# Smoke-test device detection and training demos
./blood-metal-train/blood-metal-train device
./blood-metal-train/blood-metal-train demo-vision --steps 5
./blood-metal-train/blood-metal-train demo-rl --steps 4
```

Optional: set `BLOOD_MODEL_TEST_HF_DIR` to a local Gemma 4 E2B Hugging Face snapshot directory to enable the two large-checkpoint `mmap` streaming tests in `blood-model/tests/model_tests.blood` (they skip automatically when unset).
