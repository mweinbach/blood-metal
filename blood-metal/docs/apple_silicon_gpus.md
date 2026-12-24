# Apple Silicon GPU Microarchitecture Reference

This document summarizes the hardware parameters encoded in [src/chips.blood](../src/chips.blood) for all 48 Apple Silicon GPU SKUs across **M1–M6** and **A14–A20** (AGX **G13–G18**, `MTLGPUFamilyApple7`–`MTLGPUFamilyApple11`), together with the confidence tags and how `blood-metal` uses them during optimization and analysis.

## 1. Per-Core AGX Microarchitecture (G13–G18)

Every Apple Silicon GPU core from G13 through G18 shares the same scalar-lane SIMT geometry:

| Parameter | Value | Notes |
|---|---|---|
| SIMD-group width | `32` threads | Native scheduling & divergence unit (8 quadgroups of 4 / 2×2) |
| Execution units (EUs) / core | `16` | Each EU executes 8 FP32 ALUs |
| FP32 ALUs / core | `128` | `16 × 8` ALUs |
| Peak FP32 throughput / core | `256` FLOP/cycle | `128` FMA/cycle |
| Peak FP16 throughput / core | `512` FLOP/cycle | `256` FMA/cycle (2× FP32) |
| Max threads / threadgroup | `1024` | `32` SIMD groups (`maxTotalThreadsPerThreadgroup` ceiling) |
| Max resident threads / core | `3072` | `96` SIMD groups (e.g., M1: `8 × 3072 = 24,576` concurrent threads) |
| Max 32-bit GPRs / thread | `128` | Addressable as `256` × 16-bit half-registers (`r0l`/`r0h`) |
| 32-bit uniform registers | `256` | `u0`–`u255` shared across a SIMD group |
| Constant preload cache | `64 KB` | High-bandwidth read-only `constant` address space |
| Cache line / sector size | `128 B` / `32 B` | 128 B coalesced line; 32 B sector (1 B/thread per SIMD group); up to 16 B/thread (`float4`) loads |
| Max threadgroup memory / TG | `32 KB` (`32,768 B`) | Metal API architectural cap per threadgroup |

### Generation Differences (G13 → G18)

| Gen | Metal Family | SoCs | Reg File / Core | Phys TG SRAM / Core | Max Tile Mem | L1D / Core | L2 BW / Cycle / Core | Matrix FP16 / Cycle / Core | Key Features |
|---|---|---|---|---|---|---|---|---|---|
| **G13** | `apple7` | M1, A14 | `208 KB` | `60 KB` | `32 KB` | `8 KB` | `32 B` | `512` | `simdgroup_matrix` (`8×8`), Metal 3 mesh shaders |
| **G14** | `apple8` | M2, A15, A16 | `240 KB` (est. ~256 KB gross) | `60 KB` | `32 KB` | `12 KB` | `32 B` | `512` | Expanded regfile & L1D, Metal 3 mesh shaders |
| **G15** | `apple9` | M3, A17 Pro | `256 KB` (unified pool) | `64 KB` | `64 KB` | `16 KB` | `64 B` | `512` | Dynamic Caching, HW RT, HW-accelerated mesh shading |
| **G16** | `apple9` | M4, A18, A18 Pro | `256 KB` (unified pool) | `64 KB` | `64 KB` | `16 KB` | `64 B` | `512` | Same core geometry, N3E clocks & LPDDR5X |
| **G17** | `apple10` | M5, A19, A19 Pro | `256 KB` (unified pool) | `64 KB` | `64 KB` | `16 KB` | `64 B` | `1024` | Per-core Neural Accelerators (Metal 4 / MPP) |
| **G18** | `apple11` | M6, A20, A20 Pro | `256 KB` (unified pool, est.) | `64 KB` (est.) | `64 KB` | `16 KB` (est.) | `64 B` (est.) | `1024` (est.) | TSMC N2, Neural Accelerators |

### Key Occupancy Cliffs & Trade-offs

- **G13/G14 30 KB threadgroup-memory cliff:** Although Metal allows up to `32 KB` per threadgroup, G13 and G14 only back it with **`60 KB` physical TG SRAM per core**. Allocating `> 30 KB` (`30,720 B`) drops residency from **2** concurrent threadgroups/core to **1**. G15+ raises this to `64 KB`, allowing two full `32 KB` threadgroups/core.
- **G15+ Dynamic Caching unified pool:** On G15–G18, GPRs and threadgroup memory draw dynamically from the shared `256 KB` per-core SRAM pool instead of statically partitioned buffers, so keeping registers lean directly frees space for threadgroup tiles (and vice versa). `ChipSpec.max_concurrent_tgs_per_core` models `reg_bytes + aligned_tg_mem <= 256 KB` alongside the `64 KB` TG SRAM cap.
- **Register pressure:** Each 32-bit GPR on a 256-thread TG consumes `1 KB` (`256 × 4 B`). At `16` regs/thread (`16 KB`/TG), all 12 TGs (`3072` threads = 100%) fit. At `64` regs/thread (`64 KB`/TG), G13 fits `3` TGs (25%) while G15+ fits `4` TGs (33%). At `128` regs/thread (`512 KB` for a 1024-thread TG, `128 KB` for 256 threads), a 1024-thread TG cannot fit on-chip without spilling or shrinking `tg_threads`.
- **Mesh shaders:** G13/G14 (`apple7`/`apple8`) support Metal 3 mesh shaders (`has_mesh_shaders = true`), while G15+ (`apple9`+) adds hardware-accelerated mesh shading.
- **G17+ L2 & Neural Accelerators:** G15+ doubles per-core L2 bandwidth from `32 B/cycle` to `64 B/cycle` (verified on 80-core M3 Ultra: `7,469.5 GB/s / 80 / 1.398 GHz ≈ 66.8 B/cycle` peak, `80 × 1.398 × 64 = 7,158 GB/s` modeled). G17+ integrates per-core Neural Accelerators (`1024` FP16 matrix ops/cycle/core, e.g. 40-core M5 Max = `66.4 TFLOPS` FP16, 80-core M5 Ultra = `132.7 TFLOPS` FP16).

## 2. Confidence Tags

Each `ChipSpec` records three independent `SpecConfidence` tags (`bw_confidence` / `sram_confidence` / `clock_confidence`):

- **`official` (`O`):** Directly derived from Apple-published GPU core counts, `MTLGPUFamily`, DRAM bandwidth / LPDDR class, Dynamic Caching, or Neural Accelerator specs. Note that sustained DRAM bandwidth (`dram_bw_sustained_gbps`) is estimated (~85% of peak) on all SKUs except `m3-ultra` (`700 GB/s` live-measured), even where `bw_confidence` is `O` for official peak/quoted bandwidth.
- **`measured` (`M`):** Empirically measured via published `metal-benchmarks` (M1–M4 / A14–A18) or our live 80-core Apple M3 Ultra microbenchmark (`m3-ultra` is `M/M/M`).
- **`estimated` (`E`):** Extrapolated SLC, L1/L2, or peak DVFS GPU clock where direct hardware measurements are unavailable (e.g. M3/M4 Pro SLC, M5–M6 / A19–A20 SRAM and clocks).

Exact DRAM peak bandwidth is computed as `bus_bits / 8 × MT/s` (stored in tenths of GB/s as `dram_bw_gbps_x10`):

- `128-bit LPDDR4X-4266` (`12800/3 MT/s`) → `16 × 4.2667 = 68.267 GB/s` (stored `68.3`, quoted `68`)
- `128-bit LPDDR5-6400` → `16 × 6.4 = 102.4 GB/s` (`256b = 204.8`, `192b = 153.6`, `384b = 307.2`, `512b = 409.6`, `1024b = 819.2`)
- `128-bit LPDDR5X-7500` → `16 × 7.5 = 120.0 GB/s` (`64b = 60.0`)
- `256-bit LPDDR5X-8533` (`25600/3 MT/s`) → `32 × 8.5333 = 273.067 GB/s` (stored `273.1`; `384b = 409.6`, `512b = 546.1`, `64b = 68.3`)
- `128-bit LPDDR5X-9600` → `16 × 9.6 = 153.6 GB/s` (`96b = 115.2`, `256b = 307.2`, `384b = 460.8`, `512b = 614.4`, `1024b = 1228.8`; `a19-pro` is widely reported at ~`75.8 GB/s` vs `76.8 GB/s` nominal 9600 MT/s, and both `a19-pro` and `a20` store `75.8 GB/s` for consistency)
- `128-bit LPDDR5X-10667` (`32000/3 MT/s`) → `16 × 10.6667 = 170.67 GB/s` (stored `170.7`; `m6` ships with `153 GB/s` on the 16 GB configuration and `170 GB/s` on 24/32 GB, and the table below models the `170.7 GB/s` LPDDR5X-10667 tier)

## 3. Complete SKU Database (48 Chips)

Columns: **DRAM GB/s** shows `exact (quoted / sustained)`. **Ridge** is `peak FP32 / peak DRAM` in FLOP/byte (using sustained DRAM bandwidth shifts the effective ridge ~15–18% higher). **Conf** is `bw/sram/clock` (`O`/`M`/`E`).

### M-Series (M1–M6)

| ID | Family | Gen (Arch) | Node | Year | Dies | Cores | MHz | FP32 TF | FP16 TF | Mat TF | Bus / Memory | DRAM GB/s | L2 | SLC | Ridge | Conf |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|
| `m1-7c` | `apple7` | G13 (`applegpu_g13g`) | TSMC N5 | 2020 | 1 | 7 | 1278 | 2.3 | 4.6 | 4.6 | 128-bit LPDDR4X-4266 | 68.3 (68 / 58) | 1 MB | 8 MB | 33.5 | O/M/M |
| `m1` | `apple7` | G13 (`applegpu_g13g`) | TSMC N5 | 2020 | 1 | 8 | 1278 | 2.6 | 5.2 | 5.2 | 128-bit LPDDR4X-4266 | 68.3 (68 / 58) | 1 MB | 8 MB | 38.3 | O/M/M |
| `m1-pro-14c` | `apple7` | G13 (`applegpu_g13s`) | TSMC N5 | 2021 | 1 | 14 | 1296 | 4.6 | 9.3 | 9.3 | 256-bit LPDDR5-6400 | 204.8 (200 / 175) | 2 MB | 16 MB | 22.7 | O/M/M |
| `m1-pro` | `apple7` | G13 (`applegpu_g13s`) | TSMC N5 | 2021 | 1 | 16 | 1296 | 5.3 | 10.6 | 10.6 | 256-bit LPDDR5-6400 | 204.8 (200 / 175) | 2 MB | 24 MB | 25.9 | O/M/M |
| `m1-max-24c` | `apple7` | G13 (`applegpu_g13c`) | TSMC N5 | 2021 | 1 | 24 | 1296 | 8.0 | 15.9 | 15.9 | 512-bit LPDDR5-6400 | 409.6 (400 / 350) | 4 MB | 48 MB | 19.4 | O/M/M |
| `m1-max` | `apple7` | G13 (`applegpu_g13c`) | TSMC N5 | 2021 | 1 | 32 | 1296 | 10.6 | 21.2 | 21.2 | 512-bit LPDDR5-6400 | 409.6 (400 / 350) | 4 MB | 48 MB | 25.9 | O/M/M |
| `m1-ultra-48c` | `apple7` | G13 (`applegpu_g13d`) | TSMC N5 | 2022 | 2 | 48 | 1296 | 15.9 | 31.9 | 31.9 | 1024-bit LPDDR5-6400 | 819.2 (800 / 690) | 8 MB | 96 MB | 19.4 | O/M/M |
| `m1-ultra` | `apple7` | G13 (`applegpu_g13d`) | TSMC N5 | 2022 | 2 | 64 | 1296 | 21.2 | 42.5 | 42.5 | 1024-bit LPDDR5-6400 | 819.2 (800 / 690) | 8 MB | 96 MB | 25.9 | O/M/M |
| `m2-8c` | `apple8` | G14 (`applegpu_g14g`) | TSMC N5P | 2022 | 1 | 8 | 1398 | 2.9 | 5.7 | 5.7 | 128-bit LPDDR5-6400 | 102.4 (100 / 86) | 1 MB | 8 MB | 28.0 | O/M/M |
| `m2` | `apple8` | G14 (`applegpu_g14g`) | TSMC N5P | 2022 | 1 | 10 | 1398 | 3.6 | 7.2 | 7.2 | 128-bit LPDDR5-6400 | 102.4 (100 / 86) | 1 MB | 8 MB | 35.0 | O/M/M |
| `m2-pro-16c` | `apple8` | G14 (`applegpu_g14s`) | TSMC N5P | 2023 | 1 | 16 | 1398 | 5.7 | 11.5 | 11.5 | 256-bit LPDDR5-6400 | 204.8 (200 / 175) | 2 MB | 24 MB | 28.0 | O/M/M |
| `m2-pro` | `apple8` | G14 (`applegpu_g14s`) | TSMC N5P | 2023 | 1 | 19 | 1398 | 6.8 | 13.6 | 13.6 | 256-bit LPDDR5-6400 | 204.8 (200 / 175) | 2 MB | 24 MB | 33.2 | O/M/M |
| `m2-max-30c` | `apple8` | G14 (`applegpu_g14c`) | TSMC N5P | 2023 | 1 | 30 | 1398 | 10.7 | 21.5 | 21.5 | 512-bit LPDDR5-6400 | 409.6 (400 / 350) | 4 MB | 48 MB | 26.2 | O/M/M |
| `m2-max` | `apple8` | G14 (`applegpu_g14c`) | TSMC N5P | 2023 | 1 | 38 | 1398 | 13.6 | 27.2 | 27.2 | 512-bit LPDDR5-6400 | 409.6 (400 / 350) | 4 MB | 48 MB | 33.2 | O/M/M |
| `m2-ultra-60c` | `apple8` | G14 (`applegpu_g14d`) | TSMC N5P | 2023 | 2 | 60 | 1398 | 21.5 | 42.9 | 42.9 | 1024-bit LPDDR5-6400 | 819.2 (800 / 690) | 8 MB | 96 MB | 26.2 | O/M/M |
| `m2-ultra` | `apple8` | G14 (`applegpu_g14d`) | TSMC N5P | 2023 | 2 | 76 | 1398 | 27.2 | 54.4 | 54.4 | 1024-bit LPDDR5-6400 | 819.2 (800 / 690) | 8 MB | 96 MB | 33.2 | O/M/M |
| `m3-8c` | `apple9` | G15 (`applegpu_g15g`) | TSMC N3B | 2023 | 1 | 8 | 1380 | 2.8 | 5.7 | 5.7 | 128-bit LPDDR5-6400 | 102.4 (100 / 86) | 1 MB | 8 MB | 27.6 | O/M/M |
| `m3` | `apple9` | G15 (`applegpu_g15g`) | TSMC N3B | 2023 | 1 | 10 | 1380 | 3.5 | 7.1 | 7.1 | 128-bit LPDDR5-6400 | 102.4 (100 / 86) | 1 MB | 8 MB | 34.5 | O/M/M |
| `m3-pro-14c` | `apple9` | G15 (`applegpu_g15s`) | TSMC N3B | 2023 | 1 | 14 | 1380 | 4.9 | 9.9 | 9.9 | 192-bit LPDDR5-6400 | 153.6 (150 / 130) | 2 MB | 24 MB | 32.2 | O/E/M |
| `m3-pro` | `apple9` | G15 (`applegpu_g15s`) | TSMC N3B | 2023 | 1 | 18 | 1380 | 6.4 | 12.7 | 12.7 | 192-bit LPDDR5-6400 | 153.6 (150 / 130) | 2 MB | 24 MB | 41.4 | O/E/M |
| `m3-max-30c` | `apple9` | G15 (`applegpu_g15c`) | TSMC N3B | 2023 | 1 | 30 | 1398 | 10.7 | 21.5 | 21.5 | 384-bit LPDDR5-6400 | 307.2 (300 / 260) | 4 MB | 48 MB | 35.0 | O/M/M |
| `m3-max` | `apple9` | G15 (`applegpu_g15c`) | TSMC N3B | 2023 | 1 | 40 | 1398 | 14.3 | 28.6 | 28.6 | 512-bit LPDDR5-6400 | 409.6 (400 / 350) | 4 MB | 48 MB | 35.0 | O/M/M |
| `m3-ultra-60c` | `apple9` | G15 (`applegpu_g15d`) | TSMC N3B | 2025 | 2 | 60 | 1398 | 21.5 | 42.9 | 42.9 | 1024-bit LPDDR5-6400 | 819.2 (800 / 695) | 8 MB | 96 MB | 26.2 | O/M/M |
| `m3-ultra` | `apple9` | G15 (`applegpu_g15d`) | TSMC N3B | 2025 | 2 | 80 | 1398 | 28.6 | 57.3 | 57.3 | 1024-bit LPDDR5-6400 | 819.2 (800 / 700) | 8 MB | 96 MB | 34.9 | M/M/M |
| `m4` | `apple9` | G16 (`applegpu_g16g`) | TSMC N3E | 2024 | 1 | 10 | 1470 | 3.8 | 7.5 | 7.5 | 128-bit LPDDR5X-7500 | 120.0 (120 / 102) | 1 MB | 8 MB | 31.4 | O/M/M |
| `m4-pro-16c` | `apple9` | G16 (`applegpu_g16s`) | TSMC N3E | 2024 | 1 | 16 | 1578 | 6.5 | 12.9 | 12.9 | 256-bit LPDDR5X-8533 | 273.1 (273 / 232) | 2 MB | 24 MB | 23.7 | O/E/M |
| `m4-pro` | `apple9` | G16 (`applegpu_g16s`) | TSMC N3E | 2024 | 1 | 20 | 1578 | 8.1 | 16.2 | 16.2 | 256-bit LPDDR5X-8533 | 273.1 (273 / 232) | 2 MB | 24 MB | 29.6 | O/E/M |
| `m4-max-32c` | `apple9` | G16 (`applegpu_g16c`) | TSMC N3E | 2024 | 1 | 32 | 1578 | 12.9 | 25.9 | 25.9 | 384-bit LPDDR5X-8533 | 409.6 (410 / 350) | 4 MB | 48 MB | 31.6 | O/M/M |
| `m4-max` | `apple9` | G16 (`applegpu_g16c`) | TSMC N3E | 2024 | 1 | 40 | 1578 | 16.2 | 32.3 | 32.3 | 512-bit LPDDR5X-8533 | 546.1 (546 / 465) | 4 MB | 48 MB | 29.6 | O/M/M |
| `m5-8c` | `apple10` | G17 (`applegpu_g17g`) | TSMC N3P | 2025 | 1 | 8 | 1620 | 3.3 | 6.6 | 13.3 | 128-bit LPDDR5X-9600 | 153.6 (153 / 130) | 2 MB | 16 MB | 21.6 | O/E/E |
| `m5` | `apple10` | G17 (`applegpu_g17g`) | TSMC N3P | 2025 | 1 | 10 | 1620 | 4.1 | 8.3 | 16.6 | 128-bit LPDDR5X-9600 | 153.6 (153 / 130) | 2 MB | 16 MB | 27.0 | O/E/E |
| `m5-pro-16c` | `apple10` | G17 (`applegpu_g17s`) | TSMC N3P | 2026 | 2 | 16 | 1620 | 6.6 | 13.3 | 26.5 | 256-bit LPDDR5X-9600 | 307.2 (307 / 260) | 2 MB | 24 MB | 21.6 | O/E/E |
| `m5-pro` | `apple10` | G17 (`applegpu_g17s`) | TSMC N3P | 2026 | 2 | 20 | 1620 | 8.3 | 16.6 | 33.2 | 256-bit LPDDR5X-9600 | 307.2 (307 / 260) | 2 MB | 24 MB | 27.0 | O/E/E |
| `m5-max-32c` | `apple10` | G17 (`applegpu_g17c`) | TSMC N3P | 2026 | 2 | 32 | 1620 | 13.3 | 26.5 | 53.1 | 384-bit LPDDR5X-9600 | 460.8 (460 / 390) | 4 MB | 48 MB | 28.8 | O/E/E |
| `m5-max` | `apple10` | G17 (`applegpu_g17c`) | TSMC N3P | 2026 | 2 | 40 | 1620 | 16.6 | 33.2 | 66.4 | 512-bit LPDDR5X-9600 | 614.4 (614 / 520) | 4 MB | 48 MB | 27.0 | O/E/E |
| `m5-ultra-64c` | `apple10` | G17 (`applegpu_g17d`) | TSMC N3P | 2026 | 4 | 64 | 1620 | 26.5 | 53.1 | 106.2 | 1024-bit LPDDR5X-9600 | 1228.8 (1200 / 1040) | 8 MB | 96 MB | 21.6 | O/E/E |
| `m5-ultra` | `apple10` | G17 (`applegpu_g17d`) | TSMC N3P | 2026 | 4 | 80 | 1620 | 33.2 | 66.4 | 132.7 | 1024-bit LPDDR5X-9600 | 1228.8 (1200 / 1040) | 8 MB | 96 MB | 27.0 | O/E/E |
| `m6` | `apple11` | G18 (`applegpu_g18g`) | TSMC N2 | 2026 | 1 | 12 | 1650 | 5.1 | 10.1 | 20.3 | 128-bit LPDDR5X-10667 | 170.7 (170 / 145) | 2 MB | 16 MB | 29.7 | O/E/E |

### A-Series (A14–A20)

| ID | Family | Gen (Arch) | Node | Year | Dies | Cores | MHz | FP32 TF | FP16 TF | Mat TF | Bus / Memory | DRAM GB/s | L2 | SLC | Ridge | Conf |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|
| `a14` | `apple7` | G13 (`applegpu_g13p`) | TSMC N5 | 2020 | 1 | 4 | 1278 | 1.3 | 2.6 | 2.6 | 64-bit LPDDR4X-4266 | 34.1 (34 / 29) | 512 KB | 16 MB | 38.4 | M/M/M |
| `a15` | `apple8` | G14 (`applegpu_g14p`) | TSMC N5P | 2021 | 1 | 5 | 1338 | 1.7 | 3.4 | 3.4 | 64-bit LPDDR4X-4266 | 34.1 (34 / 29) | 512 KB | 32 MB | 50.2 | M/M/M |
| `a16` | `apple8` | G14 (`applegpu_g14p`) | TSMC N4 | 2022 | 1 | 5 | 1398 | 1.8 | 3.6 | 3.6 | 64-bit LPDDR5-6400 | 51.2 (51 / 44) | 512 KB | 32 MB | 34.9 | M/M/M |
| `a17-pro` | `apple9` | G15 (`applegpu_g15p`) | TSMC N3B | 2023 | 1 | 6 | 1398 | 2.1 | 4.3 | 4.3 | 64-bit LPDDR5-6400 | 51.2 (51 / 44) | 1 MB | 24 MB | 41.9 | M/M/M |
| `a18` | `apple9` | G16 (`applegpu_g16p`) | TSMC N3E | 2024 | 1 | 5 | 1470 | 1.9 | 3.8 | 3.8 | 64-bit LPDDR5X-7500 | 60.0 (60 / 51) | 1 MB | 24 MB | 31.4 | M/E/M |
| `a18-pro` | `apple9` | G16 (`applegpu_g16p`) | TSMC N3E | 2024 | 1 | 6 | 1470 | 2.3 | 4.5 | 4.5 | 64-bit LPDDR5X-7500 | 60.0 (60 / 51) | 1 MB | 24 MB | 37.6 | M/E/M |
| `a19` | `apple10` | G17 (`applegpu_g17p`) | TSMC N3P | 2025 | 1 | 5 | 1578 | 2.0 | 4.0 | 8.1 | 64-bit LPDDR5X-8533 | 68.3 (68 / 58) | 1 MB | 32 MB | 29.6 | E/E/E |
| `a19-pro` | `apple10` | G17 (`applegpu_g17p`) | TSMC N3P | 2025 | 1 | 6 | 1578 | 2.4 | 4.8 | 9.7 | 64-bit LPDDR5X-9600 | 75.8 (76 / 64) | 1 MB | 32 MB | 32.0 | E/E/E |
| `a20` | `apple11` | G18 (`applegpu_g18p`) | TSMC N2 | 2026 | 1 | 6 | 1620 | 2.5 | 5.0 | 10.0 | 64-bit LPDDR5X-9600 | 75.8 (76 / 64) | 1 MB | 32 MB | 32.8 | E/E/E |
| `a20-pro` | `apple11` | G18 (`applegpu_g18p`) | TSMC N2 | 2026 | 1 | 7 | 1620 | 2.9 | 5.8 | 11.6 | 96-bit LPDDR5X-9600 | 115.2 (115 / 98) | 1 MB | 32 MB | 25.2 | E/E/E |

## 4. Live Benchmark Curve: 80-Core Apple M3 Ultra (`m3-ultra`)

Measured working-set bandwidth sweep on an 80-core Apple M3 Ultra (AGX G15D, dual-die UltraFusion, 1024-bit LPDDR5-6400, 819.2 GB/s theoretical peak):

| Working Set | Measured Bandwidth | Dominant Level |
|---:|---:|---|
| `64 KB` | `7,469.5 GB/s` | GPU L1/L2 (~`66.8 B/cycle/core` at 1.398 GHz) |
| `8 MB` | `6,931.1 GB/s` | GPU L2 knee (8 MB aggregate across 2 dies) |
| `16 MB` | `3,851.4 GB/s` | L2 → SLC spillover |
| `32 MB` | `1,447.7 GB/s` | System Level Cache (SLC) peak (`slc_bw_gbps = 1450`) |
| `64 MB` | `1,028.9 GB/s` | SLC (96 MB total) under cross-die traffic |
| `128 MB` | `716.9 GB/s` | LPDDR5-6400 DRAM |
| `512 MB` | `690.2 GB/s` | LPDDR5-6400 DRAM steady state |
| `256 MB → 256 MB` copy | `701–705 GB/s` | Sustained copy (`dram_bw_sustained_gbps = 700`, ~85.4% of 819.2 GB/s) |

Derived M3 Ultra roofline checkpoints (FP32 peak `28,631 GFLOP/s`):
- **L2 ridge:** `28,631 / 7,158 = 4.0 FLOP/byte` (`l2_ridge_fp32_x10 = 40`)
- **SLC ridge:** `28,631 / 1,450 = 19.7 FLOP/byte` (`slc_ridge_fp32_x10 = 197`)
- **DRAM ridge (peak):** `28,631 / 819.2 = 34.9 FLOP/byte` (`dram_ridge_fp32_x10 = 349`; ~`40.9 FLOP/byte` at 700 GB/s sustained)

## 5. How `blood-metal` Uses This Database

- **Target selection (`--chip`):** Sets `Options.chip` via `Options.with_chip` (auto-populating and updating `Options.gpu_family` unless explicitly set via `-gpu-family`, and clearing it back to `.Any` on `--chip any`). Accepts canonical IDs (`m3-ultra`, `m4-max-32c`), core-count aliases (`m3-ultra-80`, `m4-max-32`, `m1-7`), compact forms (`a17pro`, `m3ultra`), and marketing names (`Apple M3 Ultra`). Binned chip names are also accepted by `-gpu-family` via `parse_gpu_family`. Host detection uses `detect_chip_model(brand, gpu_cores)`. When `--chip` is omitted, `effective_chip_spec` falls back to `-arch applegpu_g*`, then `default_chip_for_family(opts.gpu_family)`.
- **Roofline & cache analysis (`analyze`, `stats`):** Uses `peak_fp32_gflops`, `peak_fp16_gflops`, `peak_matrix_fp16_gflops`, `l2_bw_gbps`, `dram_ridge_fp32_x10`, `dram_ridge_fp16_x10`, `slc_ridge_fp32_x10`, and `l2_ridge_fp32_x10` to classify kernels as DRAM-, SLC-, L2-, or compute-bound.
- **Occupancy & launch geometry:** `max_concurrent_tgs_per_core`, `occupancy_pct`, `optimal_tg_size_1d`, and `optimal_tg_size_2d` enforce SIMD-group rounding, 16-byte TG memory alignment, 4-register allocation granularity, the G13/G14 30 KB TG-memory cliff, and the G15+ unified Dynamic Caching pool.
- **GEMM tiling & vectorization:** `optimal_tile_mnk` chooses double-buffered `(M, N, K)` multiples of 8 (e.g., `(64, 64, 16)` FP32 on G13/G14 to stay under `30 KB`, `(64, 64, 32)` FP32/FP16 on G15+, and `(64, 64, 64)` FP16 on G17+ when `use_neural_accel` is enabled). `optimal_vec_width` targets 128-bit per-thread loads/stores (`4` for 1–4 B scalars, `2` for 8 B, `1` for ≥16 B).
- **Target-aware `-O2` / `-O3` optimizations:** Guides `__restrict` pointer emission (with `Options.assume_noalias`), invariant load hoisting, redundant load elimination / CSE, and `#pragma clang loop unroll` heuristics calibrated against each chip's register-file budget, cache line size, and Dynamic Caching pool (reported when `Options.opt_report` is enabled).

## 6. Quantized & Microscaling Precision Hardware Mapping (Apple7–Apple11)

`blood-metal` maps tensor data types, OCP Microscaling (MX) block-scaled formats, and NVIDIA low-precision formats onto each Apple GPU generation's matrix execution units (see [src/quant.blood](../src/quant.blood) and `ChipSpec` in [src/chips.blood](../src/chips.blood)):

| Family (Gen) | SoCs | Matrix Hardware | `has_native_fp8` | Quantized / FP8 Execution Path |
|---|---|---|---:|---|
| **Apple7–Apple9** (G13–G16) | M1–M4, A14–A18 | `simdgroup_matrix` (`8×8`, `f16`/`bf16`/`f32`) | `false` | MPP `matmul2d` lowers all 78 `(left, right, dest)` combinations — including OCP MX block-32 `UE8M0` — onto SIMD groups (`simdgroup_matrix`). |
| **Apple10** (G17) | M5, A19, A19 Pro | Per-core Neural Accelerators (`f16`/`bf16`/`i8`/`u8`/sub-byte) | `false` | Native Neural Accelerator execution (`neural_accelerator`); FP8 routes through the MPP mixed path rather than dedicated hardware FP8 throughput. |
| **Apple11** (G18) | M6, A20, A20 Pro | Upgraded per-core Neural Accelerators + **native hardware FP8** | `true` | Adds dedicated native hardware FP8 execution (`neural_accelerator_fp8` for unscaled/MX FP8, `epilogue_scaled_neural_accelerator_fp8` for epilogue-scaled FP8). |

> **Estimated per-cycle rates:** Apple does not publish separate per-cycle FP8 or INT8 matrix throughput rates. `ChipSpec.matrix_bf16_ops_per_cycle_per_core` matches `matrix_fp16_ops_per_cycle_per_core`; `matrix_fp8_ops_per_cycle_per_core` (and `peak_matrix_fp8_gflops()`) is **Estimated** as `2 × matrix_fp16` on G18+ (Apple11+) and `1 × matrix_fp16` on G13–G17; and `matrix_int8_ops_per_cycle_per_core` is a **conservative estimate** equal to `matrix_fp16_ops_per_cycle_per_core`.

### OCP MX vs. NVIDIA FP & Metal `tensor_plane_scales`

Metal 4.1 (`MPPTensorOps` / `MTLTensor.h`) supports multi-plane blockwise scaling exclusively via `tensor_plane_scales` (`MTLTensorPlaneTypeScales = 1`) with `metal_fp8_ue8m0_format` (`MTLTensorDataTypeMetalFloat8UE8M0 = 145`) and block factor **`[32, 1, ...]`** (one shared E8M0 exponent per 32 elements along the innermost dimension):

- **OCP MX (native Metal 4.1 `tensor_plane_scales`):** `MXFP4` (`Fp4E2m1`), `MXFP8 E4M3` / `E5M2`, `MXINT8/4/2`, and `MXUINT8/4/2` match the block-32 `UE8M0` auxiliary scale plane directly and dispatch to native MPP `matmul2d` (`is_native_tensor_op = true`). Note that `MXUINT8/4/2` dispatch to native MPP `matmul2d` only when paired with float peers on macOS 27.3+ (there is no `uint8 × uint* → float` row in the `MPPTensorOps` matrix, and scaled `int × int → i32` is rejected on 27.3+).
- **NVIDIA `NVFP4` (block-16 `Fp8E4m3` + global `f32` scale):** Exceeds Metal's `UE8M0` block-32 plane restriction because it uses 16-element blocks with `Fp8E4m3` per-block scales plus a tensor-wide `f32` scale. `blood-metal` provides a hardware-accelerated unpack path using `nvfp4_unpack16_f16` followed by `f16` `matmul2d` (`unpack_then_neural_accelerator` on Apple10+, `unpack_then_simdgroup_matrix` on Apple7–Apple9).
- **NVIDIA `NVFP8` (block-128 or per-tensor `f32` scale):** Lowers via unscaled `fp8 × fp8` `matmul2d` followed by an epilogue scale (`epilogue_scaled_neural_accelerator_fp8` on Apple11+, `epilogue_scaled_neural_accelerator` on Apple10, `epilogue_scaled_simdgroup_matrix` on Apple7–Apple9).

### `MTLTensor.h` Alignment Rules (Format Types `141..=150`)

For the packed numeric and FP8 format types (`MTLTensorDataTypeMetalFloat8E5M2 = 141`, `E4M3 = 142`, `Int4 = 143`, `UInt4 = 144`, `UE8M0 = 145`, `Float4E2M1 = 148`, `UInt2 = 149`, `Int2 = 150`):

- **Innermost dimension (`dim[0]`):** Must be a multiple of **32 elements** (enforced statically at compile time).
- **Outer strides & buffer base offset:** Must be aligned to **128 bytes**.
- **Burst-efficiency tip (`tensor_inner_dim_suboptimal_burst`):** To keep each inner row an exact 128-byte (1024-bit) multiple with no stride padding or partial cache-line bursts, choose `dim[0]` as a multiple of **256** (FP4/INT4), **512** (INT2), or **128** (FP8).

### CLI & Language Usage

```sh
# Inspect supported precision formats and hardware backends for Apple M6 (Apple11)
blood-metal formats --chip m6
blood-metal formats --chip m6 --format=json

# Analyze MatMul2d FLOPs, tensor traffic, backend mapping, and alignment hints
blood-metal analyze kernel.blood --chip m6
```

Declare OCP MX block-scaled tensors directly in Metal 4.1 kernels using the shorthand element aliases:

```blood
@kernel fn gemm_mxfp4(
    @buffer(0) w: Tensor<Device<Mxfp4>, Dextents<i32, 2>>,
) { ... }
```

## 7. TBDR & Fast Rendering (`blood-metal render`)

Apple Silicon GPUs (AGX G13–G18) are **Tile-Based Deferred Rendering (TBDR)** architectures. Unlike immediate-mode GPUs that flush every G-buffer write to DRAM between geometry and lighting passes, a TBDR GPU bins transformed geometry into screen-space tiles during a vertex/mesh phase (via the parameter buffer) and then executes each tile's entire rasterization, hidden-surface removal, programmable-blend, and tile-shader workload inside high-bandwidth on-chip **tile memory** before writing only the final color attachment back to DRAM.

### Tile Memory Capacity & Tile-Size Breakdown

| Generation | Metal Family | SoCs | Max Tile Mem / Tile | `32×32` (1024 px) Cap | `32×16` (512 px) Cap | `16×16` (256 px) Cap |
|---|---|---|---:|---:|---:|---:|
| **G13–G14** | `apple7`–`apple8` | M1–M2, A14–A16 | `32 KB` (`32,768 B`) | `32 B/px` (`8 B/sample` @ 4×) | `64 B/px` (`16 B/sample` @ 4×) | `128 B/px` (`32 B/sample` @ 4×) |
| **G15–G18** | `apple9`–`apple11` | M3–M6, A17–A20 | `64 KB` (`65,536 B`) | `64 B/px` (`16 B/sample` @ 4×) | `128 B/px` (`32 B/sample` @ 4×) | `256 B/px` (`64 B/sample` @ 4×) |

> **Estimated imageblock alignment:** `blood-metal render --tile-budget` estimates per-sample imageblock storage by rounding color attachment bytes up to **16-byte** alignment (`imageblock_sample_bytes_est`, tagged as **Estimated**). Driver-internal padding, MSAA sample tracking, and explicit imageblock layouts vary by OS and SKU, so always confirm the exact runtime footprint via `MTLRenderPipelineState.imageblockSampleLength` (and `imageblockMemoryLength(forDimensions:)`).

When an attachment set plus MSAA sample count exceeds the `32×32` tile budget, Metal steps the tile size down to `32×16` and then `16×16` (doubling or quadrupling per-tile edge overhead and tile-shader dispatch count). Keep G-buffers compact — for example, encoding normals with `oct_encode_snorm16x2` (`R32Uint`, 4 B) and HDR color with `pack_rgb9e5` or `pack_rg11b10f` (4 B) fits comfortably inside `16 B/sample` and lets a `32×32` tile hold **4× MSAA** on G15+ (`64 KB`) without spilling or shrinking tiles.

### Hidden Surface Removal (HSR) & Early-Z

Before launching opaque fragment shaders, Apple GPUs run per-pixel **Hidden Surface Removal (HSR)** across all primitives in the tile so only the front-most opaque fragment executes — even without strict front-to-back CPU sorting. HSR is **disabled** (or forced to serialize/defer depth updates) whenever a fragment shader:

- calls `discard_fragment()` (`frag_breaks_hsr_discard`, and `frag_late_discard_after_tex` when placed after texture reads);
- writes `@depth(any|greater|less)` (`frag_breaks_hsr_depth_write`); or
- modifies `@sample_mask` output (`frag_breaks_hsr_sample_mask`).

For side-effecting fragments (writing `Device<T>` or `ReadWrite` textures), Apple GPUs cannot run depth/stencil tests early unless `@early_fragment_tests` is explicitly present (`frag_side_effect_missing_early_z`). At `-O2+`, `blood-metal`'s fast-render optimizer (`src/opt_render.blood`, pass R7) automatically inserts `[[early_fragment_tests]]` on side-effect-free fragments without `discard_fragment()` / `@depth` / `@stencil` / `@sample_mask` output, and also on side-effecting fragments (without `extern` calls) when `--auto-early-z` (or `--fast-render`) is supplied. Also avoid per-sample interpolation triggers (`sample_id`, `sample_perspective`, `sample_no_perspective`, `interpolate_at_sample`; `frag_per_sample_shading_rate`) on opaque geometry, as they multiply fragment execution by the MSAA sample count.

### Parameter Buffer & Varying Compression

All post-transform vertex/mesh outputs crossing from tiling into fragment rasterization are buffered in the tiled **parameter buffer** (DRAM-backed when large). Bloated varyings (`stage_varying_oversized`) or poorly ordered struct fields and `Vec3<f32>` gaps (`stage_varying_padding_waste`) amplify both parameter-buffer memory traffic and on-chip varying-interpolation work:

- Pack varyings from largest to smallest alignment, replace `Vec3<f32>` with `Vec2<f16>`/`f16` (using octahedral normals where appropriate), and prefer `f16` for shading math (`frag_f32_heavy_shading` — AGX provides **2×** FP16 ALU throughput and 2× half-register density over FP32).
- Keep `@raster_order_group` counts minimal (`frag_multiple_rogs`) and hoist `get_width()`/`get_height()` out of fragment loops (`frag_tex_dim_in_loop`).
- Pass explicit `level(...)` or `gradient2d(...)` when sampling textures inside divergent fragment branches to avoid undefined implicit derivatives (`divergent_implicit_lod`).
- For hardware ray tracing, set `Intersector` hints (`assume_geometry_type`, `force_opacity`, or `accept_any_intersection`; checked by `rt_intersector_missing_hints`) and `set_triangle_cull_mode` where appropriate.

### Meshlet Sizing, Object Compaction & VRR

- **Meshlet bounds (`mesh_oversized_meshlet`):** On Apple Silicon mesh shaders, target up to **64 vertices** and **64–126 primitives** per meshlet (well below the MSL `256`v / `1024`p hard ceiling) to keep vertex/primitive output buffers resident on-chip and avoid throttling occupancy.
- **Object payload & compaction (`mesh_oversized_payload`, `object_atomic_without_simd_compact`):** Keep `@payload` structs small (ideally `<= 4 KB`, hard ceiling `16 KB`). In `@object` shaders and GPU-driven culling kernels, compact surviving lanes per SIMD group with `simd_compact_rank` and `simd_compact_count` instead of issuing per-thread `atomic_fetch_add` calls.
- **Variable Rasterization Rate (VRR):** Use `RasterRateMapDecoder` on supported GPUs (`device.supportsRasterizationRateMap(layerCount:)`) to lower shading density toward screen periphery while preserving full geometric visibility resolution.

### Host-Side Memory, Compression & Metal 4 Encoders

- **`MTLStorageModeMemoryless` + programmable blending:** Backing transient G-buffer, MSAA resolve, and depth/stencil attachments with `MTLStorageModeMemoryless` and `loadAction = .dontCare` / `.clear`, `storeAction = .dontCare` keeps them strictly in tile SRAM with **zero** DRAM allocation and zero load/store bandwidth across the tile pass. Lighting fragments read `@color(n)` inputs directly from tile memory in the same render pass.
- **`MTLTextureCompressionTypeLossy`:** For `.storageModePrivate` render targets and intermediate textures (such as `RGBA16Float` HDR color buffers or shadow/history targets) that must round-trip through DRAM, `MTLTextureCompressionTypeLossy` (macOS 12.5+) cuts memory footprint and DRAM bandwidth when minor perceptual error is acceptable; keep lossless compression (`MTLTextureCompressionTypeLossless`) for exact data such as visibility buffers (`R32Uint`) or packed normal/ID targets.
- **Deprecated formats:** `MTLPixelFormatDepth24Unorm_Stencil8` (`255`) and `MTLPixelFormatX24_Stencil8` (`262`) are deprecated in macOS 27.0 (`deprecated_macos_27`); use `Depth32Float_Stencil8` / `X32_Stencil8` (or `Depth32Float` when stencil is unused).
- **Metal 4 `MTL4RenderCommandEncoder`:** On macOS 26.0+ (`MTLGPUFamilyMetal4`), `MTL4CommandQueue` + `MTL4CommandAllocator` + `MTL4RenderCommandEncoder` pairs with reusable `MTL4ArgumentTable` bindings, explicit `MTLResidencySet` lifetime management, and `MTL4CommitOptions.addFeedbackHandler` GPU timing (`gpuStartTime`/`gpuEndTime`) to reduce CPU encoding overhead on multi-draw passes.

### CLI Usage

```sh
# Run TBDR & render-stage diagnostics on a shader file
blood-metal render examples/fast_rendering_tbdr.blood --chip m3-ultra

# Plan tile memory budget across attachment formats (1x and 4x MSAA)
blood-metal render --tile-budget rgba8unorm,rg11b10f,rgb10a2unorm,depth32float --samples 4 --chip m3-ultra

# Inspect the MTLPixelFormat database (raw values, block sizes, macOS 27 deprecations)
blood-metal render --pixel-formats

# Compile with fast-render optimizations (-O3, R1–R7, fast math, auto early-Z)
blood-metal compile examples/fast_rendering_tbdr.blood --std metal3.2 -O3 --fast-render --chip m3-ultra
```
