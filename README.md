<div align="center">

# Basalt: RTX 5070 + Zen 3/5 Optimization Release

**Fast, exact-quality local inference for `Qwen4-35B-A3B-NVFP4` on consumer 12 GB GPUs**  
Built cleanly on top of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`v0.7.3`, commit `071a771`)

[![Release](https://img.shields.io/badge/release-v0.7.3--opt.2-2ea043?style=for-the-badge)](../../releases/tag/v0.7.3-opt.2)
[![Upstream](https://img.shields.io/badge/upstream-jesdga95%2Fbasalt%20v0.7.3-58a6ff?style=for-the-badge)](https://github.com/jesdga95/basalt)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20%7C%20sm__120-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CPU](https://img.shields.io/badge/CPU-Zen%203%20AVX2%20V4%20%2B%20Zen%205%20AVX--512-ed1c24?style=for-the-badge)](patches/0003-zen5-avx512-nvfp4-tokblk-simd.patch)
[![License](https://img.shields.io/badge/license-MIT-blue?style=for-the-badge)](LICENSE)

<br/>

![Measured Zen 3 vs Zen 5 Throughput Comparison](assets/benchmark-chart.svg)

</div>

Welcome! If you're running `Qwen4-35B-A3B-NVFP4` on a 12 GB Blackwell GPU and want every drop of real throughput without trading away model quality, you're in the right place. Grab the prebuilt Windows release below, apply the clean source patches yourself, or open a benchmark issue to share numbers from your own rig.

---

## Highlights (`v0.7.3-opt.2`)

- **New in `opt.2` (Zen 5 AVX-512 Kernel, [`0003-zen5-avx512-nvfp4-tokblk-simd.patch`](patches/0003-zen5-avx512-nvfp4-tokblk-simd.patch)):** Pre-packed 64B-aligned `TokBlk` activations, direct `kabs_fp4` magnitude LUT + hoisted negative-weight mask (`_mm512_cmpgt_epu8_mask`), and adaptive SIMD UE4M3 scale decode. Cuts AVX-512 kernel latency by **`-8.92%` (`T=1`) to `-12.09%` (`T=8`)** on Ryzen 9 9900X with **`46/46` bitwise-exact (`std::memcmp == 0`) tests passing** ([upstream PR #2507](https://github.com/jesdga95/basalt/pull/2507)).
- **#1 Windows RTX 5070 Official `community-1` Run ([upstream PR #2508](https://github.com/jesdga95/basalt/pull/2508)):** **`369.0 tok/s` overall decode** (`210.8` conv / **`526.6` struct** / `179.8` prose), **`6,695 tok/s` 16K prefill**, and **`9,312 tok/s` 64K prefill** on RTX 5070 12 GB + Ryzen 9 9900X (`61.7 GB/s` DDR5-6000, `57.9 GB/s` PCIe 5.0 x16).
- **2x262K Dual-Stream Zen 5 Results:** Exact production (`197.0` conv / `366.9` struct / `150.9` prose) and Max-Speed (`--route-tail-skip 2 --exp prune_renorm=1`) at **`272.5 tok/s` conv (`2.96x` over Zen 3 upstream)** / **`426.3 tok/s` struct** / **`183.2 tok/s` prose** (`0.63 ms` CPU wait!).
- **Zen 3 / PCIe 3.0 Gains Preserved (`opt.1`):** **`+35.8%` conv / `+21.8%` prose / `+8.7%` struct** with zero quality loss (`10/10` experts) via our non-VNNI AVX2 `V4` kernel + PCIe 3.0 swap de-thrashing.
- **PCIe 3.0 vs PCIe 5.0 Swap-Policy Finding:** Slowing swaps (`--adapt-every 4 --adapt-swaps 16 --adapt-decay 0.92`) wins big on PCIe 3.0 (`11.5 GB/s`), while **fast adaptation (`--adapt-every 1 --adapt-swaps 24 --adapt-decay 0.85`) wins on PCIe 5.0 (`57.9 GB/s`)** because swaps become nearly free. Both profiles are tuned and shipped separately!
- **Minimal, CI-Verified Source Patches:** `+406 / -61` lines across 11 files, CI-verified on every push to apply cleanly via `git apply` onto `jesdga95/basalt@071a771`.

> **Upstream attribution:** All core engine architecture, CUDA/CPU kernels, DFlash2 drafter, and serving stack are the work of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and its upstream contributors (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)).

---

## Measured Benchmarks (Stock 250 W RTX 5070)

### 1. Zen 5 Platform: Ryzen 9 9900X + DDR5-6000 (`61.7 GB/s`) + PCIe 5.0 x16 (`57.9 GB/s`)
Raw data: [`benchmarks/results/opt2_9900x_summary.json`](benchmarks/results/opt2_9900x_summary.json) & [`benchmarks/results/community_9900x_rtx5070.json`](benchmarks/results/community_9900x_rtx5070.json).

| Profile / Preset | `conv` tok/s | `struct` tok/s | `prose` tok/s | Prefill (16K / 64K) | `dm_cpu_wait` | Quality Track |
|---|---:|---:|---:|---:|---:|---|
| **Official `community-1` (64K x 1, PR #2508)** | **`210.8`** | **`526.6`** | **`179.8`** | **`6,695 / 9,312`** | Cold run | **Exact (10/10)** |
| **Upstream v0.7.3 (2x262K, 3-run)** | `200.1` (±11.1) | `379.9` (±18.9) | `154.5` (±1.5) | *(dual-slot)* | `1.99 ms` | Exact (10/10) |
| **`opt.2` Exact PCIe 5.0 (`production_exact_9900x.json`, 2x262K, 3-run)** | `197.0` (±8.0) | `366.9` (±17.5) | `150.9` (±16.1) | *(dual-slot)* | `2.55 ms` | **Exact (10/10)** |
| **`opt.2` Max-Speed PCIe 5.0 (`skip-2 + renorm`, 2x262K, 3-run)** | **`272.5` (±7.7)** | **`410.6`** *(426.3 slow-adapt)* | **`183.2` (±7.4)** | *(dual-slot)* | **`0.63 ms`** | **Approx (`3/3` audit pass)** |

### 2. Zen 3 Platform: Ryzen 5 5600 + DDR4-3200 (`36.4 GB/s`) + PCIe 3.0 x16 (`14.2 GB/s`)
**Protocol:** `Qwen4-35B-A3B-NVFP4.basalt`, `--kv nvfp4 --max-context 262144 --max-running 2 --vram-reserve-mib 700 --ple-row-cache 262144 --resident-budget-gib 10.5 --pool-workers 4 --reproducible --seed 42`, **5 repetitions** on unseen fixtures. Raw data: [`benchmarks/results/final_summary.json`](benchmarks/results/final_summary.json).

| Profile | `conv` tok/s (±sd) | `struct` tok/s (±sd) | `prose` tok/s (±sd) | `dm_cpu_wait` | Swap Volume (15 runs) | Quality Track |
|---|---:|---:|---:|---:|---:|---|
| **Upstream v0.7.3 Default** | `92.2` (±6.2) | `222.1` (±16.4) | `81.8` (±4.3) | `12.97 ms` | `537.1 GiB` | Exact (10/10) |
| **Exact Production** ([`production_exact.json`](configs/production_exact.json)) | **`125.2` (±8.3) [`+35.8%`]** | **`241.4` (±9.5) [`+8.7%`]** | **`99.6` (±1.9) [`+21.8%`]** | **`9.45 ms` [`-27.1%`]** | **`348.3 GiB` [`-35.2%`]** | **Exact (10/10, 0% dropped)** |
| **Experimental Max-Speed** ([`experimental_maxspeed.json`](configs/experimental_maxspeed.json)) | **`219.9` (±34.2) [`2.38×`]** | **`382.3` (±29.8) [`1.72×`]** | **`151.5` (±2.7) [`1.85×`]** | **`1.65 ms` [`-87.3%`]** | **`128.4 GiB` [`-76.1%`]** | **Approx (`skip-2 + soft renorm`)** |

---

## Architecture & What Changed

```mermaid
flowchart LR
    A["DFlash2 (block=8)<br/>+ Suffix-16 Bypass"] -->|"T = 1..16 Verify Window"| B["RTX 5070 12 GB (sm_120)<br/>VRAM Resident Experts (~88% hits)"]
    B -->|"VRAM Misses (Exact 10/10)"| C["CPU Pool (4 Physical Cores)<br/>Fused AVX2 V4 (R=2 NT=1..2 / R=1 NT=3..8)<br/>or Auto AVX-512 VNNI on Zen 5"]
    B -.->|"Opt-In Max-Speed Profile Only"| D["route_tail_skip (top-2 kept)<br/>+ Soft Weight Renorm (<=1.5x)"]
    C -->|"De-Thrashed Swaps (-35% PCIe)"| B
    D --> B
```

### 1. Zen 3 / Non-VNNI AVX2 NVFP4 Fused `V4` Kernel ([`0001-zen3-avx2-nvfp4-fused-v4.patch`](patches/0001-zen3-avx2-nvfp4-fused-v4.patch))
- **Bottleneck found:** Upstream AVX2 NVFP4 ran at `9.6–15.1 GB/s` on a `36.4 GB/s` DDR4 bus (~3× AVX2 compute-bound due to 4× FP32 convert/mul/FMA ops per sub-block and YMM spills).
- **Solution:** Exact integer sub-block reduction via fast single-uop `unpacklo/unpackhi + add_epi32` (avoiding Zen 3's slow microcoded `vphaddd`), branchless bit-exact SIMD UE4M3 scale decoding (`0` mismatches across 0..127), parallel `kabs_fp4` LUT shuffle, **fused 2-row (`R=2`) kernels for `NT=1..2`** and **2-token packed `R=1` for `NT=3..8`**.
- **4-Core Microbenchmark ([`microbench_v4_r2.cpp`](benchmarks/microbench_v4_r2.cpp)):** `+14.3%` (`NT=1 R=2`), **`+42.8%` (`NT=2 R=2`)**, **`+29.3%` (`NT=4 R=1`)**, `+5.4%` (`NT=8 R=1`), `<= 1` FP32 ULP diff.

### 2. Extended `T = 16` Speculative Verification ([`0002-extended-t16-verify-and-adaptive-pruning.patch`](patches/0002-extended-t16-verify-and-adaptive-pruning.patch))
- Unclamps `kVerifySegMaxT` (`8 → 16`), `kDmMixMaxT` (`12 → 16`), and `kRouteTailSkipMax` (`128 → 256`), preserving single-tile `<= 8` guards on `hc_fused` `glue_on`, `q80p_vhead`, and `gdn_ab_multi`.
- Unlocks Suffix-16 verification (`avg T` rose from `7.77` → `8.30` exact / `8.81` max-speed) and makes Basalt's `k >= SuffixDrafter::LONG_ORDER` (8) DFlash2 bypass reachable.

### 3. Swap De-Thrashing (`--adapt-every 4 --adapt-swaps 16 --adapt-decay 0.92`)
- Cuts bidirectional PCIe/DDR4 swap volume from `537.1 → 348.3 GiB` (`-35.2%`), eliminating bus contention during CPU miss execution with zero quality impact.

### 4. Opt-In Soft Weight Renormalization & Quality Audit ([`quality_audit.json`](benchmarks/results/quality_audit.json))
Without renormalization, dropping off-GPU tail experts shrinks MoE residual norms and breaks code syntax. Adding `--exp prune_renorm=1` softly rescales surviving weights (`min(1 / kept_sum, 1.5)`), preserving hidden-state norm and DFlash2 alignment:

| Configuration | Python Unit Test | Strict JSON | Multi-Step Math | Verdict |
|---|---|---|---|---|
| **Exact Production (`0%` dropped)** | PASS | PASS | Baseline | **Primary Exact Profile** |
| Upstream `--route-tail-skip 1` | **FAIL** (`SyntaxError`) | PASS | Rambled (512 tok) | Discarded |
| `--route-tail-skip 1 --exp prune_renorm=1` | **FAIL** (repeat loop) | PASS | PASS | Discarded |
| **`--route-tail-skip 2 --exp prune_renorm=1`** | **PASS** (121 tok, clean) | **PASS** | **PASS (`100.2 tok/s`)** | **Selected Max-Speed Profile** |
| `--route-tail-skip 1 --exp prune_max_w=0.12 --exp prune_renorm=1` | PASS | PASS | PASS | Conservative adaptive option |

<details>
<summary><b>Discarded Experiments (Falsified & Excluded)</b></summary>

- **SMT oversubscription (`8–10` pool workers on 6C Zen 3):** Regressed `-12%` to `-18%` end-to-end due to 80 spin-barriers/window + host polling preemption.
- **Host-planned PCIe+CPU co-execution (`--exp dm_off=1`):** Regressed `-4.8%` to `-13.0%` vs `DecMoe` on PCIe 3.0 x16.
- **Concurrent Layer-35 early-tap DFlash2 commit on `tail_on()`:** Cut `non_verify_ms` `-30.9%` (`4.37 → 3.02 ms`), but WDDM queue contention + `242.5 MiB` host codebook PCIe reads erased net throughput on Windows 12 GB.

</details>

---

## Quick Start

### Option A: Use the Prebuilt Windows Release (`sm_120`, RTX 50-Series)
1. Download `basalt-v0.7.3-opt.2-windows-x64-sm120.zip` from [**Releases**](../../releases/latest) and verify `SHA256SUMS.txt`.
2. Drop `bin/basalt.exe` into your existing upstream Basalt v0.7.3 directory (keeping `serve/`, `tools/`, `data/`, `.venv/`, and CUDA 13 DLLs), or use a separate copy to preserve upstream untouched.
3. Update model paths in [`configs/production_exact.json`](configs/production_exact.json) and launch:
   ```powershell
   .\scripts\start_exact.ps1      # Exact Production (10/10 experts, 0% dropped)
   .\scripts\start_maxspeed.ps1   # Experimental Max-Speed (qwen4-maxspeed + qwen4-hq)
   ```

### Option B: Build Cleanly from Upstream Source
```powershell
git clone https://github.com/jesdga95/basalt.git
cd basalt
git checkout 071a771
git apply path\to\patches\combined-release.patch
```
Or run [`scripts/build_from_upstream.ps1`](scripts/build_from_upstream.ps1) (MSVC 2022 Build Tools + Ninja + CMake + CUDA 13.x).

### Reproduce Benchmarks
```powershell
.\benchmarks\run_benchmarks.ps1 `
  -UpstreamDir "path\to\basalt-v0.7.3-windows-x64" `
  -ReleaseExe  "path\to\release\bin\basalt.exe" `
  -ModelPath   "path\to\Qwen4-35B-A3B-NVFP4.basalt" `
  -FixturesDir "path\to\fixtures"
```

---

## Upstream Contributions (`jesdga95/basalt`)
- **[PR #2508](https://github.com/jesdga95/basalt/pull/2508):** Official `#1 Windows RTX 5070` `community-1` leaderboard submission (`369.0 tok/s` overall decode, `526.6` struct, `210.8` conv, `9,312 tok/s` 64K prefill, `57.9 GB/s` PCIe 5.0 H2D).
- **[PR #2507](https://github.com/jesdga95/basalt/pull/2507):** Bitwise-exact (`std::memcmp == 0`) AVX-512 `TokBlk` pre-packing, hoisted sign mask, and adaptive SIMD UE4M3 scale decode in `src/kernels/cpu/nvfp4_avx512.cpp` (`-8.92%` T=1 to **`-12.09%`** T=8 gate/up latency on Ryzen 9 9900X, 46/46 unit tests passing).
- **[PR #2479](https://github.com/jesdga95/basalt/pull/2479):** Bitwise-exact (`std::memcmp == 0`) vectorized UE4M3 scale decode & parallel `kabs_fp4` LUT in `src/kernels/cpu/nvfp4_avx2_rows.inc` (`-32.4%` T=1 / `-39.5%` T=2 gate/up kernel latency, 24/24 unit tests passing).
- **[Issue #2435](https://github.com/jesdga95/basalt/issues/2435#issuecomment-7658187773):** Empirical DFlash2 norm-calibration & acceptance-rate audit (`4.92 → 6.27 tok/win`, `+27.4%`).

## Roadmap & Releases
See [`CHANGELOG.md`](CHANGELOG.md) for full version history (`v0.7.3-opt.2` live now!). Got an 8–24 GB GPU and want to share numbers or test a tweak? Check out [`CONTRIBUTING.md`](CONTRIBUTING.md) or open a [Benchmark Report](../../issues/new?template=benchmark-report.yml)!
