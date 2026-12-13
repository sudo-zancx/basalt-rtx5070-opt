# Changelog

All notable changes to `basalt-rtx5070-opt` are documented here.  
Versioning tracks upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt): `v<upstream>-opt.<release>`.

## [v0.7.3-opt.2] (2026-12-13)

### Added
- **Zen 5 / AVX-512 NVFP4 Kernel Patch (`0003-zen5-avx512-nvfp4-tokblk-simd.patch`, upstream PR #2507):**
  - Pre-packs 64B-aligned `TokBlk` (`a` + `d`) per block so inner rows stream with aligned 512-bit L1 loads instead of unaligned 256-bit splits.
  - Direct `kabs_fp4` magnitude LUT + hoisted negative-weight mask (`_mm512_cmpgt_epu8_mask(codes, 8)`), freeing 2 ZMM registers and removing `NT` repeated `vpmovb2m` calls.
  - Adaptive branchless SIMD UE4M3 scale decode at `NT >= 2` (keeping `kLut` at `T=1`).
  - Verified **`46/46` `nvfp4_cpu_rows_test` (`std::memcmp == 0`)** and **`-8.92%` (`T=1`) to `-12.09%` (`T=8`)** across all 8/8 shapes on Ryzen 9 9900X (6-leg ABBAAB).
- **Verified Ryzen 9 9900X + DDR5-6000 + PCIe 5.0 Benchmarks:**
  - Official `basalt-bench --community` submission (PR #2508): **`369.0 tok/s` overall decode** (`210.8` conv / `526.6` struct / `179.8` prose), `6,695` 16K prefill, `9,312` 64K prefill, `61.7 GB/s` RAM, `57.9 GB/s` PCIe 5.0 H2D.
  - 3-run 2x262K dual-stream Zen 5 suite (`opt2_9900x_summary.json`): up to **`272.5 tok/s` conv** / **`426.3 tok/s` struct** / **`183.2 tok/s` prose** (`0.63 ms` CPU wait) on Max-Speed.
- **PCIe 5.0 Fast-Adapt Profile (`configs/production_exact_9900x.json`):** Updated to `--adapt-every 1 --adapt-swaps 24 --adapt-decay 0.85` after empirically confirming PCIe 5.0 (`57.9 GB/s`) rewards fast cache adaptation whereas PCIe 3.0 (`11.5 GB/s`) rewards swap de-thrashing.

## [v0.7.3-opt.1] (2026-12-12)

### Added
- **Zen 3 / Non-VNNI AVX2 NVFP4 Fused `V4` Kernel (`0001-zen3-avx2-nvfp4-fused-v4.patch`):**
  - Fused 2-row (`R=2`) kernels for `NT=1..2` (`+14.3%` / `+42.8%` on 4-core microbench) and packed 2-token `R=1` for `NT=3..8` (`+29.3%` at `NT=4`).
  - Branchless bit-exact SIMD UE4M3 scale decoding (`0` mismatches across all 128 codes) and parallel `kabs_fp4` LUT shuffle.
  - Strictly gated under `#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI` so AVX-512 / Zen 5 CPUs auto-dispatch upstream's native 512-bit VNNI path untouched.
- **Extended `T = 16` Speculative Verification (`0002-extended-t16-verify-and-adaptive-pruning.patch`):**
  - Unclamps `kVerifySegMaxT` (`8 → 16`), `kDmMixMaxT` (`12 → 16`), and `kRouteTailSkipMax` (`128 → 256`).
  - Unlocks Suffix-16 drafting and makes Basalt's `k >= SuffixDrafter::LONG_ORDER` DFlash2 neural-bypass reachable.
- **Opt-In Soft Weight Renormalization & Adaptive Weight-Threshold Pruning:**
  - `--exp prune_renorm=1`: softly rescales surviving expert weights (`min(1 / kept_sum, 1.5)`) when off-GPU tail misses are dropped, keeping hidden-state norms aligned with DFlash2.
  - `--exp prune_max_w=<w>`: preserves heavy off-GPU experts above router weight threshold `w`.
- **Validated Runtime Profiles & Benchmarks:**
  - `configs/production_exact.json`: 256K × 2 streams, 10/10 experts, de-thrashed swaps (`+35.8%` conv / `+21.8%` prose / `+8.7%` struct over upstream default).
  - `configs/experimental_maxspeed.json`: `skip-2 + prune_renorm=1` (`219.9` conv / `382.3` struct / `151.5` prose, 3/3 code/JSON/math audit pass).
  - `configs/production_exact_9900x.json`: Zen 5 / 12-core AVX-512 VNNI + DDR5-6000 + PCIe 5.0 profile.

### Planned ([v0.7.3-opt.2])
- Full 5-run Zen 5 (Ryzen 9 9900X) + DDR5-6000 + PCIe 5.0 x16 benchmark comparison table (decode + `pp16384` prefill).
- Native Linux vs Windows WDDM comparative benchmarks.
