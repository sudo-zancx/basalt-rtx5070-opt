# Contributing & Benchmark Standards

We welcome patches, hardware profiles, and benchmark reports, especially on consumer 8–24 GB GPUs and Zen 2/3/4/5 or Intel AVX2/AVX-512 CPUs. Feel free to open an issue or PR anytime!

## Scientific & Benchmarking Rules
1. **Separate Track A (Exact) from Track B (Approximate):** Never mix lossy routing/pruning numbers into exact-quality benchmark tables.
2. **Stock Clocks & Reproducibility:** Report GPU power limit, driver, RAM speed, PCIe link gen/width, and use `--reproducible --seed 42` with at least `-r 5` runs on unseen fixtures.
3. **Never Claim Simulated Numbers as Measured:** Every speedup in a PR must be backed by raw `basalt-bench -o json` output and `engine.log` telemetry (`dm_wait`, swap volume, SSD expert count).
4. **Quality Audit for Track B:** Any approximate optimization must include output verification (`benchmarks/run_quality_audit.py` or equivalent) proving valid code execution and coherent stopping behavior.
5. **Preserve Upstream Attribution:** Keep patches minimal and cleanly applicable via `git apply` onto upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt).
