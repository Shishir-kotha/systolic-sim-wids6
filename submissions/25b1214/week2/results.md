# Week 2 — 2D Systolic Array Results

## Utilization Definition & PE-Cycle Breakdown

All experiments use the weight-stationary 2D systolic array simulator (`array_2d.py`) under the Week 2 timing contract (INT8 activations/weights = 1 byte, INT32 partial sums = 4 bytes, naive `R`-cycle weight load per tile unless double-buffering is enabled).

Utilization is defined over the entire GEMM run as:

$$\text{Utilization} = \frac{\text{useful\_macs}}{R \times C \times \text{total\_cycles}}$$

Every available PE-cycle (`R * C * total_cycles`) is accounted for across four disjoint buckets that sum to 100%:

- **Useful MACs:** `M * K * N` (multiplies touching real, non-padded data)
- **Fill / Drain Overhead:** `tiles * R * C * (R + C - 2)` (pipeline ramp-up and flush per tile)
- **Weight-Load Stalls:** `R * C * weight_load_cycles` (array idle while loading weights)
- **Partial-Tile (Edge) Waste:** `M * (tiles * R * C - K * N)` (unused zero-padded PEs in partial `K` or `N` tiles)

---

## Experiment 1: Square GEMMs (`32x32` array)

Varying `M = K = N` across multiples of 32 (zero edge waste, isolating fill/drain and weight-load amortization):

| M=K=N | Tiles | Total Cycles | Util % | Fill/Drain % | Weight Load % | Edge Waste % | Total Traffic |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32x32x32 | 1 | 126 | 25.4% | 49.2% | 25.4% | 0.0% | 6.0 KB |
| 64x64x64 | 4 | 632 | 40.5% | 39.2% | 20.3% | 0.0% | 60.0 KB |
| 128x128x128 | 16 | 3,552 | 57.7% | 27.9% | 14.4% | 0.0% | 528.0 KB |
| 256x256x256 | 64 | 22,400 | 73.1% | 17.7% | 9.1% | 0.0% | 4.31 MB |
| 512x512x512 | 256 | 155,136 | 84.5% | 10.2% | 5.3% | 0.0% | 35.25 MB |
| 1024x1024x1024 | 1,024 | 1,144,832 | 91.6% | 5.5% | 2.9% | 0.0% | 285.00 MB |

![Square GEMM Utilization and PE-Cycle Breakdown](plot_square_gemms.png)

**Analysis:** On a `32x32` array, every tile pays a fixed overhead of `R + C - 2 = 62` fill/drain cycles plus `R = 32` weight-load cycles (`94` overhead cycles total). At `32x32x32`, only `32` streaming rows amortize those `94` cycles, so **74.6%** of PE-cycles are lost (**49.2%** to fill/drain, **25.4%** to weight load), leaving just **25.4%** utilization. As `M` grows to `1024`, the same `94`-cycle per-tile tax shrinks to **8.4%** (**5.5%** fill/drain, **2.9%** weight load), pushing utilization to **91.6%** toward an asymptote of `100%`.

---

## Experiment 2: Edge Effects (`32x32` array, `M = 256`, `N = 256`)

Sweeping `K` across `32`-row tile boundaries:

| K | Tiles | Total Cycles | Util % | Fill/Drain % | Weight Load % | Edge Waste % |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 8 | 2,800 | 73.1% | 17.7% | 9.1% | 0.0% |
| 33 | 16 | 5,600 | 37.7% | 17.7% | 9.1% | 35.4% |
| 64 | 16 | 5,600 | 73.1% | 17.7% | 9.1% | 0.0% |
| 65 | 24 | 8,400 | 49.5% | 17.7% | 9.1% | 23.6% |
| 96 | 24 | 8,400 | 73.1% | 17.7% | 9.1% | 0.0% |
| 100 | 32 | 11,200 | 57.1% | 17.7% | 9.1% | 16.0% |
| 128 | 32 | 11,200 | 73.1% | 17.7% | 9.1% | 0.0% |

![Edge Effects Sawtooth](plot_edge_sawtooth.png)

**Analysis:** Because `M = 256` and array size `32x32` are fixed, fill/drain (**17.7%**) and weight load (**9.1%**) stay constant across all rows—every single drop in utilization comes directly from **partial-tile edge waste**. Crossing `K = 32` to `K = 33` doubles the tile count from `8` to `16` and doubles total cycles from `2,800` to `5,600` just to compute one extra row. That second `k`-tile leaves 31 of 32 PE rows zero-padded, costing **35.4%** of all PE-cycles in edge waste and slashing utilization almost in half (**73.1% -> 37.7%**). The sawtooth rebounds at every multiple of `32`, and each subsequent cliff (`K = 65`, `K = 100`) is shallower because the partial tile is amortized across more full tiles.

---

## Experiment 3: Skinny GEMMs (`32x32` array, `M = 1024`, `N = 1024`)

Sweeping a narrow reduction dimension `K < R`:

| K | Tiles | Total Cycles | Util % | Fill/Drain % | Weight Load % | Edge Waste % | Total Traffic |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 32 | 35,776 | 22.9% | 5.5% | 2.9% | 68.7% | 4.26 MB |
| 16 | 32 | 35,776 | 45.8% | 5.5% | 2.9% | 45.8% | 4.52 MB |
| 32 | 32 | 35,776 | 91.6% | 5.5% | 2.9% | 0.0% | 5.03 MB |

**Analysis:** All three configurations execute in the exact same `32` tiles and `35,776` cycles because `ceil(K / 32) = 1` regardless of whether `K` is `8`, `16`, or `32`. Even though `M = 1024` keeps fill/drain (**5.5%**) and weight-load (**2.9%**) tiny, `K = 8` leaves 24 of 32 array rows permanently idle with zero weights—losing **68.7%** of all PE-cycles to edge waste and capping utilization at **22.9%**. This mirrors why low-dimension layers (and batch-size-1 inference, where a small `M` fails to amortize fill/drain and weight load) starve wide systolic arrays.

---

## Experiment 4: Array Size Sweep (fixed `256x256x256` GEMM)

Scaling array dimensions from `8x8` (64 PEs) up to `64x64` (4,096 PEs) on a fixed workload:

| Array | PEs | Tiles | Total Cycles | Util % | Fill/Drain % | Weight Load % | Total Traffic |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8x8 | 64 | 1,024 | 284,672 | 92.1% | 5.0% | 2.9% | 17.81 MB |
| 16x16 | 256 | 256 | 77,312 | 84.8% | 9.9% | 5.3% | 8.81 MB |
| 32x32 | 1,024 | 64 | 22,400 | 73.1% | 17.7% | 9.1% | 4.31 MB |
| 64x64 | 4,096 | 16 | 7,136 | 57.4% | 28.3% | 14.3% | 2.06 MB |

![Array Size Scaling on Fixed 256x256x256 GEMM](plot_array_size.png)

**Analysis:** Increasing hardware from `8x8` to `64x64` multiplies the PE count by **64x**, yet reduces total cycles by only **39.9x** (`284,672 -> 7,136`). Larger arrays suffer from linearly growing per-tile overhead (`R + C - 2` grows from `14` to `126` cycles; weight load `R` grows from `8` to `64` cycles) against the same fixed `M = 256` stream, dragging utilization down monotonically from **92.1%** to **57.4%** (**28.3%** lost to fill/drain and **14.3%** to weight load). However, larger arrays sharply cut on-chip SRAM traffic (**17.81 MB -> 2.06 MB**, an **8.6x** reduction) because fewer `k`-tiles mean far fewer INT32 accumulator read-modify-writes and fewer repeated passes over `A`.

---

## Experiment 5: Naive vs. Double-Buffered Weights (`32x32` array, `K = 256`, `N = 256`, `64` tiles)

Comparing naive weight loading against weight double-buffering as streaming length `M` shrinks:

| M | Tiles | Naive Cycles | DBuf Cycles | Cycles Saved | Speedup | Util (Naive -> DBuf) |
|---:|---:|---:|---:|---:|---:|---|
| 8 | 64 | 6,528 | 4,512 | 2,016 | 1.45x | 7.8% -> 11.3% |
| 16 | 64 | 7,040 | 5,024 | 2,016 | 1.40x | 14.5% -> 20.4% |
| 32 | 64 | 8,064 | 6,048 | 2,016 | 1.33x | 25.4% -> 33.9% |
| 64 | 64 | 10,112 | 8,096 | 2,016 | 1.25x | 40.5% -> 50.6% |
| 256 | 64 | 22,400 | 20,384 | 2,016 | 1.10x | 73.1% -> 80.4% |

**Analysis:** Across 64 tiles, double-buffering hides the `R = 32`-cycle weight load for every tile after the first, saving exactly `(64 - 1) * 32 = 2,016` cycles in every row. The payoff depends heavily on `M`: on short passes (`M = 8`), weight loading accounts for nearly a third of total runtime, so double-buffering delivers a **1.45x** speedup. On long passes (`M = 256`), streaming dominates and the same `2,016` saved cycles yield only a **1.10x** speedup.

---

## Modeling Limitations

- **`im2col` memory blow-up is not modeled in traffic:** Lowering a convolution to GEMM duplicates overlapping input pixels by an expansion factor of `(M * K) / (H * W * C_in)` (approximately **9x** for a same-padded `3x3` stride-1 convolution). Real accelerators avoid materializing the expanded matrix in SRAM/DRAM by generating patch addresses on the fly and reading each pixel directly from the original input tensor. This simulator passes `(M, K, N)` directly to `run_gemm()`, so `ifmap_bytes` reflects streamed tile reads rather than the extra storage footprint of materializing `im2col` (or the address-generator hardware required to avoid it).
- **Idealized memory bandwidth:** The simulator assumes SRAM can supply `R` activations and drain `C` partial sums every cycle without bank conflicts or DRAM stalls (modeled in later weeks).
- **No inter-tile overlap:** Even with weight double-buffering, tile `t + 1` waits for tile `t` to completely drain before starting, rather than pipelining consecutive tiles back-to-back.