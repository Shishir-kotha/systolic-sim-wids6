# Week 2 — Answers

## (a) Wasted PE-Cycles from Partial Tiles (32x32 array, K = 100)

- Number of k-tiles: ceil(100 / 32) = 4 (3 full tiles of 32 rows, 1 partial tile of 4 rows)
- Unused rows in the last k-tile: 32 - 4 = 28
- Idle PEs per partial tile: 28 * 32 = 896
- For n_tiles = N / 32 (assuming N is a multiple of 32) and M streamed rows:
  Wasted PE-cycles = n_tiles * 896 * M = 28 * M * N

Simulator check (M = 256, K = 100, N = 256):
- By hand: 28 * 256 * 256 = 1,835,008 PE-cycles
- From simulator:
  - pe_cycles_available = 1024 * 11,200 = 11,468,800
  - useful_macs = 256 * 100 * 256 = 6,553,600
  - weight_load_pe_cycles = 1024 * 1,024 = 1,048,576
  - fill_drain_pe_cycles = 32 * 1024 * 62 = 2,031,616
  - partial_tile_waste = 11,468,800 - 6,553,600 - 1,048,576 - 2,031,616 = 1,835,008 (16.0%)

Yes, the simulator agrees with the hand calculation (1,835,008 PE-cycles).

---

## (b) 1024-PE Budget: 32x32 vs. 16x64 vs. 64x16 (M = 4096, K = 64, N = 1024)

| Array (R x C) | Tiles (k x n) | Naive Cycles | Naive Util | DBuf Cycles | ifmap | ofmap W+R | Total Traffic |
|---|---|---:|---:|---:|---:|---:|---:|
| 32x32 | 2 x 32 (64) | 268,160 | 97.76% | 266,144 | 8.00 MB | 48.00 MB | 56.06 MB |
| 16x64 | 4 x 16 (64) | 268,160 | 97.76% | 267,152 | 4.00 MB | 112.00 MB | 116.06 MB |
| 64x16 | 1 x 64 (64) | 271,232 | 96.65% | 267,200 | 16.00 MB | 16.00 MB | 32.06 MB |

Choice: 64x16

- Cycles are almost the same: All three hit ~97-98% utilization because M = 4096 is huge. 64x16 is only 1.15% slower naively (and 0.40% slower with double-buffering) than 32x32.
- Huge memory savings: Since R = K = 64, 64x16 finishes the entire reduction in 1 k-tile, so INT32 partial-sum read-back drops to 0 MB. Total traffic drops to 32.06 MB — almost 2x less than 32x32 (56.06 MB) and 3.6x less than 16x64 (116.06 MB).
- Trade-off: 64x16 wins clearly on this layer, though 32x32 would be safer on a general-purpose chip that also runs skinny layers (K < 64).

---

## (c) Double-Buffering Weights: Hardware Cost & When to Skip It

Hardware cost:
- 2x weight registers per PE (a shadow register alongside the active weight register) plus a mux to switch between them.
- Extra control wiring and power to shift new weights in while the PE is actively computing.

When it isn't worth paying:
- Large M (M >> R): Weight load is already a tiny fraction of total cycles (e.g., on M = 4096 with a 32x32 array, it only saves 0.75% of cycles).
- Single-tile workloads (tiles = 1): Saved cycles = (tiles - 1) * R = 0, since the first load can never be hidden.
