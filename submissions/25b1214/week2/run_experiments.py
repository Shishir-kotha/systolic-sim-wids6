"""Run all Week 2 experiments, print Markdown tables, and save plots."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from array_2d import SystolicArray


def run_case(rows, cols, m, k, n, double_buffer=False):
    arr = SystolicArray(rows, cols, double_buffer_weights=double_buffer)
    _, s = arr.run_gemm(m, k, n, compute_result=False)

    avail = s.pe_cycles_available
    useful = s.useful_macs
    wload = rows * cols * s.weight_load_cycles
    fill_drain = s.tiles * rows * cols * (rows + cols - 2)
    edge = m * (s.tiles * rows * cols - k * n)

    assert useful + wload + fill_drain + edge == avail, "Breakdown mismatch!"

    return {
        "stats": s,
        "util_pct": 100.0 * useful / avail,
        "fill_pct": 100.0 * fill_drain / avail,
        "wload_pct": 100.0 * wload / avail,
        "edge_pct": 100.0 * edge / avail,
    }


def fmt_bytes(b):
    if b >= 1024 * 1024:
        return f"{b / (1024 * 1024):.2f} MB"
    if b >= 1024:
        return f"{b / 1024:.1f} KB"
    return f"{b} B"


def print_table(title, headers, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")


def main():
    # ------------------------------------------------------------------
    # 1. Square GEMMs: M = K = N in {32, 64, 128, 256, 512, 1024}
    # ------------------------------------------------------------------
    sq_sizes = [32, 64, 128, 256, 512, 1024]
    sq_results = []
    sq_rows = []
    for sz in sq_sizes:
        res = run_case(32, 32, sz, sz, sz)
        s = res["stats"]
        sq_results.append(res)
        sq_rows.append([
            f"{sz}x{sz}x{sz}",
            f"{s.tiles:,}",
            f"{s.total_cycles:,}",
            f"{res['util_pct']:.1f}%",
            f"{res['fill_pct']:.1f}%",
            f"{res['wload_pct']:.1f}%",
            f"{res['edge_pct']:.1f}%",
            fmt_bytes(s.total_bytes),
        ])

    print_table(
        "Experiment 1: Square GEMMs (32x32 array)",
        ["M=K=N", "Tiles", "Total Cycles", "Util %", "Fill/Drain %", "Weight Load %", "Edge Waste %", "Total Traffic"],
        sq_rows,
    )

    # ------------------------------------------------------------------
    # 2. Edge Effects: K in {32, 33, 64, 65, 96, 100, 128}, fixed M=N=256
    # ------------------------------------------------------------------
    edge_ks = [32, 33, 64, 65, 96, 100, 128]
    edge_rows = []
    for k in edge_ks:
        res = run_case(32, 32, 256, k, 256)
        s = res["stats"]
        edge_rows.append([
            f"{k}",
            f"{s.tiles:,}",
            f"{s.total_cycles:,}",
            f"{res['util_pct']:.1f}%",
            f"{res['fill_pct']:.1f}%",
            f"{res['wload_pct']:.1f}%",
            f"{res['edge_pct']:.1f}%",
        ])

    print_table(
        "Experiment 2: Edge Effects (32x32 array, M=256, N=256)",
        ["K", "Tiles", "Total Cycles", "Util %", "Fill/Drain %", "Weight Load %", "Edge Waste %"],
        edge_rows,
    )

    # ------------------------------------------------------------------
    # 3. Skinny GEMMs: M=1024, N=1024, K in {8, 16, 32}
    # ------------------------------------------------------------------
    skinny_ks = [8, 16, 32]
    skinny_rows = []
    for k in skinny_ks:
        res = run_case(32, 32, 1024, k, 1024)
        s = res["stats"]
        skinny_rows.append([
            f"{k}",
            f"{s.tiles:,}",
            f"{s.total_cycles:,}",
            f"{res['util_pct']:.1f}%",
            f"{res['fill_pct']:.1f}%",
            f"{res['wload_pct']:.1f}%",
            f"{res['edge_pct']:.1f}%",
            fmt_bytes(s.total_bytes),
        ])

    print_table(
        "Experiment 3: Skinny GEMMs (32x32 array, M=1024, N=1024)",
        ["K", "Tiles", "Total Cycles", "Util %", "Fill/Drain %", "Weight Load %", "Edge Waste %", "Total Traffic"],
        skinny_rows,
    )

    # ------------------------------------------------------------------
    # 4. Array Size Sweep: 8x8, 16x16, 32x32, 64x64 on fixed 256^3 GEMM
    # ------------------------------------------------------------------
    array_sizes = [8, 16, 32, 64]
    arr_results = []
    arr_rows = []
    for dim in array_sizes:
        res = run_case(dim, dim, 256, 256, 256)
        s = res["stats"]
        arr_results.append(res)
        arr_rows.append([
            f"{dim}x{dim}",
            f"{dim * dim:,}",
            f"{s.tiles:,}",
            f"{s.total_cycles:,}",
            f"{res['util_pct']:.1f}%",
            f"{res['fill_pct']:.1f}%",
            f"{res['wload_pct']:.1f}%",
            fmt_bytes(s.total_bytes),
        ])

    print_table(
        "Experiment 4: Array Size Sweep (fixed 256x256x256 GEMM)",
        ["Array", "PEs", "Tiles", "Total Cycles", "Util %", "Fill/Drain %", "Weight Load %", "Total Traffic"],
        arr_rows,
    )

    # ------------------------------------------------------------------
    # 5. Weight-Load: Naive vs Double-Buffered on many small tiles
    #    Fixed 32x32 array, K=256, N=256 (64 tiles), sweeping small M
    # ------------------------------------------------------------------
    dbuf_ms = [8, 16, 32, 64, 256]
    dbuf_rows = []
    for m in dbuf_ms:
        naive = run_case(32, 32, m, 256, 256, double_buffer=False)
        dbuf = run_case(32, 32, m, 256, 256, double_buffer=True)
        saved = naive["stats"].total_cycles - dbuf["stats"].total_cycles
        speedup = naive["stats"].total_cycles / dbuf["stats"].total_cycles
        dbuf_rows.append([
            f"{m}",
            f"{naive['stats'].tiles}",
            f"{naive['stats'].total_cycles:,}",
            f"{dbuf['stats'].total_cycles:,}",
            f"{saved:,}",
            f"{speedup:.2f}x",
            f"{naive['util_pct']:.1f}% -> {dbuf['util_pct']:.1f}%",
        ])

    print_table(
        "Experiment 5: Naive vs Double-Buffered Weights (32x32 array, K=256, N=256, 64 tiles)",
        ["M", "Tiles", "Naive Cycles", "DBuf Cycles", "Cycles Saved", "Speedup", "Util (Naive -> DBuf)"],
        dbuf_rows,
    )

    # ==================================================================
    # PLOTS
    # ==================================================================

    # Plot 1: Square GEMMs — Utilization + Stacked Loss Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [str(sz) for sz in sq_sizes]
    x = range(len(sq_sizes))
    utils = [r["util_pct"] for r in sq_results]
    fills = [r["fill_pct"] for r in sq_results]
    wloads = [r["wload_pct"] for r in sq_results]

    ax1.plot(x, utils, marker="o", linewidth=2, color="#1f77b4")
    for xi, u in zip(x, utils):
        ax1.annotate(f"{u:.1f}%", (xi, u), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Matrix Size (M = K = N)")
    ax1.set_ylabel("Utilization (%)")
    ax1.set_title("Square GEMM Utilization (32x32 Array)")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.bar(x, utils, label="Useful MACs", color="#2ca02c")
    ax2.bar(x, fills, bottom=utils, label="Fill / Drain", color="#ff7f0e")
    bottoms = [u + f for u, f in zip(utils, fills)]
    ax2.bar(x, wloads, bottom=bottoms, label="Weight Load", color="#d62728")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Matrix Size (M = K = N)")
    ax2.set_ylabel("Share of PE-Cycles (%)")
    ax2.set_title("PE-Cycle Breakdown (Square GEMMs)")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    p1 = os.path.join(HERE, "plot_square_gemms.png")
    plt.savefig(p1, dpi=150)
    plt.close()

    # Plot 2: Sawtooth — Utilization vs K (dense K=1..128 + highlighted table points)
    dense_ks = list(range(1, 129))
    dense_utils = [run_case(32, 32, 256, k, 256)["util_pct"] for k in dense_ks]
    mark_utils = [run_case(32, 32, 256, k, 256)["util_pct"] for k in edge_ks]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(dense_ks, dense_utils, linewidth=1.8, color="#1f77b4", label="K = 1..128")
    ax.scatter(edge_ks, mark_utils, color="#d62728", zorder=5, s=45, label="Table points")
    for k, u in zip(edge_ks, mark_utils):
        offset_y = 8 if k in (32, 64, 96, 128) else -14
        ax.annotate(f"K={k}\n({u:.1f}%)", (k, u), textcoords="offset points",
                    xytext=(0, offset_y), ha="center", fontsize=8)
    for boundary in (32, 64, 96, 128):
        ax.axvline(boundary, color="gray", linestyle=":", alpha=0.5)

    ax.set_xlim(0, 134)
    ax.set_ylim(0, 95)
    ax.set_xlabel("Reduction Dimension K (M = 256, N = 256)")
    ax.set_ylabel("Utilization (%)")
    ax.set_title("Edge Effects Sawtooth: Utilization vs. K on a 32x32 Array")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    p2 = os.path.join(HERE, "plot_edge_sawtooth.png")
    plt.savefig(p2, dpi=150)
    plt.close()

    # Plot 3: Array Size Sweep — Cycles vs Utilization on fixed 256^3 GEMM
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    arr_labels = [f"{d}x{d}" for d in array_sizes]
    x_arr = list(range(len(array_sizes)))
    cycles = [r["stats"].total_cycles for r in arr_results]
    arr_utils = [r["util_pct"] for r in arr_results]

    bars = ax1.bar(x_arr, cycles, width=0.5, color="#aec7e8", edgecolor="#1f77b4", label="Total Cycles")
    ax1.set_xticks(x_arr)
    ax1.set_xticklabels(arr_labels)
    ax1.set_xlabel("Array Dimensions (R x C)")
    ax1.set_ylabel("Total Cycles", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_yscale("log")
    for xi, c in zip(x_arr, cycles):
        ax1.annotate(f"{c:,}", (xi, c), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8, color="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(x_arr, arr_utils, color="#d62728", marker="s", linewidth=2, label="Utilization (%)")
    ax2.set_ylabel("Utilization (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, 105)
    for xi, u in zip(x_arr, arr_utils):
        ax2.annotate(f"{u:.1f}%", (xi, u), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#d62728")

    ax1.set_title("Array Size Scaling on Fixed 256x256x256 GEMM")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    p3 = os.path.join(HERE, "plot_array_size.png")
    plt.savefig(p3, dpi=150)
    plt.close()

    print(f"\nSaved plots:\n  - {p1}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()