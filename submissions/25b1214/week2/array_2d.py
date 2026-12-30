"""Week 2 — the 2D weight-stationary systolic array.

Read week2/README.md §2a (the timing contract) before you start. The
golden cycle counts are generated from that contract, so an implementation
that disagrees with it by one cycle will not match them, however sensible
it looks.

TWO PATHS, AND YOU NEED BOTH
----------------------------
`step()` is cycle-accurate: it advances the array one clock and updates
every PE. It is how you understand and debug the hardware, and it is far
too slow for a 1024x1024 GEMM.

`run_gemm()` uses the closed-form cycle count per tile. It is what you run
the Week 2 experiments with.

A test checks the two agree on small cases. That test is the point: the
fast model is only trustworthy because the slow model validates it. Keep
them in step as you add features — when you add double-buffering, make the
cycle-accurate path do it too, or you'll be measuring a model you never
verified.
"""

import math

import numpy as np

from stats import Stats, BYTES_ACT, BYTES_PSUM


class PE2D:
    """Weight-stationary PE. Same as Week 1, now with a left and a top
    neighbour. Both outputs are still registered."""

    __slots__ = ("weight", "act_out", "psum_out")

    def __init__(self, weight=0):
        self.weight = weight
        self.act_out = 0
        self.psum_out = 0

    def compute(self, act_in, psum_in):
        """Pure. Returns (act_out, psum_out). Do not touch self."""
        act_out = act_in
        psum_out = psum_in + self.weight*act_in
        return act_out, psum_out
        

    def commit(self, act_out, psum_out):
        self.act_out = act_out
        self.psum_out = psum_out
        


class SystolicArray:
    """An R x C weight-stationary array.

    Wiring:
        act  flows LEFT  -> RIGHT across columns
        psum flows TOP   -> BOTTOM down columns
        weights sit still

    PE[r][c] takes its activation from PE[r][c-1] (or the left edge when
    c == 0) and its partial sum from PE[r-1][c] (or zero when r == 0).
    Both arrive via registers, so both are one cycle old.
    """

    def __init__(self, rows, cols, double_buffer_weights=False):
        self.rows = rows
        self.cols = cols
        self.double_buffer_weights = double_buffer_weights
        self.pes = [[PE2D() for _ in range(cols)] for _ in range(rows)]
        self.cycle = 0
        self.stats = Stats()

    # ------------------------------------------------------------------
    # cycle-accurate path
    # ------------------------------------------------------------------

    def load_tile(self, weight_tile):
        """Load an (r_valid, c_valid) weight tile, zero-padding to the full
        array. Returns the cycle cost: `self.rows`, per the contract.

        Zero-padding matters. A partial tile leaves real zeros in the unused
        PEs, so they multiply by zero and contribute nothing — which is
        exactly the waste you're about to measure.
        """
        r_valid = len(weight_tile)
        c_valid = len(weight_tile[0]) 
        if r_valid > self.rows or c_valid > self.cols:
            raise ValueError("Weight tile is larger than the array")
        
        for r in range(self.rows):
            for c in range(self.cols):
                if r < r_valid and c < c_valid:
                    self.pes[r][c].weight = weight_tile[r][c]
                else:
                    self.pes[r][c].weight = 0
        return self.rows


    def step(self, act_left):
        """Advance exactly one cycle.

        Args:
            act_left: length-`rows` list. act_left[r] is the activation
                entering row r at column 0 this cycle.

        Returns:
            list[int] of length `cols`: the psum leaving the bottom of each
            column at the end of this cycle.

        Golden rule, same as Week 1 and twice as easy to break in 2D:
        gather every PE's inputs from the OLD state, compute all of them,
        and only then commit. Two dimensions means two ways for data to
        teleport — rightward along a row and downward along a column.
        """
        if len(act_left) != self.rows:
            raise ValueError("act_left must have length self.rows")

        # Phase 1: Snapshot old state & compute (do not commit yet!)
        next_state = [[None] * self.cols for _ in range(self.rows)]

        for r in range(self.rows):
            for c in range(self.cols):
                act_in = act_left[r] if c == 0 else self.pes[r][c-1].act_out
                psum_in = 0 if r == 0 else self.pes[r-1][c].psum_out
                next_state[r][c] = self.pes[r][c].compute(act_in, psum_in)

        # Phase 2: Commit all new values at once
        for r in range(self.rows):
            for c in range(self.cols):
                act_out, psum_out = next_state[r][c]
                self.pes[r][c].commit(act_out, psum_out)

        # Phase 3: Advance clock and return bottom row's psum_out
        self.cycle += 1
        return [self.pes[self.rows-1][c].psum_out for c in range(self.cols)]
        

    def reset_registers(self):
        for row in self.pes:
            for pe in row:
                pe.act_out = 0
                pe.psum_out = 0

    def run_tile_accurate(self, a_tile, b_tile):
        """One tile pass, stepped cycle by cycle.

        Returns (result, stream_cycles).

        The schedule is the contract:
            activation A[m][r] enters row r at cycle  m + r
            output[m][c] leaves column c at the end of cycle  m + c + R - 1
            stream_cycles = M + R + C - 2

        Derive those three lines on paper for a 3x3 array before you code
        them. The 2D stagger is where Week 2 is actually won or lost.
        """
        m_rows = len(a_tile)
        r_valid = len(b_tile)
        c_valid = len(b_tile[0])

        if len(a_tile[0]) != r_valid:
            raise ValueError("Inner dimensions of a_tile and b_tile must match")

        # 1. Load weights and clear old pipeline registers
        self.load_tile(b_tile)
        self.reset_registers()

        # 2. Prepare blank M x c_valid output matrix and cycle count
        result = [[0] * c_valid for _ in range(m_rows)]
        stream_cycles = m_rows + self.rows + self.cols - 2

        # 3. Step through every clock cycle
        for t in range(stream_cycles):
            # Build the left-edge activation list for cycle t
            act_left = [0] * self.rows
            for r in range(r_valid):
                m = t-r
                if 0 <= m < m_rows:
                    act_left[r] = a_tile[m][r]

            # Advance the array by 1 cycle
            bottom = self.step(act_left)

            # Catch valid results leaving the bottom edge on cycle t
            for c in range(c_valid):
                m = t-self.rows-c+1
                if 0 <= m < m_rows:
                    result[m][c] = bottom[c]

        return result, stream_cycles
    # ------------------------------------------------------------------
    # closed-form path
    # ------------------------------------------------------------------

    @staticmethod
    def tile_stream_cycles(m_rows, rows, cols):
        """Streaming cycles for one tile pass. Fill and drain included."""
        tile_stream_cycles = m_rows + rows + cols - 2
        return tile_stream_cycles

    def run_gemm(self, m, k, n, a=None, b=None, compute_result=True):
        """Tiled GEMM over an R x C array.

        Returns (result_or_None, stats).

        Tile order is normative: k_tile outer, n_tile inner. Tiles run
        strictly one after another — each pays its own weight load, fill and
        drain, with no overlap. (Adding that overlap is what the
        double_buffer_weights flag is for, and it is the last experiment in
        §7.)

        Per tile you must accumulate, into self.stats:
            weight_load_cycles  += rows
            compute_cycles      += tile_stream_cycles(m, rows, cols)
            total_cycles        += both of the above
            pe_cycles_available += rows * cols * tile_cycles
            useful_macs         += m * r_valid * c_valid
            filter_bytes        += r_valid * c_valid * BYTES_ACT
            ifmap_bytes         += m * r_valid * BYTES_ACT
            ofmap_write_bytes   += m * c_valid * BYTES_PSUM
            ofmap_read_bytes    += m * c_valid * BYTES_PSUM  (k_tile > 0)

        where r_valid = min(rows, k - k_tile*rows) and likewise c_valid.
        Those two are where the edge waste lives: a K of 100 on a 32-row
        array gives r_valid = 4 on the last tile, and the other 28 rows burn
        the full tile doing nothing.

        When compute_result is True, also return the actual product so the
        tests can check it against np.matmul. Accumulate across k_tiles into
        the output columns that tile owns.
        """
        # Reset stats for this GEMM run
        self.stats = Stats()

        # Blank output scoreboard (only if we are actually computing values)
        result = None
        if compute_result and a is not None and b is not None:
            a_arr = np.asarray(a, dtype=np.int64)
            b_arr = np.asarray(b, dtype=np.int64)
            result = np.zeros((m, n), dtype=np.int64)

        # 1. Number of tiles along K and N (round up for partial edge tiles)
        n_k_tiles = math.ceil(k / self.rows)
        n_n_tiles = math.ceil(n / self.cols)

        # 2. Tile loop (normative order: k_tile outer, n_tile inner)
        for k_tile in range(n_k_tiles):
            k0 = k_tile * self.rows
            r_valid = min(self.rows, k - k0)

            for n_tile in range(n_n_tiles):
                n0 = n_tile * self.cols
                c_valid = min(self.cols, n - n0)

                # 3. Timing for this tile
                if self.double_buffer_weights and self.stats.tiles > 0:
                    load_cycles = 0
                else:
                    load_cycles = self.rows

                stream_cycles = self.tile_stream_cycles(m, self.rows, self.cols)
                tile_cycles = load_cycles + stream_cycles

                self.stats.weight_load_cycles += load_cycles
                self.stats.compute_cycles += stream_cycles
                self.stats.total_cycles += tile_cycles

                # 4. Compute capacity vs. real work
                self.stats.pe_cycles_available += self.rows * self.cols * tile_cycles
                self.stats.useful_macs += m * r_valid * c_valid

                # 5. Memory traffic in bytes (use BYTES_ACT and BYTES_PSUM)
                self.stats.filter_bytes += r_valid * c_valid *BYTES_ACT
                self.stats.ifmap_bytes += m * r_valid * BYTES_ACT
                self.stats.ofmap_write_bytes += m * c_valid * BYTES_PSUM
                if k_tile > 0:
                    self.stats.ofmap_read_bytes += m * c_valid * BYTES_PSUM

                self.stats.tiles += 1

                # 6. Multiply this tile and add partial sums onto the scoreboard
                if result is not None:
                    a_tile = a_arr[:, k0 : k0 + r_valid]
                    b_tile = b_arr[k0 : k0 + r_valid, n0 : n0 + c_valid]
                    result[:, n0 : n0 + c_valid] += a_tile @ b_tile

        return result, self.stats
