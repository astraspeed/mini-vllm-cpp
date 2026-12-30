// Sizing helpers shared by the MoE layers of every model.
#pragma once

namespace minivllm {

// Tile height used for the MoE grouped GEMM. Fewer tokens per expert ->
// shorter tiles, so less work is wasted on padding rows.
// Thresholds measured with build/bench_kernels on a GB10:
//   <= 8 rows/expert  : skinny (memory-bound) kernel, 16-row tiles
//   <= 128 rows/expert: 64-row tensor-core tiles
//   more              : 128-row tensor-core tiles (compute-bound prefill)
inline int moe_block_m(int T, int k, int E) {
  int avg_rows = (T * k + E - 1) / E;
  if (avg_rows <= 8) return 16;
  if (avg_rows <= 128) return 64;
  return 128;
}

// Rows needed after padding every expert's group to a multiple of bm.
inline int moe_capacity(int T, int k, int E, int bm) {
  int rows = T * k + E * (bm - 1);
  return (rows + bm - 1) / bm * bm;
}

}  // namespace minivllm
