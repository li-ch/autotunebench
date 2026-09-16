# mlx_probe — Phase 6 Track C, session C1 (Mac-local spike, 2026-09-16)

Owner decision D6-3-A probe: does the C3 harness interface port to Apple
MLX as the heterogeneous held-out device for the G5 graduation story?
Spike only — no harness/, config/, or existing-experiment files were
modified; nothing here enters the program DB.

## Files

- `env_check.py` → `results/env.json` — software/hardware fingerprint.
- `correctness_probe.py` → `results/correctness.json` — correctness-path
  port on gelu_tune (task.yaml shapes/atol/rtol verbatim; PyTorch stays
  the source of inputs and the expectation anchor) + a reduced-shape
  kb_frontier_41_Max_Pooling_1D operator-coverage check.
- `timing_probe.py` → `results/timing.json`,
  `results/c3_result_equivalent.json` — timing-path port mirroring
  config/protocol.yaml (warmup=25, rep=100, p50/p95/p99 via
  harness.engine_bench_core.percentiles reused unmodified), flush
  emulation vs hot vs clear_cache, cross-run CV vs the 0.05 bar, and the
  kernel-result artifact shape (validated ACCEPTED by
  pdb.ingest_validate.validate_result, kind='kernel').

## Headline results

- mlx 0.32.2 / mlx-metal 0.32.2 on Apple M5 Max (applegpu_g17s), Metal
  available; torch 2.14.0 (cpu/mps) installed locally as the input
  source per the mandate.
- Correctness: all 5 gelu_tune shapes PASS at atol=rtol=0.01 with
  max_abs_err ≤ 4.77e-07 (reference port, naive-seed port, and the
  pilot-best formulation port); internal candidate-vs-reference checks
  PASS; maxpool1d semantics reproduce bitwise on a reduced shape via a
  manual masked-gather port (MLX has no native pooling).
- mx.allclose == torch.allclose semantics (verified at the tolerance
  boundary: |a−b| ≤ atol + rtol·|b|).
- Timing: cross-run CV of p50 = 0.0001–0.0022 (hot / 256 MiB flush-fill
  modes) vs the protocol bar 0.05; 256 MiB flush emulation shifts p50 by
  ≤0.3% on this streaming-elementwise task; mx.metal.clear_cache is NOT
  a flush equivalent (allocator cache) and destabilizes (CV up to 0.108).
- Cross-architecture inversion, measured: the pilot-best gelu
  formulation (>=1.5x bin on GB10 Triton) runs at **0.77x** on MLX vs
  the mx.tanh reference port — ratios are per-device, exactly what the
  held-out device is for (cross_box_rule applies unchanged).

## Non-translating protocol fields (recorded)

- cuda events → host perf_counter_ns + mx.eval sync barrier (dispatch
  overhead inside each sample; fine at ms scale, inflates µs kernels).
- do_bench L2-flush zero-buffer write → 256 MiB uint8 zero-fill
  emulation (bandwidth-equivalent, not an architectural flush; Apple
  exposes no L2 controls).
- NCU / ASI profiling → no Metal analog (G5 retest needs neither).
- Triton num_warps/occupancy knobs → no Python-level analog in MLX.

Full verdict, interface points, C2 effort estimate, and risks:
`plans/away-2026-09-15-overnight/state/C1_mlx_probe_report.md`.
