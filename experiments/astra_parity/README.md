# astra_parity — Astra SGLang-kernel parity retest (Phase 5, Task 5.2)

Harness for the pre-registered acceptance (phased plan Task 5.2, quoted in
program `plans/away-2026-09-14-overnight/programs/P4_astra_prep.md`):
"per-kernel speedups within ±10% of Astra's reported numbers, OR a
documented divergence with a roofline/ASI-backed explanation (GB10 ≠
Astra's hardware)". Created by the D3 redo (owner decision 2026-09-15,
Option 1: upstream Astra sources authorized) after the first run blocked
with `ASTRA_N_UNAMBIGUOUS = 0/3` from the corpus alone.

## Upstream sources (stage-1 mining, D3-extended domain)

- Paper: Astra: A Multi-Agent System for GPU Kernel Performance
  Optimization, arXiv:2509.07506v2 (2025-12-02). Per-kernel Table 2
  (Section 5.1), per-shape Table 4 (Section 6.1), techniques Section 5.3
  (Figures 2-5), measurement protocol Section 4, "speedups relative to
  the original SGLang kernels" Section 3.2.
- Repo: github.com/Anjiang-Wei/Astra, `test/{merge,rms,silu}/` — the
  baseline (`*_v1.cu`) and optimized (`*_ultimate.cu`) kernels plus the
  test/bench scripts that define the exact shapes, tolerances, and timing
  loop. Apache-2.0. Repo rule compliance: only short factual citations
  are committed; `candidate.cu` files here are clean-room
  technique-level implementations of the published optimizations, not
  verbatim copies.

## Tasks (reference = stock SGLang, candidate = Astra's optimization)

| dir | paper name | SGLang/sgl_kernel op | Astra Table 2 | change (paper §5.3) |
|---|---|---|---|---|
| `merge_state/` | merge_attn_states_lse | `sgl_kernel.merge_state` | 1.26× (31.4→24.9 μs) | hoist LSE mixing weights out of the element loop; float4/`__half2` vectorized access; fmaf/`__fdividef` |
| `fused_add_rmsnorm/` | fused_add_rmsnorm | `sgl_kernel.fused_add_rmsnorm` | 1.25× (41.3→33.1 μs) | replace shared-memory tree reduction with `__shfl_down_sync` register reduction + one small inter-warp finalize; fused single kernel; float4 |
| `silu_and_mul/` | silu_and_mul | `sgl_kernel.silu_and_mul` | 1.46× (20.1→13.8 μs) | `__half2` vectorized loads; fast-math SiLU (`__expf`, `__frcp_rn`, `__fmul_rn`) |

Astra's measurement context (mirrored by `bench_task.py`): NVIDIA H100;
20 warm-up + 100 timed repetitions per shape; per-repetition CUDA events
with synchronize; mean/std/min/max; speedup = stock/candidate per shape,
geometric mean aggregate; correctness must pass before timing counts.
Shapes and tolerances are transcribed from the repo test scripts (see
each `task.yaml`).

## Documented deltas (kept explicit so stage 3 can attribute divergence)

1. **fused_add_rmsnorm semantics**: Astra's extracted kernel (both
   `rms_v1.cu` and `rms_ultimate.cu`) updates only `input` in place; the
   stock SGLang op also writes the running sum back to `residual`. The
   bench compares the normalized `input` only, and the candidate does the
   same work Astra's did (this can only make the candidate look faster
   than a full drop-in replacement would).
2. **bf16 rms path**: Astra's rms bench is fp32 end-to-end; parity target
   is fp32 (paper snippets show `float`).
3. **silu fp16 focus**: the paper's Kernel 3 snippets/kernels are
   `__half`; fp16 is the parity dtype, bf16 recorded as secondary.
4. **GB10 ≠ H100**: the whole point of the DIVERGENCE_DOCUMENTED clause;
   no bar movement.

## Layout / usage

- `<task>/task.yaml` — task-style spec: shapes, dtypes, tolerances,
  timing protocol, Astra's reported numbers (Table 2 + Table 4), and the
  candidate modification surface.
- `<task>/reference.py` — stock SGLang path (imports `sgl_kernel` from
  the engine image).
- `<task>/candidate.py` + `<task>/candidate.cu` — the Astra-technique
  candidate (JIT-built, Astra's flags: `-O3 --use_fast_math -std=c++17`).
- `bench_task.py` — runs INSIDE the ar-engine:sglang container on
  spark-1; correctness then timing per Astra's protocol; JSONL records.
- `run_parity.py` — Mac-side driver:
  - `validate` (CPU): structure check, also enforced by
    `tests/test_astra_parity.py`;
  - `plan` (CPU): prints the exact stage-3 dispatch commands;
  - `dispatch --confirm-gpu-stage` (GPU, orchestrator-gated): rsync to
    spark-1, bench inside the digest-pinned engine image with the shared
    container flag core (`orchestrator/docker.py`), records to
    `results/<ts>/` (gitignored). Refuses spark-2 (AD6).

## Stage status

- Stage 1 (D3 redo): `ASTRA_N_UNAMBIGUOUS = 3/3` → gate passed. See
  `plans/away-2026-09-14-overnight/state/P4_report.md`.
- Stage 2: harness authored and committed (`ae8cf28`, `e1cc2a4`); suite
  green.
- Stage 3 (GPU measurement): EXECUTED 2026-09-15 on spark-1 (dispatch
  confirmed; pinned image, tag form — `name@digest` cannot resolve for
  this mirror-relayed retag, see report). Verdict:
  **DIVERGENCE_DOCUMENTED** (equal standing to PASS per the frozen
  acceptance): silu_and_mul fp16 within ±10% (PARITY_RATIO 1.047);
  merge_state 0.687/0.817 and fused_add_rmsnorm 1.153 outside, with
  mechanism-level explanations (GB10 DRAM wall vs H100; pre-registered
  rms input-only semantic delta; stock-kernel evolution in v0.5.19).
  Full parity table + mechanisms in P4_report.md ("Stage 3" under the
  D3 redo section).
