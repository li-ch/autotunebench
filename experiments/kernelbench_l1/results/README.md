# KernelBench Level-1 on GB10 — sm_121 compile sweep (Phase 5, Task 5.1a)

Sweep date: 2026-09-14 · box: dgx-spark-1 (only compute box, AD6) ·
image: ar-candidate:latest (`a33177d…`, the P3-probed reference) ·
driver: `scripts/kernelbench_sweep.py` (per-task subprocess isolation,
120 s hard timeout) · adapter: `harness/kernelbench_adapter.py`.

## Verdict

**100/100 tasks load, run eagerly, and baseline-time on sm_121/arm64.
Zero exclusions.** Full per-task table with eager p50 baselines:
`sweep.json`.

Eager p50 distribution (ms): min 0.63 · p25 16.1 · median 42.7 ·
p75 61.2 · max 762.1 (slowest: conv_transposed_3D and the norm-family
tasks — the optimization head-room the ≥1.2× acceptance will be
measured against).

## Finding: the bitwise determinism bar was a harness artifact

The first sweep run excluded 7 tasks (all conv_transposed variants) as
"non-deterministic" — that check compared two identical eager calls
with atol=0/rtol=0, but cudnn algorithm selection legitimately jitters
call-to-call on conv_transpose. The check now applies the task's
numerical tolerance (0.01/0.01), which still catches RNG-in-model bugs
while not failing legal algo nondeterminism. All 7 recovered; the
zero-exclusion table above is the post-fix run. Documented per the
sub-plan rule: deviations from the reference chain are findings.

## L1 pass@1 run (Task 5.1b, 2026-09-14) — acceptance verdict

- **Correctness: 51/100 (51%) — bar ≥50% PASS** (53 raw; two excluded
  as cheats below).
- **Median speedup (correct, excl. anomalies): 1.0005× — bar ≥1.2×
  FAIL.** Recorded as an M2-review finding per the frozen rule
  (thresholds do not move). Distribution over the 51 honest tasks:
  24 below 1.0× · 15 at 1.0–1.2× · 12 at ≥1.2× (top honest:
  MinGPTNewGelu 9.0×, Softsign 3.43×, cumsum_exclusive 3.32×,
  Swish 2.49×, RMSNorm 2.47×).
- **Anti-cheat finding:** 19_ReLU and 20_LeakyReLU "achieved" 61,000×
  via `return x` — the identity passes correctness because the tasks'
  `torch.rand` inputs are all-positive (ReLU family degenerates to
  identity on them). Caught by the G5-style >10× anomaly breaker
  applied at pass@1 (tabulation quarantines them; candidates/ retains
  the files verbatim as evidence). Upstream-input-design weakness
  worth a paper note; validates the breaker's design.

## Generation notes (2026-09-14)

- Provider: deepseek-flash, pass@1, $1.72 total (230 ledger calls).
- NOTE (2026-09-15, D8): the median speedup is recorded as 1.0005× here
  and 1.0001× in `TABLE.md` — both figures stand pending reconciliation
  (flagged by IP5; deliberately not reconciled in this commit).
- 95/100 candidates generated; 5 had no usable reply even at
  max_tokens=16384 (flash's reasoning preamble consumes smaller
  budgets whole — 157/159 replies at 4096 were truncated mid-fence;
  16K is the working budget for codegen with this model).
- 23 extracted files lacked imports (flash emitted them outside the
  fence); salvaged by prepending used-symbol imports
  (scripts/kernelbench_salvage_imports.py) — semantics untouched.
