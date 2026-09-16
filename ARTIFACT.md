# ARTIFACT.md — paper-to-artifact map

Claim-by-claim pointers from the paper (arXiv preprint, 2026, "AutoTuneBench:
Trustworthy Measurement for Agent Auto-Tuning of LLM Serving Engines") into
this repository. Every measured number the paper reports traces to a file
here; figure scripts embed the same values with provenance comments.

| Paper element | Artifact |
|---|---|
| Protocol-as-code, frozen fields with provenance (Sec. 5) | `config/protocol.yaml`; provenance enforced by tests in `tests/` |
| Ingest rejection at the DB level (Sec. 5) | `pdb/ingest_validate.py`, `pdb/store.py` |
| Gate battery G1–G6 (Table 1) | `gates/`, wired in `agents/loop.py` |
| Reference outside modification surface | `experiments/<task>/reference.py` + whitelist in each `task.yaml` |
| 10x anomaly breaker (Sec. 5) | `gates/` (anomaly quarantine) |
| Treatment-delivery checkpoint (Sec. 5.3) | `agents/loop.py` (first-keep checkpoint) |
| External anchoring vs Astra published speedups (Sec. 6.1, Table 2, Fig. regime) | `experiments/astra_parity/`, `harness/engine_bench.py`, `figs/plot_cand_regime_dumbbell.py` |
| Pre-registered on/off A/B, saturated task (Sec. 6.2, Table 3, Fig. ab-sat) | `experiments/mingpt_gelu_tune/`, per-iteration records in `observability/iterations.jsonl`, `figs/plot_cand_ab_saturation.py` |
| KernelBench Level-1 honest medians (Sec. 6.3, Table 4, Fig. kb-dist) | `experiments/kernelbench_l1/` (incl. `results/l1_run.json`, `results/TABLE.md`), `figs/plot_cand_kb_distribution.py` |
| Proposer efficacy arms (Sec. 6.4, Table 5, Fig. proposer) | `agents/proposer.py`, `agents/random_proposer.py`, `observability/proposer_failures.jsonl`, `figs/plot_cand_proposer_bars.py` |
| SGLang flag-space search, replication clustering (Sec. 6.5, Table 6, Fig. sglang) | `experiments/sglang_sched_pilot/`, `config/engines.yaml`, `figs/plot_cand_sglang_clustering.py` |
| Infrastructure defects the audit trail caught (Sec. 6.6, Table 7) | `observability/audit-*.log`, `observability/proposer_failures.jsonl` |
| Held-out device retest, GB10 winner at 0.79x on M5 Max (Sec. 6.7) | `orchestrator/heldout_mlx.py`, `orchestrator/local_executor.py`, `harness/kernel_bench_mlx.py`, `harness/mlx_ports/` |
| Per-iteration evidence ledger (design Sec. 4) | `observability/iterations.jsonl` (full field set, one record per iteration) |
| Engine pins (SGLang v0.5.19 `0bcd822`, vLLM v0.29.0 `98dff2a`) | upstream submodules; digest-pinned images in `config/engines.yaml` |

## Reproduce

```bash
uv sync
pytest                                   # 329 tests; no GPU required (MLX
                                          # tests need Apple Silicon, skip
                                          # elsewhere)
python figs/plot_cand_kb_distribution.py # reads kernelbench_l1/results/l1_run.json
```

Each remaining figure script runs the same way and embeds its measured
values inline (provenance comments cite the raw evidence files).

## Environment notes

- The controller runs on any machine; build/timing legs are dispatched over
  SSH to a compute box (`config/autoresearch.yaml`). Kernel tasks expect an
  arm64 CUDA box (GB10); the MLX held-out path expects Apple Silicon.
- Engine benchmarks run in containers with the load-bearing flags kept in
  `docker-compose.yml` / `config/engines.yaml` (GPU, host network, IPC,
  Infiniband device, `IPC_LOCK`, unlimited memlock).
- LLM proposer arms need `DEEPSEEK_API_KEY` in the environment. The
  flag-space and random proposers need no key.
