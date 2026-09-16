"""Orchestrator tests: state machine edges, §9 iteration schema,
audit chain integrity, ar audit/inspect wiring."""

import json
from pdb import store

import pytest

from orchestrator import iteration_log, statem
from orchestrator.audit import append_audit, verify_chain

GATES = {
    k: {"status": "pass", "detail": "", "checked_at": "2026-09-11T00:00:00Z"}
    for k in ("G1", "G2", "G3", "G4", "G5")
}


def test_full_pipeline_advance():
    pipeline = [
        "proposed",
        "sandboxed",
        "compiled",
        "validated",
        "benchmarked",
        "profiled",
        "scored",
    ]
    assert statem.advance(pipeline + ["committed"]) == pipeline + ["committed"]
    assert statem.next_state("proposed") == "sandboxed"


def test_illegal_transitions():
    with pytest.raises(ValueError):
        statem.advance(["proposed", "benchmarked"])  # skipped sandboxed/compiled
    with pytest.raises(ValueError):
        statem.advance(["committed", "rejected"])
    with pytest.raises(ValueError):
        statem.advance(["rejected", "committed"])


def test_quarantine_adjudication_only_downgrades():
    assert statem.can_transition("quarantined", "committed")
    assert not statem.can_transition("rejected", "quarantined")


def test_iteration_record_schema(tmp_path):
    rec = iteration_log.build_record(
        iteration_id="i1",
        task_id="t",
        candidate_id="c1",
        parent_id=None,
        semantic_delta="widen tile",
        metrics={"p50_ms": 5.0, "speedup_vs_baseline": 1.21, "cross_seed_std": 0.01},
        gates={"G1": "pass", "G2": "pass", "G3": "pass", "G4": "pass", "G5": "n/a"},
        state_transitions=["proposed", "sandboxed", "scored", "committed"],
    )
    iteration_log.append(tmp_path / "it.jsonl", rec)
    assert iteration_log.read(tmp_path / "it.jsonl")[0]["semantic_delta"] == "widen tile"
    with pytest.raises(ValueError, match="missing fields"):
        iteration_log.append(tmp_path / "it.jsonl", {"ts": "x"})
    with pytest.raises(ValueError, match="G1"):
        bad = dict(rec, gates={"G1": "pass"})
        iteration_log.append(tmp_path / "it.jsonl", bad)


def test_audit_chain(tmp_path):
    p = tmp_path / "observability" / "audit.log"
    for i in range(5):
        append_audit(p, "gate_reject", {"gate": "G1", "i": i})
    assert verify_chain(p)
    log_file = next(p.parent.glob("audit-*.log"))  # daily rotation: no hardcodes
    lines = log_file.read_text().splitlines()
    assert len(lines) == 5
    tampered = lines[:]
    tampered[2] = tampered[2].replace("gate_reject", "gate_pass", 1)
    _h, body = tampered[2].split("\t", 1)
    import hashlib

    tampered[2] = (
        hashlib.sha256((tampered[1].split("\t")[0] + body).encode()).hexdigest() + "\t" + body
    )
    log_file.write_text("\n".join(tampered) + "\n")
    assert not verify_chain(p)


def test_ar_audit_and_inspect(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from orchestrator import cli

    conn = store.connect(tmp_path / "v.db")
    store.new_variant(
        conn,
        task_id="tk",
        diff="+x",
        semantic_delta="TODO",
        metrics={},
        hw_fingerprint={},
        gate_results=GATES,
        cost_usd=0.5,
        gpu_seconds=10.0,
        llm_queries=1,
        status="rejected",
    )
    rc = cli.main(["--db", str(tmp_path / "v.db"), "audit", "--task", "tk"])
    out = capsys.readouterr().out
    assert rc == 0 and json.loads(out)["semantic_delta_missing"] == 1
    rc = cli.main(["--db", str(tmp_path / "v.db"), "inspect", "lineage", "--task", "tk"])
    capsys.readouterr()
    assert rc == 0


def test_ar_audit_since_filters_and_totals(tmp_path, capsys, monkeypatch):
    """Task 5.3a: --since keeps only created_at >= cutoff; the JSON gains
    llm_queries_total / gpu_seconds_total additively (old keys intact)."""
    monkeypatch.chdir(tmp_path)
    from orchestrator import cli

    conn = store.connect(tmp_path / "v.db")
    for gpu_s, llm_q in ((10.0, 1), (20.0, 2)):
        store.new_variant(
            conn,
            task_id="tk",
            diff="+x",
            semantic_delta="d",
            metrics={},
            hw_fingerprint={},
            gate_results=GATES,
            cost_usd=0.0,
            gpu_seconds=gpu_s,
            llm_queries=llm_q,
        )
    # backdate the first variant: raw fixture SQL (the no-UPDATE rule binds
    # application code, not test setup)
    conn.execute(
        "UPDATE variants SET created_at = '2026-09-01T00:00:00+00:00' WHERE gpu_seconds = 10.0"
    )
    conn.commit()

    rc = cli.main(
        ["--db", str(tmp_path / "v.db"), "audit", "--task", "tk", "--since", "2026-09-14"]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["variants"] == 1  # only the fresh row survives the filter
    assert out["since"] == "2026-09-14"
    assert out["gpu_seconds_total"] == 20.0 and out["llm_queries_total"] == 2
    assert out["total_gpu_seconds"] == 20.0  # old key still present (additive)

    rc = cli.main(["--db", str(tmp_path / "v.db"), "audit", "--task", "tk"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["variants"] == 2 and out["since"] is None  # full history
    assert out["gpu_seconds_total"] == 30.0 and out["llm_queries_total"] == 3


def test_ar_audit_since_accepts_iso_datetime(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from orchestrator import cli

    conn = store.connect(tmp_path / "v.db")
    store.new_variant(
        conn,
        task_id="tk",
        diff="+x",
        semantic_delta="d",
        metrics={},
        hw_fingerprint={},
        gate_results=GATES,
        cost_usd=0.0,
        gpu_seconds=1.0,
        llm_queries=1,
    )
    rc = cli.main(
        ["--db", str(tmp_path / "v.db"), "audit", "--task", "tk", "--since", "2100-01-01T00:00:00"]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["variants"] == 0  # future cutoff filters everything


def test_ar_audit_sweep_readonly_report(tmp_path, capsys, monkeypatch):
    """Task 5.3a continuation: --sweep lists pre-freeze rows that would fail
    the testable protocol rule, flags the seed-verifiability limit, and
    mutates nothing (row count identical after the sweep)."""
    monkeypatch.chdir(tmp_path)
    from orchestrator import cli

    conn = store.connect(tmp_path / "v.db")
    for metrics in (
        {"p50_ms": 3.0, "speedup_vs_baseline": 1.1},  # conforming measured row
        {"speedup_vs_baseline": 1.1},  # timing without p50_ms -> would reject
        {"p50_ms": None, "speedup_vs_baseline": None},  # measurement-less: fine
    ):
        store.new_variant(
            conn,
            task_id="tk",
            diff="+x",
            semantic_delta="d",
            metrics=metrics,
            hw_fingerprint={},
            gate_results=GATES,
            cost_usd=0.0,
            gpu_seconds=1.0,
            llm_queries=1,
        )
    # fixture SQL: pin all rows pre-freeze (raw UPDATE in tests only; the
    # no-UPDATE rule binds application code)
    conn.execute("UPDATE variants SET created_at = '2026-09-11T00:00:00+00:00'")
    conn.commit()
    before = conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0]

    rc = cli.main(["--db", str(tmp_path / "v.db"), "audit", "--task", "tk", "--sweep"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    sweep = out["protocol_sweep"]
    assert sweep["checked_rows"] == 2  # measured rows only
    assert [w["why"] for w in sweep["would_reject"]] == ["timing lacks p50_ms"]
    assert sweep["unverifiable"]["seeds_not_stored"] == 2  # seeds never persisted
    assert conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0] == before


def test_engine_image_default_is_vllm():
    """B2 regression: no `engine:` field in task.yaml -> default resolves to
    the vLLM pin — the spec_decode_pilot corpus must keep running unchanged."""
    from orchestrator import cli

    assert cli._resolve_engine_image("vllm", cli.ROOT) == "ar-engine:vllm"


def test_engine_image_resolves_sglang_pin():
    """B2: `engine: sglang` resolves the digest-pinned local_tag from
    config/engines.yaml (ar-engine:sglang, lmsysorg/sglang:v0.5.19)."""
    from orchestrator import cli

    assert cli._resolve_engine_image("sglang", cli.ROOT) == "ar-engine:sglang"


def test_engine_image_unknown_engine_rejected(tmp_path):
    """B2: an engine without a local_tag pin (or a typo) fails fast at CLI
    parse time — never falls back to a wrong image at GPU time."""
    from orchestrator import cli

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "engines.yaml").write_text(
        "vllm:\n  local_tag: ar-engine:vllm\nbase: nvcr.io/nvidia/pytorch:25.09-py3\n"
    )
    for bad in ("tensorrt", "base"):  # unknown name / pin without local_tag
        with pytest.raises(SystemExit, match="unknown engine"):
            cli._resolve_engine_image(bad, tmp_path)
