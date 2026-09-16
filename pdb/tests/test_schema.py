"""Program DB tests (spec §6 acceptance): state-machine write/read-back,
lineage over 1000 synthetic rows <2 s, delete protection by construction."""

import time
from pdb import store
from pdb.ids import uuid7

import pytest

GATES = {
    k: {"status": "pass", "detail": "", "checked_at": "2026-09-11T00:00:00Z"}
    for k in ("G1", "G2", "G3", "G4", "G5")
}


def add(conn, task="t", parent=None, status="proposed", delta="d", asi=None, score_bin=None):
    return store.new_variant(
        conn,
        task_id=task,
        diff="+x",
        semantic_delta=delta,
        metrics={"timing": {"speedup_vs_baseline": 1.1}},
        hw_fingerprint={"hostname": "spark-e0c0", "gpu": "NVIDIA GB10"},
        gate_results=GATES,
        cost_usd=0.01,
        gpu_seconds=10.0,
        llm_queries=1,
        parent_id=parent,
        asi=asi,
        score_bin=score_bin,
        status=status,
    )


def test_full_state_machine_roundtrip(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    v1 = add(conn)
    v2 = add(conn, parent=v1)
    store.transition(conn, v1, "committed")
    store.transition(conn, v2, "quarantined")
    store.transition(conn, v2, "committed")  # human adjudication path
    assert store.lineage(conn, "t", committed_only=True)[0]["id"] == v1


def test_illegal_transitions_rejected(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    v = add(conn)
    store.transition(conn, v, "committed")
    with pytest.raises(ValueError):
        store.transition(conn, v, "rejected")  # committed is terminal
    with pytest.raises(ValueError):
        store.transition(conn, add(conn), "proposed")  # no self/unknown edges
    with pytest.raises(KeyError):
        store.transition(conn, "missing", "rejected")


def test_uuid7_time_ordered():
    ids = [uuid7() for _ in range(100)]
    # uuid7 guarantees a non-decreasing 48-bit unix-ms prefix; ids born in
    # the same millisecond sort randomly after it.
    ms = [i.split("-")[0] for i in ids]
    assert ms == sorted(ms)
    assert len(set(ids)) == 100


def test_lineage_1000_rows_under_2s(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    parent = None
    for i in range(1000):
        parent = add(conn, delta=f"iter {i}", parent=parent)
    t0 = time.monotonic()
    rows = store.lineage(conn, "t")
    assert len(rows) == 1000
    assert time.monotonic() - t0 < 2.0


def test_bottleneck_hist_and_divergence(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    asi_mem = {"bottleneck_class": "memory-bound", "hints": []}
    asi_bad = {
        "bottleneck_class": "occupancy",
        "hints": [{"mechanism": "tile_widening", "adopted": True, "worked": False}] * 3,
    }
    add(conn, task="b", asi=asi_mem, status="proposed")
    add(conn, task="b", asi=asi_bad, status="proposed")
    assert store.bottleneck_hist(conn, "b") == {"memory-bound": 1, "occupancy": 1}
    assert store.hint_failures(conn, min_fails=3) == [{"mechanism": "tile_widening", "fails": 3}]


def test_no_delete_path_exists():
    # delete protection is structural: the store exposes no delete/update
    # helpers other than transition()
    import inspect
    from pdb import store as s

    src = inspect.getsource(s)
    assert "DELETE FROM" not in src
    assert src.count("UPDATE variants") == 1
