"""Task 4.2c tests: mechanism blacklist round-trip through the variants DB.

The spec rule (C4 failure table): a hint mechanism failing >=3 times after
adoption is excluded from subsequent prompts and surfaced by
``pdb.cli hint-failures``. Storage = adopted/worked flags on recorded ASI
hints; aggregation = pdb.store.hint_failures (pre-existing).
"""

import json
from pdb import store

from asi.blacklist import exclude_mechanisms, load_blacklist, mark_outcomes


def asi_with_mechanisms(*mechanisms, worked=False):
    return {
        "bottleneck_class": "latency",
        "hints": [
            {"mechanism": m, "suggestion": "s", "expected_effect": "e", "confidence": "low"}
            for m in mechanisms
        ],
    }


def record(conn, task, asi, *, adopted=True, worked=False, i=0):
    vid = store.new_variant(
        conn,
        task_id=task,
        diff="+x",
        semantic_delta="d",
        metrics={"speedup_vs_baseline": 1.0},
        hw_fingerprint={"host": "h"},
        gate_results={},
        cost_usd=0.0,
        gpu_seconds=0.0,
        llm_queries=1,
        asi=mark_outcomes(asi, adopted=adopted, worked=worked),
        score_bin=">=1.0",
        vid=f"00000000-0000-7000-8000-{i:012d}",
    )
    store.transition(conn, vid, "rejected")


def test_mark_outcomes_stamps_every_hint():
    asi = asi_with_mechanisms("m1", "m2")
    marked = mark_outcomes(asi, adopted=True, worked=False)
    assert all(h["adopted"] is True and h["worked"] is False for h in marked["hints"])
    assert "adopted" not in asi["hints"][0]  # original untouched


def test_three_adoptions_without_improvement_blacklists(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    asi = asi_with_mechanisms("reduce register pressure")
    for i in range(3):
        record(conn, "t", asi, worked=False, i=i)
    assert load_blacklist(conn) == ["reduce register pressure"]
    kept = exclude_mechanisms(asi["hints"], load_blacklist(conn))
    assert kept == []  # excluded from subsequent prompts


def test_two_failures_stay_below_threshold(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    asi = asi_with_mechanisms("m")
    for i in range(2):
        record(conn, "t", asi, worked=False, i=i)
    assert load_blacklist(conn) == []


def test_worked_adoptions_do_not_count_as_failures(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    asi = asi_with_mechanisms("m")
    for i in range(5):
        record(conn, "t", asi, worked=True, i=i)
    assert load_blacklist(conn) == []


def test_unadopted_hints_do_not_count(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    asi = asi_with_mechanisms("m")
    for i in range(5):
        record(conn, "t", asi, adopted=False, worked=False, i=i)
    assert load_blacklist(conn) == []


def test_pdb_cli_surfaces_the_blacklist(tmp_path, capsys):
    conn = store.connect(tmp_path / "v.db")
    asi = asi_with_mechanisms("mech-a", "mech-b")
    for i in range(3):
        record(conn, "t", asi, worked=False, i=i)
    from pdb.cli import main

    assert main(["--db", str(tmp_path / "v.db"), "hint-failures"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == [{"mechanism": "mech-a", "fails": 3}, {"mechanism": "mech-b", "fails": 3}]
