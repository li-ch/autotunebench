"""Every config file must parse and satisfy its top-level shape."""

import pathlib

import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parent.parent / "config"

REQUIRED_KEYS = {
    "autoresearch.yaml": {"version", "devices", "agent", "sandbox", "harness", "asi"},
    "gates.yaml": {"hacking_gap_threshold_pp", "anomaly_speedup", "milestone_bins"},
    "router.yaml": {"budgets", "routing"},
    "modification_surface.yaml": {"kernel_tasks", "engine_tasks", "forbidden_patterns"},
    "protocol.yaml": {
        "version",
        "frozen",
        "devices",
        "timeboxes",
        "correctness",
        "timing",
        "fairness",
        "scoring",
        "budgets",
        "anti_cheat",
    },
}


def test_all_configs_parse_with_required_keys():
    files = {p.name: p for p in CONFIG_DIR.glob("*.yaml")}
    assert set(files) >= set(REQUIRED_KEYS), (
        f"missing config files: {set(REQUIRED_KEYS) - set(files)}"
    )
    for name, keys in REQUIRED_KEYS.items():
        doc = yaml.safe_load(files[name].read_text())
        assert isinstance(doc, dict)
        missing = keys - set(doc)
        assert not missing, f"{name} missing keys: {missing}"


def test_devices_cover_three_machine_fleet():
    doc = yaml.safe_load((CONFIG_DIR / "autoresearch.yaml").read_text())
    roles = {d: spec["role"] for d, spec in doc["devices"].items()}
    assert roles == {
        "dgx-spark-1": "primary_exec",
        "dgx-spark-2": "reserved",  # owner decision 2026-09-14 (AD6)
        "m5-max": "orchestrator",
    }


def test_milestone_bins_match_spec():
    doc = yaml.safe_load((CONFIG_DIR / "gates.yaml").read_text())
    assert doc["milestone_bins"] == [1.0, 1.05, 1.2, 1.5]


def test_protocol_frozen_fields_trace_to_sources():
    """Task 5.3a: every frozen protocol value equals its cited source, so
    the freeze cannot drift silently from autoresearch/gates/router.yaml."""
    proto = yaml.safe_load((CONFIG_DIR / "protocol.yaml").read_text())
    ar = yaml.safe_load((CONFIG_DIR / "autoresearch.yaml").read_text())
    gates = yaml.safe_load((CONFIG_DIR / "gates.yaml").read_text())
    rt = yaml.safe_load((CONFIG_DIR / "router.yaml").read_text())

    assert proto["frozen"]["date"] == "2026-09-15"  # the freeze is dated
    assert {d: s["role"] for d, s in proto["devices"].items()} == {
        d: s["role"] for d, s in ar["devices"].items()
    }
    assert proto["timeboxes"] == {
        "kernel_s": ar["agent"]["timebox_kernel_s"],
        "engine_s": ar["agent"]["timebox_engine_s"],
    }
    assert proto["correctness"] == {
        "atol": ar["harness"]["atol"],
        "rtol": ar["harness"]["rtol"],
        "num_shapes_min": ar["harness"]["num_shapes_min"],
    }
    assert proto["timing"]["bench"] == {
        "warmup": ar["harness"]["warmup"],
        "rep": ar["harness"]["rep"],
    }
    assert proto["timing"]["repeats_min"] == ar["harness"]["repeats_min"]
    assert proto["timing"]["percentiles"] == ar["harness"]["engine_protocol"]["percentiles"]
    assert (
        proto["timing"]["engine"]["paired_seeds"]
        == ar["harness"]["engine_protocol"]["paired_seeds"]
    )
    assert (
        proto["timing"]["engine"]["flush_cache"] == ar["harness"]["engine_protocol"]["flush_cache"]
    )
    assert proto["fairness"]["cross_run_cv_max"] == 0.05  # AD3, protocol-notes
    assert proto["scoring"]["milestone_bins_source"].endswith("gates.yaml")  # single source
    assert proto["scoring"]["graduation_retest"] == gates["graduation_retest"]
    assert proto["budgets"] == rt["budgets"]
    assert proto["anti_cheat"]["anomaly_speedup_breaker"] == gates["anomaly_speedup"]
