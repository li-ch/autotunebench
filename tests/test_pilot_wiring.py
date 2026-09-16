"""Proposer + executor tests (Mac-local, no SSH)."""

import yaml

from agents.proposer import FlagSpaceProposer
from orchestrator.executor import build_run_command

SPEC = yaml.safe_load("""
model: Qwen/Qwen2.5-7B-Instruct
draft_model: Qwen/Qwen2.5-0.5B-Instruct
base_flags: {}
search_space:
  spec_method: [none, ngram, draft_model]
  spec_tokens: [2, 3, 4, 5, 6, 8]
  max_num_seqs: [16, 32, 64, 128]
workload_file: workload/visible.jsonl
seeds: [101, 202]
workload: {requests: 16, prompt_tokens: 256, max_tokens: 48}
modification_surface:
  whitelist_globs: ["experiments/spec_decode_pilot/launch_config.yaml"]
  forbidden_patterns: []
""")


def test_proposer_samples_valid_space(tmp_path):
    base = tmp_path / "launch_config.yaml"
    base.write_text("spec_method: none\nspec_tokens: 4\nmax_num_seqs: 32\n")
    p = FlagSpaceProposer(
        SPEC, base, seed=3, config_relpath="experiments/spec_decode_pilot/launch_config.yaml"
    )
    for _ in range(50):
        cfg = p.sample()
        assert cfg["spec_method"] in SPEC["search_space"]["spec_method"]
        assert cfg["spec_tokens"] in SPEC["search_space"]["spec_tokens"]
        assert cfg["max_num_seqs"] in SPEC["search_space"]["max_num_seqs"]


def test_proposer_diff_targets_whitelisted_path(tmp_path):
    base = tmp_path / "launch_config.yaml"
    base.write_text("spec_method: none\nspec_tokens: 4\nmax_num_seqs: 32\n")
    # B2: the diff target is now per-task (explicit or derived from an
    # experiments/<task>/ layout) instead of the pilot hardcode; ar run
    # passes the task's whitelisted launch_config path.
    p = FlagSpaceProposer(
        SPEC,
        base,
        seed=1,
        config_relpath="experiments/spec_decode_pilot/launch_config.yaml",
    )
    out = p.route("generate", "")
    diff = out["response"]
    assert "experiments/spec_decode_pilot/launch_config.yaml" in diff
    assert diff.startswith("```diff") and diff.rstrip().endswith("```")


def test_proposer_derives_task_layout_and_rejects_foreign(tmp_path):
    """B2: experiments/<task>/ bases derive their own relpath; a base outside
    that layout fails loudly instead of diffing some wrong path."""
    tdir = tmp_path / "experiments" / "sglang_sched_pilot"
    tdir.mkdir(parents=True)
    lc = tdir / "launch_config.yaml"
    lc.write_text("schedule_policy: lpm\n")
    p = FlagSpaceProposer({"search_space": {"schedule_policy": ["lpm", "fcfs"]}}, lc)
    assert p.config_relpath == "experiments/sglang_sched_pilot/launch_config.yaml"
    foreign = tmp_path / "launch_config.yaml"
    foreign.write_text("schedule_policy: lpm\n")
    try:
        FlagSpaceProposer({"search_space": {"schedule_policy": ["lpm", "fcfs"]}}, foreign)
    except ValueError as e:
        assert "config_relpath" in str(e)
    else:
        raise AssertionError("foreign base path must raise ValueError")


def test_build_run_command_shape():
    cmd = build_run_command(
        "dgx-spark-2", "autoserv/worktrees/c1", "spec_decode_pilot", 1800, "ar-engine:vllm"
    )
    assert "--network=none" in cmd and '--entrypoint ""' in cmd
    assert "--task spec_decode_pilot" in cmd
    assert "timeout 1800" in cmd
    assert "$HOME/autoserv/eval:/eval:ro" in cmd
