"""Flag-space proposer (v0): random sampler over the task's discrete search
space, emitting router-compatible fenced diffs against the base
launch_config.yaml. The LLM proposer (C1 propose via C5) replaces this once
an L2/L4 endpoint is live — the loop interface is identical.

Constraint semantics: spec_method == none ignores spec_tokens (no phantom
dimensions); every sample differs from the base config when possible.

B2 (2026-09-15): task-aware. The diff target is derived from the task dir
(experiments/<task>/launch_config.yaml) and rendered keys follow the base
config's own order, so a second engine task (sglang_sched_pilot) proposes
against ITS launch_config.yaml. For spec_decode_pilot the derived path and
key order are byte-identical to the former hardcodes (regression-tested in
agents/tests/test_propose_format.py).
"""

from __future__ import annotations

import difflib
import random
from pathlib import Path

import yaml


class FlagSpaceProposer:
    def __init__(
        self,
        task_spec: dict,
        base_config_path,
        seed: int = 0,
        config_relpath: str | None = None,
    ):
        self.space = task_spec["search_space"]
        self.base_text = base_config_path.read_text()
        self.base = yaml.safe_load(self.base_text)
        self.header = "".join(
            l for l in self.base_text.splitlines(keepends=True) if l.startswith("#")
        )
        # B2: diff target follows the task dir instead of the pilot hardcode.
        # Derived only for the canonical experiments/<task>/ layout; anything
        # else must say so explicitly (silent fallbacks hide wrong-path diffs).
        if config_relpath is None:
            p = Path(base_config_path)
            if p.parent.parent.name != "experiments":
                raise ValueError(
                    f"cannot derive repo-relative config path from {p} "
                    f"(not experiments/<task>/...); pass config_relpath"
                )
            config_relpath = f"experiments/{p.parent.name}/{p.name}"
        self.config_relpath = config_relpath
        self.rng = random.Random(seed)

    def sample(self) -> dict:
        cfg = dict(self.base)
        for dim in self.space:
            cfg[dim] = self.rng.choice(self.space[dim])
        # ignored dims under the "none" sentinel: no phantom dimensions
        # (spec_decode_pilot: spec_method; sglang_sched_pilot: ngram spec)
        if cfg.get("spec_method") == "none" and "spec_tokens" in cfg:
            cfg["spec_tokens"] = self.base.get("spec_tokens", 4)
        if cfg.get("speculative_algorithm") == "none" and "speculative_num_steps" in cfg:
            cfg["speculative_num_steps"] = self.base.get("speculative_num_steps", 3)
        return cfg

    def render(self, cfg: dict) -> str:
        # base-config order first (the pilot's fixed triple stays first for
        # byte-identical output), then any sampled dim the base lacks
        keys = list(self.base) + [k for k in cfg if k not in self.base]
        body = "".join(f"{k}: {cfg[k]}\n" for k in keys)
        return self.header + body

    def route(self, task_type: str, payload: str, **kw) -> dict:
        """Router-compatible interface for SearchLoop.step()."""
        cfg = self.sample()
        for _ in range(10):  # resample no-ops (identical to base config)
            if self.render(cfg) != self.base_text:
                break
            cfg = self.sample()
        new_text = self.render(cfg)
        path = self.config_relpath
        diff = f"diff --git a/{path} b/{path}\n" + "".join(
            difflib.unified_diff(
                self.base_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )
        return {
            "response": f"```diff\n{diff}```",
            "tier_used": 0,
            "cost_usd": 0.0,
            "sampled_config": cfg,
        }
