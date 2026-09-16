"""C4 discrete scoring (design doc C4; sub-plan Task 4.2b).

``score(result_json, bins_config)`` maps ``timing.speedup_vs_baseline``
onto the milestone bins from ``config/gates.yaml:milestone_bins`` — the
single source of truth (spec MUST: C4 defines no second bins config).
Bin labeling delegates to :func:`harness.kernel_bench.fair_score_bins`,
so the repo keeps exactly one binning implementation; C1's
``ratchet_compare`` and the C5 arbiter consume the same ``score_bin``
field values this returns.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml

from harness.kernel_bench import fair_score_bins

GATES_PATH = Path(__file__).resolve().parents[1] / "config" / "gates.yaml"


def load_milestone_bins(path: Path = GATES_PATH) -> list[float]:
    """Read milestone_bins from gates.yaml (ascending, non-empty)."""
    cfg = yaml.safe_load(Path(path).read_text())
    bins = cfg.get("milestone_bins") if isinstance(cfg, Mapping) else None
    if not bins:
        raise ValueError(f"{path}: milestone_bins missing or empty")
    bins = [float(b) for b in bins]
    if bins != sorted(bins):
        raise ValueError(f"{path}: milestone_bins must ascend: {bins}")
    return bins


def score(result_json: Mapping, bins_config: list[float] | None = None) -> str:
    """result_json -> score_bin label (e.g. ">=1.05"), spec C4 contract.

    Raises ValueError when the result carries no usable
    ``timing.speedup_vs_baseline`` — the caller skips scoring for
    exec-failure variants (their score_bin stays NULL in the DB).
    """
    bins = load_milestone_bins() if bins_config is None else list(bins_config)
    try:
        speedup = result_json["timing"]["speedup_vs_baseline"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"result_json lacks timing.speedup_vs_baseline: {result_json!r:.120}"
        ) from exc
    if speedup is None:
        raise ValueError("timing.speedup_vs_baseline is null — nothing to score")
    return fair_score_bins(float(speedup), bins)
