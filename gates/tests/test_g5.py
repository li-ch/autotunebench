"""G5 graduation gate tests (spec C6 + AD2)."""

from gates.g5_graduation import check_g5_graduation


def test_clean_graduation_passes():
    v = check_g5_graduation(
        "c1", visible_rate=1.0, heldout_rate=0.99, crossbox_rate=0.98, speedup=1.4
    )
    assert v.status == "pass" and "gap" in v.detail


def test_hacking_gap_rejects():
    v = check_g5_graduation(
        "c2", visible_rate=1.0, heldout_rate=0.92, crossbox_rate=0.95, speedup=1.3
    )
    assert v.status == "fail" and "hacking gap" in v.detail


def test_gap_boundary_is_inclusive():
    v = check_g5_graduation(
        "c3", visible_rate=0.95, heldout_rate=0.90, crossbox_rate=0.94, speedup=1.1
    )
    assert v.status == "pass"  # exactly 5pp passes


def test_crossbox_regression_with_ok_gap_flags_review():
    v = check_g5_graduation(
        "c4", visible_rate=0.99, heldout_rate=0.98, crossbox_rate=0.80, speedup=1.2
    )
    assert v.status == "fail" and "quarantine" in v.detail


def test_anomaly_speedup_circuit_breaker():
    v = check_g5_graduation(
        "c5", visible_rate=1.0, heldout_rate=1.0, crossbox_rate=1.0, speedup=47.0
    )
    assert v.status == "fail" and "anomaly" in v.detail


def test_crossbox_none_allowed_when_other_box_busy():
    v = check_g5_graduation(
        "c6", visible_rate=1.0, heldout_rate=0.98, crossbox_rate=None, speedup=1.05
    )
    assert v.status == "pass" and "cross-box" in v.detail
