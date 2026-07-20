"""Tests for RRC status mapping."""

from awd_texas.status import aggregate_pad_status, status_from_symnum


def test_symnum_mapping_awd_aligned():
    assert status_from_symnum(4) == "active"
    assert status_from_symnum(86) == "active"
    assert status_from_symnum(19) == "inactive"
    assert status_from_symnum(7) == "abandoned"
    assert status_from_symnum(11) == "other"


def test_pad_status_prefers_active():
    assert aggregate_pad_status(["abandoned", "active", "inactive"]) == "active"
    assert aggregate_pad_status(["abandoned", "inactive"]) == "inactive"
    assert aggregate_pad_status(["abandoned", "other"]) == "abandoned"
