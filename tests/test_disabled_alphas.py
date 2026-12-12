import pytest

from vnpy.alpha.alpha_formula import enabled_alpha_records


def test_disabled_drafts_are_excluded_and_enabled_flag_is_removed():
    records = [
        {"name": "draft", "formula": "unsupported(x)", "enabled": False},
        {"name": "active", "formula": "close", "enabled": True},
        {"name": "default", "formula": "open"},
    ]
    assert enabled_alpha_records(records) == [
        {"name": "active", "formula": "close"},
        {"name": "default", "formula": "open"},
    ]


def test_enabled_requires_boolean():
    with pytest.raises(ValueError, match="boolean"):
        enabled_alpha_records([{"name": "draft", "enabled": "false"}])
