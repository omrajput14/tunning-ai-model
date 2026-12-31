import pytest

from app.loader import get_nested, load_db_port


def test_load_configured_port():
    assert load_db_port({"db": {"port": 3306}}) == 3306


def test_missing_or_none_intermediate_returns_default():
    assert get_nested({}, "db.port", default=5432) == 5432
    assert get_nested({"db": None}, "db.port", default=5432) == 5432
    assert load_db_port({}) == 5432


def test_invalid_port_raises():
    with pytest.raises(ValueError):
        load_db_port({"db": {"port": 70000}})
