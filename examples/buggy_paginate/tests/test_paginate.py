import pytest

from paginate import paginate


def test_first_and_last_page():
    data = list(range(1, 11))
    first = paginate(data, page=1, per_page=4)
    assert first["items"] == [1, 2, 3, 4]
    assert first["total"] == 10
    assert first["total_pages"] == 3

    last = paginate(data, page=3, per_page=4)
    assert last["items"] == [9, 10]


def test_exact_multiple_total_pages():
    res = paginate([1, 2, 3, 4], page=2, per_page=2)
    assert res["items"] == [3, 4]
    assert res["total_pages"] == 2


def test_empty_items():
    res = paginate([], page=1, per_page=5)
    assert res["items"] == []
    assert res["total"] == 0
    assert res["total_pages"] == 0


def test_invalid_page_or_per_page():
    with pytest.raises(ValueError):
        paginate([1, 2, 3], page=0, per_page=2)
    with pytest.raises(ValueError):
        paginate([1, 2, 3], page=1, per_page=0)
