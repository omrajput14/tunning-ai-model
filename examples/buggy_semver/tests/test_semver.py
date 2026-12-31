from semver import compare_versions


def test_numeric_comparison():
    assert compare_versions("1.10.0", "1.2.0") == 1
    assert compare_versions("1.2.0", "1.10.0") == -1
    assert compare_versions("2.0.0", "2.0.0") == 0


def test_optional_v_prefix():
    assert compare_versions("v1.2.3", "1.2.3") == 0
    assert compare_versions("V2.1.0", "v2.0.9") == 1


def test_trailing_zero_padding():
    assert compare_versions("1.2", "1.2.0") == 0
    assert compare_versions("1.2.1", "1.2") == 1
