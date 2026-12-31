from slugify import slugify


def test_basic_title():
    assert slugify("Hello, World!") == "hello-world"


def test_collapses_separators():
    assert slugify("  Python --- Tips & Tricks  ") == "python-tips-tricks"


def test_keeps_numbers():
    assert slugify("Top 10 Ideas") == "top-10-ideas"
