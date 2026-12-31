from parser import parse_csv_line


def test_simple_fields():
    assert parse_csv_line("alice,30,delhi") == ["alice", "30", "delhi"]


def test_quoted_commas():
    line = '"Smith, Jane",30,"New York, NY"'
    assert parse_csv_line(line) == ["Smith, Jane", "30", "New York, NY"]


def test_escaped_double_quotes():
    line = '"He said ""hi""",ok'
    assert parse_csv_line(line) == ['He said "hi"', "ok"]


def test_empty_fields_and_empty_line():
    assert parse_csv_line("a,,c") == ["a", "", "c"]
    assert parse_csv_line("") == []
