from devpilot.llm import parse_fallback_tool_calls

ALLOWED = {"list_files", "read_file", "replace_in_file", "run_tests"}


def test_parses_fenced_json_tool_call():
    raw = '```json\n{\n  "name": "list_files",\n  "arguments": {}\n}\n```'
    content, calls = parse_fallback_tool_calls(raw, ALLOWED)
    assert content == ""
    assert len(calls) == 1
    assert calls[0].name == "list_files"
    assert calls[0].arguments == {}


def test_parses_multiple_xml_tool_calls_and_keeps_prose():
    raw = (
        "Let me inspect the files.\n"
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "stats.py"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "run_tests", "arguments": {}}\n</tool_call>'
    )
    content, calls = parse_fallback_tool_calls(raw, ALLOWED)
    assert content == "Let me inspect the files."
    assert [(c.name, c.arguments) for c in calls] == [
        ("read_file", {"path": "stats.py"}),
        ("run_tests", {}),
    ]


def test_parses_raw_json_object():
    raw = '{"name": "read_file", "arguments": {"path": "a.py", "start_line": 1}}'
    content, calls = parse_fallback_tool_calls(raw, ALLOWED)
    assert content == ""
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "a.py", "start_line": 1}


def test_ignores_unknown_tools_and_plain_json():
    raw = '```json\n{"name": "delete_everything", "arguments": {}}\n```'
    content, calls = parse_fallback_tool_calls(raw, ALLOWED)
    assert content == raw
    assert calls == []

    plain = '```json\n{"status": "ok"}\n```'
    content2, calls2 = parse_fallback_tool_calls(plain, ALLOWED)
    assert content2 == plain
    assert calls2 == []


def test_unique_fallback_ids_and_chat_marker_prefix():
    raw = '<|im_start|>\n{"name": "replace_in_file", "arguments": {"path": "slugify.py", "old": "a", "new": "b"}}\n```'
    content1, calls1 = parse_fallback_tool_calls(raw, ALLOWED)
    content2, calls2 = parse_fallback_tool_calls(raw, ALLOWED)
    assert content1 == ""
    assert len(calls1) == 1
    assert calls1[0].name == "replace_in_file"
    assert calls1[0].arguments == {"path": "slugify.py", "old": "a", "new": "b"}
    assert calls1[0].id != calls2[0].id
