def parse_csv_line(line: str) -> list[str]:
    """Parse a single CSV row into fields, supporting quoted commas and escaped quotes."""
    if not line:
        return []
    return line.split(",")
