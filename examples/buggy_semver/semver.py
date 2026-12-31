def compare_versions(a: str, b: str) -> int:
    """Compare two semantic version strings. Returns -1 if a < b, 0 if a == b, 1 if a > b."""
    parts_a = a.split(".")
    parts_b = b.split(".")
    if parts_a < parts_b:
        return -1
    if parts_a > parts_b:
        return 1
    return 0
