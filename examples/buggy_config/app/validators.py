def validate_port(port) -> int:
    """Validate that port is an integer between 1 and 65535."""
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"invalid port: {port}")
    return port
