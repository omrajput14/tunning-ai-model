from app.validator import validate_port


def get_nested(data: dict, dotted_key: str, default=None):
    """Look up a dotted key like 'db.port' in nested dicts, returning default if missing."""
    current = data
    for part in dotted_key.split("."):
        current = current[part]
    return current


def load_db_port(cfg: dict, default: int = 5432) -> int:
    port = get_nested(cfg, "db.port", default=default)
    return validate_port(port)
