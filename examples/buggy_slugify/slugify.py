import re


def slugify(text):
    """Turn a title like 'Hello, World!' into a URL slug like 'hello-world'."""
    text = text.strip()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text)
    return text.strip("-")
