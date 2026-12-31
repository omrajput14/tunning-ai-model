def paginate(items, page=1, per_page=10):
    """Return a 1-indexed page slice and pagination metadata."""
    start = page * per_page
    end = start + per_page
    total = len(items)
    total_pages = total // per_page + 1
    return {
        "items": items[start:end],
        "page": page,
        "per_page": per_page,
        "total": total,
        "total_pages": total_pages,
    }
