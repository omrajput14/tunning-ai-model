from collections import defaultdict


class SlidingWindowLimiter:
    """Allow at most `limit` requests per client within `window_seconds`."""

    def __init__(self, limit: int, window_seconds: float, clock):
        self.limit = limit
        self.window_seconds = window_seconds
        self.clock = clock
        self._hits: dict[str, list[float]] = defaultdict(list)

    def allow(self, client_id: str) -> bool:
        now = self.clock.time()
        hits = [ts for ts in self._hits[client_id] if now - ts <= self.window_seconds]
        hits.append(now)
        self._hits[client_id] = hits
        return len(hits) <= self.limit
