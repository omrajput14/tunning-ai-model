from lru import LRUCache


def test_get_refreshes_recency():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # 'a' is now most recently used
    cache.put("c", 3)           # should evict 'b', not 'a'
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_updating_existing_key_at_capacity_does_not_evict():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)  # update existing key; should keep 'b'
    assert cache.get("a") == 10
    assert cache.get("b") == 2
