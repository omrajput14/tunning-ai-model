from clock import FakeClock
from limiter import SlidingWindowLimiter


def test_allows_up_to_limit_and_resets_after_window():
    clock = FakeClock(0.0)
    limiter = SlidingWindowLimiter(limit=2, window_seconds=10.0, clock=clock)

    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is False

    # Exactly at window boundary (now - ts == 10.0), old hits have expired.
    clock.advance(10.0)
    assert limiter.allow("u1") is True


def test_rejected_requests_do_not_extend_lockout():
    clock = FakeClock(0.0)
    limiter = SlidingWindowLimiter(limit=2, window_seconds=10.0, clock=clock)

    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is True

    # Rejected calls at t=5 and t=9 should not count toward the window.
    clock.advance(5.0)
    assert limiter.allow("u1") is False
    clock.advance(4.0)
    assert limiter.allow("u1") is False

    # At t=10 the original two hits have expired, so the client should be allowed again.
    clock.advance(1.0)
    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is True
