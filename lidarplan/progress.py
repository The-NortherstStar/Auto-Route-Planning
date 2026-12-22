"""Cancelling a running plan. The planner's inner loops call check(); a caller that wants to
be able to stop a plan runs it inside cancel_scope(is_cancelled). The scope belongs to the
thread that opened it, so plans on different threads do not stop each other."""
import threading
from contextlib import contextmanager

_local = threading.local()


class Cancelled(Exception):
    """The plan was stopped on request."""


@contextmanager
def cancel_scope(is_cancelled):
    """Inside, check() raises once is_cancelled() is true. None keeps the scope around it."""
    before = getattr(_local, "fn", None)
    _local.fn = is_cancelled or before
    try:
        yield
    finally:
        _local.fn = before


def check():
    """Raise Cancelled if the running plan was asked to stop."""
    fn = getattr(_local, "fn", None)
    if fn is not None and fn():
        raise Cancelled("Planning cancelled")
