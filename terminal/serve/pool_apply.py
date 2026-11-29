"""Applying a saved pool: POST /pool/apply (docs/REMOTE_STAGE.md, "Applying a layout").

While the pool changes, the server's `applying` holds WORDS: a new inference request gets 503 with them and
Retry-After: 30 (Service.reserve_inference), nothing starts the engine but the apply, and nothing unloads it.  A
request that was reserved, running or queued before that is answered on the old layout: drain waits for it.
"""
from __future__ import annotations

import time

WORDS = "The pool is changing its layout. Try again in a minute or two."
WAIT_S = 300.0


def drain(svc, wait_s: float = WAIT_S) -> bool:
    """With svc.applying set: every inference request that is reserved, running or queued waited for, at most `wait_s`
    seconds, then svc.fifo taken and nothing checked to run again.  True holding the fifo; False when the time ran out
    (the fifo not held).  It returns at once when nothing is reserved, running or queued."""
    deadline = time.monotonic() + wait_s

    def busy() -> bool:
        return bool(svc.admission_reserved or svc.status.get("busy") or svc.status.get("queued"))

    while True:
        with svc.admission_changed:
            while busy() and time.monotonic() < deadline:
                svc.admission_changed.wait(min(0.5, deadline - time.monotonic()))
        left = deadline - time.monotonic()
        if left <= 0 or not svc.fifo.acquire(timeout=left):
            return False
        with svc.status_lock:
            if not busy():
                return True
        svc.fifo.release()
