"""External funding detection (deposits / withdrawals).

Billing and performance both need to tell *trading* profit apart from money the
customer moved in or out of the account.  A deposit must never be charged the
15% performance fee, and a withdrawal must not turn into a fake loss (which
would wipe a real fee).  The source of truth is Capital.com's own transaction
history, read through a short-lived client.

``net_deposits`` returns ``None`` (not ``0.0``) when the history could not be
read, so callers can fall back to a previously stored value instead of silently
counting a deposit as profit.
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

from app import identity

# Cache successful reads only. Keyed by customer + exact window so a period
# rollover (new ``from_dt``) is never served a stale total.
_CACHE: Dict[str, Tuple[float, float]] = {}
_TTL = 300.0


def _key(identifier: str, from_dt: datetime, to_dt: datetime) -> str:
    return f"{identifier}|{from_dt.isoformat()}|{to_dt.date().isoformat()}"


async def net_deposits(
    identifier: str, from_dt: datetime, to_dt: datetime
) -> Optional[float]:
    """Net deposit/withdrawal total over ``[from_dt, to_dt]``.

    ``None`` on failure (no credentials, broker error) — callers must treat that
    as "unknown", not as zero.
    """
    key = _key(identifier, from_dt, to_dt)
    now_ts = time.time()
    cached = _CACHE.get(key)
    if cached and now_ts - cached[1] < _TTL:
        return cached[0]

    row = await identity.get_account_row(identifier)
    if not row:
        return None

    def _fetch() -> Optional[float]:
        try:
            from app.capital_client import CapitalClient
        except Exception:
            return None
        client = CapitalClient()
        client._timeout = 10
        try:
            ok = client.initialize(
                api_key=row.get("api_key"),
                identifier=row.get("identifier"),
                password=row.get("password"),
                demo=bool(row.get("demo", True)),
            )
            if not ok:
                return None
            return client.get_net_deposits(from_dt, to_dt)
        except Exception:
            return None
        finally:
            try:
                client.shutdown()
            except Exception:
                pass

    try:
        value = await asyncio.to_thread(_fetch)
    except Exception:
        value = None

    if value is not None:
        _CACHE[key] = (float(value), now_ts)
    return value


def invalidate(identifier: Optional[str] = None) -> None:
    if identifier is None:
        _CACHE.clear()
        return
    prefix = f"{identifier}|"
    for k in [k for k in _CACHE if k.startswith(prefix)]:
        _CACHE.pop(k, None)
