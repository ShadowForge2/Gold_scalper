import threading
from typing import Dict

AUTH_FAILURE_LIMIT = 3
_lock = threading.Lock()
_failures: Dict[str, int] = {}


def _norm(identifier: str) -> str:
    return (identifier or "").strip().lower()


def get_auth_failure_state(identifier: str) -> Dict:
    ident = _norm(identifier)
    if not ident:
        return {"identifier": "", "failures": 0, "dropped": False}
    with _lock:
        failures = int(_failures.get(ident, 0))
    return {
        "identifier": ident,
        "failures": failures,
        "dropped": failures >= AUTH_FAILURE_LIMIT,
    }


def is_auth_dropped(identifier: str) -> bool:
    return bool(get_auth_failure_state(identifier).get("dropped"))


def record_auth_failure(identifier: str) -> Dict:
    ident = _norm(identifier)
    if not ident:
        return {"identifier": "", "failures": 0, "dropped": False}
    with _lock:
        failures = int(_failures.get(ident, 0)) + 1
        _failures[ident] = failures
    return {
        "identifier": ident,
        "failures": failures,
        "dropped": failures >= AUTH_FAILURE_LIMIT,
    }


def clear_auth_failures(identifier: str) -> None:
    ident = _norm(identifier)
    if not ident:
        return
    with _lock:
        _failures.pop(ident, None)
