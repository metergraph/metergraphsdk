"""Record completed custom-transport inferences through the normal capture path."""
import hashlib
import json
import threading
from collections.abc import Mapping
from datetime import datetime
from weakref import WeakKeyDictionary

from ._capture import _get_runtime
from ._google_interactions import google_interactions

_recorded = WeakKeyDictionary()
_lock = threading.Lock()


def _time(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None and parsed.timestamp() >= 0 else None
    except (ValueError, OverflowError):
        return None


def record_inference_result(*, provider: str, endpoint: str, id: str, request: Mapping,
                            response=None, error=None, started_at=None, completed_at=None) -> bool:
    """Record a supported terminal result in the current route/trace context."""
    runtime = _get_runtime()
    if runtime is None or not all(isinstance(value, str) and value.strip() for value in
                                 (provider, endpoint, id, request.get("model"))):
        return False
    if response is None and not isinstance(error, BaseException):
        return False
    if provider not in {"google", "vertex-ai"} or endpoint != "interactions":
        return False
    decoded = google_interactions(response)
    if decoded is None and error is None:
        return False
    start, end = _time(started_at), _time(completed_at)
    timing = {}
    if start:
        timing["started_at"] = start.isoformat()
        if end and end >= start:
            timing["latency_ms"] = (end - start).total_seconds() * 1000
    key = json.dumps([provider, endpoint, id], separators=(",", ":"), ensure_ascii=False)
    with _lock:
        seen = _recorded.setdefault(runtime, set())
        if key in seen:
            return False
        if len(seen) >= 100_000:
            seen.clear()
        seen.add(key)
    # Redaction and enqueue may invoke user callbacks; never hold our lock here.
    accepted = False
    try:
        call = runtime.call_state(provider, endpoint, request)
        accepted = call.finish(response, error=error, status=decoded[2] if decoded else None,
                               normalized_usage=decoded[0] if decoded else None,
                               served_tier=decoded[1] if decoded else None,
                               response_text=decoded[3] if decoded else None,
                               request_id=f"{provider}-inference-{hashlib.sha256(key.encode()).hexdigest()}", timing=timing)
        return accepted
    finally:
        if not accepted:
            with _lock:
                seen.discard(key)
