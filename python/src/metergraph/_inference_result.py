"""Record completed custom-transport inferences through the normal capture path."""
import hashlib
import json
import threading
from collections.abc import Mapping
from datetime import datetime

from ._capture import _get_runtime
from ._google_interactions import google_interactions

_seen: set[str] = set()
_lock = threading.Lock()
_USAGE = {"input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens", "cache_write_tokens", "web_search_calls", "grounding_queries", "grounded_prompt"}


def _time(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None and parsed.timestamp() >= 0 else None
    except (ValueError, OverflowError):
        return None


def record_inference_result(*, provider: str, endpoint: str, id: str, request: Mapping,
                            response=None, error=None, started_at=None, completed_at=None,
                            usage=None, service_tier=None) -> bool:
    """Usage/tier overrides require verified billing semantics; arbitrary row or context
    overrides are not supported. Identity is deduplicated only after enqueue accepts it.
    """
    runtime = _get_runtime()
    if runtime is None or not all(isinstance(value, str) and value.strip() for value in
                                 (provider, endpoint, id, request.get("model"))):
        return False
    if response is None and not isinstance(error, BaseException):
        return False
    if service_tier is not None and (not isinstance(service_tier, str) or not service_tier.strip()):
        return False
    decoded = google_interactions(response) if provider in {"google", "vertex-ai"} and endpoint == "interactions" else None
    if provider in {"google", "vertex-ai"} and endpoint == "interactions" and decoded is None and error is None:
        return False
    normalized = dict(decoded[0]) if decoded else {}
    for key, value in (usage or {}).items():
        if key not in _USAGE or not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 2**53 - 1:
            return False
        if decoded is None:
            normalized[key] = value
    start, end = _time(started_at), _time(completed_at)
    timing = {}
    if start:
        timing["started_at"] = start.isoformat()
        if end and end >= start:
            timing["latency_ms"] = (end - start).total_seconds() * 1000
    key = json.dumps([provider, endpoint, id], separators=(",", ":"), ensure_ascii=False)
    with _lock:
        if key in _seen:
            return False
        call = runtime.call_state(provider, endpoint, request)
        accepted = call.finish(response, error=error, status=decoded[2] if decoded else None,
                               normalized_usage=normalized, served_tier=decoded[1] if decoded else service_tier,
                               request_id=f"{provider}-inference-{hashlib.sha256(key.encode()).hexdigest()}", timing=timing)
        if not accepted:
            return False
        if len(_seen) >= 100_000:
            _seen.clear()
        _seen.add(key)
        return True
