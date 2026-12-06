"""Terminal Interactions decoding, separate from generic capture mechanics."""
from collections.abc import Mapping


def _valid_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 2**53 - 1


def google_interactions(response):
    if not isinstance(response, Mapping):
        return None
    status = response.get("status")
    if status not in {"completed", "incomplete", "requires_action", "requires_continuation", "failed", "cancelled"}:
        return None
    raw = response.get("usage")
    raw = raw if isinstance(raw, Mapping) else {}
    usage = {}
    for native, normalized in {
        "total_input_tokens": "input_tokens", "total_output_tokens": "output_tokens",
        "total_thought_tokens": "reasoning_tokens", "total_cached_tokens": "cache_read_tokens",
    }.items():
        value = raw.get(native)
        if _valid_count(value):
            usage[normalized] = value
    if "total_cached_tokens" in raw and "cache_read_tokens" not in usage:
        usage.pop("input_tokens", None)
    if "total_thought_tokens" in raw and "reasoning_tokens" not in usage:
        usage.pop("output_tokens", None)
    tool_use = raw.get("total_tool_use_tokens")
    valid_tool_use = _valid_count(tool_use)
    if "total_tool_use_tokens" in raw and not valid_tool_use:
        usage.pop("input_tokens", None)
    tool_use = tool_use if valid_tool_use else 0
    for field, extra in (("input_tokens", tool_use), ("output_tokens", usage.get("reasoning_tokens", 0))):
        if field not in usage:
            continue
        total = usage[field] + extra
        if total <= 2**53 - 1:
            usage[field] = total
        else:
            del usage[field]
    queries = 0
    seen_search_ids = set()
    search_observed = False
    search_unknown = False
    steps = response.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, Mapping) or step.get("type") != "google_search_call":
                continue
            arguments = step.get("arguments")
            values = arguments.get("queries") if isinstance(arguments, Mapping) else None
            if not isinstance(values, list) or not all(isinstance(value, str) and value.strip() for value in values):
                search_unknown = True
                continue
            identity = step.get("id")
            identity = identity if isinstance(identity, str) and identity.strip() else None
            if identity and identity in seen_search_ids:
                continue
            if identity:
                seen_search_ids.add(identity)
            search_observed = True
            queries += sum(bool(value.strip()) for value in values)
    tool_counts = raw.get("grounding_tool_count")
    search_tool_unknown = "grounding_tool_count" in raw and not isinstance(tool_counts, list)
    search_tool_observed = False
    if isinstance(tool_counts, list):
        for item in tool_counts:
            if not isinstance(item, Mapping) or item.get("type") != "google_search":
                continue
            if not _valid_count(item.get("count")):
                search_tool_unknown = True
            elif item["count"] > 0:
                search_tool_observed = True
    if search_unknown or ((search_tool_observed or search_tool_unknown) and queries == 0):
        usage["grounding_queries"] = None
    elif search_observed:
        usage.update(grounding_queries=queries, grounded_prompt=int(bool(queries)))
    text = "".join(part["text"] for step in (steps if isinstance(steps, list) else [])
                   if isinstance(step, Mapping) and step.get("type") == "model_output"
                   for part in (step.get("content") if isinstance(step.get("content"), list) else [])
                   if isinstance(part, Mapping) and part.get("type") == "text" and isinstance(part.get("text"), str))
    tier = response.get("service_tier")
    return usage, tier.strip() or None if isinstance(tier, str) else None, (
        "error" if status in {"failed", "cancelled"} else None if status == "completed" else status
    ), text or None
