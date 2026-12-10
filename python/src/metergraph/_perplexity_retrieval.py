"""Perplexity Sonar and Agent search usage and request defaults."""
from collections.abc import Mapping

from ._retrieval_common import count, get, search_item_kind


def perplexity_retrieval_usage(endpoint: str, request: dict, values: list, items: list | None) -> dict:
    if "responses" not in endpoint:
        return {"retrieval_api": "sonar"}
    searches = None
    for body in values:
        value = count(get(get(get(get(body, "usage"), "tool_calls_details"), "search_web"), "invocation"))
        if value is not None:
            searches = value
    if searches is None and items is not None:
        searches = sum(search_item_kind(item, "responses") == "result" for item in items)
    extra = request.get("extra_body")
    request = {**request, **extra} if isinstance(extra, Mapping) else request
    tools = request.get("tools")
    # Active effort bundles use fast search; pinned versions and profiles are not inferred.
    effort = request.get("effort")
    active_fast = isinstance(effort, str) and effort.removesuffix("@latest") in {"fast", "low", "medium", "high", "xhigh"}
    default_type = None if "profile" in request else "fast" if active_fast else "web" if "effort" not in request else None
    types = [get(tool, "search_type", default_type) for tool in tools if get(tool, "type") == "web_search"] if isinstance(tools, list) else []
    if "tools" not in request and default_type == "fast":
        types = ["fast"]
    search_type = types[0] if types and all(value == types[0] for value in types) and types[0] in {"web", "fast"} else None
    return {"retrieval_api": "agent", **({"web_search_calls": searches} if searches is not None else {}), **({"search_type": search_type} if search_type else {})}


def perplexity_attribution(endpoint: str, request: dict, response, chunks=None) -> dict:
    """Preset/profile requests can omit model; native responses name what served them."""
    if 'responses' not in endpoint:
        return {}
    extra = request.get('extra_body')
    request = {**request, **extra} if isinstance(extra, Mapping) else request

    def text(value):
        return isinstance(value, str) and bool(value.strip()) and len(value) <= 256

    model = request.get('model')
    missing_model = model is None or isinstance(model, str) and not model.strip()
    served_effort = None
    for body in [value for chunk in chunks or [] for value in (get(chunk, 'response'), chunk)] + [response]:
        if missing_model and text(get(body, 'model')):
            model = get(body, 'model')
        if text(get(body, 'effort')):
            served_effort = get(body, 'effort')
    return {
        **({'model': model} if text(model) else {}),
        **({'requested_effort': request['effort']} if text(request.get('effort')) else {}),
        **({'served_effort': served_effort} if text(served_effort) else {}),
    }
