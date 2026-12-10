"""Shared accessors for native retrieval usage."""
from collections.abc import Mapping

def get(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def count(value):
    return value if type(value) is int and value >= 0 else None


def search_item_kind(value, api):
    """Recognize native response items, without inferring completion or billing."""
    kind = get(value, 'type')
    if api == 'responses':
        if kind == 'web_search_call':
            return 'call'
        if kind == 'search_results':
            return 'result'
    elif api == 'messages':
        if kind == 'server_tool_use' and get(value, 'name') == 'web_search':
            return 'call'
        if kind == 'web_search_tool_result':
            return 'result'
    elif api == 'interactions':
        if kind == 'google_search_call':
            return 'call'
        if kind == 'google_search_result':
            return 'result'
    return None
