// Shared accessors for native retrieval usage.
export function get(value: unknown, key: string): any {
  return value && typeof value === 'object' ? (value as Record<string, unknown>)[key] : undefined;
}
export function count(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}


/** Recognize native response items, without inferring completion or billing. */
export function searchItemKind(value: unknown, api: 'responses' | 'messages' | 'interactions'): 'call' | 'result' | undefined {
  const kind = get(value, 'type');
  if (api === 'responses') {
    if (kind === 'web_search_call') return 'call';
    if (kind === 'search_results') return 'result';
  } else if (api === 'messages') {
    if (kind === 'server_tool_use' && get(value, 'name') === 'web_search') return 'call';
    if (kind === 'web_search_tool_result') return 'result';
  } else if (api === 'interactions') {
    if (kind === 'google_search_call') return 'call';
    if (kind === 'google_search_result') return 'result';
  }
  return undefined;
}
