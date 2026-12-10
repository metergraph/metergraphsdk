// Perplexity Sonar and Agent search usage and request defaults.
import { count, get, searchItemKind } from './retrieval-common.js';

export function perplexityRetrievalUsage(endpoint: string, request: Record<string, unknown>, values: unknown[], items: unknown[] | undefined): Record<string, unknown> {
  if (!endpoint.includes('responses')) return {retrieval_api: 'sonar'};
  let searches: number | undefined;
  for (const body of values) {
    const usage = get(get(get(get(body, 'usage'), 'tool_calls_details'), 'search_web'), 'invocation');
    searches = count(usage) ?? searches;
  }
  searches ??= items?.filter(item => searchItemKind(item, 'responses') === 'result').length;
  const extra = request.extra_body;
  if (extra && typeof extra === 'object' && !Array.isArray(extra)) request = {...request, ...extra};
  const tools = Array.isArray(request.tools) ? request.tools : [];
  // Active effort bundles use fast search; pinned versions and profiles are not inferred.
  const activeFast = typeof request.effort === 'string' && ['fast','low','medium','high','xhigh'].some(level => request.effort === level || request.effort === `${level}@latest`);
  const defaultType = 'profile' in request ? undefined : activeFast ? 'fast' : !('effort' in request) ? 'web' : undefined;
  const types = request.tools === undefined && defaultType === 'fast' ? ['fast'] : tools.filter(tool => get(tool, 'type') === 'web_search')
    .map(tool => get(tool, 'search_type') === undefined ? defaultType : get(tool, 'search_type'));
  const searchType = types.length && types.every(type => type === types[0]) && ['web', 'fast'].includes(types[0]) ? types[0] : undefined;
  return {retrieval_api: 'agent', ...(searches !== undefined ? {web_search_calls: searches} : {}), ...(searchType ? {search_type: searchType} : {})};
}

// Preset/profile requests can omit model; the native response names what served them.
export function perplexityAttribution(endpoint: string, request: Record<string, unknown>, response: unknown, chunks: unknown[] = []): Record<string, unknown> {
  if (!endpoint.includes('responses')) return {};
  const extra = request.extra_body;
  if (extra && typeof extra === 'object' && !Array.isArray(extra)) request = {...request, ...extra};
  const text = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0 && value.length <= 256;
  const missingModel = request.model == null || typeof request.model === 'string' && !request.model.trim();
  let model = request.model;
  let servedEffort: unknown;
  for (const body of [...chunks.flatMap(chunk => [get(chunk, 'response'), chunk]), response]) {
    if (missingModel && text(get(body, 'model'))) model = get(body, 'model');
    if (text(get(body, 'effort'))) servedEffort = get(body, 'effort');
  }
  return {
    ...(text(model) ? {model} : {}),
    ...(text(request.effort) ? {requested_effort: request.effort} : {}),
    ...(text(servedEffort) ? {served_effort: servedEffort} : {}),
  };
}
