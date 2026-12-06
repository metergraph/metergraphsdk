function validCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

/** Decode terminal Interactions results, never submission/poll acknowledgements. */
export function googleInteractions(response: unknown): {
  usage: Record<string, number | null>; tier?: string; status?: string; text?: string;
} | undefined {
  if (!response || typeof response !== "object") return undefined;
  const body = response as Record<string, unknown>;
  const status = body.status;
  if (!["completed", "incomplete", "requires_action", "requires_continuation", "failed", "cancelled"].includes(String(status))) return undefined;
  const raw = body.usage && typeof body.usage === "object" ? body.usage as Record<string, unknown> : {};
  const usage: Record<string, number | null> = {};
  for (const [native, normalized] of Object.entries({ total_input_tokens: "input_tokens", total_output_tokens: "output_tokens", total_thought_tokens: "reasoning_tokens", total_cached_tokens: "cache_read_tokens" })) {
    const value = raw[native];
    if (validCount(value)) usage[normalized] = value;
  }
  if (Object.hasOwn(raw, "total_cached_tokens") && usage.cache_read_tokens === undefined) delete usage.input_tokens;
  if (Object.hasOwn(raw, "total_thought_tokens") && usage.reasoning_tokens === undefined) delete usage.output_tokens;
  const toolUse = raw.total_tool_use_tokens;
  const validToolUse = validCount(toolUse);
  if (toolUse !== undefined && !validToolUse) delete usage.input_tokens;
  for (const [field, extra] of [
    ["input_tokens", validToolUse ? toolUse : 0],
    ["output_tokens", usage.reasoning_tokens ?? 0],
  ] as const) {
    const base = usage[field];
    if (typeof base !== "number") continue;
    const total = base + extra;
    if (Number.isSafeInteger(total)) usage[field] = total;
    else delete usage[field];
  }
  let queries = 0;
  const seenSearchIds = new Set<string>();
  let searchObserved = false;
  let searchUnknown = false;
  if (Array.isArray(body.steps)) for (const step of body.steps) {
    if (!step || typeof step !== "object" || step.type !== "google_search_call") continue;
    const values = step.arguments?.queries;
    if (!Array.isArray(values) || !values.every((value: unknown) => typeof value === "string" && value.trim())) { searchUnknown = true; continue; }
    const id = typeof step.id === "string" && step.id.trim() ? step.id : undefined;
    if (id && seenSearchIds.has(id)) continue;
    if (id) seenSearchIds.add(id);
    searchObserved = true;
    queries += values.filter((query: string) => query.trim()).length;
  }
  const toolCounts = raw.grounding_tool_count;
  let searchToolUnknown = Object.hasOwn(raw, "grounding_tool_count") && !Array.isArray(toolCounts);
  let searchToolObserved = false;
  if (Array.isArray(toolCounts)) for (const item of toolCounts) {
    if (!item || item.type !== "google_search") continue;
    if (!validCount(item.count)) searchToolUnknown = true;
    else if (item.count > 0) searchToolObserved = true;
  }
  if (searchUnknown || ((searchToolObserved || searchToolUnknown) && queries === 0)) {
    usage.grounding_queries = null;
  } else if (searchObserved) {
    usage.grounding_queries = queries;
    usage.grounded_prompt = Number(queries > 0);
  }
  const text = Array.isArray(body.steps) ? body.steps.flatMap(step =>
    step?.type === "model_output" && Array.isArray(step.content)
      ? step.content.filter((part: any) => part?.type === "text" && typeof part.text === "string").map((part: any) => part.text)
      : []).join("") : "";
  return { usage, text: text || undefined, tier: typeof body.service_tier === "string" && body.service_tier.trim() ? body.service_tier.trim() : undefined,
    status: status === "failed" || status === "cancelled" ? "error" : status === "completed" ? undefined : String(status) };
}
