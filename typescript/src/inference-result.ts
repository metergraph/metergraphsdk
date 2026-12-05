import { createHash } from "node:crypto";
import { getCaptureRuntime } from "./wrap.js";
import { googleInteractions } from "./google-interactions.js";

/** A completed inference, not a submission, status poll, or result-file envelope.
 * Normalized usage/tier overrides are for custom transports with verified billing
 * semantics; request identity and current context cannot be overridden by row data.
 */
export type InferenceResult = {
  provider: string; endpoint: string; id: string;
  request: Record<string, unknown> & { model: string };
  startedAt?: string; completedAt?: string;
  usage?: Partial<Record<"input_tokens" | "output_tokens" | "reasoning_tokens" | "cache_read_tokens" | "cache_write_tokens" | "web_search_calls" | "grounding_queries" | "grounded_prompt", number>>;
  serviceTier?: string;
} & ({ response: unknown; error?: never } | { response?: never; error: Error });

const seen = new Set<string>();
export function recordInferenceResult(item: InferenceResult): boolean {
  const capture = getCaptureRuntime();
  if (!capture || !item.provider?.trim() || !item.endpoint?.trim() || !item.id?.trim() || !item.request?.model?.trim()) return false;
  if (item.response == null && !(item.error instanceof Error)) return false;
  if (item.serviceTier !== undefined && (typeof item.serviceTier !== "string" || !item.serviceTier.trim())) return false;
  const decoded = ["google", "vertex-ai"].includes(item.provider) && item.endpoint === "interactions"
    ? googleInteractions(item.response) : undefined;
  if (["google", "vertex-ai"].includes(item.provider) && item.endpoint === "interactions" && !decoded && !item.error) return false;
  const key = JSON.stringify([item.provider, item.endpoint, item.id]);
  if (seen.has(key)) return false;
  const normalizedUsage = { ...decoded?.usage };
  for (const [name, value] of Object.entries(item.usage ?? {})) {
    if (!["input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens", "cache_write_tokens", "web_search_calls", "grounding_queries", "grounded_prompt"].includes(name)
      || typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) return false;
    if (!decoded) normalizedUsage[name] = value;
  }
  const start = Date.parse(item.startedAt ?? "");
  const end = Date.parse(item.completedAt ?? "");
  const state = capture.start(item.provider, item.endpoint, item.request, new Error().stack);
  const accepted = capture.finish(state, item.response, {
    error: item.error, status: decoded?.status,
    normalizedUsage, servedTier: decoded ? decoded.tier : item.serviceTier,
    requestId: `${item.provider}-inference-${createHash("sha256").update(key).digest("hex")}`,
    timing: { startedAt: Number.isFinite(start) && start >= 0 ? new Date(start).toISOString() : undefined,
      latencyMs: Number.isFinite(start) && start >= 0 && Number.isFinite(end) && end >= start ? end - start : undefined },
  });
  if (!accepted) return false;
  if (seen.size >= 100_000) seen.clear();
  seen.add(key);
  return true;
}
