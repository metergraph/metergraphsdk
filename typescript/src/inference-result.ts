import { createHash } from "node:crypto";
import { getCaptureRuntime } from "./wrap.js";
import { googleInteractions } from "./google-interactions.js";

/** Record a terminal result for a supported provider endpoint in the current context. */
export type InferenceResult = {
  provider: "google" | "vertex-ai"; endpoint: "interactions"; id: string;
  request: Record<string, unknown> & { model: string };
  startedAt?: string; completedAt?: string;
} & ({ response: unknown; error?: never } | { response?: never; error: Error });

const recorded = new WeakMap<object, Set<string>>();
export function recordInferenceResult(item: InferenceResult): boolean {
  const capture = getCaptureRuntime();
  if (!capture || !item.provider?.trim() || !item.endpoint?.trim() || !item.id?.trim() || !item.request?.model?.trim()) return false;
  if (item.response == null && !(item.error instanceof Error)) return false;
  if (!["google", "vertex-ai"].includes(item.provider) || item.endpoint !== "interactions") return false;
  const decoded = googleInteractions(item.response);
  if (!decoded && !item.error) return false;
  const seen = recorded.get(capture) ?? new Set<string>();
  recorded.set(capture, seen);
  const key = JSON.stringify([item.provider, item.endpoint, item.id]);
  if (seen.has(key)) return false;
  const time = (value: string | undefined) => value && /(?:Z|[+-]\d{2}:\d{2})$/.test(value) ? Date.parse(value) : NaN;
  const start = time(item.startedAt);
  const end = time(item.completedAt);
  if (seen.size >= 100_000) seen.clear();
  seen.add(key);
  let accepted = false;
  try {
    const state = capture.start(item.provider, item.endpoint, item.request, new Error().stack);
    accepted = capture.finish(state, item.response, {
      error: item.error, status: decoded?.status,
      normalizedUsage: decoded?.usage, servedTier: decoded?.tier, responseText: decoded?.text,
      requestId: `${item.provider}-inference-${createHash("sha256").update(key).digest("hex")}`,
      timing: { startedAt: Number.isFinite(start) && start >= 0 ? new Date(start).toISOString() : undefined,
        latencyMs: Number.isFinite(start) && start >= 0 && Number.isFinite(end) && end >= start ? end - start : undefined },
    });
    return accepted;
  } finally {
    if (!accepted) seen.delete(key);
  }

}
