/** Content-free native facts; receivers own outcome classification. */
import { searchItemKind } from "./retrieval-common.js";
function get(value: unknown, key: string): unknown {
  return value && typeof value === "object" ? (value as Record<string, unknown>)[key] : undefined;
}
function items(value: unknown): unknown[] { return Array.isArray(value) ? value : []; }
function text(value: unknown): value is string { return typeof value === "string" && value.trim().length > 0 && value.length <= 256; }
function inspect(value: unknown) {
  const reasons: string[] = [], coverage: boolean[] = [];
  let positive = false, received = false;
  const reason = (raw: unknown) => { if (text(raw)) reasons.push(raw); };
  reason(get(value, "finish_reason")); reason(get(value, "stop_reason"));
  const camelFinish = get(value, "finishReason");
  reason(get(camelFinish, "raw") ?? get(camelFinish, "unified") ?? camelFinish);
  if (["refusal", "response.refusal.delta", "response.refusal.done"].includes(String(get(value, "type")))) positive = true;
  for (const part of [get(value, "part"), get(value, "content_block")]) positive ||= get(part, "type") === "refusal";
  const delta = get(value, "delta");
  reason(get(delta, "stop_reason")); positive ||= Boolean(get(delta, "refusal"));
  const choices = get(value, "choices");
  if (Array.isArray(choices)) {
    received = true;
    for (const choice of choices) {
      const finish = get(choice, "finish_reason"), message = get(choice, "message");
      reason(finish);
      positive ||= Boolean(get(message, "refusal")) || Boolean(get(get(choice, "delta"), "refusal")) || items(get(message, "content")).some(part => get(part, "type") === "refusal");
      coverage.push(message != null && text(finish) && (get(message, "content") != null || get(message, "tool_calls") != null || typeof message === "object" && "refusal" in message));
    }
  }
  const content = get(value, "content");
  if (Array.isArray(content)) {
    positive ||= content.some(part => get(part, "type") === "refusal");
    if (text(get(value, "stop_reason"))) {
      received = true;
      const answer = content.filter(part => searchItemKind(part, "messages") === undefined);
      coverage.push(["end_turn", "stop_sequence", "max_tokens", "tool_use", "refusal"].includes(get(value, "stop_reason") as string)
        && answer.some(part => ["text", "tool_use", "refusal"].includes(get(part, "type") as string))
        && answer.every(part => ["text", "thinking", "redacted_thinking", "tool_use", "refusal"].includes(get(part, "type") as string)));
    }
  }
  const output = get(value, "output");
  if (Array.isArray(output)) {
    received = true;
    coverage.push(output.some(item => ["message", "function_call", "refusal"].includes(get(item, "type") as string)));
    for (const item of output) {
      const parts = items(get(item, "content"));
      positive ||= get(item, "type") === "refusal" || parts.some(part => get(part, "type") === "refusal");
      const searchKind = searchItemKind(item, "responses");
      if (searchKind === "result" || searchKind === "call" && get(item, "status") === "completed") continue;
      coverage.push(["completed", "incomplete"].includes(String(get(value, "status"))) && (
        get(item, "type") === "message" && parts.length > 0 && parts.every(part => ["output_text", "refusal"].includes(String(get(part, "type")))) ||
        ["function_call", "reasoning"].includes(String(get(item, "type")))));
    }
  }
  const steps = get(value, "steps");
  if (Array.isArray(steps)) {
    received = true;
    const answerSteps = steps.filter(step => searchItemKind(step, "interactions") === undefined
      && get(step, "type") !== "thought");
    coverage.push(answerSteps.length > 0 && get(answerSteps.at(-1), "type") === "model_output");
    for (const step of steps) {
      if (searchItemKind(step, "interactions") !== undefined || ["thought", "user_input", "system_input"].includes(get(step, "type") as string)) continue;
      const parts = items(get(step, "content"));
      coverage.push(get(value, "status") === "completed" && get(step, "type") === "model_output"
        && parts.length > 0 && parts.every(part => get(part, "type") === "text" && typeof get(part, "text") === "string"));
    }
  }
  reason(get(get(value, "incomplete_details"), "reason"));
  const feedback = get(value, "promptFeedback") ?? get(value, "prompt_feedback");
  if (feedback != null) { received = true; reason(get(feedback, "blockReason") ?? get(feedback, "block_reason")); }
  const candidates = get(value, "candidates");
  if (Array.isArray(candidates)) {
    received = true;
    for (const candidate of candidates) {
      const finish = get(candidate, "finishReason") ?? get(candidate, "finish_reason");
      reason(finish);
      const parts = items(get(get(candidate, "content"), "parts"));
      positive ||= parts.some(part => get(part, "type") === "refusal");
      coverage.push(text(finish) && parts.length > 0);
    }
  }
  return { positive, complete: coverage.length > 0 && coverage.every(Boolean), received, reasons };
}
export function modelEvidence(input: {
  provider?: string; response?: unknown; error?: unknown; stream_chunks?: unknown[]; stream_complete?: boolean;
  refusalSignal?: boolean;
}) {
  const { response, error } = input;
  const raw = get(error, "status_code") ?? get(error, "status") ?? get(error, "statusCode")
    ?? get(get(error, "response"), "status_code") ?? get(response, "status_code");
  const status = typeof raw === "number" && Number.isInteger(raw) && raw >= 100 && raw <= 599 ? raw : null;
  let payload = get(error, "error") ?? get(error, "body") ?? error;
  payload = get(payload, "error") ?? payload;
  const code = get(payload, "code") ?? get(error, "code");
  const safeInspect = (value: unknown) => {
    try { return inspect(value); } catch { return { positive: false, complete: false, received: false, reasons: [] as string[] }; }
  };
  const native = safeInspect(response);
  const policyMessage = get(payload, "message");
  if (input.provider?.toLowerCase() === "meta" && status === 403 && code === "user_blocked"
      && get(payload, "type") === "permission_error" && typeof policyMessage === "string"
      && policyMessage.toLowerCase().includes("repeated policy violations")) native.positive = true;
  for (const chunk of input.stream_chunks ?? []) {
    for (const value of [chunk, get(chunk, "response")]) {
      const inspected = safeInspect(value);
      native.positive ||= inspected.positive;
      native.received ||= inspected.received;
      native.reasons.push(...inspected.reasons);
    }
  }
  const signal = native.positive ? true : typeof input.refusalSignal === "boolean" ? input.refusalSignal :
    native.complete && (input.stream_chunks === undefined || input.stream_complete) ? false : null;
  return {
    http_status_code: status, error_code: text(code) ? code : null,
    refusal_signal: signal, response_received: native.received || native.positive ? true : null,
    ...(native.reasons.length ? { otel: { finish_reasons: native.reasons } } : {}),
  };
}
