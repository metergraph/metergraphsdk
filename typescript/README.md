# metergraph (TypeScript)

See where your agentic AI application's LLM spend comes from. Attribute usage
to functions, agents, and workflows without changing provider call sites, then
send it to Metergraph Cloud or your self-hosted Metergraph server.

[Metergraph](https://www.metergraph.dev/) helps teams understand and optimize
agentic AI applications. This open-source, zero-runtime-dependency package
provides function-level LLM cost attribution for OpenAI, Anthropic, and Gemini
clients plus provider-independent Vercel AI SDK language models. Paid
Metergraph builds on that attribution with experimentation and optimization
across models, prompts, tools, retrieval, context, batching, and caching. This
package captures and attributes usage; it does not run experiments or optimize
your application.

The package runs on Node 18+, including AWS Lambda. Worker-style `waitUntil` hooks are present but are not part of the v1
public-package qualification contract.

Metergraph supports OpenAI JavaScript SDK majors 4 through 7. The current
major is tested in normal CI; the oldest supported major is qualified with a
manually triggered compatibility workflow.

Initialize Metergraph once, then wrap each provider client. `init()` reads the
token and other omitted options from the environment.

Initialization is process-wide. The first `init()` configuration remains
active; later explicit calls are ignored and produce one generic warning
without option names, token values, or other secrets.

```ts
import { init, wrap, route, trace, modelFor, recordOutcome, withContext, withSession } from "metergraph";
import OpenAI from "openai";

init({ repository: "owner/repository" });
// new Anthropic() and new GoogleGenAI({}) wrap the same way.
const client = wrap(new OpenAI());

let model = "gpt-4.1-mini";
await withSession("ticket-123", async () => {
  await trace("ticket-workflow", () =>
    route("ticket-classifier", async () => {
      model = modelFor("ticket-classifier", { default: model });
      await client.chat.completions.create({ model, messages: [] });
    }, { unit: "answer" })
  );

  recordOutcome("ticket-classifier", {
    model,
    taskCompleted: true,
    feedbackScore: 1,
    turnsToResolution: 2,
    escalated: false,
  });
});
```

Use `withContext({ userId, sessionId, metadata }, fn)`, `withSession(sessionId, fn)`, or
`withTags(tags, fn)` for request and job identity. These callback scopes follow
Node's asynchronous execution and isolate concurrent jobs. Legacy
`setSession()` and `setTags()` remain available inside an active Metergraph
scope, but warn and do nothing when called outside one. Use `setDefaultTags()`
only for deliberate process-wide tags; sessions are always execution-scoped.

```ts
await withContext({
  userId: "user-123",
  sessionId: "ticket-123",
  metadata: { customer_id: "customer-123" },
}, async () => client.chat.completions.create({ model, messages: [] }));
```

`setUser("user-123")` updates an active scope; `setUser()` clears it until that
scope exits. Omitted user/session arguments inherit. User identity is never
process-wide. `metadata` accepts flat string pairs and shares the existing
`tags` wire field. Valid local metadata overrides local tags and inherited or
default values; legacy tags still stringify. Captured calls hold copied maps.

Invalid attribution is omitted with one generic warning that contains no
submitted values. User IDs are nonblank strings of at most 512 Unicode code
points. Metadata keeps up to 32 valid pairs in Unicode key order, keys up to
200 and values up to 1,000 code points, within 64 KiB compact UTF-8 JSON. NUL,
lone surrogates and credential-like keys are omitted. Attribution remains when
prompt capture is off and is not added to provider requests. Historical batch
downloads leave `user_id` unset because submission identity is unknown;
existing batch tags are unchanged. Deploy compatible ingestion before relying
on user attribution; older collectors may ignore the optional `user_id` field.

## OpenRouter

Point an OpenAI client at `https://openrouter.ai/api/v1` and `wrap()` auto-detects
the host, adding `served_model` and — when OpenRouter supplies a valid
`usage.cost` — `reported_cost_usd` to Chat Completions rows without changing the
requested model or the capture provider. A trusted custom domain uses
`wrap(client, { gateway: "openrouter" })`;
the existing `wrap(client, "openai")` form is unchanged. The runnable
[Node OpenRouter example](../examples/integrations/providers/openrouter/typescript/) covers requested-vs-served
model, reported-vs-catalog cost, streaming usage, and the BYOK limitation.

## Vercel AI SDK

Use Metergraph as language-model middleware. It records each actual provider
request made by `generateText` or `streamText`, so multi-step tool loops produce
one costed span per model call rather than an inaccurate aggregate:

```ts
import { generateText, wrapLanguageModel } from "ai";
import { openai } from "@ai-sdk/openai";
import * as mg from "metergraph";

const model = wrapLanguageModel({
  model: openai("gpt-5.6-luna"),
  middleware: mg.vercelAISDKMiddleware({ repository: "owner/repository" }),
});

const result = await mg.trace("support-answer", () =>
  mg.route("support.answer", () =>
    generateText({ model, prompt: "Help this customer" })
  )
);
```

The middleware is provider-independent and retains the model/provider identity,
normalized input, output, cache, and reasoning tokens, response ID, finish
reason, latency, streaming TTFT, and tool calls. Vercel AI Gateway model IDs
such as `anthropic/claude-sonnet-5` are attributed to their upstream provider
for server-side pricing. Provider options, abort signals, and transport headers
are never serialized. Calls outside `trace()` remain valid one-span traces;
wrap a multi-call workflow in `trace()` to group its spans.

`vercelAISDKMiddleware()` initializes Metergraph itself, so the standard
integration needs only the middleware call. Pass any `init()` options there,
as shown above, or omit them when configuration comes from environment
variables. Applications that initialize Metergraph centrally may continue to
call `init()` first and then create the middleware without initialization
options.

Applications with several providers should use the [examples
chooser](../examples/README.md): apply MeterGraph once through the AI SDK
provider registry, or wrap the controlled exit of a custom factory the
application already has. The separate examples mark original application code
and every MeterGraph addition.

| Vercel AI SDK | Metergraph middleware | Node.js |
|---|---|---|
| 5 | `vercelAISDKMiddleware({ aiSdkVersion: 5 })` | 18+ |
| 6 | `vercelAISDKMiddleware()` | 18+ |
| 7 | `vercelAISDKMiddleware()` | 22+ |

Metergraph itself supports Node.js 18+; the AI SDK version you choose may
impose a newer runtime requirement — AI SDK 7 requires Node.js 22+.

Advanced/backward compatibility: the middleware also accepts a raw
`specificationVersion` (`"v2"` | `"v3"` | `"v4"`) instead of `aiSdkVersion`,
for callers pinning the underlying Vercel middleware protocol directly.
`aiSdkVersion` and `specificationVersion` cannot be combined.

`modelFor(routeName, { default, sessionKey })` takes an options object.
**Breaking change from `metergraph@0.1.0`**, which took positional
`modelFor(routeName, fallback, sessionKey?)` arguments; `default` is
required and throws if missing so a caller error surfaces immediately
instead of an `undefined` model reaching a provider call.

Set `METERGRAPH_APP_TOKEN`; `METERGRAPH_INGEST_URL` is only needed to override
the hosted HTTPS endpoint. Repository identity enables repository-level
attribution and [MeterGraph Bot](https://github.com/apps/metergraph). Choose any
one of these options; each is sufficient on its own:

- Pass `{ repository: "owner/repository" }` to `mg.init()`.
- Set `METERGRAPH_REPOSITORY=owner/repository` in the environment.
- Store the identity with the source code in `.metergraph/config.json`:

```json
{"repository":"owner/repository"}
```

Resolution order is the explicit option, environment variable, then
configuration file. The SDK treats the file as read-only. Without repository
identity, it warns once and continues capture without repository attribution.
Metergraph captures the scrubbed provider request and a
normalized response envelope, including assistant content and tool calls, by
default. Provider credentials and transport headers are removed. Request and
response are each limited to 1 MiB of UTF-8 by default with an explicit
truncation marker. Set `METERGRAPH_TEXT_MAX_BYTES` or initialize with
`textMaxBytes` to raise the per-field limit. Set `METERGRAPH_CAPTURE_TEXT=0`,
initialize with `captureText: false`, or set `captureText: false` on an
individual `route()` or `trace()` to opt out for sensitive operations. The
public open-source server still discards content; hosted workspaces retain it
under their metadata retention period.

`trace(name, fn, { traceId, parentSpanId, captureText })` groups calls into a
logical trace using `AsyncLocalStorage`. Nested traces reuse the active trace
unless given a different trace ID. Calls outside a trace become one-span
traces. Manual IDs can join work across process boundaries; automatic W3C HTTP
propagation is not included.

Actual wire batches never exceed 4 MiB after optional gzip.
Long-running Node processes use an unref'd
background timer. On Workers or Vercel, call
`bindWaitUntil(ctx)` once per request. On Lambda, use `wrapHandler(handler)`
or `await flush()` before returning. `flush(timeoutMs)` returns `false` while
queued records or delivery attempts remain pending; `true` means the transport
drained, including dropped or rejected batches, not durable server acceptance.
A flush timeout does not cancel the pending attempt.

`recordOutcome` uses the same bounded asynchronous channel and sends no prompt
or output content. A stable session ID and the model actually used let a
session-sticky canary compare task completion and optional feedback,
turn-count, escalation, abandonment, edit-distance, and regeneration signals.

OpenAI Responses created with `background: true` are recorded once, when a
wrapped `client.responses.retrieve()` or `cancel()` first returns a terminal
status (`completed`, `failed`, `cancelled` or `incomplete`), with that
response's usage and output. A `retrieve(id, { stream: true })` or
`responses.stream({ response_id })` resume is observed through its terminal
`response.*` event when the stream is iterated directly; `tee()` and
`toReadableStream()` copies are not observed. Polls that still report
`queued` or `in_progress` add no rows, and latency runs from `create` to the
observed terminal response. A background response whose terminal status the
process never observes is recorded at `shutdown()` with status `abandoned`
and unknown usage, never as a completed call with zero tokens. Only retrieves
made through the same wrapped client in the same process are observed; a
client derived with `withOptions()` or polling from a different process leaves
the call to be recorded as `abandoned`.

## Completed custom-transport inference

For an inference retrieved outside `wrap()`, call `recordInferenceResult` inside
its route/context:

```ts
mg.recordInferenceResult({
  provider: "vertex-ai", endpoint: "interactions", id: result.id,
  request: { model: "example-model", input: "Synthetic request" }, response: result,
});
```

Currently supports Google/Vertex Interactions only. Pending responses and
unsupported endpoints are skipped. Usage and served tier come from the native
response; caller overrides are not accepted. Call inside the original route/trace
context, including after an async resume. Optional timezone-qualified
`startedAt`/`completedAt` measure turnaround. `true` means queued, not delivered;
on queue rejection, `flush()` and retry. Accepted identities are suppressed within
the current SDK runtime, not across processes. The cache is bounded to 100,000
identities and is not a durable delivery guarantee. This API never submits, polls or
cancels requests.

## Batch results

With `wrap()`, OpenAI `files.content()` captures JSONL read through `text()`,
`arrayBuffer()` or `blob()`. Anthropic `messages.batches.results()` captures items
during iteration. Consume results inside `route()` to retain workload attribution.

For results downloaded separately, such as Vertex Cloud Storage output, record
each native inference response:

```ts
const queued = mg.recordBatchResult({
  provider: "google",
  batchId: job.name,
  customId: itemId,
  request: nativeRequest,
  response: item.response,
});
```

Also supports `provider: "anthropic"` and `"openai"`. OpenAI requires
`endpoint: "responses"` or `"chat.completions"`. Pass the native response body,
not its batch envelope, and only record results that `wrap()` has not captured.

- For failed items, pass `error` instead of `response`.
- For Vertex pricing, use the full `projects/.../locations/.../publishers/google/models/...` resource in `request.model`.
- Optional `startedAt` and `completedAt` report job turnaround, including queueing. Without valid timing, latency is omitted.

`true` means queued, not delivered. `false` means skipped, including duplicates in this process,
unavailable capture or a full queue. After queue rejection, `await mg.flush()`
and retry the same item; rejected items are not marked captured.

## Batch-first execution (opt-in)

`batchFirst()` is a separate, explicitly opt-in code path from `wrap()`/capture: submit one request through a provider's Batch API, wait up to a caller-chosen deadline, and fall back to exactly one direct call if the batch hasn't finished in time.

```ts
import { batchFirst } from "metergraph";
import OpenAI from "openai";

const client = new OpenAI(); // unwrapped — batchFirst() drives it directly, not through wrap()

const outcome = await batchFirst(
  client,
  "openai",
  { model: "gpt-5-mini", input: "Summarize this document." },
  {
    deadlineMs: 60_000,
    acceptDuplicateProviderExecution: true, // required: a missed deadline can execute the request twice
    onLateBatchSettled: (info) => {
      // Fires later, asynchronously, only if a losing batch eventually
      // settles. Never blocks batchFirst()'s own return, and never exposes
      // the late result's content — only whether it contained a
      // tool-call plan.
    },
  },
);

outcome.source;                 // "batch" | "direct"
outcome.result;                 // the provider response
outcome.metadata.batch_outcome; // "completed" | "failed" | "expired" | "pending_at_deadline"
```

`provider` is `"openai" | "anthropic" | "google"`, never inferred from the client instance. Perplexity capture support does not add a Perplexity batch adapter. A request with `stream: true` is rejected before any provider call. A request carrying `tools` is rejected unless `allowDuplicateToolCallPlans: true` is also set, acknowledging that the batch result and the direct fallback are independent provider executions that may each choose a different tool-call plan. `acceptDuplicateProviderExecution` must be exactly `true` — there is no default and no environment-variable override, and a missed deadline can execute (and bill) the same request twice. Neither the batch nor the direct path executes a tool call automatically; the caller receives the tool-call plan in `outcome.result` and is responsible for executing it, exactly as with a normal (non-batch-first) provider response.

`batchFirst()` is not integrated with `wrap()`'s capture/telemetry pipeline; its result and metadata are returned directly to the caller, never enqueued for delivery. The background poll that watches a losing batch for late telemetry uses an ordinary `setTimeout`, not an unref'd one — after a deadline-triggered direct fallback it keeps the Node process alive until the batch reaches a terminal state, which can take up to 24 hours; this is currently unmitigated, so a short-lived script or CLI process should not assume it exits promptly after a fallback.

OpenAI, Anthropic, and Google Gemini all have adapters (`createOpenAIBatchAdapter`, `createAnthropicBatchAdapter`, `createGoogleBatchAdapter`), built against each provider's documented Batch API shape and covered by fake-client contract tests, but **none has been exercised against a live provider Batch API from this SDK** — treat this as a beta-quality, code-reviewed-but-not-live-verified surface.

## Set up with an AI coding agent

Paste this into Claude Code, Codex, Cursor, or any coding agent inside the
codebase you want instrumented:

```text
Instrument this codebase's LLM API costs with the `metergraph` npm package
(https://github.com/metergraph/metergraphsdk): npm install metergraph,
then wrap every new OpenAI(), new Anthropic(), and new GoogleGenAI()
construction in place, e.g. const client = mg.wrap(new OpenAI()) after
import * as mg from "metergraph". wrap() returns the same client and
initializes itself from the environment. Before wrapping, call
mg.init({ repository: "owner/repository" }) using the actual GitHub owner and
repository name. METERGRAPH_APP_TOKEN is required; the SDK warns and disables
capture when it is missing. METERGRAPH_INGEST_URL is only for self-hosted
servers. Document variable names with placeholders in .env.example, and put
real values only in deployment configuration. Metergraph captures scrubbed
provider requests and normalized responses by default for the hosted dashboard;
use METERGRAPH_CAPTURE_TEXT=0 or
captureText: false around sensitive operations. Provider credentials and
transport headers must never be captured. Capture is fail-open, so do not
change call sites, arguments, or error handling; async and streaming work
unchanged. Use mg.trace("stable-name", fn) to group multi-call workflows. Wrap
each function that calls a
wrapped client with mg.track("stable.name", fn), because stack-based
attribution is unreliable under bundlers. On serverless (Lambda / Workers /
Vercel), ensure delivery before the runtime freezes: mg.wrapHandler(handler),
or mg.bindWaitUntil(ctx) once per request, or await mg.flush() before
returning; long-running servers need nothing extra. For Vercel AI SDK calls,
wrap each language model with wrapLanguageModel({ model, middleware:
mg.vercelAISDKMiddleware() }); do not also wrap its internal provider transport.
When done, list every client and AI SDK model you instrumented, and flag LLM
calls made outside these supported paths.
```

### Service tier evidence

Calls record `service_tier` separately from `requested_service_tier`: requesting Flex does not prove it was served. Capture reads OpenAI's response tier, Anthropic's usage tier, and Google's usage tier or traffic type, retaining evidence across trailing stream events. Successful Batch API results record `batch` from the transport, without inventing a requested tier. Missing response evidence stays unknown.

Interrupted Anthropic streams retain available input/cache usage and message IDs, plus `http_request_id` when the SDK exposes it. `usage_complete: false` marks observed usage as incomplete; it does not establish the final charge or mean the request was free.

Search usage is retained independently of text capture: OpenAI search-call counts, Anthropic server-tool usage, and Google grounding-query counts. Perplexity Responses capture uses invocation counters, with search-result items as a fallback. Clients using `https://api.perplexity.ai` are detected automatically; use `wrap(client, { provider: "perplexity" })` when a gateway hides the provider. Perplexity Agent and legacy Sonar calls are identified separately. Agent requests without a model use the native response model when available; explicit request models stay unchanged. Requested and served preset identifiers are retained as `requested_effort` and `served_effort`, including when text capture is disabled. Agent search type is recorded when explicitly set on the tool; missing evidence remains unknown. Prices are resolved by the receiver.

For other OpenAI-compatible clients, pass the actual provider name to `wrap()` (for example, `provider="deepseek"` in Python or `{ provider: "deepseek" }` in TypeScript). Capture uses the OpenAI-compatible methods while preserving that provider identity; no provider SDK dependency or routing change is added.

OpenAI image generation and edit calls are captured for direct, non-streaming requests. Prompts, input images, masks, output images, and image error messages are excluded. Streaming image calls and image calls through gateways or other compatible providers pass through without capture.

For direct OpenAI image calls, numeric input and output text/image usage is recorded when provided. Safe size, quality, and count metadata is retained even when content capture is disabled. Image content and prompts remain excluded. Pricing requires a supported catalog and enough usage evidence; custom OpenAI-compatible origins remain unpriced. SVG output can include separate author-model usage, so these calls remain unpriced until that usage is supported.
