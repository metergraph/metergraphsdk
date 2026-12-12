# metergraph (Python)

See where your agentic AI application's LLM spend comes from. Attribute usage
to functions, agents, and workflows without changing provider call sites, then
send it to Metergraph Cloud or your self-hosted Metergraph server.

[Metergraph](https://www.metergraph.dev/) helps teams understand and optimize
agentic AI applications. This open-source, zero-runtime-dependency package
provides function-level LLM cost attribution for OpenAI, Anthropic, Gemini, and
Python Vercel AI Gateway clients. Paid Metergraph builds on that attribution
with experimentation and optimization across models, prompts, tools,
retrieval, context, batching, and caching. This package captures and
attributes usage; it does not run experiments or optimize your application.

Initialize Metergraph once, then wrap each provider client. `init()` reads the
token and other omitted options from the environment.

Initialization is process-wide. The first `init()` configuration remains
active; later explicit calls are ignored and produce one generic warning
without option names, token values, or other secrets.

```python
import metergraph
from openai import OpenAI

metergraph.init(repository="owner/repository")
# Anthropic() and google-genai's genai.Client() wrap the same way.
client = metergraph.wrap(OpenAI())

with metergraph.context(
    user_id="user-123",
    session_id="ticket-123",
    metadata={"customer_id": "customer-123"},
):
    with metergraph.trace("ticket-workflow"):
        with metergraph.route("ticket-classifier", unit="answer"):
            model = metergraph.model_for("ticket-classifier", default="gpt-4.1-mini")
            client.chat.completions.create(model=model, messages=[...])

# Emit this after the user-visible task resolves. It shares the bounded async
# transport and contains no prompt or output content.
metergraph.record_outcome(
    "ticket-classifier",
    model=model,
    task_completed=True,
    feedback_score=1,
    turns_to_resolution=2,
    escalated=False,
)
```

Use `metergraph.context()` for request or job identity. It follows async work
created inside the scope and is restored afterward, so concurrent and reused
workers cannot leak session IDs or tags into one another. The narrower
`metergraph.session()` and `metergraph.tags()` scopes compose with it.
`metergraph.set_default_tags()` sets process-wide service metadata. Legacy
`set_session()` and `set_tags()` calls only update an active Metergraph scope;
outside one they warn once and do nothing. `set_user("user-123")` updates the
active scope; `set_user()` clears it until that scope exits. Omitted or `None`
user/session arguments inherit their parent. Identity is never process-wide.

`metadata` accepts flat string pairs and shares the existing `tags` wire field.
Valid local metadata overrides local tags and inherited/default values; legacy
tags still stringify values. Maps are copied so later caller mutations do not
change captured calls. Invalid user IDs or metadata pairs are omitted with one
generic warning, without logging their values. User IDs are at most 512 Unicode
code points and cannot be blank. Metadata keeps up to 32 valid pairs in Unicode
key order, with keys up to 200 and values up to 1,000 code points, within 64 KiB
of compact UTF-8 JSON. NUL, lone surrogates and credential-like keys are omitted.
Attribution remains available when prompt capture is off and is not added to
provider request parameters. Historical batch-result downloads leave `user_id`
unset because the submitting user is unknown; existing batch tags are unchanged.
Automatic OpenTelemetry user/metadata mapping is not part of this interface.
Deploy compatible ingestion before relying on user attribution; older collectors
may ignore the optional `user_id` field.

Vercel's supported Python surface is AI Gateway through the OpenAI or
Anthropic SDK. Point either client at the public gateway and `wrap()` detects
it automatically:

```python
import os
import metergraph
from openai import OpenAI

metergraph.init(repository="owner/repository")
gateway = metergraph.wrap(OpenAI(
    api_key=os.getenv("AI_GATEWAY_API_KEY") or os.getenv("VERCEL_OIDC_TOKEN"),
    base_url="https://ai-gateway.vercel.sh/v1",
))

gateway.chat.completions.create(
    model="anthropic/claude-sonnet-4.6",
    messages=[{"role": "user", "content": "Hello"}],
)
```

Creator-qualified model IDs are normalized for gateway catalog pricing. Sync,
async, streaming, tool calls, and OpenAI Responses API calls are captured. Use
`metergraph.wrap(client, provider="vercel")` only when a compatible client is
behind a custom gateway URL that cannot be detected automatically.

OpenRouter is captured the same way: point an OpenAI client at
`https://openrouter.ai/api/v1` and `wrap()` auto-detects the host, adding
`served_model` and — when OpenRouter supplies a valid `usage.cost` —
`reported_cost_usd` to Chat Completions rows without changing the requested model
or the capture provider. A trusted custom domain uses
`metergraph.wrap(client, gateway="openrouter")`. The runnable
[Python OpenRouter example](../examples/integrations/providers/openrouter/python/) covers requested-vs-
served model, reported-vs-catalog cost, streaming usage, and the BYOK limitation.

### Service tier evidence

Calls record `service_tier` separately from `requested_service_tier`: requesting Flex does not prove it was served. Capture reads OpenAI's response tier, Anthropic's usage tier, and Google's usage tier or traffic type, retaining evidence across trailing stream events. Successful Batch API results record `batch` from the transport, without inventing a requested tier. Missing response evidence stays unknown.

Direct, non-streaming OpenAI `images.generate` and `images.edit` calls are captured with model, usage, timing and errors. Image inputs, prompts, output images and URLs are not captured. Streaming image calls and image calls through gateways or other compatible providers are passed through without a capture row. A captured call is not a guarantee that its image cost can be priced: missing modality or catalog rates remain unknown.

For direct OpenAI image calls, numeric input and output text/image usage is recorded when provided. Safe size, quality, and count metadata is retained even when content capture is disabled. Image content and prompts remain excluded. Pricing requires a supported catalog and enough usage evidence; custom OpenAI-compatible origins remain unpriced. SVG output can include separate author-model usage, so these calls remain unpriced until that usage is supported.

Interrupted Anthropic streams retain available input/cache usage and message IDs, plus `http_request_id` when the SDK exposes it. `usage_complete: false` marks observed usage as incomplete; it does not establish the final charge or mean the request was free.

Search usage is retained independently of text capture: OpenAI search-call counts, Anthropic server-tool usage, and Google grounding-query counts. Perplexity Responses capture uses invocation counters, with search-result items as a fallback. Clients using `https://api.perplexity.ai` are detected automatically; use `metergraph.wrap(client, provider="perplexity")` when a gateway hides the provider. Perplexity Agent and legacy Sonar calls are identified separately. Agent requests without a model use the native response model when available; explicit request models stay unchanged. Requested and served preset identifiers are retained as `requested_effort` and `served_effort`, including when text capture is disabled. Agent search type is recorded when explicitly set on the tool; missing evidence remains unknown. Prices are resolved by the receiver.


## OpenTelemetry GenAI export

`MetergraphGenAIExporter` is a standard OpenTelemetry span exporter for GenAI
semantic-convention spans. The currently qualified integration is LiteLLM:
install the optional integration and configure MeterGraph as LiteLLM's custom
exporter. Existing LiteLLM call sites remain unchanged and must not also be
wrapped.

```bash
python -m pip install 'metergraph[otel]' 'litellm[proxy]>=1.96.2,<2'
```

```python
import litellm
from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from metergraph.opentelemetry import MetergraphGenAIExporter

litellm.callbacks.append(OpenTelemetry(OpenTelemetryConfig(
    exporter=MetergraphGenAIExporter(),
)))

response = litellm.completion(
    model="openai/gpt-5-mini",
    messages=messages,
    metadata={"generation_name": "ticket-triage"},
)
```

- LiteLLM logs message content on its spans by default. Releases before 1.85
  have no `capture_message_content` option, so leave it out.
- Do not set `litellm.turn_off_message_logging`. It removes messages, tool
  definitions and outputs from the spans, so MeterGraph can count the calls but
  cannot analyse them.
- Name each call with `metadata={"generation_name": "<workload name>"}`.
  LiteLLM uses it as the span name and MeterGraph records it as the call's
  route. Without it every call is stored under the route `chat`. A
  `metergraph.route` or `gen_ai.prompt.name` span attribute still takes
  precedence.
- To group the calls of a multi-step agent run into one trace, make them inside
  one application span and set `USE_OTEL_LITELLM_REQUEST_SPAN=true`. Without
  that variable LiteLLM writes each call onto the application span itself, and
  only one of the calls is recorded.
- Pass a new `metadata` dict to each call. Reusing one dict across calls makes
  LiteLLM 1.103 drop spans.

The exporter preserves OpenTelemetry trace identity, model/provider metadata,
token usage, latency, system instructions, ordered messages, and text output.
From LiteLLM spans it also records the provider response id as the request id,
the request's tool definitions, and the tool calls in the response. Text parts
are retained and replayable in the current POC pipeline. Calls containing other
part types retain their model, usage, timing, and status metadata, but those
parts are not replayable yet. See the runnable
[`LiteLLM OpenTelemetry example`](../examples/integrations/telemetry/litellm/python/).

The exporter reads the OpenTelemetry `gen_ai.*` conventions, OpenInference
(Arize Phoenix), Langfuse and LangSmith spans. Dialects that label span kind
are honoured: a Langfuse observation that is not a `generation`, an
OpenInference span that is not `LLM`, and a LangSmith run whose
`langsmith.span.kind` is not `llm` are skipped as `"ineligible-kind"` rather
than counted as calls.

On a tracer provider shared with other instrumentation,
`MetergraphGenAIExporter(include_scopes=[...], exclude_scopes=[...])` filters on
`span.instrumentation_scope.name` (exclude wins; with `include_scopes` set, only
the listed scopes pass), so one call is never captured twice. The public
`exporter.skipped` dict counts spans that produced no row, keyed by reason
(`"scope"`, `"not-genai"`, `"ineligible-kind"`, `"no-model"`). The first thing to check when a tee
shows nothing.

Configuration:

- `METERGRAPH_APP_TOKEN` — required bearer token
- `METERGRAPH_INGEST_URL` — optional override; defaults to the hosted HTTPS endpoint
- `METERGRAPH_REPOSITORY` — optional `owner/repository` identity; used by [MeterGraph Bot](https://github.com/apps/metergraph)
- `METERGRAPH_CAPTURE_TEXT=0` — opt out of content capture globally
- `METERGRAPH_TEXT_MAX_BYTES` — per-field content limit; defaults to 1 MiB
- `METERGRAPH_DISABLED=1` — process kill switch
- `METERGRAPH_QUEUE_SIZE`, `METERGRAPH_BATCH_SIZE`, `METERGRAPH_FLUSH_SECONDS`

Repository identity enables repository-level attribution and
[MeterGraph Bot](https://github.com/apps/metergraph). Choose any one of these
options; each is sufficient on its own:

- Pass `repository="owner/repository"` to `metergraph.init()`.
- Set `METERGRAPH_REPOSITORY=owner/repository` in the environment.
- Store the identity with the source code in `.metergraph/config.json`:

```json
{"repository":"owner/repository"}
```

Resolution order is the explicit option, environment variable, then
configuration file. The SDK treats the file as read-only. Without repository
identity, it warns once and continues capture without repository attribution.

Delivery is bounded and off the request path. Queue overflow or a collector
outage drops capture and increments internal counters; it never changes the
provider call. Each wire batch is bounded to 4 MiB after optional gzip.
By default, Metergraph captures the scrubbed provider request and a normalized
response envelope, including assistant content and tool calls. Provider
credentials and transport headers are removed. Request and response are each
limited to 1 MiB of UTF-8 by default with an explicit truncation marker. Set
`METERGRAPH_TEXT_MAX_BYTES` or initialize with `text_max_bytes=...` to raise
the per-field limit for larger prompts and responses.
Typed OpenAI Chat `parse(response_format=Model)` and Responses
`parse(text_format=Model)` / `stream(text_format=Model)` capture the strict JSON
Schema sent by the installed OpenAI client. This changes only the telemetry
copy; native arguments and typed return values keep their existing behavior.
Responses helpers record one inference call through iteration, `until_done()`,
or `get_final_response()`, including when their native
implementation delegates to `responses.create`. Closing before completion
records an abandoned stream without draining it.

`capture_text=False` on `route()` or `trace()` overrides the global content
policy for a sensitive operation. The equivalent initialization option is
`metergraph.init(capture_text=False)`. The public open-source server continues
to discard content even when the SDK sends it; the hosted dashboard retains
content under the workspace retention period.

`metergraph.trace(name, trace_id=..., parent_span_id=...)` is a sync/async
context manager and decorator. Calls inside one trace share a trace ID and
receive distinct span IDs. Calls outside a trace become deterministic
single-span traces after ingestion. Manual IDs can join work across process
boundaries; automatic W3C HTTP propagation is not included.

Config reads are ETag-aware and fail open to the default model.
`record_outcome` requires a stable session ID and the model actually used so a
session-sticky canary can compare task completion and optional feedback,
turn-count, escalation, abandonment, edit-distance, and regeneration signals.

OpenAI Batch API output JSONL is captured per inference when a wrapped
`client.files.content()` / `retrieve_content()` result is read. Anthropic
message batches are captured per inference while iterating a wrapped
`client.messages.batches.results()` result. Run result consumption inside a
`route()` context so the asynchronous batch retains its product route. Batch
rows carry real per-result usage and the batch pricing flag; job-management
polls themselves are not miscounted as model calls.

OpenAI Responses created with `background=True` are recorded once, when a
wrapped `client.responses.retrieve()` or `cancel()` first returns a terminal
status (`completed`, `failed`, `cancelled` or `incomplete`), with that
response's usage and output. Polls that still report `queued` or
`in_progress` add no rows, and latency runs from `create` to the observed
terminal response. A background response whose terminal status the process
never observes is recorded at `shutdown()` with status `abandoned` and
unknown usage, never as a completed call with zero tokens. A streamed
`retrieve(..., stream=True)` or `responses.stream(response_id=...)` resume is
observed through its terminal response event. Only retrieves made through the same wrapped client in the same process
are observed: a client derived with `with_options()` or `copy()`,
`with_raw_response`/`with_streaming_response` retrieves, and polling from a
different process leave the call to be recorded as `abandoned`.

## Batch-first execution (opt-in)

`metergraph.batch_first()` is a separate, explicitly opt-in code path from `wrap()`/capture: submit one request through a provider's Batch API, wait up to a caller-chosen deadline, and fall back to exactly one direct call if the batch hasn't finished in time. It is synchronous/blocking, matching this SDK's own background-work model — a daemon thread, not asyncio.

```python
import metergraph
from openai import OpenAI

client = OpenAI()  # unwrapped — batch_first() drives it directly, not through wrap()

outcome = metergraph.batch_first(
    client, "openai",
    {"model": "gpt-5-mini", "input": "Summarize this document."},
    deadline_seconds=60,
    accept_duplicate_provider_execution=True,  # required: a missed deadline can execute the request twice
    on_late_batch_settled=lambda info: None,   # fires later, in the background, only for a losing batch
)

outcome.source                  # "batch" | "direct"
outcome.result                  # the provider response
outcome.metadata.batch_outcome  # "completed" | "failed" | "expired" | "pending_at_deadline"
```

`provider` is `"openai" | "anthropic" | "google"`, never inferred from the client instance. Perplexity capture support does not add a Perplexity batch adapter. A request with `stream=True` is rejected before any provider call. A request carrying `tools` is rejected unless `allow_duplicate_tool_call_plans=True` is also set, acknowledging that the batch result and the direct fallback are independent provider executions that may each choose a different tool-call plan. `accept_duplicate_provider_execution` must be exactly `True` — there is no default and no environment-variable override, and a missed deadline can execute (and bill) the same request twice. Neither the batch nor the direct path executes a tool call automatically; the caller receives the tool-call plan in `outcome.result` and is responsible for executing it, exactly as with a normal (non-batch-first) provider response.

`batch_first()` is not integrated with `wrap()`'s capture/telemetry pipeline; its result and metadata are returned directly to the caller, never enqueued for delivery. The background poll that watches a losing batch for late telemetry runs on a daemon thread, which does not keep the process alive — a short-lived script may exit before `on_late_batch_settled` ever fires, silently dropping that signal. This milestone's adapters call their provider client's methods synchronously; `AsyncOpenAI`, `AsyncAnthropic`, and google-genai's `.aio` namespace are not supported.

OpenAI, Anthropic, and Google Gemini all have adapters (`create_openai_batch_adapter`, `create_anthropic_batch_adapter`, `create_google_batch_adapter`), built against each provider's real SDK method signatures — verified by inspecting `openai`, `anthropic`, and `google-genai` as installed from this package's own dev extras, not by a live call — but **none has been exercised against a live provider Batch API from this SDK**. Treat this as a beta-quality, code-reviewed-but-not-live-verified surface.

## Set up with an AI coding agent

Paste this into Claude Code, Codex, Cursor, or any coding agent inside the
codebase you want instrumented:

```text
Instrument this codebase's LLM API costs with the `metergraph` PyPI package
(https://github.com/metergraph/metergraphsdk): pip install metergraph,
then wrap every OpenAI()/AsyncOpenAI(), Anthropic()/AsyncAnthropic(), and
genai.Client() construction in place, e.g. client = metergraph.wrap(OpenAI()).
OpenAI or Anthropic clients pointed at https://ai-gateway.vercel.sh are Vercel
AI Gateway clients and are detected automatically; keep their creator/model ID
and AI_GATEWAY_API_KEY / VERCEL_OIDC_TOKEN configuration unchanged.
Before wrapping, call metergraph.init(repository="owner/repository") using the
actual GitHub owner and repository name. METERGRAPH_APP_TOKEN is required; the
SDK warns and disables capture when it is missing. METERGRAPH_INGEST_URL is
only for self-hosted servers. Document variable names with placeholders in
.env.example, and put real values only in deployment configuration. Metergraph
captures scrubbed provider requests and normalized responses by default for
the hosted dashboard; use
METERGRAPH_CAPTURE_TEXT=0 or capture_text=False around sensitive operations.
Provider credentials and transport headers must never be captured. Capture is
fail-open, so do not change call sites, arguments, or error handling; sync,
async, and streaming work unchanged. Use metergraph.trace("stable-name") to
group multi-call workflows. Attribution to the calling function is automatic;
optionally pin stable names on key LLM-calling functions with
@metergraph.track. On
serverless, call metergraph.flush() before the handler returns. When done,
list every client you wrapped and flag LLM calls made outside the official
openai / anthropic / google-genai SDKs, since those are not captured.
```

For other OpenAI-compatible clients, pass the actual provider name to `wrap()` (for example, `provider="deepseek"` in Python or `{ provider: "deepseek" }` in TypeScript). Capture uses the OpenAI-compatible methods while preserving that provider identity; no provider SDK dependency or routing change is added.

## Completed custom-transport inference

Record a terminal result retrieved outside `wrap()` inside its route/context:

```python
metergraph.record_inference_result(
    provider="vertex-ai", endpoint="interactions", id=result["id"],
    request={"model": "example-model", "input": "Synthetic request"}, response=result,
)
```

Currently supports Google/Vertex Interactions only. Pending responses and
unsupported endpoints are skipped. Usage and served tier come from the native
response; caller overrides are not accepted. Call inside the original route/trace
context, including after an async resume. Optional timezone-qualified
`started_at`/`completed_at` measure turnaround. True means queued, not delivered;
if the queue rejects a result, `flush()` and retry. Accepted identities are
suppressed within the current SDK runtime, not across processes. This cache is
bounded to 100,000 identities and is not a durable delivery guarantee. This API never
submits, polls or cancels requests.
