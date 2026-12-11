import assert from "node:assert/strict";
import test from "node:test";
import { wrap, withContext } from "../dist/index.js";
import { CaptureRuntime, DEFAULT_TEXT_MAX_BYTES } from "../dist/capture.js";
import { setCaptureRuntime } from "../dist/wrap.js";

test("capture preserves response identity and emits native evidence without content", () => {
  const rows = [];
  setCaptureRuntime(
    new CaptureRuntime(
      {
        enqueue(row) {
          rows.push(row);
          return true;
        },
      },
      {
        captureText: false,
        appRoot: "",
        skipFrames: [],
        textMaxBytes: DEFAULT_TEXT_MAX_BYTES,
      },
    ),
  );
  const response = {
    choices: [{ finish_reason: "content_filter", message: { content: null } }],
  };
  const client = {
    chat: {
      completions: {
        create() {
          return response;
        },
      },
    },
  };
  try {
    wrap(client, { provider: "openai" });
    withContext({ userId: "person", metadata: { customer_id: "customer" } }, () => {
      assert.equal(client.chat.completions.create({ model: "example-model", messages: [] }), response);
    });
    assert.equal(rows.length, 1);
    assert.equal(rows[0].user_id, "person");
    assert.deepEqual(rows[0].tags, { customer_id: "customer" });
    assert.equal("metadata" in rows[0], false);
    assert.equal("availability" in rows[0], false);
    assert.equal("refused" in rows[0], false);
    assert.deepEqual(rows[0].otel.finish_reasons, ["content_filter"]);
    assert.equal(rows[0].refusal_signal, null);
    assert.equal(rows[0].response_received, true);
    assert.equal(rows[0].response_text, undefined);
  } finally {
    setCaptureRuntime();
  }
});

test("capture snapshots attribution and leaves historical batches unattributed", () => {
  const rows = [];
  const runtime = new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } }, {
    captureText: false, appRoot: "", skipFrames: [], textMaxBytes: DEFAULT_TEXT_MAX_BYTES,
  });
  const context = { userId: "person", tags: { customer_id: "before" } };
  const call = runtime.start("openai", "chat.completions", { model: "example-model" }, undefined, context);
  context.tags.customer_id = "after";
  context.userId = "after";
  runtime.finish(call, { choices: [] }, { stream: true });
  assert.equal(rows[0].user_id, "person");
  assert.deepEqual(rows[0].tags, { customer_id: "before" });
  const batch = runtime.start("openai", "batch.responses", { model: "example-model" }, undefined, context);
  runtime.finish(batch, { output: [] });
  assert.equal("user_id" in rows[1], false);
});

test("stream refusal survives a terminal usage-only chunk", async () => {
  const rows = [];
  setCaptureRuntime(
    new CaptureRuntime(
      {
        enqueue(row) {
          rows.push(row);
          return true;
        },
      },
      {
        captureText: false,
        appRoot: "",
        skipFrames: [],
        textMaxBytes: DEFAULT_TEXT_MAX_BYTES,
      },
    ),
  );
  const chunks = [
    { choices: [{ delta: { refusal: "policy" }, finish_reason: null }] },
    { choices: [{ delta: {}, finish_reason: "stop" }] },
    { choices: [], usage: { prompt_tokens: 3, completion_tokens: 1 } },
  ];
  const client = {
    chat: {
      completions: {
        create() {
          return {
            async *[Symbol.asyncIterator]() {
              yield* chunks;
            },
          };
        },
      },
    },
  };
  try {
    wrap(client, { provider: "openai" });
    for await (const chunk of client.chat.completions.create({
      model: "example-model",
      messages: [],
      stream: true,
    })) {
    }
    assert.equal(rows.length, 1);
    assert.equal(rows[0].refusal_signal, true);
    assert.deepEqual(rows[0].otel.finish_reasons, ["stop"]);
    assert.equal("availability" in rows[0], false);
    assert.equal(rows[0].input_tokens, 3);
  } finally {
    setCaptureRuntime();
  }
});


test("scoped refusal hint is inherited and native positive wins", async () => {
  const { contextSnapshot } = await import("../dist/context.js");
  const { modelEvidence } = await import("../dist/model-evidence.js");
  withContext({ refusalSignal: false }, () => {
    assert.equal(contextSnapshot().refusalSignal, false);
    assert.equal(modelEvidence({ response: { choices: [{ message: { refusal: "policy" }, finish_reason: "stop" }] }, refusalSignal: contextSnapshot().refusalSignal }).refusal_signal, true);
    withContext({ refusalSignal: true }, () => assert.equal(contextSnapshot().refusalSignal, true));
    assert.equal(contextSnapshot().refusalSignal, false);
  });
  assert.equal(contextSnapshot().refusalSignal, undefined);
});


test("evidence preserves raw multi-choice and prompt-block facts", async () => {
  const { modelEvidence } = await import("../dist/model-evidence.js");
  assert.deepEqual(modelEvidence({ response: { choices: [
    { finish_reason: "stop", message: { content: "private content" } },
    { finish_reason: "content_filter", message: {} }] },
    error: { status_code: 400, body: { error: { code: "structured_code", message: "private error" } } } }), {
      http_status_code: 400, error_code: "structured_code", refusal_signal: null, response_received: true,
      otel: { finish_reasons: ["stop", "content_filter"] },
    });
  assert.deepEqual(modelEvidence({ response: { promptFeedback: { blockReason: "SAFETY" } } }).otel.finish_reasons, ["SAFETY"]);
  assert.equal(modelEvidence({ response: { choices: [{ finish_reason: "stop", message: { content: "ok" } }] } }).refusal_signal, false);
  assert.equal(modelEvidence({ stream_chunks: [{ choices: [{ finish_reason: "stop", delta: {} }] }], stream_complete: true }).refusal_signal, null);
  assert.deepEqual(modelEvidence({ stream_chunks: [{ type: "response.refusal.delta" }] }), {
    http_status_code: null, error_code: null, refusal_signal: true, response_received: true,
  });
});


test('blank finish reason preserves lifecycle status', () => {
  const rows = [];
  const runtime = new CaptureRuntime({enqueue(row) { rows.push(row); return true; }},
    {captureText: false, appRoot: '', skipFrames: [], textMaxBytes: DEFAULT_TEXT_MAX_BYTES});
  for (const reason of ['', ' \t ', 'length']) {
    for (const [extra, expected] of [
      [{}, reason === 'length' ? 'length' : 'success'],
      [{error: new Error('synthetic failure'), stream: true}, 'error'],
      [{status: 'abandoned', stream: true}, 'abandoned'],
    ]) {
      runtime.finish(runtime.start('openai', 'chat.completions.create', {model: 'example-model'}),
        {choices: [{finish_reason: reason}]}, extra);
      const row = rows.at(-1);
      assert.equal(row.status, expected);
      if (extra.stream) assert.equal(row.usage_complete, false);
      if (reason.trim() !== reason) assert.equal(row.finish_reason_raw, reason);
    }
  }
});


test('completed search bookkeeping keeps response assessment', async () => {
  const { modelEvidence } = await import('../dist/model-evidence.js');
  const answer = {type: 'message', content: [{type: 'output_text', text: 'Example answer'}]};
  const search = {type: 'web_search_call', status: 'completed'};
  for (const [output, expected] of [
    [[search, answer], false],
    [[search, {type: 'message', content: [{type: 'refusal', refusal: 'Policy'}]}], true],
    [[search], null],
    [[{type: 'web_search_call', status: 'in_progress'}, answer], null],
    [[{type: 'unknown_item'}, answer], null],
  ]) assert.equal(modelEvidence({response: {status: 'completed', output}}).refusal_signal, expected);
});

test('verified policy error keeps evidence without content', () => {
  const rows = [];
  const runtime = new CaptureRuntime({enqueue(row) { rows.push(row); return true; }},
    {captureText: false, appRoot: '', skipFrames: [], textMaxBytes: DEFAULT_TEXT_MAX_BYTES});
  const error = Object.assign(new Error('Example policy error'), {status: 403, error: {
    code: 'user_blocked', type: 'permission_error', message: 'Access restricted for Repeated POLICY violations',
  }});
  runtime.finish(runtime.start('meta', 'responses', {model: 'example-model'}), undefined, {error});
  assert.equal(rows[0].refusal_signal, true);
  assert.equal(rows[0].response_received, true);
  assert.equal(rows[0].error_code, 'user_blocked');
  assert.equal(rows[0].response_text, undefined);
  assert.equal('refused' in rows[0], false);
  assert.equal('availability' in rows[0], false);
});

test('unverified policy errors remain unknown', async () => {
  const { modelEvidence } = await import('../dist/model-evidence.js');
  const policy = {code: 'user_blocked', type: 'permission_error', message: 'Access restricted for repeated policy violations'};
  for (const [provider, status, body] of [
    ['openai', 403, policy], ['meta', 401, policy],
    ['meta', 403, {...policy, message: 'Access denied'}],
    ['meta', 403, {...policy, code: 'permission_denied'}],
    ['meta', 403, {...policy, type: 'authentication_error'}],
  ]) assert.equal(modelEvidence({provider, error: {status, error: body}}).refusal_signal, null);
});


test('native searched response assessment', async () => {
  const { modelEvidence } = await import('../dist/model-evidence.js');
  for (const [response, expected] of [
    [{"status":"completed","output":[{"type":"search_results"},{"type":"reasoning","summary":[]}]},null],
    [{"stop_reason":"end_turn","content":[{"type":"server_tool_use","name":"web_search"},{"type":"web_search_tool_result"},{"type":"text","text":"Example answer"}]},false],
    [{"stop_reason":"end_turn","content":[{"type":"server_tool_use","name":"web_search"},{"type":"web_search_tool_result"}]},null],
    [{"stop_reason":"pause_turn","content":[{"type":"server_tool_use","name":"web_search"},{"type":"text","text":"Still searching"}]},null],
    [{"stop_reason":"end_turn","content":[{"type":"server_tool_use","name":"web_search"},{"type":"unknown_item"},{"type":"text","text":"Example answer"}]},null],
    [{"stop_reason":"refusal","content":[{"type":"web_search_tool_result"},{"type":"refusal","refusal":"Policy"}]},true],
    [{"status":"completed","output":[{"type":"search_results"},{"type":"message","content":[{"type":"output_text","text":"Example answer"}]}]},false],
    [{"status":"completed","output":[{"type":"search_results"}]},null],
    [{"status":"in_progress","output":[{"type":"search_results"},{"type":"message","content":[{"type":"output_text","text":"Partial answer"}]}]},null],
    [{"status":"completed","output":[{"type":"search_results"},{"type":"message","content":[{"type":"refusal","refusal":"Policy"}]}]},true],
    [{"status":"completed","steps":[{"type":"google_search_call"},{"type":"google_search_result"},{"type":"model_output","content":[{"type":"text","text":"Example answer"}]}]},false],
    [{"status":"completed","steps":[{"type":"user_input","content":[{"type":"text","text":"Example question"}]},{"type":"thought"},{"type":"model_output","content":[{"type":"text","text":"Example answer"}]},{"type":"google_search_call"},{"type":"google_search_result"}]},false],
    [{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"Example answer"}]},{"type":"thought"}]},false],
    [{"status":"in_progress","steps":[{"type":"model_output","content":[{"type":"text","text":"Partial answer"}]},{"type":"google_search_result"}]},null],
    [{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"Example answer"}]},{"type":"google_search_result"},{"type":"unknown_item"}]},null],
    [{"status":"completed","steps":[{"type":"google_search_result"}]},null],
    [{"status":"in_progress","steps":[{"type":"model_output","content":[{"type":"text","text":"Partial answer"}]}]},null],
    [{"status":"failed","steps":[{"type":"model_output","content":[{"type":"text","text":"Partial answer"}]}]},null],
    [{"status":"completed","steps":[{"type":"unknown_item"},{"type":"model_output","content":[{"type":"text","text":"Example answer"}]}]},null],
    [{"status":"completed","steps":[{"type":"model_output","content":[{"type":"unknown_item"}]}]},null],
    [{"status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"Earlier answer"}]},{"type":"user_input","content":[{"type":"text","text":"Next question"}]}]},null],
    [{"stop_reason":"end_turn","content":[{"type":"web_search_tool_result"},{"type":"thinking","thinking":"Searching"}]},null],
    [{"stop_reason":[],"content":[{"type":"text","text":"Example"}]},null],
    [{"stop_reason":{},"content":[{"type":"text","text":"Example"}]},null],
    [{"stop_reason":"end_turn","content":[{"type":[]}]},null],
    [{"status":"completed","steps":[{"type":[]},{"type":"model_output","content":[{"type":"text","text":"Example"}]}]},null],
  ]) {
    const facts = modelEvidence({response});
    assert.equal(facts.refusal_signal, expected);
    if (expected !== null) assert.equal(facts.response_received, true);
    if (expected === false) assert.equal(modelEvidence({response, stream_chunks: [], stream_complete: false}).refusal_signal, null);
  }
});
