import assert from 'node:assert/strict';
import test from 'node:test';
import { CaptureRuntime } from '../dist/capture.js';
import { wrap, setCaptureRuntime } from '../dist/wrap.js';

async function consume(t, provider, chunks, helper) {
  const rows = [];
  setCaptureRuntime(new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } },
    { captureText: true, appRoot: '', skipFrames: [], textMaxBytes: 100_000 }));
  t.after(() => setCaptureRuntime());
  const stream = { async *[Symbol.asyncIterator]() { yield* chunks; } };
  if (helper) stream.finalMessage = async () => helper;
  const client = wrap(provider === 'openai'
    ? { responses: { create() { return stream; } } }
    : { messages: { create() { return stream; } } }, provider);
  const result = provider === 'openai'
    ? await client.responses.create({ model: 'example-model', stream: true })
    : await client.messages.create({ model: 'example-model', stream: true });
  const seen = [];
  for await (const event of result) seen.push(event);
  assert.equal(seen.length, chunks.length);
  seen.forEach((event, index) => assert.equal(event, chunks[index]));
  assert.equal(rows.length, 1);
  return rows[0];
}

for (const [status, reason] of [['completed', 'stop'], ['incomplete', 'length'], ['failed', 'error']]) {
  test(`raw Responses ${status} preserves terminal usage and tools`, async t => {
    const response = { id: 'resp_synthetic', status,
      incomplete_details: { reason: 'max_output_tokens' },
      usage: { input_tokens: 9, output_tokens: 7 },
      output: [{ type: 'function_call', call_id: 'call_synthetic', name: 'lookup', arguments: '{"key":"value"}' }] };
    const row = await consume(t, 'openai', [
      { type: 'response.output_text.delta', delta: 'Synthetic' },
      { type: `response.${status}`, response }, { type: 'response.done' },
    ]);
    assert.equal(row.input_tokens, 9);
    assert.equal(row.output_tokens, 7);
    assert.equal(row.finish_reason, reason);
    assert.equal(row.request_id, 'resp_synthetic');
    assert.equal(row.tool_calls.length, 1);
    assert.deepEqual(row.tool_calls[0].arguments, { key: 'value' });
    assert.equal(row.text_truncated, false);
  });
}

test('raw Anthropic usage replaces cumulative counts and preserves cache fields', async t => {
  const row = await consume(t, 'anthropic', [
    { type: 'message_start', message: { usage: { input_tokens: 9, output_tokens: 0,
      cache_read_input_tokens: 4, cache_creation_input_tokens: 3,
      cache_creation: { ephemeral_5m_input_tokens: 1, ephemeral_1h_input_tokens: 2 } } } },
    { type: 'message_delta', usage: { output_tokens: 3 } },
    { type: 'message_delta', usage: { output_tokens: 7, cache_read_input_tokens: 0 } },
    { type: 'message_stop' },
  ]);
  assert.equal(row.input_tokens, 9);
  assert.equal(row.output_tokens, 7);
  assert.equal(row.cache_read_tokens, 0);
  assert.equal(row.cache_write_tokens, 3);
  assert.equal(row.cache_write_5m_tokens, 1);
  assert.equal(row.cache_write_1h_tokens, 2);
});

test('native raw Responses client retains parsed HTTP events', async t => {
  const { default: OpenAI } = await import('openai');
  const rows = [];
  setCaptureRuntime(new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } },
    { captureText: false, appRoot: '', skipFrames: [], textMaxBytes: 100_000 }));
  t.after(() => setCaptureRuntime());
  const response = { id: 'resp_synthetic', object: 'response', created_at: 0,
    model: 'example-model', status: 'completed', output: [],
    usage: { input_tokens: 9, output_tokens: 7, total_tokens: 16 } };
  const event = { type: 'response.completed', sequence_number: 0, response };
  const client = wrap(new OpenAI({ apiKey: 'test', maxRetries: 0,
    fetch: async () => new Response(`event: response.completed\ndata: ${JSON.stringify(event)}\n\n`,
      { headers: { 'content-type': 'text/event-stream' } }) }));
  const seen = [];
  for await (const value of await client.responses.create({ model: 'example-model', input: 'Synthetic', stream: true })) seen.push(value);
  assert.equal(seen[0].response.id, 'resp_synthetic');
  assert.equal(rows.length, 1);
  assert.equal(rows[0].input_tokens, 9);
  assert.equal(rows[0].output_tokens, 7);
});

test('Anthropic helper final usage remains authoritative and captures once', async t => {
  const final = { id: 'msg_synthetic', usage: { input_tokens: 11, output_tokens: 8 },
    content: [{ type: 'tool_use', id: 'call_synthetic', name: 'lookup', input: { key: 'value' } }] };
  const row = await consume(t, 'anthropic', [
    { type: 'message_start', message: { usage: { input_tokens: 9, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'call_synthetic', name: 'lookup', input: {} } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"key":"value"}' } },
    { type: 'message_delta', usage: { output_tokens: 7 } }, { type: 'message_stop' },
  ], final);
  assert.equal(row.input_tokens, 11);
  assert.equal(row.output_tokens, 8);
  assert.equal(row.tool_calls.length, 1);
  assert.deepEqual(row.tool_calls[0].arguments, { key: 'value' });
  assert.equal(row.text_truncated, false);
});

test('unrecognized Responses event does not supply terminal usage', async t => {
  const row = await consume(t, 'openai', [{ type: 'response.unknown', response: {
    status: 'completed', usage: { input_tokens: 9, output_tokens: 7 },
  } }]);
  assert.equal(row.input_tokens, undefined);
  assert.equal(row.output_tokens, undefined);
});

test('native raw Anthropic client preserves parsed HTTP events', async t => {
  const { default: Anthropic } = await import('@anthropic-ai/sdk');
  const rows = [];
  setCaptureRuntime(new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } },
    { captureText: false, appRoot: '', skipFrames: [], textMaxBytes: 100_000 }));
  t.after(() => setCaptureRuntime());
  const events = [
    { type: 'message_start', message: { id: 'msg_synthetic', type: 'message', role: 'assistant',
      content: [], model: 'example-model', stop_reason: null, stop_sequence: null,
      usage: { input_tokens: 9, output_tokens: 0 } } },
    { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 7 } },
    { type: 'message_stop' },
  ];
  const wire = events.map(event => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  const client = wrap(new Anthropic({ apiKey: 'test', maxRetries: 0,
    fetch: async () => new Response(wire, { headers: { 'content-type': 'text/event-stream' } }) }));
  const seen = [];
  for await (const event of await client.messages.create({ model: 'example-model', max_tokens: 16,
    messages: [{ role: 'user', content: 'Synthetic' }], stream: true })) seen.push(event);
  assert.deepEqual(seen.map(event => event.type), events.map(event => event.type));
  assert.equal(rows.length, 1);
  assert.equal(rows[0].input_tokens, 9);
  assert.equal(rows[0].output_tokens, 7);
});

test('gateway chat does not unwrap Responses shaped events', async t => {
  const rows = [];
  const capture = new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } },
    { captureText: false, appRoot: '', skipFrames: [], textMaxBytes: 100_000 });
  const event = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 9, output_tokens: 7 } } };
  capture.finish(capture.start('anthropic', 'chat.completions', { model: 'example-model' }), event,
    { stream: true, responseChunks: [event] });
  assert.equal(rows[0].input_tokens, undefined);
  assert.equal(rows[0].output_tokens, undefined);
});

for (const mode of ['close', 'error']) {
  test(`raw Anthropic ${mode} retains native behavior and partial usage`, async t => {
    const rows = [];
    setCaptureRuntime(new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } },
      { captureText: false, appRoot: '', skipFrames: [], textMaxBytes: 100_000 }));
    t.after(() => setCaptureRuntime());
    const failure = new Error('synthetic stream failure');
    const event = { type: 'message_start', message: { usage: { input_tokens: 9, output_tokens: 0 } } };
    let closes = 0;
    const native = { close() { closes++; return 'closed'; }, async *[Symbol.asyncIterator]() { yield event; throw failure; } };
    const client = wrap({ messages: { create() { return native; } } }, 'anthropic');
    const stream = await client.messages.create({ model: 'example-model', stream: true });
    const iterator = stream[Symbol.asyncIterator]();
    assert.equal((await iterator.next()).value, event);
    if (mode === 'close') {
      assert.equal(stream.close(), 'closed');
      assert.equal(closes, 1);
    } else {
      await assert.rejects(iterator.next(), error => error === failure);
    }
    assert.equal(rows.length, 1);
    assert.equal(rows[0].status, mode === 'close' ? 'abandoned' : 'error');
    assert.equal(rows[0].input_tokens, 9);
    assert.equal(rows[0].output_tokens, 0);
  });
}

function record(provider, endpoint, response, extra) {
  const rows = [];
  const capture = new CaptureRuntime({ enqueue(row) { rows.push(row); return true; } },
    { captureText: false, appRoot: '', skipFrames: [], textMaxBytes: 100_000 });
  capture.finish(capture.start(provider, endpoint, {}), response, extra);
  assert.equal(rows.length, 1);
  return rows[0];
}

for (const status of ['error', 'abandoned']) {
  test(`observed Responses terminal survives explicit ${status} status`, () => {
    const event = { type: 'response.completed', response: { status: 'completed', output: [], usage: { input_tokens: 9, output_tokens: 7 } } };
    const row = record('openai', 'responses', event, { stream: true, responseChunks: [event], status });
    assert.equal(row.status, status);
    assert.equal(row.input_tokens, 9);
    assert.equal(row.output_tokens, 7);
  });
}

test('stream metadata preserves helper and explicit usage precedence and ignores non-stream/evidence chunks', () => {
  const event = { type: 'response.completed', response: { usage: { input_tokens: 9, output_tokens: 7 } } };
  const helper = record('openai', 'responses', { usage: { input_tokens: 11, output_tokens: 8 } }, { stream: true, responseChunks: [event] });
  assert.equal(helper.input_tokens, 11);
  assert.equal(helper.output_tokens, 8);
  assert.equal(record('anthropic', 'messages', { type: 'message_stop' }, {
    stream: true, responseChunks: [{ type: 'message_start', message: { usage: { input_tokens: 9 } } }],
    normalizedUsage: { input_tokens: 12 },
  }).input_tokens, 12);
  assert.equal(record('openai', 'responses', event, { responseChunks: [event] }).input_tokens, undefined);
  assert.equal(record('openai', 'responses', { type: 'response.done' }, { stream: true, evidenceChunks: [event] }).input_tokens, undefined);
});

test('unreadable optional items do not erase terminal or accumulated usage', () => {
  const unreadable = () => {
    let reads = 0;
    return { get type() { if (reads++ === 0) throw new Error('synthetic inspection failure'); return undefined; } };
  };
  const event = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 9, output_tokens: 7 } } };
  assert.equal(record('openai', 'responses', { type: 'response.done' }, {
    stream: true, responseChunks: [event, unreadable()],
  }).input_tokens, 9);
  let usageReads = 0;
  const brokenUsage = { type: 'message_delta', get usage() {
    if (usageReads++ === 0) throw new Error('synthetic inspection failure'); return undefined;
  } };
  const row = record('anthropic', 'messages', { type: 'message_stop' }, { stream: true, responseChunks: [
    { type: 'message_start', message: { usage: { input_tokens: 9 } } }, unreadable(), brokenUsage,
    { type: 'message_delta', usage: { output_tokens: 7 } },
  ] });
  assert.equal(row.input_tokens, 9);
  assert.equal(row.output_tokens, 7);
});

test('malformed terminal body does not hide earlier valid response', () => {
  const valid = { type: 'response.completed', response: { status: 'completed', output: [], usage: { input_tokens: 9, output_tokens: 7 } } };
  for (const malformed of [null, 'invalid', 3, true, []]) {
    const invalid = { type: 'response.completed', response: malformed };
    const row = record('openai', 'responses', invalid, { stream: true, responseChunks: [valid, invalid] });
    assert.equal(row.input_tokens, 9);
    assert.equal(row.output_tokens, 7);
  }
});
