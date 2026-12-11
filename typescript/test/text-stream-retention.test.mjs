import assert from 'node:assert/strict';
import test from 'node:test';
import { setCaptureRuntime, wrap } from '../dist/wrap.js';
import { recordingRuntime } from './support/instrumentation-doubles.mjs';
import { trace } from '../dist/context.js';

function chunk(content = 'abcdefgh', extra = {}) {
  return { id: 'chat_synthetic', object: 'chat.completion.chunk', created: 1,
    model: 'synthetic-model', choices: [{ index: 0, delta: { content }, finish_reason: null }], ...extra };
}

async function captureChunks(t, values, options = {}, captureOverride) {
  const { runtime, rows } = recordingRuntime(options);
  let captured;
  const finish = runtime.finish.bind(runtime);
  runtime.finish = (state, response, extra) => { captured = extra; return finish(state, response, extra); };
  setCaptureRuntime(runtime);
  t.after(() => setCaptureRuntime());
  const stream = { async *[Symbol.asyncIterator]() { yield* values; } };
  const client = wrap({ chat: { completions: { create: async () => stream } } }, 'openai');
  const consume = async () => {
    const observed = [];
    for await (const value of await client.chat.completions.create({ model: 'synthetic-model', stream: true, stream_options: { include_usage: true } })) observed.push(value);
    assert.deepEqual(observed, values);
    for (let i = 0; i < values.length; i++) assert.equal(observed[i], values[i]);
  };
  if (captureOverride === undefined) await consume();
  else await trace('synthetic-stream', consume, { captureText: captureOverride });
  return { captured, row: rows[0] };
}

for (const laterTier of [undefined, 'default']) {
  test(`interleaved tierless/special evidence preserves tier ${laterTier ?? 'priority'}`, async t => {
    const refusal = { choices: [{ delta: { refusal: 'synthetic refusal' }, finish_reason: 'stop' }], service_tier: 'priority' };
    const { row, captured } = await captureChunks(t, [chunk('', { service_tier: 'flex' }), refusal,
      chunk('text', { service_tier: laterTier }), { choices: [], usage: { prompt_tokens: 3, completion_tokens: 2 } }]);
    assert.equal(row.service_tier, laterTier ?? 'priority');
    assert.equal(row.refusal_signal, true);
    assert.equal(row.input_tokens, 3);
    assert.equal(row.output_tokens, 2);
    assert.ok(row.otel.finish_reasons.includes('stop'));
    assert.equal(captured.responseChunks[1], refusal);
  });
}

test('unknown fields and fragmented tools retain native evidence', async t => {
  const unknown = chunk('text', { future_metadata: { synthetic: true } });
  const tool = { choices: [{ delta: { tool_calls: [{ index: 0, id: 'tool_synthetic', function: { name: 'lookup', arguments: '{"key":' } }] } }] };
  const toolEnd = { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '"value"}' } }] }, finish_reason: 'tool_calls' }] };
  const { row, captured } = await captureChunks(t, [unknown, tool, toolEnd]);
  assert.deepEqual(captured.responseChunks, [unknown, tool, toolEnd]);
  assert.deepEqual(row.tool_calls[0].arguments, { key: 'value' });
});

test('multiple choices and classifier exceptions keep native evidence', async t => {
  const multiple = chunk();
  multiple.choices.push({ delta: { refusal: 'synthetic refusal' } });
  const opaque = new Proxy(chunk(), { ownKeys() { throw new Error('cannot enumerate'); } });
  const { captured } = await captureChunks(t, [multiple, opaque]);
  assert.equal(captured.responseChunks[0], multiple);
  assert.equal(captured.responseChunks[1], opaque);
});

test('native null fields do not prevent text compaction', async t => {
  const value = chunk();
  Object.assign(value, { usage: null, system_fingerprint: null });
  Object.assign(value.choices[0], { logprobs: null });
  Object.assign(value.choices[0].delta, { refusal: null, tool_calls: null, function_call: null });
  const { captured } = await captureChunks(t, [value]);
  assert.deepEqual(captured.responseChunks, [{ choices: [] }]);
});

test('blank native tier does not fall back to an alternate spelling', async t => {
  const { row } = await captureChunks(t, [
    chunk('text', { service_tier: '', serviceTier: 'flex' }),
    { choices: [], usage: { prompt_tokens: 3, completion_tokens: 2 } },
  ]);
  assert.equal(row.service_tier, undefined);
});

test('default obfuscation padding compacts without mutating provider chunks', async t => {
  const values = Array.from({ length: 100 }, () => chunk('text', { obfuscation: 'synthetic-padding' }));
  const { row, captured } = await captureChunks(t, values);
  assert.deepEqual(captured.responseChunks, [{ choices: [] }]);
  assert.ok(values.every(value => value.obfuscation === 'synthetic-padding'));
  assert.equal(JSON.parse(row.response_text).content, 'text'.repeat(100));
  assert.equal(row.response_received, true);
});

test('nonstring obfuscation keeps native evidence', async t => {
  const value = chunk('text', { obfuscation: { future_metadata: true } });
  const { captured } = await captureChunks(t, [value]);
  assert.equal(captured.responseChunks[0], value);
});

test('redactor receives full text before truncation', async t => {
  const observed = [];
  const { row } = await captureChunks(t, Array.from({ length: 100 }, () => chunk()), {
    textMaxBytes: 128,
    redact(text, kind) { if (kind === 'response') observed.push(JSON.parse(text).content); return text; },
  });
  assert.deepEqual(observed, ['abcdefgh'.repeat(100)]);
  assert.equal(row.text_truncated, true);
});

for (const captureText of [false, true]) {
  test(`context capture override ${captureText} controls retained text`, async t => {
    const { captured } = await captureChunks(t, [chunk()], { captureText: !captureText }, captureText);
    assert.equal(captured.responseText, captureText ? 'abcdefgh' : undefined);
  });
}

for (const captureText of [false, true]) {
  test(`ordinary chat deltas retain compact evidence with captureText=${captureText}`, async t => {
    const { runtime, rows } = recordingRuntime({ captureText });
    let captured;
    const finish = runtime.finish.bind(runtime);
    runtime.finish = (state, response, extra) => {
      captured = extra;
      return finish(state, response, extra);
    };
    setCaptureRuntime(runtime);
    t.after(() => setCaptureRuntime());
    let yielded = 0;
    const stream = { async *[Symbol.asyncIterator]() {
      for (let i = 0; i < 4096; i++) {
        const value = chunk('abcdefgh', { service_tier: 'flex' });
        yield value;
        assert.equal(last, value);
      }
    } };
    let last;
    const client = wrap({ chat: { completions: { create: async () => stream } } }, 'openai');
    for await (const value of await client.chat.completions.create({ model: 'synthetic-model', stream: true })) {
      last = value;
      yielded++;
    }
    assert.equal(yielded, 4096);
    assert.equal(captured.responseChunks.length, 1);
    assert.equal(captured.responseText, captureText ? 'abcdefgh'.repeat(4096) : undefined);
    assert.equal(rows[0].response_received, true);
    assert.equal(rows[0].service_tier, 'flex');
  });
}
