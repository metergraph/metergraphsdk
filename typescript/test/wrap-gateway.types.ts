// Compile-time contract for wrap()'s gateway option. Compiled by `npm run
// test:types`; the @ts-expect-error lines fail the build if the rejection stops
// working.
import { wrap, recordBatchResult } from "../dist/index.js";
import type { WrapOptions } from "../dist/index.js";

declare const client: {
  chat: { completions: { create(args: unknown): Promise<unknown> } };
};

// The client type (and return identity) is preserved across every form.
const a: typeof client = wrap(client);
const b: typeof client = wrap(client, "openai"); // provider-string overload remains
const c: typeof client = wrap(client, { gateway: "openrouter" });
const d: typeof client = wrap(client, { provider: "openai", gateway: "openrouter" });
const e: typeof client = wrap(client, { provider: "anthropic" });

// An unsupported gateway value is rejected.
// @ts-expect-error gateway must be "openrouter"
wrap(client, { gateway: "portkey" });

// A provider that contradicts the gateway is rejected.
// @ts-expect-error a non-openai provider cannot combine with gateway
wrap(client, { provider: "anthropic", gateway: "openrouter" });

// An explicit compatible-provider identity retains the client type.
const f: typeof client = wrap(client, "example-provider");

// WrapOptions is usable as a named public type.
const options: WrapOptions = { provider: "openai", gateway: "openrouter" };

void a;
void b;
void c;
void d;
void e;
void f;
void options;

const item = { batchId: "example-batch", customId: "example-item", request: { model: "example-model" }, response: {} };
recordBatchResult({ ...item, provider: "google" });
recordBatchResult({ ...item, provider: "anthropic" });
recordBatchResult({ ...item, provider: "openai", endpoint: "responses" });
// @ts-expect-error OpenAI failures also need an explicit inference endpoint
recordBatchResult({ ...item, provider: "openai" });
// @ts-expect-error file downloads are not inference endpoints
recordBatchResult({ ...item, provider: "openai", endpoint: "files.content" });
