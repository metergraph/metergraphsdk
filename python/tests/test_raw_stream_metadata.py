"""Raw events preserve terminal metadata without changing native values."""
import asyncio

import pytest

from metergraph._capture import AsyncStream, Options, Runtime, SyncStream


class Rows:
    def __init__(self):
        self.rows = []

    def enqueue(self, row):
        self.rows.append(row)
        return True


class Events:
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        return iter(self.chunks)

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def consume(provider, endpoint, chunks, is_async):
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=True))
    call = runtime.call_state(provider, endpoint, {"model": "example-model", "stream": True})
    if is_async:
        async def run():
            return [chunk async for chunk in AsyncStream(Events(chunks), call)]
        seen = asyncio.run(run())
    else:
        seen = list(SyncStream(Events(chunks), call))
    assert all(left is right for left, right in zip(seen, chunks))
    assert len(seen) == len(chunks)
    assert len(rows.rows) == 1
    return rows.rows[0]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("status,reason", [("completed", "stop"), ("incomplete", "length"), ("failed", "error")])
def test_responses_terminal_metadata(is_async, status, reason):
    response = {"id": "resp_synthetic", "status": status,
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 9, "output_tokens": 7},
                "output": [{"type": "function_call", "call_id": "call_synthetic",
                            "name": "lookup", "arguments": '{"key":"value"}'}]}
    chunks = [{"type": "response.output_text.delta", "delta": "Synthetic"},
              {"type": f"response.{status}", "response": response},
              {"type": "response.done"}]
    row = consume("openai", "responses", chunks, is_async)
    assert (row["input_tokens"], row["output_tokens"]) == (9, 7)
    assert row["finish_reason"] == reason
    assert row["request_id"] == "resp_synthetic"
    assert len(row["tool_calls"]) == 1
    assert row["tool_calls"][0]["arguments"] == {"key": "value"}
    assert row["text_truncated"] is False


@pytest.mark.parametrize("is_async", [False, True])
def test_anthropic_latest_usage_and_caches(is_async):
    chunks = [{"type": "message_start", "message": {"usage": {
        "input_tokens": 9, "output_tokens": 0, "cache_read_input_tokens": 4,
        "cache_creation_input_tokens": 3,
        "cache_creation": {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 2}}}},
        {"type": "message_delta", "usage": {"output_tokens": 3}},
        {"type": "message_delta", "usage": {"output_tokens": 7, "cache_read_input_tokens": 0}},
        {"type": "message_stop"}]
    row = consume("anthropic", "messages", chunks, is_async)
    assert (row["input_tokens"], row["output_tokens"]) == (9, 7)
    assert (row["cache_read_tokens"], row["cache_write_tokens"]) == (0, 3)
    assert (row["cache_write_5m_tokens"], row["cache_write_1h_tokens"]) == (1, 2)


@pytest.mark.parametrize("status", ["abandoned", "error"])
@pytest.mark.parametrize("provider,endpoint,chunks", [
    ("openai", "responses", [{"type": "response.created", "response": {
        "status": "in_progress", "usage": {"input_tokens": 9}}}]),
    ("anthropic", "messages", [{"type": "message_start", "message": {
        "usage": {"input_tokens": 9, "output_tokens": 0}}}]),
])
def test_partial_stream_does_not_fabricate_completion(status, provider, endpoint, chunks):
    from metergraph._capture import _StreamState
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False))
    state = _StreamState(Events(chunks), runtime.call_state(provider, endpoint, {"model": "example-model"}))
    for chunk in chunks:
        state.chunk(chunk)
    state.finish(status=status, error=RuntimeError("synthetic") if status == "error" else None)
    assert len(rows.rows) == 1
    row = rows.rows[0]
    assert row["status"] == status
    assert row["input_tokens"] == (9 if provider == "anthropic" else None)
    assert row["output_tokens"] == (0 if provider == "anthropic" else None)


@pytest.mark.parametrize("is_async", [False, True])
def test_native_raw_responses_http_stream(is_async):
    import json
    import httpx
    import metergraph
    from openai import AsyncOpenAI, OpenAI
    from metergraph._capture import set_runtime

    response = {"id": "resp_synthetic", "object": "response", "created_at": 0,
                "model": "example-model", "status": "completed", "output": [],
                "usage": {"input_tokens": 9, "output_tokens": 7, "total_tokens": 16}}
    event = {"type": "response.completed", "sequence_number": 0, "response": response}
    wire = f"event: response.completed\ndata: {json.dumps(event)}\n\n"
    def reply(request):
        return httpx.Response(200, text=wire, headers={"content-type": "text/event-stream"})
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False)))
    try:
        if is_async:
            async def run():
                async with AsyncOpenAI(api_key="test", max_retries=0,
                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply))) as client:
                    stream = await metergraph.wrap(client).responses.create(model="example-model", input="Synthetic", stream=True)
                    return [event async for event in stream]
            seen = asyncio.run(run())
        else:
            with OpenAI(api_key="test", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(reply))) as client:
                seen = list(metergraph.wrap(client).responses.create(model="example-model", input="Synthetic", stream=True))
        assert seen[0].response.id == "resp_synthetic"
        assert len(rows.rows) == 1
        assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 7)
    finally:
        set_runtime(None)


@pytest.mark.parametrize("is_async", [False, True])
def test_anthropic_helper_final_usage_is_authoritative(is_async):
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=True))
    final = {"id": "msg_synthetic", "usage": {"input_tokens": 11, "output_tokens": 8},
             "content": [{"type": "tool_use", "id": "call_synthetic", "name": "lookup", "input": {"key": "value"}}]}
    chunks = [{"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 0}}},
              {"type": "content_block_start", "index": 0, "content_block": {
                  "type": "tool_use", "id": "call_synthetic", "name": "lookup", "input": {}}},
              {"type": "content_block_delta", "index": 0, "delta": {
                  "type": "input_json_delta", "partial_json": '{"key":"value"}'}},
              {"type": "message_delta", "usage": {"output_tokens": 7}}, {"type": "message_stop"}]
    class Helper(Events):
        def get_final_message(self):
            return final
    call = runtime.call_state("anthropic", "messages.stream", {"model": "example-model"})
    if is_async:
        async def run():
            stream = AsyncStream(Helper(chunks), call)
            assert len([event async for event in stream]) == len(chunks)
            assert await stream.get_final_message() is final
        # Native async helpers return awaitables.
        async def get_final_message(self):
            return final
        Helper.get_final_message = get_final_message
        asyncio.run(run())
    else:
        stream = SyncStream(Helper(chunks), call)
        assert len(list(stream)) == len(chunks)
        assert stream.get_final_message() is final
    assert len(rows.rows) == 1
    assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (11, 8)
    assert len(rows.rows[0]["tool_calls"]) == 1
    assert rows.rows[0]["tool_calls"][0]["arguments"] == {"key": "value"}
    assert rows.rows[0]["text_truncated"] is False


def test_responses_gateway_creator_does_not_change_wire_metadata():
    from types import SimpleNamespace
    import metergraph
    from metergraph._capture import set_runtime

    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False)))
    events = [{"type": "response.completed", "response": {
        "id": "resp_synthetic", "status": "completed", "output": [],
        "usage": {"input_tokens": 9, "output_tokens": 7}}}]
    client = SimpleNamespace(base_url="https://ai-gateway.vercel.sh/v1",
        responses=SimpleNamespace(create=lambda **kwargs: iter(events)))
    try:
        seen = list(metergraph.wrap(client).responses.create(model="anthropic/example-model", input="Synthetic", stream=True))
        assert seen[0] is events[0]
        assert len(rows.rows) == 1
        assert rows.rows[0]["provider"] == "anthropic"
        assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 7)
    finally:
        set_runtime(None)


@pytest.mark.parametrize("is_async", [False, True])
def test_unrecognized_responses_event_does_not_supply_terminal_usage(is_async):
    row = consume("openai", "responses", [{"type": "response.unknown", "response": {
        "status": "completed", "usage": {"input_tokens": 9, "output_tokens": 7}}}], is_async)
    assert row["input_tokens"] is None
    assert row["output_tokens"] is None


@pytest.mark.parametrize("is_async", [False, True])
def test_native_raw_anthropic_http_stream(is_async):
    import json
    import httpx
    import metergraph
    from anthropic import Anthropic, AsyncAnthropic
    from metergraph._capture import set_runtime

    events = [
        {"type": "message_start", "message": {"id": "msg_synthetic", "type": "message",
            "role": "assistant", "content": [], "model": "example-model", "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 0}}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 7}}, {"type": "message_stop"}]
    wire = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    def reply(request):
        return httpx.Response(200, text=wire, headers={"content-type": "text/event-stream"})
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False)))
    params = {"model": "example-model", "max_tokens": 16,
              "messages": [{"role": "user", "content": "Synthetic"}], "stream": True}
    try:
        if is_async:
            async def run():
                async with AsyncAnthropic(api_key="test", max_retries=0,
                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply))) as client:
                    stream = await metergraph.wrap(client).messages.create(**params)
                    return [event async for event in stream]
            seen = asyncio.run(run())
        else:
            with Anthropic(api_key="test", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(reply))) as client:
                seen = list(metergraph.wrap(client).messages.create(**params))
        assert [event.type for event in seen] == [event["type"] for event in events]
        assert len(rows.rows) == 1
        assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 7)
    finally:
        set_runtime(None)


@pytest.mark.parametrize("is_async", [False, True])
def test_gateway_chat_does_not_unwrap_responses_shaped_metadata(is_async):
    row = consume("anthropic", "chat.completions", [{"type": "response.completed", "response": {
        "status": "completed", "usage": {"input_tokens": 9, "output_tokens": 7}}}], is_async)
    assert row["input_tokens"] is None
    assert row["output_tokens"] is None


@pytest.mark.parametrize("is_async", [False, True])
def test_iterator_error_keeps_identity_and_partial_anthropic_usage(is_async):
    failure = RuntimeError("synthetic stream failure")
    event = {"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 0}}}
    class Broken(Events):
        def __iter__(self):
            yield event
            raise failure

        async def __aiter__(self):
            yield event
            raise failure
    rows = Rows()
    call = Runtime(rows, Options(capture_text=False)).call_state("anthropic", "messages", {"model": "example-model"})
    if is_async:
        async def run():
            stream = AsyncStream(Broken([]), call)
            assert await anext(stream) is event
            with pytest.raises(RuntimeError) as caught:
                await anext(stream)
            assert caught.value is failure
        asyncio.run(run())
    else:
        stream = SyncStream(Broken([]), call)
        assert next(stream) is event
        with pytest.raises(RuntimeError) as caught:
            next(stream)
        assert caught.value is failure
    assert len(rows.rows) == 1
    assert rows.rows[0]["status"] == "error"
    assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 0)


def test_native_anthropic_close_keeps_http_closure_and_partial_usage():
    import json
    import httpx
    import metergraph
    from anthropic import Anthropic
    from metergraph._capture import set_runtime

    closed = []
    event = {"type": "message_start", "message": {"id": "msg_synthetic", "type": "message",
        "role": "assistant", "content": [], "model": "example-model", "stop_reason": None,
        "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 0}}}
    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield f"event: message_start\ndata: {json.dumps(event)}\n\n".encode()
            yield b": lookahead\n\n"

        def close(self):
            closed.append(True)
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False)))
    try:
        with Anthropic(api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"})))) as client:
            stream = metergraph.wrap(client).messages.create(model="example-model", max_tokens=16,
                messages=[{"role": "user", "content": "Synthetic"}], stream=True)
            assert next(stream).type == "message_start"
            stream.close()
            assert closed == [True]
            assert stream.response.is_closed
        assert len(rows.rows) == 1
        assert rows.rows[0]["status"] == "abandoned"
        assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 0)
    finally:
        set_runtime(None)


@pytest.mark.parametrize("status", ["error", "abandoned"])
def test_observed_responses_terminal_survives_explicit_status(status):
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False))
    event = {"type": "response.completed", "response": {"status": "completed",
        "usage": {"input_tokens": 9, "output_tokens": 7}, "output": []}}
    runtime.call_state("openai", "responses", {"model": "example-model"}).finish(
        event, stream=True, stream_chunks=[event], status=status)
    assert rows.rows[0]["status"] == status
    assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 7)


def test_stream_normalization_keeps_explicit_usage_and_helper_precedence():
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False))
    event = {"type": "response.completed", "response": {"usage": {"input_tokens": 9, "output_tokens": 7}}}
    runtime.call_state("openai", "responses", {}).finish(
        {"usage": {"input_tokens": 11, "output_tokens": 8}}, stream=True, stream_chunks=[event])
    assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (11, 8)
    runtime.call_state("anthropic", "messages", {}).finish(
        {"type": "message_stop"}, stream=True, stream_chunks=[
            {"type": "message_start", "message": {"usage": {"input_tokens": 9}}}],
        normalized_usage={"input_tokens": 12})
    assert rows.rows[1]["input_tokens"] == 12
    runtime.call_state("openai", "responses", {}).finish(event, stream_chunks=[event])
    assert rows.rows[2]["input_tokens"] is None


def test_optional_unreadable_chunks_do_not_erase_stream_metadata():
    from metergraph._capture import _anthropic_stream_usage, _stream_response
    class Unreadable:
        @property
        def type(self):
            raise RuntimeError("synthetic inspection failure")
    class UnreadableUsage:
        type = "message_delta"
        @property
        def usage(self):
            raise RuntimeError("synthetic inspection failure")
    final = {"usage": {"input_tokens": 9}}
    assert _stream_response("responses", {"type": "response.done"}, [
        {"type": "response.completed", "response": final}, Unreadable()]) is final
    assert _anthropic_stream_usage({}, [
        {"type": "message_start", "message": final}, Unreadable(), UnreadableUsage(),
        {"type": "message_delta", "usage": {"output_tokens": 7}}]) == {"input_tokens": 9, "output_tokens": 7}


@pytest.mark.parametrize("malformed", [None, "invalid", 3, True, []])
def test_malformed_terminal_body_does_not_hide_earlier_valid_response(malformed):
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False))
    valid = {"type": "response.completed", "response": {"status": "completed", "output": [],
        "usage": {"input_tokens": 9, "output_tokens": 7}}}
    invalid = {"type": "response.completed", "response": malformed}
    runtime.call_state("openai", "responses", {}).finish(invalid, stream=True, stream_chunks=[valid, invalid])
    assert len(rows.rows) == 1
    assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (9, 7)
