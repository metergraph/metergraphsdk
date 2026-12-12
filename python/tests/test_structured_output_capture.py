"""Typed convenience inputs retain the schema the native client sends."""

import asyncio
import copy
import json
from typing import Literal

import httpx
import metergraph
import pytest
from metergraph import _capture
from metergraph._capture import Options, Runtime
from metergraph._template import template_hash
from openai import APIConnectionError, AsyncOpenAI, OpenAI
from pydantic import BaseModel


class Detail(BaseModel):
    label: str
    note: str | None


class TypedAnswer(BaseModel):
    state: Literal["accept", "reject"]
    detail: Detail
    labels: list[str]
    count: int = 0


ANSWER = {
    "state": "accept",
    "detail": {"label": "synthetic", "note": None},
    "labels": ["one"],
    "count": 0,
}


class Rows:
    def __init__(self):
        self.rows = []

    def enqueue(self, row):
        self.rows.append(row)
        return True


@pytest.mark.parametrize(
    "mode", ["chat", "beta-chat", "responses", "stream", "stream-final", "stream-until"]
)
@pytest.mark.parametrize("is_async", [False, True])
def test_native_parse_schema_matches_wire_without_changing_native_result(
    mode, is_async
):
    is_chat = mode in {"chat", "beta-chat"}
    is_stream = mode.startswith("stream")
    wire = []
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(capture_text=True)))
    options = {"model": "gpt-test"}
    text = {"verbosity": "low"}
    if is_chat:
        options.update(
            messages=[{"role": "user", "content": "Synthetic"}],
            response_format=TypedAnswer,
        )
    else:
        options.update(input="Synthetic", text_format=TypedAnswer, text=text)

    def reply(request):
        wire.append(json.loads(request.content))
        if is_chat:
            body = {
                "id": "chatcmpl_synthetic",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(ANSWER)},
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "total_tokens": 7,
                },
            }
        else:
            body = {
                "id": "resp_synthetic",
                "object": "response",
                "created_at": 0,
                "model": "gpt-test",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_synthetic",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(ANSWER),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
            }
        if wire[-1].get("stream"):
            events = [
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {
                        **body,
                        "status": "in_progress",
                        "output": [],
                        "usage": None,
                    },
                },
                {"type": "response.completed", "sequence_number": 1, "response": body},
            ]
            return httpx.Response(
                200,
                text="".join(
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    for event in events
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=body)

    # Older native clients add text.format to the caller's dictionary. Compare
    # against that client's unwrapped behavior instead of changing its contract.
    native_options = copy.deepcopy(options)
    if not is_chat:
        with OpenAI(
            api_key="synthetic",
            base_url="http://127.0.0.1:1/v1",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(reply)),
        ) as native:
            native.responses.parse(**native_options)
        wire.clear()
    expected_hash = template_hash(native_options)

    try:
        if is_async:

            async def run():
                async with AsyncOpenAI(
                    api_key="synthetic",
                    base_url="http://127.0.0.1:1/v1",
                    max_retries=0,
                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
                ) as client:
                    client = metergraph.wrap(client)
                    if is_chat:
                        completions = (
                            client.chat.completions
                            if mode == "chat"
                            else client.beta.chat.completions
                        )
                        return await completions.parse(**options)
                    if mode == "responses":
                        return await client.responses.parse(**options)
                    async with client.responses.stream(**options) as stream:
                        if mode == "stream":
                            async for _ in stream:
                                pass
                        if mode == "stream-until":
                            native_stream = await stream.until_done()
                            assert native_stream is stream._state.stream
                            assert len(rows.rows) == 1
                            return await native_stream.get_final_response()
                        return await stream.get_final_response()

            response = asyncio.run(run())
        else:
            with OpenAI(
                api_key="synthetic",
                base_url="http://127.0.0.1:1/v1",
                max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(reply)),
            ) as client:
                client = metergraph.wrap(client)
                if is_chat:
                    completions = (
                        client.chat.completions
                        if mode == "chat"
                        else client.beta.chat.completions
                    )
                    response = completions.parse(**options)
                elif mode == "responses":
                    response = client.responses.parse(**options)
                else:
                    with client.responses.stream(**options) as stream:
                        if mode == "stream":
                            for _ in stream:
                                pass
                        if mode == "stream-until":
                            native_stream = stream.until_done()
                            assert native_stream is stream._state.stream
                            assert len(rows.rows) == 1
                            response = native_stream.get_final_response()
                        else:
                            response = stream.get_final_response()
        parsed = (
            response.choices[0].message.parsed if is_chat else response.output_parsed
        )
        assert isinstance(parsed, TypedAnswer)
        assert parsed.model_dump() == ANSWER
        assert len(wire) == len(rows.rows) == 1
        row = rows.rows[0]
        assert (row["input_tokens"], row["output_tokens"]) == (5, 2)
        assert row["template_hash"] == expected_hash
        assert row["endpoint"] == (
            "chat.completions.parse"
            if is_chat
            else "responses.stream"
            if is_stream
            else "responses.parse"
        )
        captured = json.loads(row["request_json"])
        if is_chat:
            assert captured["response_format"] == wire[0]["response_format"]
            contract = captured["response_format"]["json_schema"]
            assert options["response_format"] is TypedAnswer
        else:
            assert captured["text"] == wire[0]["text"]
            assert "text_format" not in captured
            assert captured["text"]["verbosity"] == "low"
            assert text == native_options["text"]
            assert options["text_format"] is TypedAnswer
            contract = captured["text"]["format"]
        assert contract["name"] == "TypedAnswer"
        assert contract["strict"] is True
        schema = contract["schema"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["state", "detail", "labels", "count"]
        assert schema["properties"]["state"]["enum"] == ["accept", "reject"]
        assert schema["$defs"]["Detail"]["properties"]["note"]["anyOf"] == [
            {"type": "string"},
            {"type": "null"},
        ]
    finally:
        _capture.set_runtime(None)


def record(request, endpoint="chat.completions.parse", **options):
    rows = Rows()
    call = Runtime(rows, Options(**{"capture_text": True, **options})).call_state(
        "openai", endpoint, request
    )
    call.finish({"usage": {"prompt_tokens": 5, "completion_tokens": 2}})
    assert len(rows.rows) == 1
    assert (rows.rows[0]["input_tokens"], rows.rows[0]["output_tokens"]) == (5, 2)
    return rows.rows[0]


def test_existing_schema_dictionary_is_preserved():
    contract = {
        "type": "json_schema",
        "json_schema": {
            "name": "Synthetic",
            "strict": True,
            "schema": {"type": "object", "properties": {}},
        },
    }
    assert (
        json.loads(record({"response_format": contract})["request_json"])[
            "response_format"
        ]
        == contract
    )


def test_schema_conversion_failure_keeps_other_capture_fields(monkeypatch):
    import openai.lib._parsing as parsing

    def fail(_):
        raise RuntimeError("synthetic schema conversion failure")

    monkeypatch.setattr(parsing, "type_to_response_format_param", fail)
    row = record({"response_format": TypedAnswer})
    assert isinstance(json.loads(row["request_json"])["response_format"], str)


def test_schema_respects_existing_redaction_and_byte_cap():
    request = {"response_format": TypedAnswer}
    redacted = record(
        request,
        redact=lambda text, kind: text.replace("synthetic", "filtered").replace(
            "TypedAnswer", "Filtered"
        ),
    )
    assert (
        json.loads(redacted["request_json"])["response_format"]["json_schema"]["name"]
        == "Filtered"
    )
    clipped = record(request, text_max_bytes=200)
    assert clipped["text_truncated"] is True
    assert len(clipped["request_json"].encode()) <= 200


def test_capture_optout_does_not_invoke_schema_conversion(monkeypatch):
    import openai.lib._parsing as parsing

    def forbidden(_):
        pytest.fail("schema converter ran despite capture opt-out")

    monkeypatch.setattr(parsing, "type_to_response_format_param", forbidden)
    assert (
        record({"response_format": TypedAnswer}, capture_text=False)["request_json"]
        is None
    )


def test_conflicting_responses_format_is_not_rewritten():
    text = {"verbosity": "low", "format": {"type": "json_object"}}
    request = {"text": text, "text_format": TypedAnswer}
    captured = json.loads(record(request, endpoint="responses.parse")["request_json"])
    assert captured["text"] == text
    assert text["format"] == {"type": "json_object"}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "failure_mode", ["early-close", "context-break", "error", "error-until"]
)
def test_native_responses_helper_closes_and_records_one_partial_call(
    is_async, failure_mode
):
    failure = httpx.ReadError("synthetic stream failure")
    closed = []
    read_after_first = []
    requests = []
    held = []
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(capture_text=False)))
    event = {
        "type": "response.created",
        "sequence_number": 0,
        "response": {
            "id": "resp_partial",
            "object": "response",
            "created_at": 0,
            "model": "gpt-test",
            "status": "in_progress",
            "output": [],
            "usage": None,
        },
    }
    chunk = f"event: response.created\ndata: {json.dumps(event)}\n\n".encode()

    class Body(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self):
            yield chunk
            read_after_first.append(True)
            raise failure

        async def __aiter__(self):
            yield chunk
            read_after_first.append(True)
            raise failure

        def close(self):
            closed.append(True)

        async def aclose(self):
            closed.append(True)

    def reply(request):
        requests.append(request)
        return httpx.Response(
            200, stream=Body(), headers={"content-type": "text/event-stream"}
        )

    try:
        if is_async:

            async def run():
                async with (
                    AsyncOpenAI(
                        api_key="synthetic",
                        max_retries=0,
                        http_client=httpx.AsyncClient(
                            transport=httpx.MockTransport(reply)
                        ),
                    ) as client,
                    metergraph.wrap(client).responses.stream(
                        model="gpt-test", input="Synthetic"
                    ) as stream,
                ):
                    held.append(stream)
                    if not failure_mode.startswith("error"):
                        assert (await stream.__anext__()).type == "response.created"
                        if failure_mode == "early-close":
                            await stream.close()
                    else:
                        with pytest.raises(httpx.ReadError) as caught:
                            if failure_mode == "error-until":
                                await stream.until_done()
                            else:
                                async for _ in stream:
                                    pass
                        assert caught.value is failure

            asyncio.run(run())
        else:
            with (
                OpenAI(
                    api_key="synthetic",
                    max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(reply)),
                ) as client,
                metergraph.wrap(client).responses.stream(
                    model="gpt-test", input="Synthetic"
                ) as stream,
            ):
                held.append(stream)
                if not failure_mode.startswith("error"):
                    assert next(iter(stream)).type == "response.created"
                    if failure_mode == "early-close":
                        stream.close()
                else:
                    with pytest.raises(httpx.ReadError) as caught:
                        if failure_mode == "error-until":
                            stream.until_done()
                        else:
                            list(stream)
                    assert caught.value is failure
        assert len(requests) == len(rows.rows) == 1
        assert closed == [True]
        assert read_after_first == ([True] if failure_mode.startswith("error") else [])
        assert rows.rows[0]["endpoint"] == "responses.stream"
        assert rows.rows[0]["status"] == (
            "error" if failure_mode.startswith("error") else "abandoned"
        )
        assert rows.rows[0]["input_tokens"] is None
    finally:
        _capture.set_runtime(None)


def _responses_reply(request):
    body = {
        "id": "resp_scope",
        "object": "response",
        "created_at": 0,
        "model": "gpt-test",
        "status": "completed",
        "output": [],
        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
    }
    if json.loads(request.content).get("stream"):
        events = [
            {
                "type": "response.created",
                "sequence_number": 0,
                "response": {**body, "status": "in_progress", "usage": None},
            },
            {"type": "response.completed", "sequence_number": 1, "response": body},
        ]
        return httpx.Response(
            200,
            text="".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                for event in events
            ),
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(200, json=body)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("other_client", [False, True])
def test_native_responses_helper_reentry_captures_independent_create(
    is_async, other_client
):
    rows = Rows()
    calls = []
    _capture.set_runtime(Runtime(rows, Options(capture_text=True)))
    try:
        if is_async:

            async def run():
                async def reply(request):
                    payload = json.loads(request.content)
                    calls.append(payload["input"])
                    if payload["input"] == "outer":
                        result = await nested.responses.create(
                            model="gpt-test", input="nested"
                        )
                        assert result.id == "resp_scope"
                    return _responses_reply(request)

                async with (
                    AsyncOpenAI(
                        api_key="synthetic",
                        max_retries=0,
                        http_client=httpx.AsyncClient(
                            transport=httpx.MockTransport(reply)
                        ),
                    ) as native,
                    AsyncOpenAI(
                        api_key="synthetic",
                        max_retries=0,
                        http_client=httpx.AsyncClient(
                            transport=httpx.MockTransport(reply)
                        ),
                    ) as second,
                ):
                    client = metergraph.wrap(native)
                    nested = metergraph.wrap(second) if other_client else client
                    async with client.responses.stream(
                        model="gpt-test", input="outer"
                    ) as stream:
                        await stream.get_final_response()
                    assert _capture._responses_delegate.get() is None
                    await client.responses.create(model="gpt-test", input="after")

            asyncio.run(run())
        else:

            def reply(request):
                payload = json.loads(request.content)
                calls.append(payload["input"])
                if payload["input"] == "outer":
                    assert (
                        nested.responses.create(model="gpt-test", input="nested").id
                        == "resp_scope"
                    )
                return _responses_reply(request)

            with (
                OpenAI(
                    api_key="synthetic",
                    max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(reply)),
                ) as native,
                OpenAI(
                    api_key="synthetic",
                    max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(reply)),
                ) as second,
            ):
                client = metergraph.wrap(native)
                nested = metergraph.wrap(second) if other_client else client
                with client.responses.stream(model="gpt-test", input="outer") as stream:
                    stream.get_final_response()
                assert _capture._responses_delegate.get() is None
                client.responses.create(model="gpt-test", input="after")
        assert calls == ["outer", "nested", "after"]
        assert [
            (json.loads(row["request_json"])["input"], row["endpoint"])
            for row in rows.rows
        ] == [
            ("nested", "responses"),
            ("outer", "responses.stream"),
            ("after", "responses"),
        ]
        assert all(
            (row["input_tokens"], row["output_tokens"]) == (5, 2) for row in rows.rows
        )
        assert _capture._responses_delegate.get() is None
    finally:
        _capture.set_runtime(None)


def test_native_async_responses_helpers_have_independent_task_scopes():
    rows = Rows()
    calls = []
    _capture.set_runtime(Runtime(rows, Options(capture_text=True)))

    async def run():
        arrived = 0
        both_entered = asyncio.Event()
        frames = []

        async def reply(request):
            nonlocal arrived
            payload = json.loads(request.content)
            calls.append(payload["input"])
            if payload.get("stream"):
                frames.append(_capture._responses_delegate.get())
                arrived += 1
                if arrived == 2:
                    both_entered.set()
                await asyncio.wait_for(both_entered.wait(), 5)
                await client.responses.create(
                    model="gpt-test", input=payload["input"] + "-nested"
                )
            return _responses_reply(request)

        async with AsyncOpenAI(
            api_key="synthetic",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
        ) as native:
            client = metergraph.wrap(native)

            async def consume(label):
                assert _capture._responses_delegate.get() is None
                async with client.responses.stream(
                    model="gpt-test", input=label
                ) as stream:
                    await stream.get_final_response()
                assert _capture._responses_delegate.get() is None

            await asyncio.gather(consume("first"), consume("second"))
            assert len(frames) == 2 and frames[0] is not frames[1]
            assert all(frame.claimed and frame.owner is None for frame in frames)
            assert _capture._responses_delegate.get() is None

    try:
        asyncio.run(run())
        assert sorted(calls) == ["first", "first-nested", "second", "second-nested"]
        assert sorted(
            (json.loads(row["request_json"])["input"], row["endpoint"])
            for row in rows.rows
        ) == [
            ("first", "responses.stream"),
            ("first-nested", "responses"),
            ("second", "responses.stream"),
            ("second-nested", "responses"),
        ]
    finally:
        _capture.set_runtime(None)


@pytest.mark.parametrize("cancel", [False, True])
def test_native_async_responses_helper_entry_failure_resets_scope(cancel):
    rows = Rows()
    calls = []
    failure = (
        asyncio.CancelledError("synthetic entry cancellation")
        if cancel
        else ValueError("synthetic entry failure")
    )
    _capture.set_runtime(Runtime(rows, Options(capture_text=True)))

    async def run():
        async def reply(request):
            payload = json.loads(request.content)
            calls.append(payload["input"])
            if payload["input"] == "failing":
                assert _capture._responses_delegate.get().claimed
                raise failure
            return _responses_reply(request)

        async with AsyncOpenAI(
            api_key="synthetic",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
        ) as native:
            client = metergraph.wrap(native)
            # OpenAI wraps ordinary transport exceptions, but cancellation must
            # retain its exact identity through the helper and capture layer.
            with pytest.raises(
                asyncio.CancelledError if cancel else APIConnectionError
            ) as caught:
                async with client.responses.stream(model="gpt-test", input="failing"):
                    pytest.fail("failed helper entered")
            if cancel:
                assert caught.value is failure
            else:
                assert caught.value.__cause__ is failure
            assert _capture._responses_delegate.get() is None
            assert (
                await client.responses.create(model="gpt-test", input="after")
            ).id == "resp_scope"
            assert _capture._responses_delegate.get() is None

    try:
        asyncio.run(run())
        assert calls == ["failing", "after"]
        assert [(row["endpoint"], row["status"]) for row in rows.rows] == [
            ("responses.stream", "error"),
            ("responses", "completed"),
        ]
    finally:
        _capture.set_runtime(None)


@pytest.mark.parametrize("is_async", [False, True])
def test_native_until_done_without_terminal_event_preserves_success(is_async):
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(capture_text=False)))
    event = {
        "type": "response.created",
        "sequence_number": 0,
        "response": {
            "id": "resp_incomplete",
            "object": "response",
            "created_at": 0,
            "model": "gpt-test",
            "status": "in_progress",
            "output": [],
            "usage": None,
        },
    }

    def reply(request):
        return httpx.Response(
            200,
            text=f"event: response.created\ndata: {json.dumps(event)}\n\n",
            headers={"content-type": "text/event-stream"},
        )

    try:
        if is_async:

            async def run():
                async with (
                    AsyncOpenAI(
                        api_key="synthetic",
                        max_retries=0,
                        http_client=httpx.AsyncClient(
                            transport=httpx.MockTransport(reply)
                        ),
                    ) as client,
                    metergraph.wrap(client).responses.stream(
                        model="gpt-test", input="Synthetic"
                    ) as stream,
                ):
                    assert await stream.until_done() is stream._state.stream

            asyncio.run(run())
        else:
            with (
                OpenAI(
                    api_key="synthetic",
                    max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(reply)),
                ) as client,
                metergraph.wrap(client).responses.stream(
                    model="gpt-test", input="Synthetic"
                ) as stream,
            ):
                assert stream.until_done() is stream._state.stream
        assert len(rows.rows) == 1
        assert rows.rows[0]["input_tokens"] is None
        assert rows.rows[0]["status"] == "success"
    finally:
        _capture.set_runtime(None)
