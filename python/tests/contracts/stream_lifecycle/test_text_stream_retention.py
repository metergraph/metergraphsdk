"""Ordinary chat deltas must not retain every native provider object."""
import gc
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest

from metergraph._capture import Options, Runtime, SyncStream, _StreamState


class Rows:
    def __init__(self):
        self.rows = []

    def enqueue(self, row):
        self.rows.append(row)
        return True


class NativeChunk(SimpleNamespace):
    pass


def chunk(text="abcdefgh", **extra):
    return NativeChunk(
        id="chat_synthetic", object="chat.completion.chunk", created=1,
        model="synthetic-model", choices=[SimpleNamespace(
            index=0, delta=SimpleNamespace(content=text), finish_reason=None,
        )], **extra,
    )


@pytest.mark.parametrize("capture_text", [False, True])
def test_ordinary_chat_objects_are_released_before_exhaustion(capture_text):
    rows = Rows()
    call = Runtime(rows, Options(capture_text=capture_text, app_root="")).call_state(
        "openai", "chat.completions", {"model": "synthetic-model"},
    )
    state = _StreamState(object(), call)
    references = []
    for _ in range(4096):
        value = chunk(service_tier="flex")
        references.append(weakref.ref(value))
        assert state.chunk(value) is value
    del value
    gc.collect()
    assert sum(reference() is not None for reference in references) <= 1
    assert len(state.chunks) <= 1
    if not capture_text:
        assert state.parts == []
    state.finish()
    row = rows.rows[0]
    assert row["response_received"] is True
    assert row["service_tier"] == "flex"
    if capture_text:
        assert "abcdefgh" * 4096 in json.loads(row["response_text"])["content"]


@pytest.mark.parametrize("later_tier, expected", [(None, "priority"), ("default", "default")])
def test_interleaved_special_chunks_preserve_tier_and_refusal_evidence(later_tier, expected):
    rows = Rows()
    call = Runtime(rows, Options(capture_text=False, app_root="")).call_state(
        "openai", "chat.completions", {"model": "synthetic-model"},
    )
    state = _StreamState(object(), call)
    state.chunk(chunk(service_tier="flex"))
    refusal = {"choices": [{"delta": {"refusal": "synthetic refusal"}, "finish_reason": "stop"}],
               "service_tier": "priority"}
    state.chunk(refusal)
    state.chunk(chunk(service_tier=later_tier))
    state.chunk({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    state.finish()
    row = rows.rows[0]
    assert row["service_tier"] == expected
    assert row["refusal_signal"] is True
    assert row["input_tokens"] == 3
    assert row["output_tokens"] == 2
    assert "stop" in row["otel"]["finish_reasons"]


def test_unknown_fields_and_tool_arguments_keep_native_evidence():
    rows = Rows()
    call = Runtime(rows, Options(app_root="")).call_state(
        "openai", "chat.completions", {"model": "synthetic-model"},
    )
    state = _StreamState(object(), call)
    unknown = chunk(future_metadata={"synthetic": True})
    tool = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tool_synthetic",
        "function": {"name": "lookup", "arguments": '{"key":'}}]}}]}
    tool_end = {"choices": [{"delta": {"tool_calls": [{"index": 0,
        "function": {"arguments": '"value"}'}}]}, "finish_reason": "tool_calls"}]}
    for value in (unknown, tool, tool_end):
        assert state.chunk(value) is value
    assert state.chunks == [unknown, tool, tool_end]
    state.finish()
    assert rows.rows[0]["tool_calls"][0]["arguments"] == {"key": "value"}


def test_redactor_still_receives_complete_stream_before_text_truncation():
    observed = []

    def redact(text, kind):
        if kind == "response":
            observed.append(json.loads(text)["content"])
        return text

    rows = Rows()
    call = Runtime(rows, Options(app_root="", text_max_bytes=128, redact=redact)).call_state(
        "openai", "chat.completions", {"model": "synthetic-model"},
    )
    state = _StreamState(object(), call)
    for _ in range(100):
        state.chunk(chunk())
    state.finish()
    assert observed == ["abcdefgh" * 100]
    assert rows.rows[0]["text_truncated"] is True


@pytest.mark.parametrize("capture_text", [False, True])
def test_context_capture_override_controls_accumulation(capture_text):
    call = Runtime(Rows(), Options(capture_text=not capture_text, app_root="")).call_state(
        "openai", "chat.completions", {},
    )
    call.context = replace(call.context, capture_text=capture_text)
    state = _StreamState(object(), call)
    state.chunk(chunk())
    assert state.parts == (["abcdefgh"] if capture_text else [])


def test_real_openai_models_with_null_fields_compact_but_extensions_stay_native():
    from openai.types.chat import ChatCompletionChunk

    call = Runtime(Rows(), Options(app_root="")).call_state("openai", "chat.completions", {})
    state = _StreamState(object(), call)
    value = ChatCompletionChunk(id="chat_synthetic", object="chat.completion.chunk", created=1,
        model="synthetic-model", choices=[{"index": 0, "delta": {"content": "text"}, "finish_reason": None}])
    state.chunk(value)
    assert state.chunks == [{"choices": []}]
    extended = value.model_copy(update={"future_metadata": {"synthetic": True}})
    state.chunk(extended)
    assert state.chunks[-1] is extended


def test_native_default_obfuscation_padding_compacts_without_mutating_provider_chunks():
    from openai.types.chat import ChatCompletionChunk

    rows = Rows()
    call = Runtime(rows, Options(app_root="")).call_state("openai", "chat.completions", {})
    state = _StreamState(object(), call)
    for _ in range(100):
        value = ChatCompletionChunk(id="chat_synthetic", object="chat.completion.chunk", created=1,
            model="synthetic-model", choices=[{"index": 0, "delta": {"content": "text"}, "finish_reason": None}],
            obfuscation="synthetic-padding")
        assert state.chunk(value) is value
        assert value.obfuscation == "synthetic-padding"
    assert state.chunks == [{"choices": []}]
    state.finish()
    assert json.loads(rows.rows[0]["response_text"])["content"] == "text" * 100
    assert rows.rows[0]["response_received"] is True


def test_nonstring_obfuscation_keeps_native_evidence():
    call = Runtime(Rows(), Options(app_root="")).call_state("openai", "chat.completions", {})
    state = _StreamState(object(), call)
    value = chunk(obfuscation={"future_metadata": True})
    assert state.chunk(value) is value
    assert state.chunks == [value]


@pytest.mark.parametrize("provider, endpoint", [("anthropic", "messages"), ("openai", "responses"), ("openai", "chat.completions.parse")])
def test_other_stream_dialects_retain_original_chunks(provider, endpoint):
    call = Runtime(Rows(), Options(app_root="")).call_state(provider, endpoint, {})
    state = _StreamState(object(), call)
    values = [chunk(), chunk()]
    for value in values:
        state.chunk(value)
    assert all(actual is expected for actual, expected in zip(state.chunks, values))


def test_multichoice_and_uninspectable_chunks_keep_original_evidence():
    call = Runtime(Rows(), Options(app_root="")).call_state("openai", "chat.completions", {})
    state = _StreamState(object(), call)
    multiple = chunk()
    multiple.choices.append(SimpleNamespace(delta=SimpleNamespace(refusal="synthetic refusal")))

    class Uninspectable:
        @property
        def __dict__(self):
            raise ValueError("cannot enumerate")

    opaque = Uninspectable()
    for value in (multiple, opaque):
        assert state.safe_chunk(value) is value
    assert state.chunks == [multiple, opaque]


@pytest.mark.parametrize("failed", [False, True])
def test_finalized_state_releases_native_evidence_while_wrapper_is_held(failed):
    rows = Rows()
    call = Runtime(rows, Options(app_root="")).call_state(
        "openai", "chat.completions", {"model": "synthetic-model"},
    )
    held_wrapper = SyncStream(object(), call)
    state = held_wrapper._state
    value = chunk(future_metadata={"synthetic": True})
    reference = weakref.ref(value)
    assert state.chunk(value) is value
    del value
    if failed:
        def fail(*args, **kwargs):
            raise ValueError("synthetic normalization failure")
        call.runtime._text = fail
    state.safe_finish()
    gc.collect()
    assert reference() is None
    # Native values remain usable and telemetry must not refill after close.
    late = chunk(future_metadata={"late": True})
    late_reference = weakref.ref(late)
    assert state.safe_chunk(late) is late
    del late
    state.safe_finish()
    gc.collect()
    assert late_reference() is None
    assert held_wrapper._state is state


def test_reentrant_finalization_keeps_evidence_until_normalization_returns():
    rows = Rows()
    state = None
    references = []

    def redact(text, kind):
        if kind == "request":
            state.safe_finish()
            assert references[0]() is not None
        return text

    call = Runtime(rows, Options(app_root="", redact=redact)).call_state(
        "openai", "chat.completions", {"model": "synthetic-model"},
    )
    state = _StreamState(object(), call)
    value = chunk(future_metadata={"synthetic": True}, service_tier="flex")
    references.append(weakref.ref(value))
    state.chunk(value)
    del value
    state.finish()
    gc.collect()
    assert references[0]() is None
    assert len(rows.rows) == 1
    assert rows.rows[0]["service_tier"] == "flex"


def test_overlapping_async_finish_owns_evidence_until_native_getter_returns():
    import asyncio

    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        class NativeStream:
            async def get_final_message(self):
                entered.set()
                await release.wait()
                return {"usage": {"input_tokens": 3, "output_tokens": 2}}

        rows = Rows()
        call = Runtime(rows, Options(app_root="")).call_state(
            "anthropic", "messages", {"model": "synthetic-model"},
        )
        state = _StreamState(NativeStream(), call)
        value = NativeChunk(type="content_block_delta", delta={"type": "text_delta", "text": "hello"})
        reference = weakref.ref(value)
        state.chunk(value)
        del value
        owner = asyncio.create_task(state.finish_async())
        await entered.wait()
        duplicate = asyncio.create_task(state.finish_async(status="abandoned"))
        await asyncio.sleep(0)
        assert duplicate.done()
        await duplicate
        assert reference() is not None
        late = NativeChunk(type="content_block_delta", delta={"type": "text_delta", "text": " later"})
        late_reference = weakref.ref(late)
        assert state.safe_chunk(late) is late
        del late
        release.set()
        await owner
        gc.collect()
        assert reference() is None
        assert len(rows.rows) == 1
        assert rows.rows[0]["input_tokens"] == 3
        assert "hello later" in rows.rows[0]["response_text"]
        assert late_reference() is None

    asyncio.run(exercise())


def test_cancelled_native_getter_keeps_evidence_for_later_abandonment():
    import asyncio

    async def exercise():
        entered = asyncio.Event()

        class NativeStream:
            calls = 0

            async def get_final_message(self):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    await asyncio.Future()
                return None

        rows = Rows()
        call = Runtime(rows, Options(app_root="")).call_state(
            "anthropic", "messages", {"model": "synthetic-model"},
        )
        state = _StreamState(NativeStream(), call)
        value = NativeChunk(type="message_start", message={"usage": {"input_tokens": 3}})
        reference = weakref.ref(value)
        state.chunk(value)
        del value
        owner = asyncio.create_task(state.finish_async())
        await entered.wait()
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert reference() is not None
        assert not call.done
        await state.finish_async(status="abandoned")
        gc.collect()
        assert reference() is None
        assert len(rows.rows) == 1
        assert rows.rows[0]["status"] == "abandoned"

    asyncio.run(exercise())
