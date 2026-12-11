"""Ordinary chat deltas must not retain every native provider object."""
import gc
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest

from metergraph._capture import Options, Runtime, _StreamState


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
