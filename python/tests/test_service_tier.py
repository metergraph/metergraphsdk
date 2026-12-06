"""Requested delivery and provider-confirmed billing tier stay separate."""
from types import SimpleNamespace

import pytest

from metergraph._capture import Options, Runtime


class Rows:
    def __init__(self):
        self.rows = []

    def enqueue(self, row):
        self.rows.append(row)
        return True


def finish_row(tmp_path, provider, endpoint, request, response, **extra):
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False, app_root=str(tmp_path)))
    call = runtime.call_state(provider, endpoint, {"model": "example-model", **request})
    call.finish(response, **extra)
    return rows.rows[0]


@pytest.mark.parametrize("provider,endpoint,params,response,served,requested", [
    ("openai", "responses.create", {"service_tier": "flex"}, {"service_tier": "default"}, "default", "flex"),
    ("openai", "responses.create", {"service_tier": "flex"}, {}, None, "flex"),
    ("anthropic", "messages.create", {"service_tier": "auto"}, {"usage": {"service_tier": "standard"}}, "standard", "auto"),
    ("google", "models.generate_content", {"config": {"http_options": {"headers": {"X-Vertex-AI-LLM-Shared-Request-Type": "flex"}}}}, {"usage_metadata": {"traffic_type": "ON_DEMAND_FLEX"}}, "flex", "flex"),
    ("google", "models.generate_content", {"config": {"service_tier": "flex"}}, {"usage_metadata": {"traffic_type": "ON_DEMAND"}}, "standard", "flex"),
    ("google", "models.generate_content", {"config": {"serviceTier": "flex"}}, {"usageMetadata": {"trafficType": "ON_DEMAND_FLEX"}}, "flex", "flex"),
    ("google", "models.generate_content", {"config": {"service_tier": "flex"}}, {"usage_metadata": {"service_tier": "flex"}}, "flex", "flex"),
    ("openai", "batch.responses", {"batch": True}, {"service_tier": "default"}, "batch", None),
    ("anthropic", "batch.messages", {"batch": True}, {"usage": {"service_tier": "standard"}}, "batch", None),
    ("anthropic", "messages.create", {"service_tier": "batch"}, {}, None, "batch"),
])
def test_provider_tiers(tmp_path, provider, endpoint, params, response, served, requested):
    row = finish_row(tmp_path, provider, endpoint, params, response)
    assert row["service_tier"] == served
    assert row["requested_service_tier"] == requested
    assert row["content_opted_in"] is False


@pytest.mark.parametrize("provider,endpoint,chunks,expected", [
    ("openai", "chat.completions.create", [{"service_tier": "flex"}, {"usage": {"prompt_tokens": 1}}], "flex"),
    ("openai", "responses.create", [{"response": {"service_tier": "flex"}}, {"response": {"service_tier": "default"}}, {"type": "response.done"}], "default"),
    ("anthropic", "messages.create", [{"type": "message_start", "message": {"usage": {"service_tier": "standard"}}}, {"type": "message_stop"}], "standard"),
    ("google", "models.generate_content.stream", [{"usage_metadata": {"traffic_type": "ON_DEMAND_FLEX"}}, {"candidates": []}], "flex"),
])
def test_stream_tier_survives_trailing_event(tmp_path, provider, endpoint, chunks, expected):
    row = finish_row(tmp_path, provider, endpoint, {}, chunks[-1], stream=True, stream_chunks=chunks)
    assert row["service_tier"] == expected


def test_native_objects_and_enum_values(tmp_path):
    from enum import Enum
    class TrafficType(str, Enum):
        ON_DEMAND_FLEX = "ON_DEMAND_FLEX"
    row = finish_row(tmp_path, "google", "models.generate_content", {
        "config": SimpleNamespace(http_options=SimpleNamespace(headers={"x-vertex-ai-llm-shared-request-type": "flex"})),
    }, SimpleNamespace(usage_metadata=SimpleNamespace(traffic_type=TrafficType.ON_DEMAND_FLEX)))
    assert row["service_tier"] == row["requested_service_tier"] == "flex"


def test_malformed_tiers_and_failed_batch_are_unknown(tmp_path):
    row = finish_row(tmp_path, "openai", "responses.create", {"service_tier": ""}, {"service_tier": {"unexpected": True}})
    assert row["service_tier"] is None
    assert row["requested_service_tier"] is None
    row = finish_row(tmp_path, "anthropic", "batch.messages", {"batch": True, "service_tier": "batch"}, {}, status="error")
    assert row["service_tier"] is None


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_batch_capture_does_not_invent_requested_tier(tmp_path, monkeypatch, provider):
    import json
    from metergraph import _capture
    rows = Rows()
    monkeypatch.setattr(_capture, "_runtime", Runtime(rows, Options(app_root=str(tmp_path))))
    message = {"model": "example-model", "service_tier": "default", "usage": {"service_tier": "standard"}}
    if provider == "anthropic":
        item = {"custom_id": "tier-regression", "result": {"type": "succeeded", "message": message}}
        client = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(results=lambda batch_id: [item])))
        _capture.wrap(client, provider=provider)
        assert list(client.messages.batches.results("batch-tier-regression")) == [item]
    else:
        item = {"id": "tier-regression", "custom_id": "tier-regression", "response": {"status_code": 200, "body": {"object": "response", **message}}}
        client = SimpleNamespace(files=SimpleNamespace(content=lambda file_id: SimpleNamespace(content=json.dumps(item).encode())))
        _capture.wrap(client, provider=provider)
        assert json.loads(client.files.content("file-tier-regression").content) == item
    assert len(rows.rows) == 1
    assert rows.rows[0]["service_tier"] == "batch"
    assert rows.rows[0]["requested_service_tier"] is None


@pytest.mark.parametrize('usage', [
    {'promptTokenCount': 100, 'toolUsePromptTokenCount': 7, 'candidatesTokenCount': 10, 'thoughtsTokenCount': 5},
    {'prompt_token_count': 100, 'tool_use_prompt_token_count': 7, 'candidates_token_count': 10, 'thoughts_token_count': 5},
])
def test_google_billable_token_totals_include_tool_context_and_thinking(tmp_path, usage):
    row = finish_row(tmp_path, 'google', 'models.generate_content', {}, {'usageMetadata': usage})
    assert row['input_tokens'] == 107
    assert row['output_tokens'] == 15
    assert row['reasoning_tokens'] == 5


def test_completed_custom_inference_retries_queue_and_keeps_native_usage(tmp_path, monkeypatch):
    import metergraph
    from metergraph._capture import set_runtime
    monkeypatch.setattr(metergraph, "_initialized", True)
    rows = Rows()
    accepted = False
    def enqueue(row):
        if accepted:
            rows.rows.append(row)
        return accepted
    rows.enqueue = enqueue
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        item = dict(provider="google", endpoint="interactions", id="interaction-synthetic",
                    request={"model": "example-model", "service_tier": "deferred"},
                    response={"id": "interaction-synthetic", "status": "completed", "service_tier": "deferred",
                              "usage": {"total_input_tokens": 10, "total_output_tokens": 5,
                                        "total_thought_tokens": 2, "total_cached_tokens": 3}},
                    started_at="2026-01-01T00:00:00Z", completed_at="2026-01-01T00:00:02Z")
        assert hasattr(metergraph, "record_inference_result")
        assert not metergraph.record_inference_result(**{**item, "response": {"status": "in_progress"}})
        assert not metergraph.record_inference_result(**item)
        accepted = True
        assert metergraph.record_inference_result(**item)
        assert not metergraph.record_inference_result(**item)
        assert len(rows.rows) == 1
        row = rows.rows[0]
        assert (row["input_tokens"], row["output_tokens"], row["reasoning_tokens"], row["cache_read_tokens"]) == (10, 7, 2, 3)
        assert row["service_tier"] == "deferred"
        assert row["latency_ms"] == 2000
        assert row["request_json"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("status", ["completed", "incomplete", "requires_action", "requires_continuation", "failed", "cancelled"])
def test_interactions_terminal_usage_without_invented_counters(tmp_path, status):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"terminal-{status}",
            request={"model": "example-model", "service_tier": "deferred"}, response={"status": status,
                "usage": {"total_input_tokens": 10}, "steps": [{"type": "google_search_call", "arguments": {"queries": ["Synthetic one", "Synthetic two"]}}]})
        row = rows.rows[0]
        assert row["input_tokens"] == 10
        assert row["output_tokens"] is None
        assert row["grounding_queries"] == 2
        assert row["service_tier"] is None
        assert row["status_code"] == ("error" if status in {"failed", "cancelled"} else "unset")
    finally:
        set_runtime(None)


def test_completed_inference_retains_route_and_privacy(tmp_path):
    import metergraph
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        with metergraph.route("synthetic-workload", tags={"workflow_run_id": "synthetic-run"}):
            assert record_inference_result(provider="google", endpoint="interactions", id="context-synthetic",
                request={"model": "example-model", "input": "Synthetic private input"},
                response={"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Synthetic output"}]}]})
        row = rows.rows[0]
        assert row["route"] == "synthetic-workload"
        assert row["tags"]["workflow_run_id"] == "synthetic-run"
        assert row["request_json"] is None and row["response_text"] is None
        assert row["input_tokens"] is None
        assert "grounding_queries" not in row
    finally:
        set_runtime(None)


def test_native_interactions_counts_executions(tmp_path):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id="native-authority-synthetic",
            request={"model": "example-model", "service_tier": "deferred"},
            response={"status": "completed", "usage": {"total_input_tokens": 10}, "steps": [
                {"id": "search-1", "type": "google_search_call", "arguments": {"queries": ["Synthetic query"]}},
                {"id": "search-2", "type": "google_search_call", "arguments": {"queries": ["Synthetic query"]}},
                {"id": "search-1", "type": "google_search_call", "arguments": {"queries": ["Synthetic query"]}},
            ]})
        row = rows.rows[0]
        assert row["input_tokens"] == 10
        assert row["output_tokens"] is None
        assert row["grounding_queries"] == 2
        assert row["service_tier"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("name,input_tokens,expected", [("tool-context", 1000, 1007), ("overflow", 2**53 - 1, None)])
def test_interactions_adds_tool_prompt_tokens_safely(tmp_path, name, input_tokens, expected):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"tool-{name}",
            request={"model": "example-model"}, response={"status": "completed", "usage": {
                "total_input_tokens": input_tokens, "total_tool_use_tokens": 7, "total_output_tokens": 100,
                "total_thought_tokens": 50, "total_tokens": 1157, "grounding_tool_count": [{"type": "google_search", "count": 2}]}})
        row = rows.rows[0]
        assert row["input_tokens"] == expected
        assert row["output_tokens"] == 150
        assert row["reasoning_tokens"] == 50
        assert "grounding_queries" in row and row["grounding_queries"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("name,usage,steps", [
    ("usage-only-search", {"total_input_tokens": 10, "grounding_tool_count": [{"type": "google_search", "count": 2}]}, []),
    ("malformed-search", {"total_input_tokens": 10}, [{"type": "google_search_call", "arguments": {"queries": "unknown"}}]),
    ("empty-queries-positive", {"grounding_tool_count": [{"type": "google_search", "count": 2}]}, [{"type": "google_search_call", "arguments": {"queries": []}}]),
    ("empty-queries-invalid", {"grounding_tool_count": [{"type": "google_search", "count": "2"}]}, [{"type": "google_search_call", "arguments": {"queries": []}}]),
])
def test_interactions_unknown_search_fee_stays_incomplete(tmp_path, name, usage, steps):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"unknown-{name}",
            request={"model": "example-model"}, response={"status": "completed", "usage": usage, "steps": steps})
        assert "grounding_queries" in rows.rows[0] and rows.rows[0]["grounding_queries"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("tool", [-1, 1.5, "7", 2**53])
def test_invalid_interactions_tool_count_leaves_input_unknown(tmp_path, tool):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"invalid-tool-{tool}",
            request={"model": "example-model"}, response={"status": "completed", "usage": {"total_input_tokens": 10, "total_tool_use_tokens": tool}})
        assert rows.rows[0]["input_tokens"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("thought", [-1, 1.5, "50", 2**53])
def test_invalid_interactions_thought_count_leaves_output_unknown(tmp_path, thought):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"invalid-thought-{thought}",
            request={"model": "example-model"}, response={"status": "completed", "usage": {"total_output_tokens": 100, "total_thought_tokens": thought}})
        assert rows.rows[0]["output_tokens"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("value", [-1, 1.5, "3", None, 2**53])
def test_invalid_interactions_cache_count_leaves_input_unknown(tmp_path, value):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"invalid-cache-{value}",
            request={"model": "example-model"}, response={"status": "completed", "usage": {"total_input_tokens": 10, "total_cached_tokens": value}})
        assert rows.rows[0]["input_tokens"] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize("name,count", [("invalid-count", [{"type": "google_search", "count": "2"}]), ("non-array", {}), ("negative", [{"type": "google_search", "count": -1}])])
def test_invalid_interactions_grounding_count_keeps_fee_unknown(tmp_path, name, count):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert record_inference_result(provider="vertex-ai", endpoint="interactions", id=f"invalid-grounding-{name}",
            request={"model": "example-model"}, response={"status": "completed", "usage": {"grounding_tool_count": count}})
        assert "grounding_queries" in rows.rows[0] and rows.rows[0]["grounding_queries"] is None
    finally:
        set_runtime(None)


def test_completed_inference_dedup_is_owned_by_runtime(tmp_path):
    from metergraph._capture import set_runtime
    from metergraph._inference_result import record_inference_result
    item = dict(provider='google', endpoint='interactions', id='runtime-owned',
                request={'model': 'example-model'}, response={'status': 'completed'})
    try:
        for _ in range(2):
            rows = Rows()
            set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
            assert record_inference_result(**item)
            assert not record_inference_result(**item)
            assert len(rows.rows) == 1
    finally:
        set_runtime(None)


@pytest.mark.parametrize('capture_text', [False, True])
def test_completed_interactions_text_after_async_resume(tmp_path, capture_text):
    import asyncio
    import json
    import metergraph
    from metergraph._capture import set_runtime
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=capture_text, app_root=str(tmp_path),
                                     redact=lambda value, kind: value.replace('private', 'redacted'))))
    try:
        async def resume():
            with metergraph.route('async-result', tags={'workflow_run_id': 'synthetic-run'}):
                await asyncio.sleep(0)
                assert metergraph.record_inference_result(provider='vertex-ai', endpoint='interactions',
                    id=f'async-text-{capture_text}', request={'model': 'example-model'},
                    response={'status': 'completed', 'steps': [
                        {'type': 'model_output', 'content': [{'type': 'text', 'text': 'private answer'}]}]})
        asyncio.run(resume())
        row = rows.rows[0]
        assert row['route'] == 'async-result' and row['tags']['workflow_run_id'] == 'synthetic-run'
        if capture_text:
            assert 'redacted answer' in json.dumps(json.loads(row['response_text'])['content'])
            assert 'private' not in row['response_text']
        else:
            assert row['response_text'] is None
    finally:
        set_runtime(None)


@pytest.mark.parametrize('provider,endpoint', [('openai', 'responses'), ('example-provider', 'custom'), ('google', 'poll')])
def test_completed_inference_refuses_unsupported_transports(tmp_path, provider, endpoint):
    import metergraph
    from metergraph._capture import set_runtime
    rows = Rows()
    set_runtime(Runtime(rows, Options(capture_text=False, app_root=str(tmp_path))))
    try:
        assert not metergraph.record_inference_result(provider=provider, endpoint=endpoint, id='unsupported',
            request={'model': 'example-model'}, response={'status': 'in_progress'})
        assert not rows.rows
    finally:
        set_runtime(None)
