def test_capture_emits_native_evidence_without_content_or_extra_calls():
    from types import SimpleNamespace
    from metergraph import _capture
    import metergraph

    class Rows:
        def __init__(self): self.rows = []
        def enqueue(self, row): self.rows.append(row); return True
    rows = Rows()
    _capture.set_runtime(_capture.Runtime(rows, _capture.Options(capture_text=False)))
    response = SimpleNamespace(choices=[SimpleNamespace(finish_reason='content_filter', message=SimpleNamespace(content=None))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
    try:
        metergraph.wrap(client, provider='openai')
        with metergraph.context(user_id="person", metadata={"customer_id": "customer"}):
            assert client.chat.completions.create(model='example-model', messages=[]) is response
        assert len(rows.rows) == 1
        row = rows.rows[0]
        assert row["user_id"] == "person"
        assert row["tags"] == {"customer_id": "customer"}
        assert "metadata" not in row
        assert 'availability' not in row and 'refused' not in row
        assert row['otel']['finish_reasons'] == ['content_filter']
        assert row['refusal_signal'] is None
        assert row['response_received'] is True
        assert row['response_text'] is None
    finally:
        _capture.set_runtime(None)


def test_capture_snapshots_attribution_and_leaves_historical_batches_unattributed():
    from metergraph._capture import Runtime, Options
    from metergraph._context import CaptureContext

    class Rows:
        def __init__(self): self.rows = []
        def enqueue(self, row): self.rows.append(row); return True

    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False))
    values = {"customer_id": "before"}
    context = CaptureContext(user_id="person", tags=values)
    call = runtime.call_state("openai", "chat.completions", {"model": "example-model"}, context=context)
    values["customer_id"] = "after"
    call.finish({"choices": []}, stream=True)
    assert rows.rows[0]["user_id"] == "person"
    assert rows.rows[0]["tags"] == {"customer_id": "before"}
    batch = runtime.call_state("openai", "batch.responses", {"model": "example-model"}, context=context)
    batch.finish({"output": []})
    assert "user_id" not in rows.rows[1]


def test_stream_refusal_survives_terminal_usage_chunk():
    from types import SimpleNamespace
    from metergraph import _capture
    import metergraph

    class Rows:
        def __init__(self): self.rows = []
        def enqueue(self, row): self.rows.append(row); return True
    rows = Rows()
    _capture.set_runtime(_capture.Runtime(rows, _capture.Options(capture_text=False)))
    chunks = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(refusal='policy'), finish_reason=None)]),
              SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(), finish_reason='stop')]),
              SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1))]
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: iter(chunks))))
    try:
        metergraph.wrap(client, provider='openai')
        list(client.chat.completions.create(model='example-model', messages=[], stream=True))
        assert len(rows.rows) == 1
        assert rows.rows[0]['refusal_signal'] is True
        assert rows.rows[0]['otel']['finish_reasons'] == ['stop']
        assert 'availability' not in rows.rows[0] and 'refused' not in rows.rows[0]
        assert rows.rows[0]['input_tokens'] == 3
    finally:
        _capture.set_runtime(None)


def test_scoped_refusal_hint_is_inherited_and_native_positive_wins():
    import metergraph
    from metergraph._context import snapshot
    from metergraph._model_evidence import model_evidence
    with metergraph.context(refusal_signal=False):
        assert snapshot().refusal_signal is False
        assert model_evidence(response={'choices': [{'message': {'refusal': 'policy'}, 'finish_reason': 'stop'}]}, refusal_signal=snapshot().refusal_signal)['refusal_signal'] is True
        with metergraph.context(refusal_signal=True):
            assert snapshot().refusal_signal is True
        assert snapshot().refusal_signal is False
    assert snapshot().refusal_signal is None


def test_evidence_preserves_raw_multi_choice_and_prompt_block_facts():
    from metergraph._model_evidence import model_evidence
    evidence = model_evidence(response={'choices': [
        {'finish_reason': 'stop', 'message': {'content': 'private content'}},
        {'finish_reason': 'content_filter', 'message': {}}]},
        error={'status_code': 400, 'body': {'error': {'code': 'structured_code', 'message': 'private error'}}})
    assert evidence == {'http_status_code': 400, 'error_code': 'structured_code',
        'refusal_signal': None, 'response_received': True,
        'otel': {'finish_reasons': ['stop', 'content_filter']}}
    assert model_evidence(provider='google', error={'code': 429, 'status': 'RESOURCE_EXHAUSTED'})['http_status_code'] == 429
    assert model_evidence(response={'promptFeedback': {'blockReason': 'SAFETY'}})['otel']['finish_reasons'] == ['SAFETY']
    assert model_evidence(response={'choices': [{'finish_reason': 'stop', 'message': {'content': 'ok'}}]})['refusal_signal'] is False
    assert model_evidence(stream_chunks=[{'choices': [{'finish_reason': 'stop', 'delta': {}}]}], stream_complete=True)['refusal_signal'] is None

    assert model_evidence(stream_chunks=[{'type': 'response.refusal.delta'}]) == {
        'http_status_code': None, 'error_code': None, 'refusal_signal': True, 'response_received': True}


def test_blank_finish_reason_preserves_lifecycle_status():
    from metergraph._capture import Options, Runtime

    rows = []

    class Sink:
        def enqueue(self, row):
            rows.append(row)
            return True

    runtime = Runtime(Sink(), Options(capture_text=False))
    for reason in ('', ' \t ', 'length'):
        for extra, expected in (
            ({}, 'length' if reason == 'length' else 'success'),
            ({'error': RuntimeError('synthetic failure'), 'stream': True}, 'error'),
            ({'status': 'abandoned', 'stream': True}, 'abandoned'),
        ):
            state = runtime.call_state('openai', 'chat.completions', {'model': 'example-model'})
            state.finish({'choices': [{'finish_reason': reason}]}, **extra)
            row = rows[-1]
            assert row['status'] == expected
            if extra:
                assert row['usage_complete'] is False
            if reason.strip() != reason:
                assert row['finish_reason_raw'] == reason


def test_completed_search_bookkeeping_keeps_response_assessment():
    from metergraph._model_evidence import model_evidence
    answer = {'type': 'message', 'content': [{'type': 'output_text', 'text': 'Example answer'}]}
    search = {'type': 'web_search_call', 'status': 'completed'}
    for output, expected in [
        ([search, answer], False),
        ([search, {'type': 'message', 'content': [{'type': 'refusal', 'refusal': 'Policy'}]}], True),
        ([search], None),
        ([{'type': 'web_search_call', 'status': 'in_progress'}, answer], None),
        ([{'type': 'unknown_item'}, answer], None),
    ]:
        assert model_evidence(response={'status': 'completed', 'output': output})['refusal_signal'] is expected


def test_verified_policy_error_keeps_evidence_without_content():
    from metergraph._capture import Runtime, Options
    class Rows:
        def __init__(self): self.rows = []
        def enqueue(self, row): self.rows.append(row); return True
    rows = Rows()
    runtime = Runtime(rows, Options(capture_text=False))
    error = {'status': 403, 'error': {'code': 'user_blocked', 'type': 'permission_error',
                                    'message': 'Access restricted for Repeated POLICY violations'}}
    runtime.call_state('meta', 'responses', {'model': 'example-model'}).finish(None, error=error)
    row = rows.rows[0]
    assert row['refusal_signal'] is True
    assert row['response_received'] is True
    assert row['error_code'] == 'user_blocked'
    assert row['response_text'] is None
    assert 'refused' not in row and 'availability' not in row


def test_unverified_policy_errors_remain_unknown():
    from metergraph._model_evidence import model_evidence
    policy = {'code': 'user_blocked', 'type': 'permission_error',
              'message': 'Access restricted for repeated policy violations'}
    for provider, status, body in [
        ('openai', 403, policy), ('meta', 401, policy),
        ('meta', 403, {**policy, 'message': 'Access denied'}),
        ('meta', 403, {**policy, 'code': 'permission_denied'}),
        ('meta', 403, {**policy, 'type': 'authentication_error'}),
    ]:
        assert model_evidence(provider=provider, error={'status': status, 'error': body})['refusal_signal'] is None


def test_native_searched_response_assessment():
    from metergraph._model_evidence import model_evidence
    for response, expected in [
        ({'status': 'completed', 'output': [{'type': 'search_results'}, {'type': 'reasoning', 'summary': []}]}, None),
        ({'stop_reason': 'end_turn', 'content': [{'type': 'server_tool_use', 'name': 'web_search'}, {'type': 'web_search_tool_result'}, {'type': 'text', 'text': 'Example answer'}]}, False),
        ({'stop_reason': 'end_turn', 'content': [{'type': 'server_tool_use', 'name': 'web_search'}, {'type': 'web_search_tool_result'}]}, None),
        ({'stop_reason': 'pause_turn', 'content': [{'type': 'server_tool_use', 'name': 'web_search'}, {'type': 'text', 'text': 'Still searching'}]}, None),
        ({'stop_reason': 'end_turn', 'content': [{'type': 'server_tool_use', 'name': 'web_search'}, {'type': 'unknown_item'}, {'type': 'text', 'text': 'Example answer'}]}, None),
        ({'stop_reason': 'refusal', 'content': [{'type': 'web_search_tool_result'}, {'type': 'refusal', 'refusal': 'Policy'}]}, True),
        ({'status': 'completed', 'output': [{'type': 'search_results'}, {'type': 'message', 'content': [{'type': 'output_text', 'text': 'Example answer'}]}]}, False),
        ({'status': 'completed', 'output': [{'type': 'search_results'}]}, None),
        ({'status': 'in_progress', 'output': [{'type': 'search_results'}, {'type': 'message', 'content': [{'type': 'output_text', 'text': 'Partial answer'}]}]}, None),
        ({'status': 'completed', 'output': [{'type': 'search_results'}, {'type': 'message', 'content': [{'type': 'refusal', 'refusal': 'Policy'}]}]}, True),
        ({'status': 'completed', 'steps': [{'type': 'google_search_call'}, {'type': 'google_search_result'}, {'type': 'model_output', 'content': [{'type': 'text', 'text': 'Example answer'}]}]}, False),
        ({'status': 'completed', 'steps': [{'type': 'user_input', 'content': [{'type': 'text', 'text': 'Example question'}]}, {'type': 'thought'}, {'type': 'model_output', 'content': [{'type': 'text', 'text': 'Example answer'}]}, {'type': 'google_search_call'}, {'type': 'google_search_result'}]}, False),
        ({'status': 'completed', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'Example answer'}]}, {'type': 'thought'}]}, False),
        ({'status': 'in_progress', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'Partial answer'}]}, {'type': 'google_search_result'}]}, None),
        ({'status': 'completed', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'Example answer'}]}, {'type': 'google_search_result'}, {'type': 'unknown_item'}]}, None),
        ({'status': 'completed', 'steps': [{'type': 'google_search_result'}]}, None),
        ({'status': 'in_progress', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'Partial answer'}]}]}, None),
        ({'status': 'failed', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'Partial answer'}]}]}, None),
        ({'status': 'completed', 'steps': [{'type': 'unknown_item'}, {'type': 'model_output', 'content': [{'type': 'text', 'text': 'Example answer'}]}]}, None),
        ({'status': 'completed', 'steps': [{'type': 'model_output', 'content': [{'type': 'unknown_item'}]}]}, None),
        ({'status': 'completed', 'steps': [{'type': 'model_output', 'content': [{'type': 'text', 'text': 'Earlier answer'}]}, {'type': 'user_input', 'content': [{'type': 'text', 'text': 'Next question'}]}]}, None),
        ({'stop_reason': 'end_turn', 'content': [{'type': 'web_search_tool_result'}, {'type': 'thinking', 'thinking': 'Searching'}]}, None),
        ({'stop_reason': [], 'content': [{'type': 'text', 'text': 'Example'}]}, None),
        ({'stop_reason': {}, 'content': [{'type': 'text', 'text': 'Example'}]}, None),
        ({'stop_reason': 'end_turn', 'content': [{'type': []}]}, None),
        ({'status': 'completed', 'steps': [{'type': []}, {'type': 'model_output', 'content': [{'type': 'text', 'text': 'Example'}]}]}, None),
    ]:
        facts = model_evidence(response=response)
        assert facts['refusal_signal'] is expected
        if expected is not None:
            assert facts['response_received'] is True
        if expected is False:
            assert model_evidence(response=response, stream_chunks=[], stream_complete=False)['refusal_signal'] is None
