"""Provider raw-response parsing retains normal SDK telemetry."""

import json

import httpx
import openai

from metergraph import _capture
from metergraph._capture import Options, Runtime


class Rows:
    def __init__(self):
        self.rows = []
    def enqueue(self, row):
        self.rows.append(row)
        return True


def test_openai_raw_response_parse_preserves_identity_usage_and_content(tmp_path):
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(app_root=str(tmp_path))))
    def handle(request):
        return httpx.Response(200, json={
            'id': 'synthetic-response', 'object': 'chat.completion', 'model': 'example-model',
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': 'synthetic answer'}}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7},
        })
    client = openai.OpenAI(api_key='test', http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    try:
        _capture.wrap(client, provider='openai')
        raw = client.chat.completions.with_raw_response.create(
            model='example-model', messages=[{'role': 'user', 'content': 'synthetic prompt'}])
        assert rows.rows == []
        parsed = raw.parse()
        assert raw.parse() is parsed
        assert parsed.choices[0].message.content == 'synthetic answer'
        assert len(rows.rows) == 1
        row = rows.rows[0]
        assert row['request_id'] == 'synthetic-response'
        assert (row['input_tokens'], row['output_tokens']) == (5, 2)
        assert 'synthetic prompt' in row['request_json']
        assert 'synthetic answer' in row['response_text']
    finally:
        _capture.set_runtime(None)
        client.close()


def test_openai_raw_stream_records_only_when_consumed(tmp_path):
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(app_root=str(tmp_path))))
    chunks = [
        {'id': 'synthetic-response', 'object': 'chat.completion.chunk', 'model': 'example-model',
         'choices': [{'index': 0, 'delta': {'content': 'synthetic answer'}, 'finish_reason': None}]},
        {'id': 'synthetic-response', 'object': 'chat.completion.chunk', 'model': 'example-model',
         'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
        {'id': 'synthetic-response', 'object': 'chat.completion.chunk', 'model': 'example-model',
         'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7}},
    ]
    body = ''.join('data: ' + json.dumps(chunk) + '\n\n' for chunk in chunks) + 'data: [DONE]\n\n'
    client = openai.OpenAI(api_key='test', http_client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=body))))
    try:
        _capture.wrap(client, provider='openai')
        raw = client.chat.completions.with_raw_response.create(
            model='example-model', messages=[{'role': 'user', 'content': 'synthetic prompt'}], stream=True)
        stream = raw.parse()
        assert raw.parse() is stream
        assert rows.rows == []
        assert len(list(stream)) == 2
        assert len(rows.rows) == 1
        assert rows.rows[0]['input_tokens'] == 5
        assert rows.rows[0]['output_tokens'] == 2
        assert 'synthetic answer' in rows.rows[0]['response_text']
    finally:
        _capture.set_runtime(None)
        client.close()


def test_anthropic_raw_response_parse_captures_usage_and_content(tmp_path):
    import anthropic
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(app_root=str(tmp_path))))
    payload = {
            'id': 'synthetic-message', 'type': 'message', 'role': 'assistant',
            'model': 'example-model', 'content': [{'type': 'text', 'text': 'synthetic answer'}],
            'stop_reason': 'end_turn', 'stop_sequence': None,
            'usage': {'input_tokens': 5, 'output_tokens': 2},
        }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    try:
        client = anthropic.Anthropic(api_key='test', http_client=httpx.Client(transport=transport))
    except TypeError:
        import httpx2
        transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=payload))
        client = anthropic.Anthropic(api_key='test', http_client=httpx2.Client(transport=transport))
    try:
        _capture.wrap(client, provider='anthropic')
        raw = client.messages.with_raw_response.create(
            model='example-model', max_tokens=10,
            messages=[{'role': 'user', 'content': 'synthetic prompt'}])
        parsed = raw.parse()
        assert raw.parse() is parsed
        assert len(rows.rows) == 1
        row = rows.rows[0]
        assert row['request_id'] == 'synthetic-message'
        assert (row['input_tokens'], row['output_tokens']) == (5, 2)
        assert 'synthetic prompt' in row['request_json']
        assert 'synthetic answer' in row['response_text']
    finally:
        _capture.set_runtime(None)
        client.close()


def test_concurrent_raw_response_parses_emit_one_record(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    rows = Rows()
    _capture.set_runtime(Runtime(rows, Options(app_root=str(tmp_path))))
    payload = {
        'id': 'synthetic-response', 'object': 'chat.completion', 'model': 'example-model',
        'choices': [{'index': 0, 'finish_reason': 'stop',
                     'message': {'role': 'assistant', 'content': 'synthetic answer'}}],
        'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7},
    }
    client = openai.OpenAI(api_key='test', http_client=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload))))
    try:
        _capture.wrap(client, provider='openai')
        raw = client.chat.completions.with_raw_response.create(
            model='example-model', messages=[{'role': 'user', 'content': 'synthetic prompt'}])
        with ThreadPoolExecutor(max_workers=8) as executor:
            parsed = list(executor.map(lambda _: raw.parse(), range(40)))
        assert all(item is parsed[0] for item in parsed)
        assert len(rows.rows) == 1
    finally:
        _capture.set_runtime(None)
        client.close()
