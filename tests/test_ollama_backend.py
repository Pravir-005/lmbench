import json

import httpx
import pytest

from lmbench.backends.ollama import BackendError, OllamaBackend

NS = 1_000_000_000


def make_backend(handler):
    return OllamaBackend(transport=httpx.MockTransport(handler))


def ndjson(*chunks):
    return "\n".join(json.dumps(c) for c in chunks).encode()


def test_list_models_parses_details():
    def handler(req):
        assert req.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [
            {"name": "qwen2.5:7b", "size": 4_700_000_000,
             "details": {"parameter_size": "7.6B", "quantization_level": "Q4_K_M", "family": "qwen2"}},
            {"name": "tiny:latest"},
        ]})
    models = make_backend(handler).list_models()
    assert [m.name for m in models] == ["qwen2.5:7b", "tiny:latest"]
    assert models[0].parameter_size == "7.6B" and models[0].quantization == "Q4_K_M"
    assert models[1].quantization is None


def test_generate_converts_nanoseconds_and_collects_text():
    final = {"done": True, "total_duration": 3 * NS, "load_duration": 1 * NS,
             "prompt_eval_count": 20, "prompt_eval_duration": NS // 2,
             "eval_count": 100, "eval_duration": 2 * NS}

    def handler(req):
        body = json.loads(req.content)
        assert body["stream"] is True
        assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 42
        assert body["options"]["num_ctx"] == 4096
        return httpx.Response(200, content=ndjson({"response": "Hello"}, {"response": " world"}, final))

    r = make_backend(handler).generate("m", "hi", num_ctx=4096)
    assert r.text == "Hello world"
    assert (r.output_tokens, r.prompt_tokens) == (100, 20)
    assert r.eval_s == 2.0 and r.load_s == 1.0 and r.prompt_eval_s == 0.5 and r.total_s == 3.0
    assert r.ttft_s is not None and r.ttft_s >= 0


def test_thinking_chunk_counts_for_ttft():
    final = {"done": True, "eval_count": 5, "eval_duration": NS}

    def handler(req):
        return httpx.Response(200, content=ndjson({"response": "", "thinking": "hmm"}, final))

    assert make_backend(handler).generate("m", "hi").ttft_s is not None


def test_error_in_stream_raises():
    def handler(req):
        return httpx.Response(200, content=ndjson({"error": "model not found"}))
    with pytest.raises(BackendError, match="model not found"):
        make_backend(handler).generate("nope", "hi")


def test_http_error_status_raises():
    def handler(req):
        return httpx.Response(404, json={"error": "not found"})
    with pytest.raises(BackendError, match="404"):
        make_backend(handler).generate("nope", "hi")


def test_stream_without_done_raises():
    def handler(req):
        return httpx.Response(200, content=ndjson({"response": "partial"}))
    with pytest.raises(BackendError, match="final"):
        make_backend(handler).generate("m", "hi")


def test_unreachable_server_gives_friendly_error():
    def handler(req):
        raise httpx.ConnectError("refused")
    with pytest.raises(BackendError, match="ollama serve"):
        make_backend(handler).list_models()
    with pytest.raises(BackendError, match="ollama serve"):
        make_backend(handler).generate("m", "hi")

def test_unload_sends_keep_alive_zero():
    seen = {}

    def handler(req):
        if req.url.path == "/api/generate":
            seen.update(json.loads(req.content))
        return httpx.Response(200, json={"done": True})
    make_backend(handler).unload("m")
    assert seen == {"model": "m", "keep_alive": 0}

def test_unload_waits_until_the_model_is_gone():
    polls = {"n": 0}

    def handler(req):
        if req.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        polls["n"] += 1
        loaded = [{"name": "m:latest", "model": "m:latest"}] if polls["n"] < 3 else []
        return httpx.Response(200, json={"models": loaded})
    make_backend(handler).unload("m")
    assert polls["n"] == 3                      # polled /api/ps until it came back empty

def test_unload_gives_up_after_the_timeout():
    def handler(req):
        if req.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(200, json={"models": [{"name": "m:latest", "model": "m:latest"}]})
    make_backend(handler).unload("m", wait_s=0.5)      # must return, not hang
