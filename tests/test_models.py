import asyncio
import json
import sys

import httpx

from duelbench.models import create_model, parse_spec
from duelbench.models.anthropic import to_anthropic
from duelbench.models.openai_compat import OpenAICompatible
from duelbench.types import ClassifyRequest, GenerateRequest, Image, Message, Tool, ToolCall

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


def test_parse_spec():
    assert parse_spec("ollama:qwen3:1.7b?think=false&temperature=0.2") == (
        None, "ollama", "qwen3:1.7b", {"think": False, "temperature": 0.2})
    assert parse_spec("fast=openai:gpt-x")[0] == "fast"
    assert parse_spec("cmd:python a.py --x=1?y") == (None, "cmd", "python a.py --x=1?y", {})
    assert parse_spec("oracle") == (None, "oracle", "", {})


def test_generation_options_become_params():
    m = create_model("vllm:my-model?temperature=0.7&max_tokens=99&base_url=https://gpu.example.com:1/v1")
    assert m.params == {"temperature": 0.7, "max_tokens": 99}
    assert m.base_url == "https://gpu.example.com:1/v1" and m.local is False


def test_local_servers_run_one_at_a_time():
    """A server reached by a Docker or LAN name must not be queried like a remote API (8 requests at once,
    concurrently with the other contestants)."""
    from duelbench.models.base import LOCAL_MACHINE
    from duelbench.models.openai_compat import is_local_host

    for host in ["localhost", "127.0.0.1", "::1", "llama", "gpu-box", "nas.local", "box.lan", "192.168.1.50",
                 "10.1.2.3", "172.17.0.2", "100.101.102.103", "host.docker.internal"]:
        assert is_local_host(host), host
    for host in ["api.openai.com", "openrouter.ai", "gpu.example.com", "172.217.1.1", "8.8.8.8", ""]:
        assert not is_local_host(host), host

    m = create_model("llamacpp:qwen?base_url=http://llama:8080/v1")
    assert m.local and m.concurrency == 1 and m.resource() == "http://llama:8080/v1"
    assert create_model("llamacpp:qwen").resource() == LOCAL_MACHINE
    remote = create_model("vllm:qwen?base_url=https://gpu.example.com/v1")
    assert remote.resource() is None and remote.concurrency == 8
    forced = create_model("vllm:qwen?base_url=https://gpu.example.com/v1&local=true")
    assert forced.local and forced.concurrency == 1 and forced.resource() == "https://gpu.example.com/v1"
    assert create_model("llamacpp:qwen?base_url=http://llama:8080/v1&local=false").resource() is None
    # scheduling only: the same model answers the same way, so the cache is shared
    assert forced.fingerprint() == remote.fingerprint()


def test_new_openai_compatible_local_presets():
    from duelbench.models.base import LOCAL_MACHINE

    expected = {
        "llamafile": "http://localhost:8080/v1",
        "jan": "http://localhost:1337/v1",
        "koboldcpp": "http://localhost:5001/v1",
    }
    for provider, base_url in expected.items():
        model = create_model(f"{provider}:model")
        assert model.base_url == base_url
        assert model.local and model.resource() == LOCAL_MACHINE


def test_openai_request_and_response():
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "model": "m-2026", "choices": [{"finish_reason": "tool_calls", "message": {
                "content": None, "tool_calls": [{"id": "c1", "function": {"name": "calc", "arguments": '{"x": 1}'}}]}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3}})

    m = OpenAICompatible("m", provider="vllm")
    m._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    req = GenerateRequest([Message("system", "be brief"), Message("user", [Image(data=PNG), "what?"])],
                          max_tokens=10, temperature=0, tools=[Tool("calc", "d", {"type": "object"})])
    res = asyncio.run(m.generate(req))
    body = seen["body"]
    assert body["messages"][1]["content"][0]["type"] == "image_url"
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert body["tools"][0]["function"]["name"] == "calc" and body["max_tokens"] == 10
    assert res.tool_calls[0].arguments == {"x": 1} and res.stop_reason == "tool_calls"
    assert res.usage.input_tokens == 12 and res.model_version == "m-2026"


def test_openai_drops_unsupported_parameter():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'temperature'"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    m = OpenAICompatible("m", provider="vllm")
    m._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = asyncio.run(m.generate(GenerateRequest([Message("user", "hi")], temperature=0)))
    assert res.text == "ok" and len(calls) == 2 and "temperature" in m._dropped


def test_anthropic_conversion_groups_tool_results_and_replays_content():
    msgs = [Message("system", "sys"), Message("user", [Image(data=PNG), "q"]),
            Message("assistant", "", tool_calls=[ToolCall("t1", "calc", {"x": 1}), ToolCall("t2", "calc", {"x": 2})],
                    meta={"anthropic_content": [{"type": "thinking", "thinking": "", "signature": "s"}]}),
            Message("tool", "1", tool_call_id="t1"), Message("tool", "2", tool_call_id="t2")]
    system, out = to_anthropic(msgs)
    assert system == "sys"
    assert out[0]["content"][0]["type"] == "image"
    assert out[1]["content"][0]["type"] == "thinking"  # replayed verbatim
    assert [b["tool_use_id"] for b in out[2]["content"]] == ["t1", "t2"]  # one user turn


def test_command_model_json_protocol(tmp_path):
    script = tmp_path / "echo_model.py"
    script.write_text("import json, sys\nreq = json.load(sys.stdin)\n"
                      "if req['kind'] == 'classify':\n    print(json.dumps({'label': req['request']['labels'][1]}))\n"
                      "else:\n    print(json.dumps({'text': req['request']['messages'][-1]['content'].upper()}))\n")
    m = create_model(f"cmd:{sys.executable} {script}")
    r = asyncio.run(m.generate(GenerateRequest([Message("user", "hello")])))
    assert r.text == "HELLO"
    c = asyncio.run(m.classify(ClassifyRequest(input="x", labels=["a", "b"])))
    assert c.ranking == [1]


def test_python_model(tmp_path):
    f = tmp_path / "mymodel.py"
    f.write_text("def predict(req):\n    return 'Paris' if 'France' in req.messages[-1].text() else '?'\n")
    m = create_model(f"py:{f}:predict")
    r = asyncio.run(m.generate(GenerateRequest([Message("user", "Capital of France?")])))
    assert r.text == "Paris"


def test_clip_features_of_transformers_4_and_5():
    from types import SimpleNamespace

    from duelbench.models.local import pooled

    assert pooled([1.0, 2.0]) == [1.0, 2.0]                                  # 4.x: the tensor itself
    assert pooled(SimpleNamespace(pooler_output=[1.0, 2.0])) == [1.0, 2.0]    # 5.x: an output object


def test_free_answer_is_matched_by_words_not_spelling():
    """A chat model naming an object among the 1,000 ImageNet classes: a word it uses must win over a label that
    merely looks similar ("shark" is not "hare", "bird" is not "Briard"); plurals and spacing do not matter."""
    from duelbench.catalog.vision import imagenet_classes
    from duelbench.models.base import _rank_by_text

    labels = [c["name"] for c in imagenet_classes()]

    def top(answer: str, k: int = 1) -> list[str]:
        return [labels[i].split(",")[0].lower() for i in _rank_by_text(answer, labels)[:k]]

    assert top("A great white shark.") == ["great white shark"]
    assert set(top("shark", 3)) == {"great white shark", "tiger shark", "hammerhead shark"}
    assert all("bird" in name for name in top("bird", 3))   # the 3 labels using the word come before "Briard"
    assert top("Golden Retriever") == ["golden retriever"]
    assert top("ostriches") == ["ostrich"]
    assert top("barber shop") == ["barbershop"]
    assert top("hammerhead") == ["hammerhead shark"]
    assert top("a laptop computer on a desk") == ["laptop computer"]
    assert top("barn owl") == ["great grey owl"]          # the head noun is the object, not "barn"
    assert top("tabby cat sitting on a sofa") == ["tabby cat"]
    assert top("red sewing machine") == ["sewing machine"]
    assert top("academic gown and cap") == ["academic gown"]


def test_chat_model_classification_cache_key_carries_the_method_version():
    """A chat model's classification is cached as a final ranking made by duelbench's prompt and matching:
    the cache key must change with them, while native classifiers and other calls keep their key."""
    from duelbench.models.base import GENERATIVE_CLASSIFY_VERSION, Model

    class Chat(Model):
        backend = "fake"

        def __init__(self):
            super().__init__("chat")
            self.capabilities = {"generate", "vision"}

    class Native(Model):
        backend = "fake"

        def __init__(self):
            super().__init__("native")
            self.capabilities = {"classify"}

        async def classify(self, req):
            raise NotImplementedError

    assert Chat().cache_kind("classify") == f"classify/generative-v{GENERATIVE_CLASSIFY_VERSION}"
    assert Chat().cache_kind("generate") == "generate"
    assert Native().cache_kind("classify") == "classify"
