# Contestants

A contestant is named by a spec: `[label=]backend:name[?option=value&option=value]`. The label (default:
`backend:name`) is how it appears in reports. `duel models` prints this page's summary.

## Capabilities

Each backend declares what it can do: `generate` (chat), `vision` (images in messages), `tools` (native tool
calling), `classify`, `embed`, `predict` (anything else), `agent` (an external agent program). A task asks for
what it needs; some capabilities are emulated:

- a chat model **classifies** by choosing a letter among the classes (at most 26) or by naming the object,
  matched to the class names by words, then spelling;
- a chat model without native tools is an **agent** through a text protocol (`Action:` / `Action Input:` /
  `Final Answer:`).

A contestant that cannot take a task is skipped for that task, and the report says why.

## Backends

### APIs and servers speaking the OpenAI protocol

`openai`, `openrouter`, `groq`, `together`, `mistral`, `deepseek`, `gemini`, `xai`, `fireworks` use the provider's
endpoint and key (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, ...). `vllm`, `sglang`, `llamacpp`, `lmstudio`, `mlx`,
`llamafile`, `jan`, `koboldcpp`
point to a local server (`http://localhost:8000/v1` for vLLM, `:30000` SGLang, `:8080` llama.cpp and
`mlx_lm.server` and llamafile, `:1234` LM Studio, `:1337` Jan, `:5001` KoboldCpp). Options: `base_url`, `api_key`,
`api_key_env`, `capabilities`, `local`.

Requests carry text and images (as data URLs) and tools. When a server rejects a parameter (for instance
`temperature` on a reasoning model, or `max_tokens` where `max_completion_tokens` is expected), duelbench drops
or renames it and records it in the report under `dropped_params`. Extra request fields can be passed through
the task's `generate` settings (for example `reasoning_effort`).

```bash
vllm serve Qwen/Qwen3-8B &                      # any OpenAI-compatible server
duel run -t gsm8k -m vllm:Qwen/Qwen3-8B -m openai:gpt-5-mini
```

### Anthropic

`anthropic:claude-opus-5-5`, with the official SDK (`pip install "duelbench[anthropic]"`, `ANTHROPIC_API_KEY`).
Options: `effort` (`low` to `max`, sets `output_config.effort`), `thinking`, `max_tokens` / `min_max_tokens`
(thinking shares the output budget, so at least 16,000 tokens are allowed by default), `betas`, `sampling=true`
(send temperature and top_p, for older models that accept them), `fallbacks=default`.

Evaluation choices: current Claude models reject sampling parameters, so none are sent by default (use
`--epochs` to measure their variability); a refusal is recorded as such, and the server-side fallback to another
model is **off** unless you set `fallbacks`, because a duel must measure the model it names (with fallbacks on,
the model that actually answered is recorded). Assistant turns are replayed verbatim in tool loops.

### Ollama

`ollama:<model>` on `OLLAMA_HOST` (default `http://localhost:11434`, or `?host=`). The model's capabilities
(vision, tools, thinking) are read from Ollama, and its weights' digest is recorded, so a re-pulled model does
not reuse old cached answers. Options: `think` (`true`, `false`, or a level for models that accept one),
`num_ctx`, `num_thread`, `num_gpu`, `keep_alive`. The report includes Ollama's exact prompt and decoding speeds.

### Local PyTorch models

| Backend | Example | Notes |
|---|---|---|
| `timm` | `timm:resnet50.a1_in1k` | ImageNet outputs are mapped to the task's classes by WordNet id, so 22k-class models work on 1k tasks and every model works on Imagenette |
| `clip` (or `siglip`) | `clip:openai/clip-vit-base-patch32`, `siglip:google/siglip-base-patch16-224` | zero-shot: compares the image with `a photo of a {label}.` (`templates=a photo of a {}.\|a drawing of a {}.`) |
| `hf` | `hf:Qwen/Qwen3-0.6B` | transformers chat model; `dtype`, `enable_thinking`, `trust_remote_code` (off by default) |
| `st` | `st:sentence-transformers/all-MiniLM-L6-v2` | sentence-transformers; `prefix`, `query_prefix` |

**Device**: `device=auto` (default) picks CUDA (or ROCm builds of PyTorch), then Apple MPS, then CPU; force one
with `device=cuda`, `device=mps` or `device=cpu`. The report records the device and its name. Requests are
grouped into batches automatically (`batch_size=32`), and each batch runs on a worker thread.

Contestants that compute on this machine (local PyTorch models, Ollama on localhost, local servers, `py:` and
`cmd:`) run one after the other, so that none of them slows the other down or steals its memory. Remote APIs
run concurrently.

A server counts as local when its address is `localhost`, a private address (`192.168.…`, `10.…`, `172.16-31.…`,
Tailscale's `100.64-127.…`) or a name that public DNS does not serve: a Docker service (`http://llama:8080/v1`), a
LAN name (`gpu-box`, `nas.local`, `box.lan`). A local server gets one request at a time, and contestants on the
same server run one after the other. Override the guess with `local=true` (your own server behind a public name)
or `local=false`.

## Any other AI: `py:` and `cmd:`

**`py:module:function`** (or `py:path/to/file.py:function`) calls your function with the request object
(`GenerateRequest`, `ClassifyRequest`, `EmbedRequest`, `PredictRequest`); it may be async and may return a plain
value (a string, a label, a list of vectors) or a result object. A class works too: it is instantiated once
(with the spec's options as keyword arguments) and its `generate` / `classify` / `embed` / `predict` methods are
used.

```python
# my_asr.py: a speech recogniser as a contestant (use with a predict task and the wer scorer)
import whisper
_model = whisper.load_model("small")

def predict(req):
    return _model.transcribe(req.input)["text"]
```

**`cmd:<command>`** runs a program for each request: the request arrives as JSON on standard input
(`{"kind": "generate", "request": {...}}`, images as data URLs) and the program prints a JSON answer
(`{"text": ...}`, `{"label": ...}` or `{"ranking": [...]}`, `{"vectors": [...]}`, `{"output": ...}`; plain text is
accepted for `generate`). Everything after `cmd:` is the command, so a `cmd:` contestant takes its options from a
duel file, for example to keep one process alive instead of starting one per request:

```yaml
models:
  - label: my-model
    spec: cmd:python serve_my_model.py
    options: {persistent: true}   # one long-running process, one JSON object per line
```

### External agents

For workspace tasks (such as `bugfix`), a `cmd:` contestant is an **agent CLI**: it runs inside a copy of the
workspace with `{instruction}` and `{workspace}` substituted in the command (shell-quoted) and in the
environment (`DUELBENCH_INSTRUCTION`, `DUELBENCH_WORKSPACE`); whatever it leaves in the workspace is then tested
in the sandbox by the task's hidden tests. The agent itself runs on your machine: see [sandbox.md](sandbox.md).

```bash
duel run -t bugfix -m "agent-a=cmd:my-agent --prompt {instruction}" -m "loop=ollama:qwen3:8b"
```

## Baselines

- `oracle` replays the gold answer (and plays the engine's best move in games). A sound task gives it 100%.
- `random` answers at random (a random letter, a random ranking, a random legal move).
- `constant:<text>` always answers the same thing.

They make quick sanity checks (`duel check`) and calibration points in reports.

## Writing a backend

Subclass `duelbench.models.base.Model`, set `backend`, `capabilities` and `default_concurrency`, implement
`generate` / `classify` / `embed` / `predict` as async methods, raise `ModelError(message, retryable=..., fatal=...)`
on failure, and override `fingerprint()` if something besides the name and options determines the outputs.
Register it in `BACKENDS`, or publish it as a plugin:

```toml
[project.entry-points."duelbench.models"]
mybackend = "my_package.backend:MyModel"
```
