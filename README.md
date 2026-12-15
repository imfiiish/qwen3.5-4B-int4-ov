# Qwen3.5-4B on OpenVINO — local deployment

Local inference + OpenAI-compatible API for **Qwen/Qwen3.5-4B** (vision-language,
thinking model) using the pre-converted OpenVINO INT4 IR
[`OpenVINO/Qwen3.5-4B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3.5-4B-int4-ov).

## What is here

| Path | Purpose |
|---|---|
| `pyproject.toml` / `uv.lock` | uv-managed project: OpenVINO 2026.5.1 + GenAI + FastAPI (locked) |
| `.venv/` | Environment created by `uv sync` (Python 3.14) |
| `models/Qwen3.5-4B-int4-ov/` | OpenVINO IR, INT4 weights, ~3.4 GB (downloaded) |
| `ovqwen.py` | Shared helpers: pipeline load, chat-history/image conversion, reasoning splitter |
| `app.py` | CLI: one-shot prompts and interactive streaming chat (text + images) |
| `server.py` | OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) |
| `start-server.sh` | Wrapper that starts `server.py` |
| `download_model.sh` | Re-download / update the model files |

Hardware this was set up on: Intel Core Ultra 5 125H + Intel Arc iGPU (Meteor Lake),
30 GB RAM. Devices exposed to OpenVINO: `CPU`, `GPU`, `NPU`.

## Quick start

```bash
cd ~/Projects/llm

# CLI one-shot (streaming, thinking disabled)
uv run python app.py --no-think "Explain OpenVINO in 3 sentences"

# CLI with an image
uv run python app.py --no-think --image photo.jpg "What is in this image?"

# Interactive chat (commands: /image <path>, /think on|off, /reset, /stats, /quit)
uv run python app.py

# OpenAI-compatible server (default: GPU, 127.0.0.1:8000)
./start-server.sh
# or: OV_DEVICE=CPU PORT=8000 HOST=0.0.0.0 API_KEY=secret ./start-server.sh
```

`--device` / `OV_DEVICE` accepts `GPU` (default, fastest here), `CPU`, `GPU.0`, etc.

## CLI options (`app.py`)

```
--model PATH              default models/Qwen3.5-4B-int4-ov
--device GPU|CPU          default GPU
--image PATH|URL|DATAURI  repeatable
--system "..."            system prompt
--no-think                disable the model's thinking block (much faster/terser)
--separate-reasoning      render reasoning dimmed instead of inline
--hide-reasoning          with --separate-reasoning, hide reasoning completely
--max-new-tokens N        default 2048
--temperature T           default 0.0 (greedy); >0 enables sampling
--top-p / --top-k         sampling params (used when temperature > 0)
--mtp                     MTP speculative decoding (greedy only, ~15% faster)
--quiet-stats             hide the per-response stats line
```

## OpenAI-compatible server

Environment variables: `MODEL_PATH`, `OV_DEVICE` (default `GPU`), `HOST`
(default `127.0.0.1`), `PORT` (default `8000`), `API_KEY` (optional bearer token),
`ENABLE_THINKING` (default `1`), `MTP` (default `0`), `MAX_NEW_TOKENS` (default `2048`),
`LOOP_DETECTION` (default `1`: stop degenerate repeated output early) and
`THINKING_FALLBACK` (default `1`: if a repetition loop happens inside the thinking
block before any answer, retry once with thinking disabled).

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-4b-ov",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "enable_thinking": false,
    "max_tokens": 64
  }'
```

Streaming, usage reporting, stop strings, temperature/top_p/top_k/seed/penalties and
image inputs (data URI, http(s) URL) follow the OpenAI schema.

Extensions:
- `"enable_thinking": false` (or `"chat_template_kwargs": {"enable_thinking": false}`)
  disables Qwen3.5 thinking.
- `"separate_reasoning": true` returns reasoning in `reasoning_content` and the final
  answer in `content` (works for non-streaming and streaming deltas).
- Image messages use standard OpenAI format:
  ```json
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="qwen3.5-4b-ov",
    messages=[{"role": "user", "content": "Hello!"}],
    extra_body={"enable_thinking": False},
    stream=True,
)
for chunk in resp:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Notes:
- The pipeline is guarded by a lock: requests are processed **one at a time**
  (a single -4B model instance saturates the GPU). If a streaming client
  disconnects/aborts, generation is cancelled and the lock is only released after
  the worker thread has actually stopped, so a new request never overlaps a
  still-running `generate()` call.
- Degenerate repetition loops in generated text are detected and cut off; if the
  loop happened while thinking, the request automatically falls back to a
  thinking-disabled generation so an answer is still produced.
- `/health` returns model path, device and MTP flag.
- The `openai` Python SDK is in the `dev` dependency group (`uv sync` installs it)
  for the example above; it is not required to run the server.

## Performance (measured on this machine, 100 output tokens, greedy)

| Device / mode | Load time | Generation | Notes |
|---|---|---|---|
| GPU (Arc iGPU), plain | ~6 s | ~20 tok/s | default |
| GPU + MTP (`--mtp`) | ~14 s | ~23 tok/s | greedy only, prefix cache off |
| CPU (Core Ultra 5 125H) | ~2.6 s | ~11 tok/s | no iGPU needed |
| NPU | — | did not work in test | NPU compile stalled on this multimodal IR |

Streaming TTFT after warm-up is ~0.2-0.5 s for short prompts (GPU).
With thinking enabled, responses are much longer (reasoning is generated before
`</think>` and the answer), so latency per answer grows accordingly.

## Rebuilding / updating

```bash
# re-create / update env (reads pyproject.toml + uv.lock)
uv sync

# re-download model (~3.4 GB)
./download_model.sh                     # INT4 (default, recommended)
MODEL_REPO=OpenVINO/Qwen3.5-4B-int8-ov ./download_model.sh models/Qwen3.5-4B-int8-ov
MODEL_REPO=OpenVINO/Qwen3.5-4B-fp16-ov ./download_model.sh models/Qwen3.5-4B-fp16-ov
```

The IR requires OpenVINO >= 2026.4; this deployment uses 2026.5.1.

## Alternatives

If you need multi-client concurrency/autoscaling, the OpenVINO Model Server (OVMS,
Docker image `openvino/model_server`) can serve the same model directory with the
same OpenAI API. Docker/Podman is not installed on this machine, so the Python
server above is used instead.

## uv usage

Everything runs through uv (`uv sync` creates `.venv` and installs the pinned
dependencies from `pyproject.toml` / `uv.lock`):

```bash
uv sync                              # install / restore environment
uv run python app.py "hello"         # CLI
uv run python server.py              # API server
uv add <package>                     # add a dependency (updates lockfile)
uv run --with openai python -c "..." # ad-hoc package without touching the project
```
