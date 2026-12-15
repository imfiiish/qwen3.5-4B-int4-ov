#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for Qwen3.5-4B on OpenVINO GenAI.

Endpoints:
    GET  /health
    GET  /v1/models
    POST /v1/chat/completions   (streaming + non-streaming, images supported)
    POST /v1/completions        (plain text prompt)

Environment variables:
    MODEL_PATH        default ./models/Qwen3.5-4B-int4-ov
    OV_DEVICE         default GPU (CPU / GPU / NPU)
    HOST              default 127.0.0.1
    PORT              default 8000
    API_KEY           optional bearer token; if set, requests must send
                      "Authorization: Bearer <API_KEY>"
    ENABLE_THINKING   default 1 (model default). 0 disables thinking.
    MTP               default 0. 1 enables MTP speculative decoding
                      (greedy decoding only, disables prefix caching).
    MAX_NEW_TOKENS    default 2048
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Iterator

import openvino_genai as ov_genai
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from ovqwen import (
    DEFAULT_DEVICE,
    DEFAULT_MODEL_PATH,
    ReasoningStreamSplitter,
    acquire_lock,
    apply_model_eos,
    build_history,
    load_pipeline,
    release_lock,
    split_reasoning,
)

STATE: dict[str, Any] = {}


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def load_model(
    model_path: str | None = None,
    device: str | None = None,
    use_mtp: bool | None = None,
) -> None:
    model_path = model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    device = device or os.environ.get("OV_DEVICE", DEFAULT_DEVICE)
    if use_mtp is None:
        use_mtp = env_bool("MTP", False)
    started = time.time()
    pipe = load_pipeline(model_path, device, use_mtp=use_mtp)
    STATE.update(
        pipe=pipe,
        model_path=model_path,
        device=device,
        use_mtp=use_mtp,
        model_id="qwen3.5-4b-ov",
        loaded_at=int(time.time()),
        load_seconds=round(time.time() - started, 2),
    )
    print(f"[server] loaded {model_path} on {device} (mtp={use_mtp}) "
          f"in {STATE['load_seconds']}s", flush=True)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "pipe" not in STATE:
        load_model()
    yield


app = FastAPI(
    title="Qwen3.5-4B OpenVINO GenAI server",
    version="1.0",
    lifespan=lifespan,
)


def check_auth(request: Request) -> None:
    key = os.environ.get("API_KEY")
    if not key:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if token != key:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ----------------------------------------------------------------- schemas


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "qwen3.5-4b-ov"
    messages: list[dict[str, Any]]
    stream: bool = False
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    seed: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    n: int = 1
    stream_options: dict[str, Any] | None = None
    # Qwen3.5 / OpenVINO specific extensions
    enable_thinking: bool | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    separate_reasoning: bool = False


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "qwen3.5-4b-ov"
    prompt: str | list[str]
    stream: bool = False
    max_tokens: int | None = 2048
    temperature: float = 0.0
    top_p: float = 0.9
    top_k: int = 50
    stop: str | list[str] | None = None
    seed: int | None = None
    n: int = 1


def resolve_thinking(req: ChatCompletionRequest) -> bool:
    if req.enable_thinking is not None:
        return req.enable_thinking
    kwargs = req.chat_template_kwargs or {}
    if "enable_thinking" in kwargs:
        return bool(kwargs["enable_thinking"])
    return env_bool("ENABLE_THINKING", True)


def make_generation_config(
    *,
    max_tokens: int | None,
    temperature: float,
    top_p: float,
    top_k: int,
    stop: str | list[str] | None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    repetition_penalty: float | None = None,
    use_mtp: bool = False,
) -> ov_genai.GenerationConfig:
    cfg = ov_genai.GenerationConfig()
    cfg.max_new_tokens = max_tokens or int(os.environ.get("MAX_NEW_TOKENS", "2048"))
    if stop:
        cfg.stop_strings = [stop] if isinstance(stop, str) else list(stop)
    if use_mtp:
        # MTP speculative decoding only supports greedy decoding.
        cfg.do_sample = False
        cfg.num_assistant_tokens = 2
        return cfg
    if temperature is None or temperature <= 0:
        cfg.do_sample = False
    else:
        cfg.do_sample = True
        cfg.temperature = temperature
        cfg.top_p = top_p
        cfg.top_k = top_k
    if seed is not None:
        cfg.rng_seed = seed
    if presence_penalty is not None:
        cfg.presence_penalty = presence_penalty
    if frequency_penalty is not None:
        cfg.frequency_penalty = frequency_penalty
    if repetition_penalty is not None:
        cfg.repetition_penalty = repetition_penalty
    return cfg


def usage_from_result(result: Any) -> dict[str, int]:
    pm = result.perf_metrics
    prompt_tokens = pm.get_num_input_tokens()
    completion_tokens = pm.get_num_generated_tokens()
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


# ------------------------------------------------------------------ routes


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": STATE.get("model_id"),
        "path": STATE.get("model_path"),
        "device": STATE.get("device"),
        "mtp": STATE.get("use_mtp"),
    }


@app.get("/v1/models")
def list_models(_: None = Depends(check_auth)) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": STATE.get("model_id", "qwen3.5-4b-ov"),
                "object": "model",
                "created": int(STATE.get("loaded_at", time.time())),
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest, _: None = Depends(check_auth)):
    if req.n != 1:
        raise HTTPException(status_code=400, detail="only n=1 is supported")
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    enable_thinking = resolve_thinking(req)
    cfg = make_generation_config(
        max_tokens=req.max_completion_tokens or req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        stop=req.stop,
        seed=req.seed,
        presence_penalty=req.presence_penalty,
        frequency_penalty=req.frequency_penalty,
        repetition_penalty=req.repetition_penalty,
        use_mtp=STATE.get("use_mtp", False),
    )

    try:
        history, images = build_history(req.messages, enable_thinking=enable_thinking)
    except Exception as exc:  # e.g. bad image
        raise HTTPException(status_code=400, detail=f"invalid request: {exc}")

    pipe = STATE["pipe"]
    apply_model_eos(pipe, cfg)
    model_id = STATE.get("model_id", req.model)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if not req.stream:
        acquire_lock()
        try:
            kwargs = {"generation_config": cfg}
            if images:
                kwargs["images"] = images
            result = pipe.generate(history, **kwargs)
        finally:
            release_lock()
        text = result.texts[0]
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if req.separate_reasoning:
            reasoning, answer = split_reasoning(text)
            message["content"] = answer
            if reasoning:
                message["reasoning_content"] = reasoning
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}
            ],
            "usage": usage_from_result(result),
        }

    include_usage = bool((req.stream_options or {}).get("include_usage"))

    def event_stream() -> Iterator[str]:
        def chunk(delta: dict[str, Any] | None, finish: str | None = None,
                  usage: dict[str, int] | None = None) -> str:
            payload: dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [],
            }
            if delta is not None:
                payload["choices"] = [
                    {"index": 0, "delta": delta, "finish_reason": finish}
                ]
            else:
                payload["choices"] = [
                    {"index": 0, "delta": {}, "finish_reason": finish}
                ]
            if usage is not None:
                payload["usage"] = usage
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        acquire_lock()
        result_box: dict[str, Any] = {}
        event_queue: list[tuple[str, str]] = []
        try:
            yield chunk({"role": "assistant", "content": ""})
            splitter = (ReasoningStreamSplitter(expect_reasoning=enable_thinking)
                       if req.separate_reasoning else None)

            def streamer(text: str) -> bool:
                if splitter is None:
                    if text:
                        event_queue.append(("content", text))
                else:
                    for channel, delta in splitter.feed(text):
                        event_queue.append((channel, delta))
                return False

            for channel, delta in _iter_generation(pipe, history, images, cfg,
                                                   streamer, event_queue,
                                                   splitter, result_box):
                if channel == "content":
                    yield chunk({"content": delta})
                else:
                    yield chunk({"reasoning_content": delta})
            final_usage = None
            if include_usage and "result" in result_box:
                final_usage = usage_from_result(result_box["result"])
            yield chunk(None, finish="stop")
            if include_usage and final_usage is not None:
                payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [],
                    "usage": final_usage,
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            release_lock()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _iter_generation(pipe, history, images, cfg, streamer, event_queue,
                     splitter, result_box) -> Iterator[tuple[str, str]]:
    """Run blocking generation on a worker thread and yield deltas as they arrive."""
    error: list[BaseException] = []
    done = threading.Event()

    def worker() -> None:
        try:
            kwargs = {"generation_config": cfg, "streamer": streamer}
            if images:
                kwargs["images"] = images
            result_box["result"] = pipe.generate(history, **kwargs)
        except BaseException as exc:  # noqa: BLE001
            error.append(exc)
        finally:
            if splitter is not None:
                event_queue.extend(splitter.flush())
            done.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while True:
        if event_queue:
            while event_queue:
                yield event_queue.pop(0)
            continue
        if done.is_set():
            # drain anything appended just before done was set
            if event_queue:
                continue
            break
        done.wait(0.005)
    thread.join()
    if error:
        raise error[0]


@app.post("/v1/completions")
def completions(req: CompletionRequest, _: None = Depends(check_auth)):
    if req.n != 1:
        raise HTTPException(status_code=400, detail="only n=1 is supported")
    if isinstance(req.prompt, list):
        raise HTTPException(status_code=400, detail="only a single prompt string is supported")

    cfg = make_generation_config(
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        stop=req.stop,
        seed=req.seed,
        use_mtp=STATE.get("use_mtp", False),
    )
    messages = [{"role": "user", "content": req.prompt}]
    history, images = build_history(messages, enable_thinking=env_bool("ENABLE_THINKING", True))
    pipe = STATE["pipe"]
    apply_model_eos(pipe, cfg)
    model_id = STATE.get("model_id", req.model)
    completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if not req.stream:
        acquire_lock()
        try:
            kwargs = {"generation_config": cfg}
            if images:
                kwargs["images"] = images
            result = pipe.generate(history, **kwargs)
        finally:
            release_lock()
        return {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "text": result.texts[0], "finish_reason": "stop"}],
            "usage": usage_from_result(result),
        }

    def event_stream() -> Iterator[str]:
        acquire_lock()
        try:
            queue: list[str] = []
            result_box: dict[str, Any] = {}

            def streamer(text: str) -> bool:
                if text:
                    queue.append(text)
                return False

            for _channel, delta in _iter_generation(pipe, history, images, cfg,
                                                    streamer, queue, None, result_box):
                payload = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            final = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            release_lock()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--device", default=os.environ.get("OV_DEVICE", DEFAULT_DEVICE))
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--mtp", action="store_true", default=env_bool("MTP", False))
    args = parser.parse_args()

    STATE["loaded_at"] = time.time()
    load_model(args.model, args.device, args.mtp)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
