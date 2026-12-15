"""Shared helpers for running Qwen3.5-4B (OpenVINO INT4 IR) with OpenVINO GenAI."""

from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import openvino as ov
import openvino_genai as ov_genai
import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = str(HERE / "models" / "Qwen3.5-4B-int4-ov")
DEFAULT_DEVICE = os.environ.get("OV_DEVICE", "GPU")
THINK_CLOSE = "</think>"

_generation_lock = threading.Lock()


def acquire_lock() -> None:
    """OpenVINO GenAI pipelines are not thread-safe: serialize all generations."""
    _generation_lock.acquire()


def release_lock() -> None:
    if _generation_lock.locked():
        _generation_lock.release()


def model_eos_token_id(pipe: ov_genai.VLMPipeline) -> int | None:
    """Return the tokenizer's EOS token id (``<|im_end|>`` for Qwen3.5)."""
    eos = pipe.get_tokenizer().get_eos_token_id()
    if eos is None or int(eos) < 0:
        return None
    return int(eos)


def apply_model_eos(
    pipe: ov_genai.VLMPipeline,
    cfg: ov_genai.GenerationConfig,
) -> ov_genai.GenerationConfig:
    """Force the tokenizer EOS id onto a GenerationConfig.

    The OpenVINO Qwen3.5-4B INT4 IR ships ``generation_config.json`` with
    ``eos_token_id = 248044`` (``<|endoftext|>``, which is also the pad token),
    while ``chat_template.jinja`` ends turns with ``<|im_end|>`` (id 248046,
    reported by the tokenizer as EOS). Without overriding this, generation does
    not stop at the end of an assistant reply and the model keeps writing fake
    ``user`` / ``assistant`` turns (e.g. a repeated "hello" transcript loop).
    """
    eos = model_eos_token_id(pipe)
    if eos is not None:
        cfg.set_eos_token_id(eos)
    return cfg


def configure_pipeline_eos(pipe: ov_genai.VLMPipeline) -> None:
    """Fix the pipeline's default generation config so callers inherit the right EOS."""
    eos = model_eos_token_id(pipe)
    if eos is None:
        return
    cfg = pipe.get_generation_config()
    cfg.set_eos_token_id(eos)
    pipe.set_generation_config(cfg)


def load_pipeline(
    model_path: str = DEFAULT_MODEL_PATH,
    device: str = DEFAULT_DEVICE,
    use_mtp: bool = False,
) -> ov_genai.VLMPipeline:
    """Load the VLM pipeline.

    use_mtp=True enables the bundled Multi-Token-Prediction speculative decoding
    head (greedy decoding only, prefix caching disabled -- see model card).
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at {model_path!r}. Run ./download_model.sh first."
        )
    if use_mtp:
        scheduler_config = ov_genai.SchedulerConfig()
        scheduler_config.enable_prefix_caching = False
        draft = ov_genai.draft_model(model_path, device)
        pipe = ov_genai.VLMPipeline(
            model_path,
            device,
            draft_model=draft,
            scheduler_config=scheduler_config,
        )
    else:
        pipe = ov_genai.VLMPipeline(model_path, device)
    configure_pipeline_eos(pipe)
    return pipe


# ---------------------------------------------------------------- images


def image_to_tensor(image: Image.Image) -> ov.Tensor:
    """PIL image -> NHWC uint8 ov.Tensor expected by VLMPipeline."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return ov.Tensor(np.asarray(image)[None])


def open_image(src: str | bytes) -> Image.Image:
    """Open an image from raw bytes, a data URI, an http(s) URL or a local path."""
    if isinstance(src, (bytes, bytearray)):
        return Image.open(io.BytesIO(src))
    src = src.strip()
    if src.startswith("data:"):
        _, _, b64 = src.partition(",")
        return Image.open(io.BytesIO(base64.b64decode(b64)))
    if src.startswith(("http://", "https://")):
        resp = requests.get(src, timeout=60, stream=True)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content))
    if src.startswith("file://"):
        src = src[len("file://") :]
    return Image.open(src)


def load_image_tensors(sources: Iterable[str | bytes]) -> list[ov.Tensor]:
    return [image_to_tensor(open_image(s)) for s in sources]


# ---------------------------------------------------------- chat history


def build_history(
    messages: Iterable[dict[str, Any]],
    enable_thinking: bool | None = None,
) -> tuple[ov_genai.ChatHistory, list[ov.Tensor]]:
    """Convert OpenAI-style chat messages into a GenAI ChatHistory + image tensors.

    Images are referenced in the prompt with the universal ``<ov_genai_image_i>``
    media tags, where ``i`` is the index into the returned image list.

    OpenVINO GenAI's stateless ``ChatHistory`` only resolves media tags in the
    **last** message; leaving ``<ov_genai_image_N>`` tags in earlier turns makes
    ``generate()`` fail with ``Missing image/video/audio with index N (0 provided)``
    (e.g. a conversation with an image in a previous turn followed by a new
    image). Previously-attached images are therefore replaced with a plain text
    placeholder and only the final message's images are loaded/passed through.
    """
    msg_list = list(messages)
    history = ov_genai.ChatHistory()
    images: list[ov.Tensor] = []

    for msg_index, msg in enumerate(msg_list):
        role = msg.get("role", "user")
        content = msg.get("content")
        if content is None:
            content = ""
        if isinstance(content, str):
            history.append({"role": role, "content": content})
            continue

        is_last = msg_index == len(msg_list) - 1
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            kind = item.get("type")
            if kind == "text":
                parts.append(item.get("text", ""))
            elif kind in ("image_url", "input_image", "image"):
                if not is_last:
                    parts.append("[image omitted]")
                    continue
                raw = item.get("image_url", item.get("url", item.get("image")))
                if isinstance(raw, dict):
                    raw = raw.get("url", "")
                parts.append(f"<ov_genai_image_{len(images)}>")
                images.append(image_to_tensor(open_image(raw)))
            else:
                # unknown part types: ignore gracefully
                continue
        history.append({"role": role, "content": "".join(parts)})

    if enable_thinking is not None:
        history.set_extra_context({"enable_thinking": enable_thinking})
    return history, images


class LoopDetector:
    """Detect degenerate repetition in streamed model output.

    Qwen3.5-4B INT4 can get stuck rewriting the same paragraph over and over
    inside its thinking block (for example endlessly re-drafting and
    re-counting an essay). Returning ``True`` from an OpenVINO GenAI streamer
    callback stops generation, so we feed generated text through this detector
    and terminate obviously looping output early.

    Heuristics used:
      * a degenerate tail: a long run of one repeated character (e.g. the
        model emitting spaces forever after a ``:``) or a periodic pattern
        repeated across the whole recent tail;
      * a substantial line (>= ``min_repeat_chars``) repeated ``min_repeats``
        times inside the recent window;
      * a long contiguous anchor near the end repeated ``min_repeats`` times
        (catches loops without newlines).
    """

    def __init__(
        self,
        *,
        min_repeat_chars: int = 32,
        min_repeats: int = 3,
        window: int = 4000,
        check_interval: int = 48,
        max_char_run: int = 128,
        degenerate_window: int = 256,
        max_period: int = 16,
    ) -> None:
        self.text = ""
        self._min_repeat_chars = min_repeat_chars
        self._min_repeats = min_repeats
        self._window = window
        self._check_interval = check_interval
        self._max_char_run = max_char_run
        self._degenerate_window = degenerate_window
        self._max_period = max_period
        self._next_check = check_interval
        self.detected = False

    def feed(self, chunk: str) -> bool:
        """Append a generated chunk; return True while a loop is detected."""
        if not chunk:
            return self.detected
        self.text += chunk
        if self.detected:
            return True
        # Cheap tail check runs on every chunk so degenerate whitespace loops
        # are stopped almost immediately instead of generating to max_tokens.
        if self._has_degenerate_tail(self.text):
            self.detected = True
            return True
        if len(self.text) < self._next_check:
            return False
        self._next_check = len(self.text) + self._check_interval
        self.detected = self._is_looping()
        return self.detected

    def _has_degenerate_tail(self, text: str) -> bool:
        tail = text[-self._degenerate_window :]
        if len(tail) < self._max_char_run:
            return False

        # 1. Long run of a single repeated character (spaces, dashes, CJK...).
        last = tail[-1]
        run = 0
        for ch in reversed(tail):
            if ch != last:
                break
            run += 1
        if run >= self._max_char_run:
            return True

        # 2. Short pattern repeated across the whole tail (e.g. "ababab...").
        n = len(tail)
        for period in range(2, self._max_period + 1):
            if n < period * 8:
                break
            pattern = tail[-period:]
            idx = n - period
            periodic = True
            while idx > 0:
                lo = max(0, idx - period)
                if tail[lo:idx] != tail[lo + period : idx + period]:
                    periodic = False
                    break
                idx = lo
            if periodic:
                return True
        return False

    def _is_looping(self) -> bool:
        recent = self.text[-self._window :]

        # 1. Repeated substantial lines (block-style repetition).
        counts: dict[str, int] = {}
        for raw_line in recent.splitlines():
            line = " ".join(raw_line.split())
            if len(line) < self._min_repeat_chars:
                continue
            counts[line] = counts.get(line, 0) + 1
            if counts[line] >= self._min_repeats:
                return True

        # 2. Repeated long contiguous text (loops without line breaks).
        normalized = " ".join(recent.split())
        if len(normalized) < self._min_repeat_chars * self._min_repeats:
            return False
        for size in (96, self._min_repeat_chars * 2, self._min_repeat_chars):
            for offset in (0, 64, 128, 192, 256):
                end = len(normalized) - offset
                start = end - size
                if start < 0:
                    continue
                anchor = normalized[start:end]
                if normalized.count(anchor) >= self._min_repeats:
                    return True
        return False


def split_reasoning(text: str) -> tuple[str | None, str]:
    """Split model output into (reasoning, answer) using the closing think tag."""
    if THINK_CLOSE in text:
        reasoning, _, answer = text.partition(THINK_CLOSE)
        answer = answer.lstrip("\n").rstrip()
        return reasoning.strip() or None, answer
    return None, text.rstrip()


class ReasoningStreamSplitter:
    """Incrementally separate reasoning text from the final answer while streaming."""

    def __init__(self, expect_reasoning: bool = True) -> None:
        self._expect_reasoning = expect_reasoning
        self._seen_close = False
        self._buf = ""
        self._pending = ""
        self.reasoning = ""
        self.answer = ""

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        """Feed a chunk; return list of ('reasoning'|'content', text) deltas."""
        if not self._expect_reasoning:
            if chunk:
                self.answer += chunk
                return [("content", chunk)]
            return []
        if self._seen_close:
            if chunk:
                self.answer += chunk
                return [("content", chunk)]
            return []

        self._pending += chunk
        idx = self._pending.find(THINK_CLOSE)
        if idx != -1:
            self._seen_close = True
            reasoning_part = self._pending[:idx]
            answer_part = self._pending[idx + len(THINK_CLOSE) :].lstrip("\n")
            self._pending = ""
            out: list[tuple[str, str]] = []
            if reasoning_part:
                self.reasoning += reasoning_part
                out.append(("reasoning", reasoning_part))
            if answer_part:
                self.answer += answer_part
                out.append(("content", answer_part))
            return out

        # hold back a tail that could be a partial closing tag
        keep = len(THINK_CLOSE) - 1
        if len(self._pending) > keep:
            safe = self._pending[:-keep]
            self._pending = self._pending[-keep:]
            self.reasoning += safe
            return [("reasoning", safe)]
        return []

    def flush(self) -> list[tuple[str, str]]:
        """Flush remaining buffered text (no closing tag was seen)."""
        if not self._pending:
            return []
        rest = self._pending
        self._pending = ""
        if self._seen_close:
            self.answer += rest
            return [("content", rest)]
        self.reasoning += rest
        return [("reasoning", rest)]
