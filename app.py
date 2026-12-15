#!/usr/bin/env python3
"""CLI client for Qwen3.5-4B running on OpenVINO (text + image, streaming).

Examples:
    ./app.py "Explain OpenVINO in 3 sentences"
    ./app.py --image cat.jpg "What is in this image?"
    ./app.py --no-think -p "2+2=?" --max-new-tokens 32
    ./app.py                     # interactive chat REPL
"""

from __future__ import annotations

import argparse
import sys
import time

import openvino_genai as ov_genai

from ovqwen import (
    DEFAULT_DEVICE,
    DEFAULT_MODEL_PATH,
    LoopDetector,
    ReasoningStreamSplitter,
    apply_model_eos,
    build_history,
    load_pipeline,
)


def make_config(args, enable_thinking: bool):
    cfg = ov_genai.GenerationConfig()
    cfg.max_new_tokens = args.max_new_tokens
    cfg.do_sample = args.temperature > 0
    if args.temperature > 0:
        cfg.temperature = args.temperature
        cfg.top_p = args.top_p
        cfg.top_k = args.top_k
    return cfg


def generate(pipe, messages, args, enable_thinking: bool):
    history, images = build_history(messages, enable_thinking=enable_thinking)
    cfg = make_config(args, enable_thinking)
    apply_model_eos(pipe, cfg)
    splitter = (ReasoningStreamSplitter(expect_reasoning=enable_thinking)
               if args.separate_reasoning else None)
    detector = LoopDetector()
    looped = False
    started = time.time()
    first_token_at = None
    chunks: list[str] = []

    def streamer(text: str) -> bool:
        nonlocal first_token_at, looped
        if first_token_at is None:
            first_token_at = time.time()
        if text and detector.feed(text):
            looped = True
            return True
        if splitter is None:
            chunks.append(text)
            sys.stdout.write(text)
            sys.stdout.flush()
        else:
            for channel, delta in splitter.feed(text):
                if channel == "reasoning":
                    if not args.hide_reasoning:
                        sys.stdout.write(f"\033[2m{delta}\033[0m")
                else:
                    sys.stdout.write(delta)
                sys.stdout.flush()
        return False

    kwargs = {"generation_config": cfg, "streamer": streamer}
    if images:
        kwargs["images"] = images
    result = pipe.generate(history, **kwargs)
    if splitter is not None:
        for channel, delta in splitter.flush():
            if channel == "reasoning" and args.hide_reasoning:
                continue
            sys.stdout.write(f"\033[2m{delta}\033[0m" if channel == "reasoning" else delta)
        sys.stdout.flush()
    elapsed = time.time() - started
    n = result.perf_metrics.get_num_generated_tokens()
    print()
    if looped:
        notice = "[stopped: repetitive output loop detected]"
        print(notice, file=sys.stderr if args.quiet_stats else sys.stdout)
    if elapsed > 0 and n:
        ttft = (first_token_at - started) if first_token_at else 0.0
        print(
            f"\033[2m[{n} tokens, {n / elapsed:.1f} tok/s, "
            f"TTFT {ttft:.2f}s, total {elapsed:.2f}s]\033[0m",
            file=sys.stderr if args.quiet_stats else sys.stdout,
        )
    return splitter.answer if splitter is not None else result.texts[0]


def run_single(pipe, args):
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    content: list[dict] = []
    for image in args.image or []:
        content.append({"type": "image_url", "image_url": {"url": image}})
    content.append({"type": "text", "text": args.prompt})
    messages.append({"role": "user", "content": content})
    generate(pipe, messages, args, enable_thinking=not args.no_think)


def run_repl(pipe, args):
    enable_thinking = not args.no_think
    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    pending_images: list[str] = []

    print(
        "Qwen3.5-4B / OpenVINO chat. Commands: "
        "/image <path>, /think on|off, /reset, /stats, /quit"
    )
    print(f"device={args.device} thinking={'on' if enable_thinking else 'off'}")

    while True:
        try:
            line = input("\n\033[1mYou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/reset":
            messages.clear()
            pending_images.clear()
            if args.system:
                messages.append({"role": "system", "content": args.system})
            print("(history cleared)")
            continue
        if line == "/stats":
            print(f"(messages={len(messages)}, pending_images={len(pending_images)}, "
                  f"thinking={'on' if enable_thinking else 'off'})")
            continue
        if line.startswith("/think"):
            arg = line.split(maxsplit=1)
            enable_thinking = not (len(arg) == 2 and arg[1] in ("off", "0", "false"))
            print(f"(thinking={'on' if enable_thinking else 'off'})")
            continue
        if line.startswith("/image"):
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                pending_images.append(parts[1])
                print(f"(attached image: {parts[1]})")
            else:
                print("usage: /image <path or url>")
            continue

        content: list[dict] = []
        for img in pending_images:
            content.append({"type": "image_url", "image_url": {"url": img}})
        content.append({"type": "text", "text": line})
        pending_images.clear()
        messages.append({"role": "user", "content": content})

        print("\n\033[1mQwen3.5>\033[0m ", end="", flush=True)
        answer = generate(pipe, messages, args, enable_thinking=enable_thinking)
        messages.append({"role": "assistant", "content": answer})


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-4B with OpenVINO GenAI")
    parser.add_argument("prompt", nargs="?", help="prompt; omit for interactive chat")
    parser.add_argument("-p", "--prompt", dest="prompt_opt", help="prompt (alternative)")
    parser.add_argument("--image", action="append", help="image path, URL or data URI (repeatable)")
    parser.add_argument("--system", help="system prompt")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="CPU, GPU, NPU or e.g. GPU.0")
    parser.add_argument("--mtp", action="store_true", help="enable MTP speculative decoding (greedy only)")
    parser.add_argument("--no-think", action="store_true", help="disable model thinking")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--separate-reasoning", action="store_true",
                        help="dim/hide reasoning (before </think>) instead of printing it inline")
    parser.add_argument("--hide-reasoning", action="store_true",
                        help="with --separate-reasoning, hide reasoning instead of dimming it")
    parser.add_argument("--quiet-stats", action="store_true")
    args = parser.parse_args()

    args.prompt = args.prompt_opt or args.prompt
    if args.hide_reasoning:
        args.separate_reasoning = True

    t0 = time.time()
    pipe = load_pipeline(args.model, args.device, use_mtp=args.mtp)
    print(f"[loaded {args.model} on {args.device} in {time.time() - t0:.1f}s]",
          file=sys.stderr)

    if args.prompt:
        run_single(pipe, args)
    else:
        run_repl(pipe, args)


if __name__ == "__main__":
    main()
