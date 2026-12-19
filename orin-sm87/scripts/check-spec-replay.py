#!/usr/bin/env python3
"""Check repeated-prompt suffix verification and top_k=1 on a running Qwen4 server."""

import argparse
import hashlib
import json
import urllib.request


PROMPT = (
    "请用流畅清晰的中文详细介绍自动驾驶域控制器中 SoC 与 MCU 之间的通信机制、"
    "时间同步方式、故障隔离与功能安全冗余设计，不少于400字。"
)


def check_replay(url, model):
    def complete(label, length, **options):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": length,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            **options,
        }
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
        choice = result["choices"][0]
        content = choice["message"].get("content") or ""
        count = result["usage"]["completion_tokens"]
        if count != length or not content.strip() or len(set(content)) < 4:
            raise RuntimeError(f"{label} invalid response ({count} tokens) {content!r}")
        print(label, count, hashlib.sha256(content.encode()).hexdigest(), flush=True)
        return content

    complete("FP001", 64, frequency_penalty=0.01)
    prefix = complete("GREEDY18", 18)
    greedy = complete("GREEDY32", 32)
    top1 = complete("TK1_T001", 32, temperature=0.01, top_k=1)
    if not greedy.startswith(prefix.rstrip("\ufffd")) or top1 != greedy:
        raise RuntimeError(f"Replay mismatch {prefix!r} / {greedy!r} / {top1!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    args = parser.parse_args()
    check_replay(args.url, args.model)
