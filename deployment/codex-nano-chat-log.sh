#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) == Darwin ]]; then
    tty_option=-T
    if [[ -t 0 && -t 1 ]]; then tty_option=-t; fi
    remote_args=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "$@")
    exec ssh -i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes \
        -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no \
        -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
        "$tty_option" toru@192.168.1.13 "cd ~/project/llm && exec ./codex-nano-chat-log.sh $remote_args"
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 - "$project_dir/logs/llama-api" "$@" 3<&0 <<'PY'
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

archive = Path(sys.argv[1])
max_bytes = 500_000_000
request_id = re.compile(r"[a-f0-9]{32}")
terminal_controls = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
chat_roles = {"user": "ユーザー", "assistant": "アシスタント"}
directions = {"input": "入力", "output": "出力", "progress": "途中", "reasoning": "推論中", "tool": "ツール呼び出し"}
parser = argparse.ArgumentParser(
    prog="codex-nano-chat-log.sh", description="llama.cpp の会話本文を入力と出力に分けて表示します。"
)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--list", action="store_true", help="保存したリクエスト一覧")
mode.add_argument("--show", metavar="ID", help="リクエスト ID を指定して表示（先頭数文字でも可）")
mode.add_argument("--follow", action="store_true", help="推論 API の新着を表示")
mode.add_argument("--once", action="store_true", help="保存した入出力を一度だけ表示")
mode.add_argument("--sync", action="store_true", help="保存容量を確認し、上限を超えた分を削除")
mode.add_argument("--record-api", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--output-only", action="store_true", help="出力・推論・ツール呼び出しを表示")
args = parser.parse_args(sys.argv[2:])


def archive_paths():
    return [path for path in archive.glob("*.jsonl")
            if request_id.fullmatch(path.stem) and not path.is_symlink() and path.is_file()]


def trim(incoming=0, keep=None):
    entries = [(path.stat(), path) for path in archive_paths()]
    size = sum(info.st_size for info, _ in entries)
    for info, path in sorted(entries, key=lambda entry: entry[0].st_mtime_ns):
        if size + incoming <= max_bytes:
            return
        if path != keep:
            path.unlink()
            size -= info.st_size


def append_record():
    with os.fdopen(3, "rb") as payload:
        try:
            event = json.load(payload)
        except (ValueError, UnicodeError):
            parser.exit(1, "API ログの形式が正しくありません。\n")
    rid = event.get("id", "")
    if not request_id.fullmatch(rid) or event.get("direction") not in directions:
        parser.exit(1, "API ログの ID または方向が正しくありません。\n")
    line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    path = archive / f"{rid}.jsonl"
    if len(line) + (path.stat().st_size if path.exists() else 0) > max_bytes:
        parser.exit(1, "この API ログは保存上限を超えています。\n")
    trim(len(line), keep=path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "ab") as output:
        output.write(line)


def content_text(content):
    if isinstance(content, str):
        return content if content.strip() else ""
    if not isinstance(content, list):
        return ""
    texts = []
    for part in content:
        text = None
        if isinstance(part, str):
            text = part
        elif isinstance(part, dict):
            kind = part.get("type")
            if kind in ("text", "input_text", "output_text"):
                text = part.get("text")
            elif kind == "refusal":
                text = part.get("refusal")
        if isinstance(text, str) and text.strip():
            texts.append(text)
    return "\n\n".join(texts)


def chat_messages(items):
    for item in items:
        if not isinstance(item, dict) or item.get("type", "message") != "message":
            continue
        role = item.get("role")
        if role in ("user", "assistant") and (text := content_text(item.get("content"))):
            yield role, text


def input_text(body):
    messages = body.get("messages", body.get("input"))
    if isinstance(messages, list):
        return "\n\n".join(f"[{chat_roles[role]}]\n{text}" for role, text in chat_messages(messages))
    return content_text(messages if messages is not None else body.get("prompt"))


def choice_messages(choices):
    for choice in choices:
        if isinstance(choice, dict):
            message = choice.get("message")
            yield message if isinstance(message, dict) else choice


def output_text(body):
    output = body.get("output")
    if isinstance(output, list):
        return "\n\n".join(text for role, text in chat_messages(output) if role == "assistant")

    choices = body.get("choices")
    if isinstance(choices, list):
        texts = []
        for source in choice_messages(choices):
            text = content_text(source.get("content", source.get("text")))
            if not text:
                text = content_text(source.get("refusal"))
            if text:
                texts.append(text)
        return "\n\n".join(texts)
    return content_text(body.get("content"))


def reasoning_parts(parts, kind, field):
    if not isinstance(parts, list):
        return ""
    return "\n\n".join(text for part in parts if isinstance(part, dict) and part.get("type") == kind
                       and (text := content_text(part.get(field))))


def output_reasoning(body):
    output = body.get("output")
    if isinstance(output, list):
        texts = []
        for item in output:
            if isinstance(item, dict) and item.get("type") == "reasoning":
                text = reasoning_parts(item.get("content"), "reasoning_text", "text")
                text = text or reasoning_parts(item.get("summary"), "summary_text", "text")
                if text:
                    texts.append(text)
        return "\n\n".join(texts)
    choices = body.get("choices")
    if isinstance(choices, list):
        return "\n\n".join(text for choice in choice_messages(choices)
                           if (text := content_text(choice.get("reasoning_content"))))
    return content_text(body.get("reasoning_content")) or reasoning_parts(body.get("content"), "thinking", "thinking")


def error_text(body):
    errors = body.get("errors")
    if not isinstance(errors, list):
        errors = [body.get("error")]
    details = [content_text(error.get("message") if isinstance(error, dict) else error) for error in errors]
    return "\n\n".join(detail for detail in details if detail)


def display(line, reasoning_seen):
    try:
        event = json.loads(line)
        timestamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
        timestamp = timestamp.astimezone().isoformat(sep=" ", timespec="seconds")
        rid = event["id"]
        direction = event["direction"]
        body = event["body"]
    except (TypeError, ValueError, KeyError, AttributeError):
        return reasoning_seen
    if not isinstance(rid, str) or not request_id.fullmatch(rid) or direction not in directions:
        return reasoning_seen
    if direction == "input" and args.output_only:
        return reasoning_seen

    details = []
    status = event.get("status")
    if isinstance(status, int) and status >= 400:
        details.append(f"HTTP {status}")
    if isinstance(body, dict) and body.get("interrupted"):
        details.append("中断")
        body = body.get("body")

    def print_section(label, text):
        header = "  ".join([label, timestamp, f"#{rid[:8]}", *details])
        text = terminal_controls.sub(lambda match: f"\\x{ord(match[0]):02x}", text.replace("\r\n", "\n"))
        print(f"--- {header} ---\n{text or '（会話本文なし）'}\n", flush=True)

    if isinstance(body, dict):
        if body.get("truncated"):
            details.append("一部のみ")
        if direction in ("progress", "reasoning"):
            text = content_text(body.get("text"))
        elif direction == "tool":
            text = "\n".join(filter(None, (content_text(body.get("name")), content_text(body.get("arguments")))))
        elif direction == "input":
            text = input_text(body)
        else:
            if not reasoning_seen and (reasoning := output_reasoning(body)):
                print_section("推論", reasoning)
            text = output_text(body) or error_text(body)
    else:
        text = content_text(body)

    print_section(directions[direction], text)
    return reasoning_seen or (direction == "reasoning" and bool(text))


def follow():
    offsets = {}
    for path in archive_paths():
        try:
            info = path.stat()
            offsets[(info.st_dev, info.st_ino)] = (info.st_size, False)
        except FileNotFoundError:
            continue
    print("llama.cpp の会話を監視中。Ctrl+C で終了。", flush=True)
    while True:
        try:
            paths = sorted(archive_paths(), key=lambda path: path.stat().st_mtime_ns)
        except FileNotFoundError:
            continue
        next_offsets = {}
        for path in paths:
            try:
                with path.open("rb") as stream:
                    info = os.fstat(stream.fileno())
                    key = (info.st_dev, info.st_ino)
                    position, reasoning_seen = offsets.get(key, (0, False))
                    if position > info.st_size:
                        position, reasoning_seen = 0, False
                    stream.seek(position)
                    while line := stream.readline():
                        if not line.endswith(b"\n"):
                            break
                        reasoning_seen = display(line, reasoning_seen)
                        position = stream.tell()
                    next_offsets[key] = (position, reasoning_seen)
            except FileNotFoundError:
                continue
        offsets = next_offsets
        time.sleep(1)


def main():
    os.umask(0o077)
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    directory = os.open(archive, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if args.follow or (sys.stdout.isatty() and not any(
            (args.list, args.show, args.sync, args.once, args.record_api)
        )):
            follow()
            return

        fcntl.flock(directory, fcntl.LOCK_EX)
        if args.record_api:
            append_record()
            return
        trim()
        paths = sorted(archive_paths(), key=lambda path: path.stat().st_mtime_ns)
        if args.sync:
            return
        if args.list:
            for path in reversed(paths):
                info = path.stat()
                stamp = datetime.fromtimestamp(info.st_mtime).astimezone().isoformat(timespec="seconds")
                print(f"{stamp}  {path.stem}  {info.st_size:,} bytes")
            return
        if args.show:
            paths = [path for path in paths if path.stem.startswith(args.show.lower())]
            if len(paths) != 1:
                parser.exit(1, "リクエスト ID を１件に絞れません。--list で確認してください。\n")
        fcntl.flock(directory, fcntl.LOCK_UN)
        if not paths:
            print("保存された llama.cpp の入出力はまだありません。")
        for path in paths:
            try:
                with path.open("rb") as stream:
                    reasoning_seen = False
                    for line in stream:
                        if line.endswith(b"\n"):
                            reasoning_seen = display(line, reasoning_seen)
            except FileNotFoundError:
                continue
    finally:
        os.close(directory)


try:
    main()
except KeyboardInterrupt:
    pass
except BrokenPipeError:
    sys.stdout = None
except OSError as error:
    parser.exit(1, f"API ログを処理できません — {error}\n")
PY
