#!/usr/bin/env bash
set -euo pipefail

source_mode=proxy
if [[ ${1:-} == --proxy ]]; then
    shift
elif [[ $(uname -s) == Darwin && ${1:-} != --record-api && ${1:-} != --sync ]]; then
    source_mode=sessions
fi
if [[ $source_mode == proxy && $(uname -s) == Darwin ]]; then
    tty_option=-T
    if [[ -t 0 && -t 1 ]]; then tty_option=-t; fi
    remote_args=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "$@")
    exec ssh -i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes \
        -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no \
        -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
        "$tty_option" toru@192.168.1.13 "cd ~/project/llm && exec ./codex-nano-chat-log.sh $remote_args"
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 - "$project_dir/logs/llama-api" "$source_mode" "$@" 3<&0 <<'PY'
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
local_sessions = sys.argv[2] == "sessions"
max_bytes = 500_000_000
request_id = re.compile(r"[a-f0-9]{32}")
terminal_controls = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
chat_roles = {"user": "ユーザー", "assistant": "アシスタント"}
directions = {"input": "入力", "output": "出力", "progress": "途中", "reasoning": "推論中", "tool": "ツール呼び出し"}
parser = argparse.ArgumentParser(
    prog="codex-nano-chat-log.sh", description="MacのNano会話を表示（旧APIログは --proxy を先頭に指定）。" if local_sessions else "llama.cpp の会話本文を表示します。"
)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--list", action="store_true", help="保存した会話のID一覧")
mode.add_argument("--show", metavar="ID", help="IDを指定して表示（先頭数文字でも可）")
mode.add_argument("--follow", action="store_true", help="新着を監視")
mode.add_argument("--once", action="store_true", help="保存した入出力を一度だけ表示")
if local_sessions:
    mode.add_argument("--latest", action="store_true", help="最近更新されたNano会話を表示")
else:
    mode.add_argument("--sync", action="store_true", help="保存容量を確認し、上限を超えた分を削除")
    mode.add_argument("--record-api", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--output-only", action="store_true", help="出力・推論・ツール呼び出しを表示")
args = parser.parse_args(sys.argv[3:])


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


def print_section(label, timestamp, rid, text, details=()):
    header = "  ".join([label, timestamp, f"#{rid}", *details])
    text = terminal_controls.sub(lambda match: f"\\x{ord(match[0]):02x}", text.replace("\r\n", "\n"))
    print(f"--- {header} ---\n{text or '（会話本文なし）'}\n", flush=True)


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
                print_section("推論", timestamp, rid[:8], reasoning, details)
            text = output_text(body) or error_text(body)
    else:
        text = content_text(body)

    print_section(directions[direction], timestamp, rid[:8], text, details)
    return reasoning_seen or (direction == "reasoning" and bool(text))


def session_header(stream):
    """Return (session ID, first Nano turn offset), False for other providers, or None if pending."""
    line = stream.readline()
    if not line.endswith(b"\n"):
        return None
    meta = json.loads(line).get("payload", {})
    if meta.get("model_provider") != "lan_llm":
        return False
    for line in stream:
        if b'"turn_context"' in line[:120] and line.endswith(b"\n"):
            event = json.loads(line)
            if event.get("type") == "turn_context" and event["payload"].get("model") == "nano-local":
                return meta["id"], stream.tell()
    return None


def display_session(event, sid):
    item = event.get("payload", {})
    kind = item.get("type")
    if event.get("type") == "event_msg" and kind == "item_completed":
        message = item.get("item", {})
        if message.get("type") != "UserMessage" or args.output_only:
            return
        label, text = "入力", content_text(message.get("content"))
    elif event.get("type") != "response_item":
        return
    elif kind == "message" and item.get("role") == "assistant":
        label, text = "出力", content_text(item.get("content"))
    elif kind == "reasoning":
        label, text = "推論", output_reasoning({"output": [item]})
    elif kind in ("function_call", "custom_tool_call"):
        label = "ツール呼び出し"
        text = "\n".join(filter(None, (item.get("name"), item.get("arguments") or item.get("input"))))
    elif kind in ("function_call_output", "custom_tool_call_output"):
        label, text = "ツール結果", content_text(item.get("output"))
    else:
        return
    if text:
        stamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).astimezone()
        print_section(label, stamp.isoformat(sep=" ", timespec="seconds"), sid, text)


def view_sessions():
    root = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"
    live = args.follow or (sys.stdout.isatty() and not any((args.list, args.show, args.latest, args.once)))
    headers, offsets = {}, {}
    first = True
    while True:
        sessions = []
        for path in root.glob("*/*/*/rollout-*.jsonl"):
            try:
                info = path.stat()
                key = (info.st_dev, info.st_ino)
                if key not in headers:
                    with path.open("rb") as stream:
                        header = session_header(stream)
                    if header is None:
                        continue
                    headers[key] = header
                if headers[key]:
                    sid, start = headers[key]
                    sessions.append((info.st_mtime_ns, path, key, sid, start, info.st_size))
            except FileNotFoundError:
                continue
        sessions.sort()
        if args.list:
            for mtime, path, key, sid, start, size in reversed(sessions):
                stamp = datetime.fromtimestamp(mtime / 1e9).astimezone().isoformat(timespec="seconds")
                print(f"{stamp}  {sid}  {size:,} bytes")
            return
        if args.show:
            sessions = [entry for entry in sessions if entry[3].startswith(args.show.lower())]
            if len(sessions) != 1:
                parser.exit(1, "セッションIDを1件に絞れません。--list で確認してください。\n")
        if args.latest:
            sessions = sessions[-1:]
        for _, path, key, sid, start, size in sessions:
            position, active = offsets.get(key, (start, True))
            if size == position:
                continue
            if size < position:
                position, active = start, True
            try:
                with path.open("rb") as stream:
                    stream.seek(position)
                    while stream.tell() < size:
                        line = stream.readline()
                        if not line.endswith(b"\n"):
                            break
                        position = stream.tell()
                        if first and live and b'"turn_context"' not in line[:120]:
                            continue
                        event = json.loads(line)
                        if event.get("type") == "turn_context":
                            active = event["payload"].get("model") == "nano-local"
                        elif active and not (first and live):
                            display_session(event, sid)
                offsets[key] = position, active
            except FileNotFoundError:
                continue
        if not live:
            if not sessions:
                print("保存されたNanoの会話はまだありません。")
            return
        if first:
            print("MacのNano会話の新着を監視中。Ctrl+Cで終了。", flush=True)
        first = False
        time.sleep(1)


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
    if local_sessions:
        view_sessions()
    else:
        main()
except KeyboardInterrupt:
    pass
except BrokenPipeError:
    sys.stdout = None
except OSError as error:
    parser.exit(1, f"API ログを処理できません — {error}\n")
PY
