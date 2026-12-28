#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) == Darwin ]]; then
    tty_option=-T
    if [[ -t 0 && -t 1 ]]; then tty_option=-t; fi
    remote_args=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "$@")
    exec ssh -i "$HOME/.ssh/id_ed25519_nano_linux" -o IdentitiesOnly=yes \
        -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no \
        -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
        "$tty_option" toru@192.168.1.13 "cd ~/project/llm && exec ./nano-token-graph.sh $remote_args"
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 - "$project_dir/logs/nano-service.log" "$@" <<'PY'
import argparse
from collections import deque
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import NamedTuple, Optional
from unicodedata import east_asian_width

parser = argparse.ArgumentParser(
    prog="nano-token-graph.sh",
    description="実行中のNanoテストを優先し、終了後は通常サービスに戻ります。llama-server の生成結果、CPU・RAM・GPU・VRAM の使用状況、GPUクロック・ファン・制限状態を表示します。",
)
parser.add_argument("--once", action="store_true", help="生成結果とグラフを一度だけ表示")
parser.add_argument("--log", type=Path, help="Linux上で読み込むログファイル（指定時は自動検出を無効化）")
args = parser.parse_args(sys.argv[2:])
legacy_log = Path(sys.argv[1])
fast_unit = "nano-fast.service"
legacy_unit = "mistral-nano.service"


def unit_pid(unit):
    value = command_output("systemctl", "--user", "show", unit, "-p", "MainPID", "--value").strip()
    return int(value) if value.isdecimal() and int(value) > 0 else None


live = sys.stdout.isatty() and not args.once

server_start = "llama_server: initializing"
elapsed_log_time = re.compile(rb"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3})\s")
task_id = re.compile(r"\| task\s+(\d+)\s+\|")
decoding = re.compile(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+)\s*t/s")
prefill = re.compile(r"prompt processing, n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+)")
prompt_eval = re.compile(r"prompt eval time\s*=\s*([\d.]+) ms(?:\s*/\s*(\d+) tokens)?")
completed = re.compile(
    r"eval time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens.*?,\s*([\d.]+) tokens per second"
)
released = re.compile(r"stop processing: n_tokens = (\d+), truncated = 0\b")


class Completion(NamedTuple):
    task: int
    tokens: int
    speed: float
    finished_at: Optional[float]
    observed: bool
    prompt_seconds: Optional[float]
    evaluated_tokens: Optional[int]
    generation_seconds: float
    input_tokens: Optional[int] = None


class ApiRequest(NamedTuple):
    received_at: float
    finished_at: float
    output_tokens: int
    input_tokens: Optional[int]
    cached_tokens: Optional[int]


history = deque(maxlen=8)
prompt_stats = {}
awaiting_release = {}
current = None
status = "リクエスト待ち"
measured_task = None
completed_tokens = 0
completed_seconds = 0.0
running_tokens = 0
running_seconds = 0.0


def reset_running():
    global measured_task, running_tokens, running_seconds
    measured_task = None
    running_tokens = 0
    running_seconds = 0.0


def consume(line, since_start, completed_at):
    global current, status, measured_task, completed_tokens, completed_seconds
    global running_tokens, running_seconds
    if server_start in line:
        current = None
        prompt_stats.clear()
        awaiting_release.clear()
        reset_running()
        status = "モデル読み込み中"
        return
    if "server_run_i: model loaded" in line:
        status = "リクエスト待ち"
        return

    task = task_id.search(line)
    if not task:
        return
    number = int(task[1])
    if "processing task, is_child = 0" in line:
        awaiting_release.pop(number, None)
        current = number
        reset_running()
        if since_start:
            measured_task = number
        status = f"#{number} 入力処理中"
    elif match := decoding.search(line):
        current = number
        tokens, speed = int(match[1]), float(match[2])
        status = f"#{number} 生成中  {tokens:,} tokens  {speed:.2f} tok/s"
        if speed > 0:
            status += f"  約{tokens/speed:.2f}秒  {1000/speed:.2f} ms/token"
        if measured_task == number and speed > 0:
            running_tokens = tokens
            running_seconds = tokens / speed
    elif match := prefill.search(line):
        current = number
        status = f"#{number} 入力処理中  新規評価 {int(match[1]):,} tokens  {float(match[2]):.0%}"
    elif match := prompt_eval.search(line):
        prompt_stats[number] = float(match[1]) / 1000, int(match[2]) if match[2] is not None else None
    elif "prompt eval time" not in line and (match := completed.search(line)):
        tokens = int(match[2])
        generation_seconds = float(match[1]) / 1000
        observed = completed_at is None and since_start
        finished_at = time.time() if observed else completed_at
        prompt_seconds, evaluated_tokens = prompt_stats.pop(number, (None, None))
        entry = Completion(number, tokens, float(match[3]), finished_at, observed,
                           prompt_seconds, evaluated_tokens, generation_seconds)
        if server_timings and tokens > 0:
            if len(history) == history.maxlen:
                awaiting_release.pop(history[0].task, None)
            awaiting_release[number] = entry
        history.append(entry)
        if measured_task == number:
            completed_tokens += tokens
            completed_seconds += generation_seconds
            reset_running()
        if current == number:
            current = None
            status = "リクエスト待ち"
    elif "draft acceptance =" in line:
        awaiting_release.pop(number, None)
    elif "stop processing:" in line or "send_error:" in line:
        entry = awaiting_release.pop(number, None)
        if entry is not None and (release := released.search(line)) and entry in history:
            # At release the last sampled token has not been fed back into the slot.
            input_tokens = int(release[1]) - (entry.tokens - 1)
            if entry.evaluated_tokens is not None and input_tokens >= entry.evaluated_tokens:
                history[history.index(entry)] = entry._replace(input_tokens=input_tokens)
        prompt_stats.pop(number, None)
        if current == number:
            current = None
            reset_running()
            status = "リクエスト待ち"


def log_seconds(line):
    match = elapsed_log_time.match(line)
    if not match:
        return None
    minutes, seconds, millis, micros = map(int, match.groups())
    return minutes * 60 + seconds + millis / 1000 + micros / 1_000_000


def historical_starts(stream, info):
    # 既定ログの起動行を systemd のサービス起動時刻に対応付ける。
    # ジャーナルの欠落やログの編集で対応を確かめられない場合は推定しない。
    if source.log.resolve() != legacy_log.resolve() or not info.st_size:
        return {}
    starts = []
    last_elapsed = None
    position = 0
    marker = server_start.encode()
    while (remaining := info.st_size - position) > 0 and (line := stream.readline(remaining)):
        if line.endswith(b"\n"):
            if marker in line:
                starts.append(position)
            elapsed = log_seconds(line)
            if elapsed is not None:
                last_elapsed = elapsed
        position = stream.tell()
    stream.seek(0)
    if not starts or last_elapsed is None:
        return {}
    try:
        entries = subprocess.check_output(
            ["journalctl", "--user-unit=mistral-nano.service", "--no-pager", "-o", "json",
             "MESSAGE_ID=39f53479d3a045ac8e11786248231fbf"],
            stderr=subprocess.DEVNULL, timeout=3,
        )
        times = [int(json.loads(line)["__REALTIME_TIMESTAMP"]) / 1_000_000
                 for line in entries.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return {}
    if len(times) != len(starts) or abs(times[-1] + last_elapsed - info.st_mtime) > 5:
        return {}
    return dict(zip(starts, times))


def token_count(value):
    return value if type(value) is int and value >= 0 else None


@lru_cache(maxsize=64)
def api_request_timing(path, _mtime_ns, _size):
    # ファイルに追記されたらキャッシュキーが変わる。
    received_at = None
    try:
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                direction = event["direction"]
                if direction == "input":
                    received_at = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp()
                elif direction == "output" and received_at is not None:
                    body = event["body"]
                    if not isinstance(body, dict) or body.get("interrupted"):
                        return None
                    usage = body.get("usage") or {}
                    output_tokens = token_count(usage.get(
                        "output_tokens", usage.get("completion_tokens", body.get("tokens_predicted")),
                    ))
                    if output_tokens is None:
                        return None
                    input_tokens = token_count(usage.get(
                        "input_tokens", usage.get("prompt_tokens", body.get("tokens_evaluated")),
                    ))
                    details = usage.get("input_tokens_details", usage.get("prompt_tokens_details")) or {}
                    cached_tokens = token_count(details.get("cached_tokens", (body.get("timings") or {}).get("cache_n")))
                    if event.get("route") in ("/messages", "/v1/messages"):
                        # Anthropic 形式の input_tokens はキャッシュ分を含まない。
                        cached_tokens = token_count(usage.get("cache_read_input_tokens"))
                        created_tokens = token_count(usage.get("cache_creation_input_tokens"))
                        if input_tokens is not None:
                            input_tokens += (cached_tokens or 0) + (created_tokens or 0)
                    finished_at = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp()
                    return ApiRequest(received_at, finished_at, output_tokens, input_tokens, cached_tokens)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        pass
    return None


def match_api_requests(completions):
    known = [entry for entry in completions if entry.finished_at is not None and entry.tokens > 0]
    if not known:
        return {}
    archive = source.log.parent / "llama-api"
    matches = {}
    for path in archive.glob("*.jsonl"):
        try:
            info = path.stat()
        except OSError:
            continue
        if path.is_symlink() or not any(-2 <= info.st_mtime - entry.finished_at <= 10 for entry in known):
            continue
        timing = api_request_timing(path, info.st_mtime_ns, info.st_size)
        if timing is None:
            continue
        matching = [entry for entry in known if timing.output_tokens == entry.tokens
                    and abs(timing.finished_at - entry.finished_at) <= 2]
        if len(matching) == 1:
            matches.setdefault(matching[0], []).append(timing)
    return {entry: requests[0] for entry, requests in matches.items() if len(requests) == 1}


def estimate_first_token(entry, request):
    if request is None:
        return None
    # API がリクエスト本文を受信し終えてから応答が終わるまでの時間を使う。
    # サーバー側の生成時間を引く。実際の出力イベントを観測した値ではない。
    seconds = request.finished_at - request.received_at - entry.generation_seconds
    if seconds >= 0 and (entry.prompt_seconds is None or seconds >= entry.prompt_seconds - 0.1):
        return seconds
    return None


def command_output(*command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return ""


def memory_fields(path, *keys):
    try:
        with path.open() as stream:
            return {line.split(":", 1)[0]: int(line.split()[1])
                    for line in stream if line.split(":", 1)[0] in keys}
    except (OSError, ValueError, IndexError):
        return {}


# NVIDIA NVML の clocks_event_reasons.active。アイドル（0x01）は制限に含めない。
GPU_LIMITS = {
    0x02: "クロック指定",
    0x04: "電力制限",
    0x08: "HW減速",
    0x10: "同期",
    0x20: "熱制限SW",
    0x40: "熱制限HW",
    0x80: "外部電力制限",
    0x100: "画面クロック",
}


def gpu_limits(mask):
    if mask is None:
        return ("取得不可",)
    labels = [label for bit, label in GPU_LIMITS.items() if mask & bit]
    if mask & ~0x1ff:
        labels.append(f"未識別 {mask & ~0x1ff:#x}")
    return tuple(labels)


def gpu_fan(uuids, speeds):
    # nvidia-smi の fan.speed は目標回転率。実回転数は X11 のファンセンサーから取得する。
    rates = " / ".join(f"{speed}%" if speed is not None else "—" for speed in speeds)
    rpm = "—"
    if len(uuids) == 1:
        values = command_output("nvidia-settings", "-t", "-q", "[gpu:0]/GPUUUID",
                                "-q", "[fan:0]/GPUCurrentFanSpeedRPM").splitlines()
        if len(values) == 2 and values[0] in uuids and values[1].isdecimal():
            rpm = f"{values[1]} RPM"
    return f"{rpm}（目標 {rates}）"


def gpu_metrics(pid):
    gpu_rows = command_output("nvidia-smi",
                              "--query-gpu=uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,"
                              "clocks.gr,clocks_event_reasons.active,fan.speed",
                              "--format=csv,noheader,nounits")
    devices = {}
    masks = {}
    fan_speeds = {}
    for line in gpu_rows.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) == 8:
            devices[fields[0]] = tuple(int(value) if value.isdecimal() else None for value in fields[1:6])
            fan_speeds[fields[0]] = int(fields[7]) if fields[7].isdecimal() else None
            try:
                masks[fields[0]] = int(fields[6], 16)
            except ValueError:
                masks[fields[0]] = None
    if not devices:
        return None, None, "—", None, "—", gpu_limits(None), "—"

    process_devices = set()
    process_memory = []
    if pid is not None:
        rows = command_output("nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                              "--format=csv,noheader,nounits")
        for line in rows.splitlines():
            fields = [value.strip() for value in line.split(",")]
            if len(fields) == 3 and fields[0] == str(pid) and fields[1] in devices:
                gpu, memory = fields[1:]
                process_devices.add(gpu)
                if memory.isdecimal():
                    process_memory.append(int(memory))

    # Nano が使用中の GPU を優先し、使用率は平均、メモリは合計、温度は最高値を取る。
    uuids = [uuid for uuid in devices if not process_devices or uuid in process_devices]
    selected = [devices[uuid] for uuid in uuids]
    limits = tuple(dict.fromkeys(label for uuid in uuids for label in gpu_limits(masks[uuid])))
    fan = gpu_fan(uuids, [fan_speeds[uuid] for uuid in uuids])
    utilizations = [utilization for utilization, _, _, _, _ in selected if utilization is not None]
    gpu = sum(utilizations) / len(utilizations) if utilizations else None
    memories = [(used, capacity) for _, used, capacity, _, _ in selected if used is not None and capacity]
    temperature = max((temp for _, _, _, temp, _ in selected if temp is not None), default=None)
    clocks = " / ".join(f"{mhz} MHz" if mhz is not None else "—" for _, _, _, _, mhz in selected)
    device = "—"
    vram = None
    if memories:
        used, capacity = map(sum, zip(*memories))
        vram = 100 * used / capacity
        device = f"{used / 1024:.1f}/{capacity / 1024:.1f} GiB（{vram:.1f}%）"
    nano = f"{sum(process_memory) / 1024:.1f} GiB" if process_memory else "—"
    return gpu, temperature, clocks, vram, f"Nano {nano} | GPU 全体 {device}", limits, fan


def format_percent(value):
    return f"{value:.1f}%" if value is not None else "—"


class ResourceMonitor:
    def __init__(self):
        self.logical_cpus = os.cpu_count() or 1
        self.ticks_per_second = os.sysconf("SC_CLK_TCK")
        self.previous_cpu = None
        self.previous_system_cpu = None
        self.peak_cpu = None
        self.gpu_limit_history = deque(maxlen=60)

    def system_cpu_usage(self):
        previous = self.previous_system_cpu
        self.previous_system_cpu = None
        try:
            with Path("/proc/stat").open() as stream:
                label, *fields = stream.readline().split()
            if label != "cpu" or len(fields) < 5:
                return None
            # guest と guest_nice は user と nice に含まれている。
            ticks = [int(field) for field in fields[:8]]
        except (OSError, ValueError):
            return None
        total, idle = sum(ticks), sum(ticks[3:5])
        self.previous_system_cpu = (total, idle)
        if previous is not None:
            total_delta, idle_delta = total - previous[0], idle - previous[1]
            if total_delta > 0 and 0 <= idle_delta <= total_delta:
                return 100 * (total_delta - idle_delta) / total_delta
        return None

    def nano_cpu_summary(self, pid):
        usage = None
        sample = None
        if pid is not None:
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
                identity = (pid, int(fields[19]))
                ticks = int(fields[11]) + int(fields[12])
                now = time.monotonic()
                sample = (identity, ticks, now)
                if self.previous_cpu and self.previous_cpu[0] == identity:
                    _, previous_ticks, previous_time = self.previous_cpu
                    usage = 100 * (ticks - previous_ticks) / self.ticks_per_second / (now - previous_time)
                    self.peak_cpu = max(self.peak_cpu or 0.0, usage)
            except (OSError, ValueError, IndexError):
                pass
        self.previous_cpu = sample
        current_cpu = f"{usage:.1f}%（{usage / 100:.2f} コア相当）" if usage is not None else "—"
        return f"Nano {current_cpu} | ピーク {format_percent(self.peak_cpu)} | {self.logical_cpus} 論理 CPU"

    def sample(self, pid):

        cpu = self.nano_cpu_summary(pid)
        system_cpu = self.system_cpu_usage()
        host = memory_fields(Path("/proc/meminfo"), "MemTotal", "MemAvailable")
        ram_usage = None
        ram = "—"
        total = host.get("MemTotal", 0)
        if total > 0 and "MemAvailable" in host:
            used = total - host["MemAvailable"]
            ram_usage = 100 * used / total
            ram = f"{format_percent(ram_usage)}（{used / 1024**2:.1f}/{total / 1024**2:.1f} GiB）"
        nano = "—"
        if pid is not None:
            process = memory_fields(Path(f"/proc/{pid}/status"), "VmRSS", "RssFile")
            if "VmRSS" in process:
                nano = f"{process['VmRSS'] / 1024**2:.1f} GiB"
                if "RssFile" in process:
                    nano += f"（ファイル {process['RssFile'] / 1024**2:.1f}）"
        gpu, temperature, clocks, vram_usage, vram, limits, fan = gpu_metrics(pid)
        gpu_temperature = f"{temperature} °C" if temperature is not None else "—"
        self.gpu_limit_history.append(limits)
        status = "・".join(limits) or "なし"
        if live:
            recent = [label for label in GPU_LIMITS.values()
                      if any(label in sample for sample in self.gpu_limit_history)]
            if recent:
                status += " | 直近2分の検出 " + "・".join(recent)
        lines = (
            f"CPU   システム {format_percent(system_cpu)} | {cpu}",
            f"RAM   Nano RSS {nano} | システム {ram}",
            f"GPU   {format_percent(gpu)} | 温度 {gpu_temperature} | コア {clocks} | ファン {fan}",
            f"制限  {status}",
            f"VRAM  {vram}",
        )
        return (system_cpu, ram_usage, gpu, vram_usage), lines


def line_chart(title, series, width, height):
    values = [value for value in series if value is not None]
    lower, upper = 0, 100
    lower_tick, upper_tick = f"{lower:g}", f"{upper:g}"
    axis_width = max(len(lower_tick), len(upper_tick))
    plot_width = max(4, width - axis_width - 1)
    max_x, max_y = plot_width * 2 - 1, height * 4 - 1
    grid = [[0] * plot_width for _ in range(height)]
    # 1文字の点字セルを横2×縦4の画素として使う。
    dots = ((1, 2, 4, 64), (8, 16, 32, 128))
    previous = None
    for index, value in enumerate(series):
        if value is None:
            previous = None
            continue
        x = round(index * max_x / max(1, len(series) - 1))
        y = round((upper - min(upper, max(lower, value))) / (upper - lower) * max_y)
        start_x, start_y = previous if previous is not None else (x, y)
        dx, dy = x - start_x, y - start_y
        steps = max(1, dx, abs(dy))
        for step in range(steps + 1):
            dot_x = start_x + round(dx * step / steps)
            dot_y = start_y + round(dy * step / steps)
            grid[dot_y // 4][dot_x // 2] |= dots[dot_x % 2][dot_y % 4]
        previous = (x, y)

    lines = [title]
    for row, cells in enumerate(grid):
        tick = upper_tick if row == 0 else ""
        plot = "".join(chr(0x2800 + points) if points else " " for points in cells)
        if not values and row == 0:
            plot = " —"
        lines.append(f"{tick:>{axis_width}}│{plot}")
    lines.append(f"{lower_tick:>{axis_width}}└{'─' * plot_width}")
    return lines


def join_charts(charts, panel_width, side_by_side):
    if not side_by_side:
        return [line for chart in charts for line in chart]
    lines = []
    for left, right in ((charts[0], charts[1]), (charts[2], charts[3])):
        for first, second in zip(left, right):
            lines.append(first + " " * max(2, panel_width - display_width(first) + 2) + second)
    return lines


def display_width(text):
    return sum(2 if east_asian_width(char) in ("W", "F") else 1 for char in text)


def completion_table(entries, requests, columns):
    headers = ("完了時刻", "タスク", "入力", "再利用", "出力", "生成秒", "ms/token", "tok/s", "初トークン", "入力評価")
    rows = []
    for entry in entries:
        timestamp = "—"
        if entry.finished_at is not None:
            timestamp = datetime.fromtimestamp(entry.finished_at).strftime("%Y-%m-%d %H:%M:%S")
            if entry.observed:
                timestamp += "*"
        request = requests.get(entry)
        input_tokens = request.input_tokens if request else entry.input_tokens
        cached_tokens = request.cached_tokens if request else None
        if server_timings and input_tokens is not None and entry.evaluated_tokens is not None:
            cached_tokens = input_tokens - entry.evaluated_tokens
        first_token = entry.prompt_seconds if server_timings and entry.tokens > 0 else estimate_first_token(entry, request)
        evaluation = "—"
        if entry.prompt_seconds is not None:
            evaluation = f"{entry.prompt_seconds:.2f}"
            if entry.evaluated_tokens is not None:
                evaluation += f"/{entry.evaluated_tokens:,}"
        rows.append((timestamp, f"#{entry.task}",
                     f"{input_tokens:,}" if input_tokens is not None else "—",
                     f"{cached_tokens:,}" if cached_tokens is not None else "—",
                     f"{entry.tokens:,}", f"{entry.generation_seconds:.3f}",
                     f"{1000*entry.generation_seconds/entry.tokens:.2f}" if entry.tokens else "—",
                     f"{entry.speed:.2f}",
                     f"{first_token:.2f}秒" if first_token is not None else "—", evaluation))

    widths = [max(3, max(map(display_width, column))) for column in zip(headers, *rows)]
    space = " " if sum(widths) + 3 * len(widths) + 1 <= columns else ""

    def row(cells):
        padded = []
        for index, (cell, width) in enumerate(zip(cells, widths)):
            padding = " " * (width - display_width(cell))
            padded.append(cell + padding if index < 2 else padding + cell)
        return "|" + space + (space + "|" + space).join(padded) + space + "|"

    return [row(headers), row("-" * width for width in widths), *(row(cells) for cells in rows)]


def render(total_tokens, total_seconds, display_status, resources, resource_history, api_requests):
    columns, rows = shutil.get_terminal_size((80, 24))
    side_by_side = columns >= 62
    panel_width = min(58, (columns - 3) // 2 if side_by_side else columns - 1)
    average = f"{total_tokens / total_seconds:.2f} tok/s" if total_seconds else "—"
    lines = [
        f"Mistral 5 Nano — トークン生成  [{source_label}]",
        f"監視開始後の生成トークン合計  {total_tokens:,} tokens",
        f"監視開始後の平均生成速度      {average}  生成時間 {total_seconds:.2f}秒",
        display_status,
    ]
    chart_rows = 2 if side_by_side else 4
    fixed_rows = len(lines) + len(resources) + 1 + int(live) + (5 if history else 1)
    height = min(6 if side_by_side else 4, max(1, (rows - fixed_rows) // chart_rows - 2))
    cpu, ram, gpu, vram = zip(*resource_history)
    charts = [
        line_chart("CPU 使用率（%）", cpu, panel_width, height),
        line_chart("メインメモリ使用率（%）", ram, panel_width, height),
        line_chart("GPU 使用率（%）", gpu, panel_width, height),
        line_chart("GPU メモリ使用率（%）", vram, panel_width, height),
    ]
    resource_section = [*resources, *join_charts(charts, panel_width, side_by_side)]
    resource_section.append("左→右  約2秒間隔（右端が最新）" if live else "起動時の計測（右端が最新）")
    if history:
        zone = datetime.now().astimezone().tzname()
        lines.append(f"最近の完了時刻（{zone}）  * ログ取得時刻")
        free_rows = rows - len(lines) - len(resource_section) - 4
        available = max(1, free_rows) if live else len(history)
        lines.extend(completion_table(list(history)[-available:], api_requests, columns))
        first_token_note = "初トークン = サーバー入力処理開始から最初のトークン生成まで" if server_timings else "初トークンは推定（API経過 − 生成時間）"
        lines.append(f"{first_token_note}  入力評価 = 秒/新規評価トークン数")
    else:
        lines.append("完了した生成はまだありません。")
    lines.extend(resource_section)
    if live:
        lines.append("Ctrl+C で終了")
    clear = "\x1b[H\x1b[J" if live else ""
    print(clear + "\n".join(lines), flush=True)


def profile_label(pid):
    if pid:
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            for field in env:
                if field.startswith(b"NANO_PROFILE_KEY="):
                    return field.partition(b"=")[2].decode("ascii")
        except OSError:
            pass
    return "—"


def consume_journal(cursor, opened):
    command = ["journalctl", "--user", "-b", "-u", fast_unit, "--no-pager", "-q", "-o", "json",
               "--output-fields=MESSAGE,_SYSTEMD_INVOCATION_ID"]
    if cursor:
        command += ["--after-cursor", cursor]
    else:
        invocation = command_output("systemctl", "--user", "show", fast_unit, "-p", "InvocationID", "--value").strip()
        if re.fullmatch("[0-9a-f]{32}", invocation) and int(invocation,16):
            command.append("_SYSTEMD_INVOCATION_ID="+invocation)
    # Use journal timestamps directly; the fast server has no HTTP archive.
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        for raw in proc.stdout:
            entry = json.loads(raw)
            cursor = entry["__CURSOR"]
            message = entry.get("MESSAGE", "")
            if isinstance(message, str):
                if server_start in message:
                    history.clear()
                consume(message, opened, int(entry["__REALTIME_TIMESTAMP"]) / 1_000_000)
        if proc.wait():
            raise OSError(f"{fast_unit} のジャーナルを取得できません")
    return cursor


class Source(NamedTuple):
    pid: Optional[int]
    log: Optional[Path]
    test: bool = False


def test_server(excluded, proc=Path("/proc")):
    # Only follow open logs. Completed runs can remain on disk indefinitely.
    candidates = []
    for value in command_output("pgrep", "-u", str(os.getuid()), "-x", "llama-server").split():
        if not value.isdecimal() or int(value) in excluded:
            continue
        pid = int(value)
        process = proc / value
        try:
            if b"nano" not in (process / "cmdline").read_bytes().lower():
                continue
            started = int((process / "stat").read_text().rsplit(") ", 1)[1].split()[19])
        except (OSError, IndexError, ValueError):
            continue
        for fd in ("2", "1"):
            try:
                link = process / "fd" / fd
                path = Path(os.readlink(link))
                if (path.is_absolute() and path.suffix == ".log" and path != legacy_log
                        and path.is_file() and path.samefile(link) and os.access(path, os.R_OK)):
                    candidates.append((started, pid, path))
                    break
            except OSError:
                continue  # Process exited or rotated its log during discovery.
    if candidates:
        _, pid, path = max(candidates)
        return Source(pid, path, True)


def select_source():
    if args.log is not None:
        return Source(unit_pid(legacy_unit), args.log)
    fast, legacy = unit_pid(fast_unit), unit_pid(legacy_unit)
    test = test_server((fast, legacy))
    if test:
        return test
    if fast or not legacy:
        return Source(fast, None)
    return Source(legacy, legacy_log)


def follow():
    global completed_tokens, completed_seconds
    global source, source_label, server_timings
    source = None
    stream = None
    inode = None
    starts = {}
    started_at = None
    resource_history = deque(maxlen=61)
    next_sample = 0
    try:
        while True:
            if time.monotonic() >= next_sample:
                selected = select_source()
                if selected != source:
                    if stream is not None:
                        stream.close()
                        stream = None
                    source = selected
                    server_timings = source.test or source.log is None
                    if source.test:
                        source_label = f"テスト {source.log.parent.name} / PID {source.pid}"
                    elif source.log is None:
                        source_label = f"{fast_unit} / {profile_label(source.pid)}"
                    else:
                        source_label = str(source.log)
                    completed_tokens = 0
                    completed_seconds = 0.0
                    history.clear()
                    consume(server_start, False, None)
                    cursor = start_offset = previous_view = None
                    journal_opened = False
                    next_journal = next_timing_sample = timing_deadline = 0
                    timing_history = ()
                    api_requests = {}
                    monitor = ResourceMonitor()
                    resource_history.clear()
                sample, resources = monitor.sample(source.pid)
                resource_history.append(sample)
                next_sample = time.monotonic() + 2
                if not live:
                    time.sleep(0.5)
                    sample, resources = monitor.sample(source.pid)
                    resource_history.append(sample)
            display_status = None
            if source.log is None:
                if time.monotonic() >= next_journal:
                    cursor = consume_journal(cursor, journal_opened)
                    journal_opened = True
                    next_journal = time.monotonic() + 1
                if not source.pid:
                    display_status = "高速サーバーの起動待ち"
            else:
                try:
                    info = source.log.stat()
                    identity = (info.st_dev, info.st_ino)
                    if stream is None or identity != inode or info.st_size < stream.tell():
                        if stream is not None:
                            stream.close()
                        stream = source.log.open("rb")
                        opened_file = os.fstat(stream.fileno())
                        inode = (opened_file.st_dev, opened_file.st_ino)
                        starts = historical_starts(stream, opened_file) if start_offset is None else {}
                        started_at = None
                        start_offset = opened_file.st_size if start_offset is None else 0
                        prompt_stats.clear()
                        reset_running()
                    # 末尾の書きかけの行は、改行が書き込まれるまで保留する。
                    position = stream.tell()
                    while line := stream.readline():
                        if not line.endswith(b"\n"):
                            stream.seek(position)
                            break
                        decoded = line.decode("utf-8", errors="replace")
                        if server_start in decoded:
                            started_at = starts.get(position)
                        elapsed = log_seconds(line) if started_at is not None and b"eval time" in line else None
                        completed_at = started_at + elapsed if elapsed is not None else None
                        consume(decoded, position >= start_offset, completed_at)
                        position = stream.tell()
                except FileNotFoundError:
                    if not live and not source.test:
                        parser.exit(1, f"ログが見つかりません — {source.log}\n")
                    if start_offset is None:
                        start_offset = 0
                    display_status = f"ログを待っています — {source.log}"
            display_status = display_status or status
            total_tokens = completed_tokens + running_tokens
            total_seconds = completed_seconds + running_seconds
            completions = tuple(history)
            now = time.monotonic()
            if completions != timing_history:
                timing_history = completions
                next_timing_sample = now
                timing_deadline = now + 8
            if not server_timings and next_timing_sample <= now < timing_deadline:
                # 完了ログより後に API の出力レコードが保存されることがある。
                api_requests = match_api_requests(completions)
                next_timing_sample = now + 2
            view = (display_status, completions, api_requests, total_tokens, total_seconds, resources, tuple(resource_history),
                    shutil.get_terminal_size((80, 24)))
            if view != previous_view:
                render(total_tokens, total_seconds, display_status, resources, resource_history, api_requests)
                previous_view = view
            if not live:
                break
            time.sleep(0.25)
    finally:
        if stream is not None:
            stream.close()


try:
    follow()
except KeyboardInterrupt:
    pass
except OSError as error:
    parser.exit(1, f"ログを読めません — {error}\n")
PY
