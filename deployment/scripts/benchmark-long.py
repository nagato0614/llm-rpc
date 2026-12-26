#!/usr/bin/env python3
"""Measure single-stream decode with an exact token-ID prompt on local Nano."""
import argparse
import array
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request

API = "http://127.0.0.1:8080"
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    req = urllib.request.Request(API + path, data, {"Content-Type": "application/json"})
    return CLIENT.open(req, timeout=86400)


def fetch(path, payload=None):
    with request(path, payload) as response:
        return json.load(response)


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def tokenize(text, special=False):
    return fetch("/tokenize", {"content": text, "add_special": special, "parse_special": False})["tokens"]


def prepare(folder, source):
    intro = "Review the following source archive. Its first inventory marker is OCHRE-782.\n"
    tail = "\nEnd of archive. Write a detailed technical review in English. Start by identifying the first inventory marker. Explain the recurring algorithms, numerical choices and test strategies.\nReview:\n"
    ids = tokenize(intro, special=True)
    suffix = tokenize(tail)
    files = sorted((source / "src/models").glob("*.cpp"))
    files += sorted((source / "docs").glob("*.md"))
    used = []
    for path in files:
        relative = str(path.relative_to(source))
        ids.extend(tokenize("\nFile " + relative + "\n" + path.read_text(encoding="utf-8")))
        used.append(relative)
        if len(ids) >= 500000 - len(suffix):
            break
    if len(ids) < 500000 - len(suffix):
        raise ValueError("The local source archive contains too few tokens")
    ids = ids[:500000 - len(suffix)] + suffix
    buf = array.array("I", ids)
    if buf.itemsize != 4:
        raise RuntimeError("Expected 32-bit token IDs")
    if sys.byteorder != "little":
        buf.byteswap()
    raw = buf.tobytes()
    with (folder / "prompt.u32le").open("xb") as out:
        out.write(raw)
    save(folder / "prompt.json", {"tokens": len(ids), "sha256": hashlib.sha256(raw).hexdigest(),
                                "source_files": used, "suffix_tokens": len(suffix)})


def run(folder, label, n_input, n_output, reuse, stop_below=0, keep_suffix=False):
    raw = (folder / "prompt.u32le").read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    meta = json.loads((folder / "prompt.json").read_text())
    if len(raw) != 500000 * 4 or meta["tokens"] != 500000 or fingerprint != meta["sha256"]:
        raise ValueError("Prompt does not match manifest")
    prompt = raw[:n_input * 4]
    if keep_suffix and n_input < meta["tokens"]:
        suffix = meta["suffix_tokens"]
        if not 0 < suffix < n_input:
            raise ValueError("The probe must have room for the instruction and the prefix")
        prompt = raw[:(n_input - suffix) * 4] + raw[-suffix * 4:]
    ids = array.array("I")
    ids.frombytes(prompt)
    if sys.byteorder != "little":
        ids.byteswap()
    props = fetch("/props")
    slots = fetch("/slots")
    if len(slots) != 1 or slots[0]["n_ctx"] < n_input + n_output:
        raise ValueError("The requested input and output must fit in a single slot")
    out = folder / label
    out.mkdir()
    save(out / "settings.json", {"input": n_input, "output": n_output, "cache_prompt": reuse,
                                 "temperature": 0, "seed": 42, "ignore_eos": True, "stop_below_tps": stop_below,
                                 "prompt_sha256": fingerprint, "input_sha256": hashlib.sha256(prompt).hexdigest(),
                                 "keep_suffix": keep_suffix, "slot_ctx": slots[0]["n_ctx"],
                                 "model": props.get("model_path"), "start_epoch": time.time()})
    payload = {"prompt": list(ids), "model": "nano-local", "id_slot": 0, "n_predict": n_output,
               "temperature": 0, "seed": 42, "ignore_eos": True, "cache_prompt": reuse,
               "return_progress": True, "return_tokens": True, "stream": True, "timings_per_token": True}
    begin = time.monotonic()
    first = last_update = None
    slow_windows = 0
    previous_n = 0
    previous_ms = window_ms = 0.0
    boundary = 1024
    final = None
    with request("/completion", payload) as response, (out / "windows.jsonl").open("w") as win, (out / "output.txt").open("w") as answer:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            now = time.monotonic()
            n = event.get("tokens_predicted", 0)
            progress = event.get("prompt_progress")
            timing = event.get("timings", {})
            if last_update is None or now - last_update >= 10:
                save(out / "progress.json", {"elapsed_s": now-begin, "epoch": time.time(),
                                             "predicted": n, "progress": progress, "timings": timing})
                last_update = now
            if progress is not None:
                continue
            if n > 0 and first is None:
                first = now
            answer.write(event.get("content", ""))
            if n > previous_n and "predicted_ms" in timing:
                ms = timing["predicted_ms"]
                while boundary <= n:
                    at = previous_ms + (ms-previous_ms)*(boundary-previous_n)/(n-previous_n)
                    if at <= window_ms:
                        raise ValueError("Non-increasing decode clock")
                    steps = boundary - max(1, boundary - 1024)
                    rate = steps*1000/(at-window_ms)
                    win.write(json.dumps({"end_token": boundary, "tps": rate,
                                          "interpolated": boundary != n, "elapsed_s": now-begin}) + "\n")
                    win.flush()
                    slow_windows = slow_windows + 1 if rate < stop_below else 0
                    if slow_windows >= 2:
                        save(out / "stopped.json", {"reason": "two consecutive slow windows",
                            "threshold_tps": stop_below, "end_token": boundary, "observed_tokens": n,
                            "elapsed_s": now-begin, "ttft_s": first-begin, "timings": timing})
                        raise RuntimeError(f"Stopped after two 1024-token windows below {stop_below} tok/s")
                    window_ms = at
                    boundary += 1024
                previous_n, previous_ms = n, ms
            if event.get("stop"):
                final = event
                break
    if final is None or first is None:
        raise RuntimeError("Incomplete completion stream")
    timing = final["timings"]
    valid = (final["tokens_evaluated"] == n_input and final["tokens_predicted"] == n_output
             and timing["predicted_n"] == n_output and timing["cache_n"] + timing["prompt_n"] == n_input
             and (reuse or timing["cache_n"] == 0) and not final["truncated"]
             and final["stop_type"] == "limit" and boundary == (n_output // 1024 + 1)*1024)
    result = {"valid": valid, "input": final["tokens_evaluated"], "output": final["tokens_predicted"],
              "truncated": final["truncated"], "stop_type": final["stop_type"], "timings": timing,
              "ttft_s": first-begin, "total_s": time.monotonic()-begin,
              "end_epoch": time.time(), "text_sha256": hashlib.sha256((out/"output.txt").read_bytes()).hexdigest()}
    save(out / "result.json", result)
    print(json.dumps(result), flush=True)
    if not valid:
        raise ValueError("Completion failed the benchmark counters")


def summarize(folder, telemetry_path, target_tps=30):
    groups = {"standard": 16384, "high": 32768}
    samples = []
    if telemetry_path:
        with telemetry_path.open() as stream:
            for line in stream:
                if line.strip():
                    samples.append(json.loads(line))
    report = {}
    formal_model_and_slot = None
    manifest = json.loads((folder / "prompt.json").read_text())
    if manifest["tokens"] != 500000:
        raise ValueError("Expected the 500000-token prompt manifest")
    for group, length in groups.items():
        trials = []
        incomplete = []
        prefix = f"{group}-cold-"
        paths = [p for p in folder.glob(prefix + "*") if p.is_dir() and p.name[len(prefix):].isdigit()
                 and int(p.name[len(prefix):]) > 0]
        for path in sorted(paths, key=lambda p: int(p.name[len(prefix):])):
            label = path.name
            if not (path / "result.json").is_file():
                incomplete.append(label)
                continue
            result = json.loads((path / "result.json").read_text())
            settings = json.loads((path / "settings.json").read_text())
            windows = [json.loads(line) for line in (path / "windows.jsonl").read_text().splitlines()]
            times = result["timings"]
            model_and_slot = (settings["model"], settings["slot_ctx"])
            if formal_model_and_slot is None:
                formal_model_and_slot = model_and_slot
            if (not result["valid"] or result["input"] != 500000 or result["output"] != length
                    or result["truncated"] or result["stop_type"] != "limit" or times["cache_n"] != 0
                    or times["prompt_n"] != 500000 or times["predicted_n"] != length
                    or settings["cache_prompt"] or settings["prompt_sha256"] != manifest["sha256"]
                    or settings.get("input_sha256", settings["prompt_sha256"]) != manifest["sha256"]
                    or settings["input"] != 500000 or settings["output"] != length
                    or settings["temperature"] != 0 or settings["seed"] != 42 or not settings["ignore_eos"]
                    or model_and_slot != formal_model_and_slot
                    or settings["slot_ctx"] < 500000 + length
                    or [w["end_token"] for w in windows] != list(range(1024, length + 1, 1024))):
                raise ValueError(f"Invalid formal trial: {label}")
            row = {"label": label, "decode_tps": times["predicted_per_second"],
                   "prefill_s": times["prompt_ms"] / 1000, "ttft_s": result["ttft_s"],
                   "total_s": result["total_s"], "windows_tps": [w["tps"] for w in windows]}
            for phase, start in [("request", settings["start_epoch"]),
                                 ("decode", result["end_epoch"] - times["predicted_ms"] / 1000)]:
                phase_samples = [s for s in samples if start <= s["epoch"] <= result["end_epoch"]]
                if phase_samples:
                    row[phase + "_resources"] = resources(phase_samples)
            trials.append(row)
        median = statistics.median(r["decode_tps"] for r in trials) if len(trials) >= 3 else None
        report[group] = {"measured": len(trials), "median_decode_tps": median,
                         "incomplete": incomplete, "runs": trials}
    report["target_tps"] = target_tps
    report["speed_requirement_met"] = all(
        report[g]["measured"] >= 3 and not report[g]["incomplete"]
        and report[g]["median_decode_tps"] >= target_tps for g in groups)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def resources(samples):
    gpu, rss, cpu = [], [], []
    for sample in samples:
        if sample.get("cuda"):
            gpu.append([float(v) for v in sample["cuda"].splitlines()[0].split(",")])
        procs = [p for p in sample.get("processes", []) if p["name"] == "llama-server"]
        if len(procs) == 1:
            p = procs[0]
            rss.append(p["rss_bytes"])
            cpu.append((sample["epoch"], p["pid"], p["cpu_ticks"], sample["clock_ticks_per_second"]))
    out = {"samples": len(samples)}
    if gpu:
        out["gpu_util_mean_pct"] = statistics.mean(v[0] for v in gpu)
        out["vram_peak_mib"] = max(v[2] for v in gpu)
    if rss:
        out["rss_peak_bytes"] = max(rss)
    if len(cpu) >= 2 and cpu[0][1] == cpu[-1][1] and cpu[-1][0] > cpu[0][0]:
        out["mean_cpu_cores"] = (cpu[-1][2] - cpu[0][2]) / cpu[0][3] / (cpu[-1][0] - cpu[0][0])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="Linux loopback server port")
    parser.add_argument("folder", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    trial = sub.add_parser("run")
    trial.add_argument("label")
    trial.add_argument("--input", type=int, default=500000)
    trial.add_argument("--output", type=int, required=True)
    trial.add_argument("--reuse", action="store_true")
    trial.add_argument("--keep-suffix", action="store_true",
                       help="Keep the original final instruction in shorter performance probes")
    trial.add_argument("--stop-below", type=float, default=0,
                       help="Stop after two consecutive 1024-token windows below this decode rate")
    summary = sub.add_parser("summarize")
    summary.add_argument("--telemetry", type=Path)
    summary.add_argument("--target-tps", type=float, default=30)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid loopback port")
    API = f"http://127.0.0.1:{args.port}"
    if args.action == "summarize":
        if not 0 < args.target_tps < float("inf"):
            parser.error("Expected a positive finite target rate")
        summarize(args.folder, args.telemetry, args.target_tps)
        sys.exit(0)
    if {m["id"] for m in fetch("/v1/models")["data"]} != {"nano-local"}:
        parser.error("Expected exactly nano-local")
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.action == "prepare":
        prepare(args.folder, args.source)
    else:
        if not 1 <= args.input <= 500000 or args.output < 1:
            parser.error("Invalid token count")
        if not 0 <= args.stop_below < float("inf"):
            parser.error("Expected a non-negative finite stopping rate")
        run(args.folder, args.label, args.input, args.output, args.reuse, args.stop_below, args.keep_suffix)
