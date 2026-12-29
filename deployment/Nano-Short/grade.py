import json, re, subprocess, decimal, sys, textwrap, secrets


def sandbox(program):
    # Empty root and network/PID namespaces. Only interpreter and system runtime.
    cmd = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr/bin/python3.10",
        "/python",
        "--ro-bind",
        "/usr/bin/prlimit",
        "/limit",
        "--ro-bind",
        "/usr/lib/python3.10",
        "/usr/lib/python3.10",
        "--ro-bind",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "--ro-bind",
        "/usr/lib64",
        "/lib64",
        "--remount-ro",
        "/",
        "/limit",
        "--as=268435456",
        "--cpu=2",
        "--nproc=1",
        "--nofile=16",
        "--fsize=0",
        "--core=0",
        "--",
        "/python",
        "-ISB",
        "-",
    ]
    try:
        r = subprocess.run(
            cmd,
            input=(program + "\nraise SystemExit(73)\n").encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return r.returncode == 73
    except subprocess.TimeoutExpired:
        return False


def isolation():
    assert sandbox('import math, typing, socket,os; assert not os.environ.get("HOME")')
    for code in [
        'open("/etc/passwd")',
        'open("/proc/self/environ")',
        'open("/home/toru/.ssh/config")',
        'open("/x","w")',
        'import socket;socket.create_connection(("127.0.0.1",80))',
        "import os;os.fork()",
        "bytearray(500000000)",
        "raise Exception()",
        "raise SystemExit(0)",
    ]:
        assert not sandbox(code), code


def strict(s):
    def pairs(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate")
        return dict(items)

    return json.loads(s, object_pairs_hook=pairs, parse_constant=lambda x: int(x))


def equal(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def number(s):
    match = re.search(
        r"(?<![\d.,])([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*[.%$]?\s*$",
        s.strip().replace("**", ""),
    )
    return decimal.Decimal(match[1].replace(",", "")) if match else None


def judge(q, text, calls):
    key = q["key"]
    k = q["id"][0]
    s = text.strip()
    try:
        if k == "T":
            if key == "ask":
                return not calls and bool(
                    re.search("人数|何人|何名|何めい", s)
                    and re.search("か|[?？]|教えて|ください", s)
                )
            if key == "15":
                return not calls and s == "15"
            return (
                len(calls) == 1
                and calls[0]["name"] == key[0]
                and equal(strict(calls[0]["arguments"]), key[1])
            )
        if calls or not s:
            return False
        if k == "G":
            return number(s) == number(key)
        if k == "M":
            return bool(re.fullmatch(r"\(?" + key + r"\)?[.]?", s.replace("**", "")))
        if k == "R":
            return s.split() == key
        if k == "J":
            return equal(strict(s), key)
        if k == "H":
            fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*)\n```", s, re.S)
            code = fence[1] if fence else s
            if not re.search(r"^def\s+" + key["entry"] + r"\s*\(", code, re.M):
                return False
            return sandbox(
                "from typing import *\n"
                + code
                + "\n"
                + key["test"]
                + "\ncheck("
                + key["entry"]
                + ")\n"
            )
    except (TypeError, ValueError, KeyError, RecursionError):
        return False
    raise ValueError(k)


def grade(q, event):
    if event is None or "response" not in event:
        return dict(status="missing")
    r = event["response"]
    calls = [v for v in r["output"] if v["type"] == "function_call"]
    s = "".join(
        c["text"]
        for v in r["output"]
        if v["type"] == "message"
        for c in v["content"]
        if c["type"] == "output_text"
    )
    ok = judge(q, s, calls)
    capped = r["usage"]["output_tokens"] >= q["cap"] or r["status"] == "incomplete"
    return dict(status="pass" if ok else "fail", answer=s, calls=calls, capped=capped)
