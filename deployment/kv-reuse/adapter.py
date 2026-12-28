"""Opt-in, serial, session-local Responses adapter for the Nano template."""

import json


def kind(q):
    return json.loads(q["client_metadata"]["x-codex-turn-metadata"])["request_kind"]


def adapt(previous, q):
    if not previous or q.get("tools") != [] or q.get("tool_choice") != "auto":
        return q
    try:
        if kind(q) != "compaction" or kind(previous) != "turn" or not previous["tools"]:
            return q
        for key in (
            "session_id",
            "thread_id",
            "turn_id",
            "x-codex-window-id",
            "x-codex-installation-id",
        ):
            if (
                not q["client_metadata"][key]
                or q["client_metadata"][key] != previous["client_metadata"][key]
            ):
                return q
        if q["model"] != "nano-local" or any(
            previous.get(k) != q.get(k)
            for k in ("model", "instructions", "reasoning", "prompt_cache_key")
        ):
            return q
        history = previous["input"]
        if (
            not history
            or len(q["input"]) <= len(history)
            or q["input"][: len(history)] != history
        ):
            return q
        return dict(q, tools=previous["tools"], tool_choice="none")
    except (ValueError, KeyError, TypeError):
        return q
