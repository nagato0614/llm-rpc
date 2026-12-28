import copy
import json
import unittest
from pathlib import Path

from adapter import adapt
from measurement import quality
from summary import assess


def request(kind):
    meta = dict.fromkeys(
        (
            "session_id",
            "thread_id",
            "turn_id",
            "x-codex-window-id",
            "x-codex-installation-id",
        ),
        "test",
    )
    meta["x-codex-turn-metadata"] = json.dumps({"request_kind": kind})
    return {
        "client_metadata": meta,
        "input": [{"role": "developer", "content": "keep"}],
        "model": "nano-local",
        "tool_choice": "auto",
        "tools": [],
    }


class TestKV(unittest.TestCase):
    def setUp(self):
        self.a = request("turn")
        self.a["tools"] = [{"type": "function", "name": "read"}]
        self.b = request("compaction")
        self.b["input"].append({"role": "user", "content": "summary"})

    def test_only_tool_rendering(self):
        before = copy.deepcopy(self.b)
        out = adapt(self.a, self.b)
        self.assertEqual(self.b, before)
        self.assertEqual(out, dict(before, tools=self.a["tools"], tool_choice="none"))

    def test_isolation(self):
        for key in self.b["client_metadata"]:
            b = copy.deepcopy(self.b)
            b["client_metadata"][key] = "different"
            self.assertIs(adapt(self.a, b), b)
        for change in (
            {"tools": [{}]},
            {"input": []},
            {"instructions": "new"},
            {"tool_choice": "required"},
            {"input": [{"role": "developer", "content": "changed"}, {}]},
            {"model": "other"},
        ):
            b = dict(self.b, **change)
            self.assertIs(adapt(self.a, b), b)

    def test_quality(self):
        self.assertTrue(quality([[0.001, 1, 0.01]])["passed"])
        for x in [[0.002, 1, 0], [0, 0, 0], [0, 1, -0.02]]:
            self.assertFalse(quality([x])["passed"])
        self.assertFalse(quality([[0, 1, 0]] * 95 + [[0.011, 1, 0]])["passed"])

    def test_archived(self):
        file = Path(__file__).with_name("RESULT.json")
        if not file.exists():
            self.skipTest("No archived run")
        data = json.loads(file.read_text())
        rows = data["requests"]
        for r in rows:
            self.assertEqual(r["cached"] + r["new"], r["input"])
            self.assertTrue(
                0 <= r["cached"] <= r["possible"] <= min(r["lcp"], r["input"] - 1)
            )
            self.assertEqual(r["loss"], r["possible"] - r["cached"])
            self.assertEqual(
                r["efficiency"], r["cached"] / r["possible"] if r["possible"] else None
            )
            self.assertLessEqual(r["input"] + r["generated"], 100000)
            self.assertGreater(r["ttft"], 0)
            self.assertLessEqual(r["ttft"], r["e2e"])
        for k, v in assess(rows).items():
            self.assertEqual(data[k], v)
        self.assertFalse(data["eligible"])
