"""Protocol regression tests. No model, network or submitted code is needed."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import main
from runtime import read, save, digest, validate
from grade import grade, judge
from report import render, pairs


def example(i, value):
    q = dict(id=i, ids=[0, 42], request=dict(seed=42, input=i), key="42", cap=2)
    row = dict(
        response=dict(
            output=[
                dict(type="message", content=[dict(type="output_text", text=value)])
            ],
            status="completed",
            usage=dict(
                input_tokens=2,
                output_tokens=2,
                input_tokens_details=dict(cached_tokens=0),
            ),
        ),
        timings=dict(prompt_n=2, cache_n=0, predicted_n=2, prompt_ms=9, predicted_ms=7),
        input_hash=digest(q["ids"]),
        ttft=0.01,
        e2e=0.02,
        truncated=False,
    )
    return q, row


class Management(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.hash = patch.object(
            main,
            "sha",
            lambda p: __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest(),
        )
        self.hash.start()
        self.addCleanup(self.hash.stop)
        self.q, self.row = example("G0", "42")
        self.q2, self.row2 = example("G1", "41")
        self.block = [self.q, self.q2]

    def test_history(self):
        save(self.d / "G0.json", self.row)
        key = main.identity("stable-v1", self.block)
        self.assertFalse(main.complete(self.d, key, self.block))
        save(self.d / "G1.json", self.row2)
        main.seal(self.d, key, self.block)
        self.assertTrue(main.complete(self.d, key, self.block))
        self.assertFalse(
            main.complete(self.d, main.identity("stable-v2", self.block), self.block)
        )
        self.assertFalse(
            main.complete(
                self.d, main.identity("stable-v1", self.block[::-1]), self.block
            )
        )
        save(self.d / "G0.json", self.row2)
        self.assertFalse(main.complete(self.d, key, self.block))

    def test_resume_budget(self):
        with self.assertRaises(InterruptedError):
            with main.budget(self.d):
                raise InterruptedError()
        first = main.spent(self.d)
        with main.budget(self.d):
            self.assertGreaterEqual(main.spent(self.d), first)
        save(self.d / "budget.json", dict(used=10800, started=None))
        with self.assertRaises(main.Deadline):
            with main.budget(self.d):
                self.fail()

    def test_regrade_partial(self):
        folder = self.d / "0-plain"
        folder.mkdir()
        save(folder / "G0.json", self.row)
        save(folder / "G1.json", self.row2)

        def replay():
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                main, "generate", side_effect=AssertionError
            ):
                render(
                    self.d,
                    [self.block],
                    ["plain", "stable", "l2-original"],
                    42,
                    True,
                    True,
                )
            self.assertEqual(read(self.d / "summary.json")["status"], "試験版")
            return read(self.d / "grades.json")

        one = replay()
        self.assertEqual(one, replay())
        self.assertEqual(one["G0"]["plain"]["status"], "pass")
        self.assertEqual(one["G1"]["plain"]["status"], "fail")
        self.assertEqual(one["G0"]["stable"]["status"], "missing")
        self.assertFalse(any(pairs(one, "plain", "stable").values()))

    def test_initial_reservation_and_candidate_limit(self):
        import signal
        import policy

        self.assertEqual(policy.limit(self.d), 10800)
        with main.budget(self.d):
            with policy.reserve(self.d, 0, "plain"):
                self.assertTrue(3590 < signal.getitimer(signal.ITIMER_REAL)[0] <= 3600)
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 10790)
        save(self.d / "meta.json", dict(limit=policy.REGRESSION))
        with main.budget(self.d):
            self.assertTrue(1790 < signal.getitimer(signal.ITIMER_REAL)[0] <= 1800)
        save(self.d / "budget.json", dict(used=1800, started=None))
        with self.assertRaises(main.Deadline):
            with main.budget(self.d):
                self.fail()

    def test_cap_cache_ids(self):
        for change in [
            dict(truncated=True),
            dict(input_hash="x"),
            dict(timings=dict(self.row["timings"], cache_n=1)),
        ]:
            with self.assertRaises(AssertionError):
                validate(self.q, dict(self.row, **change))
        with self.assertRaises(AssertionError):
            validate(dict(self.q, cap=1), self.row)
        self.assertTrue(grade(self.q, self.row)["capped"])
        self.assertFalse(judge(dict(id="J0", key={"a": 1}), '{"a":2,"a":1}', []))
        self.assertFalse(
            judge(
                dict(id="T0", key=["t", {"a": 1}]),
                "",
                [dict(name="t", arguments='{"a":"1"}')],
            )
        )
        self.assertFalse(
            judge(
                dict(id="T0", key=["t", {"a": 1}]),
                "",
                [dict(name="x", arguments='{"a":1}')],
            )
        )

    def test_layerwise_speed_path(self):
        from profiles import effective, switches

        raw = dict(stable=dict(argv=["256"]))
        raw["l2-original"] = dict(
            config=dict(kind="layerwise"),
            argv=["256"],
            env=dict(switches, LW_CHECK="1"),
        )
        raw["stable"]["config"] = dict(kind="stable")
        spec = effective(raw)
        self.assertEqual(spec["l2-original"]["env"], switches)
        self.assertEqual(raw["l2-original"]["env"]["LW_CHECK"], "1")

    def test_wide_profile(self):
        from profiles import B, C, effective, switches
        from copy import deepcopy

        argv = ["-b", "256", "-ub", "32"]
        raw = {
            "stable": dict(config=dict(kind="stable"), argv=argv),
            B: dict(
                config=dict(kind="layerwise"),
                argv=list(argv),
                env=dict(switches, LW_CHECK="1"),
            ),
        }
        raw[C] = deepcopy(raw[B])
        raw[C]["config"]["batch"] = 8192
        result = effective(raw)
        self.assertEqual(result[C]["argv"], ["-b", "8192", "-ub", "32"])
        self.assertEqual(result[B]["argv"], argv)
        self.assertEqual(result[C]["env"], switches)
        raw[C]["env"]["LW_FACES"] = "2"
        with self.assertRaises(AssertionError):
            effective(raw)
        good = "LWREQUEST 8192 0 1 8192\nLWBEGIN 8156 0 40\nLWEND 8156"
        self.assertEqual(main.route(good, 8192)["normal"], 36)

    def test_pairs(self):
        rows = {
            str(i): dict(S={"status": s}, B={"status": b, "lw": i})
            for i, (s, b) in enumerate(
                [
                    ("fail", "fail"),
                    ("pass", "fail"),
                    ("fail", "pass"),
                    ("pass", "pass"),
                    ("missing", "pass"),
                ]
            )
        }
        self.assertEqual(list(map(len, pairs(rows, "S", "B").values())), [1, 1, 1, 1])
        self.assertEqual(
            list(map(len, pairs(rows, "S", "B", True).values())), [1, 1, 1, 0]
        )


if __name__ == "__main__":
    unittest.main()
