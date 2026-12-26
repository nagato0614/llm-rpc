import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "scripts/benchmark-long.py"
spec = importlib.util.spec_from_file_location("benchmark_long", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        raw = bytes(4 * 499999) + (7).to_bytes(4, "little")
        self.digest = hashlib.sha256(raw).hexdigest()
        (self.folder / "prompt.u32le").write_bytes(raw)
        bench.save(self.folder / "prompt.json", {"tokens": 500000, "sha256": self.digest, "suffix_tokens": 1})

    def test_two_slow_windows_stop_even_when_event_crosses_boundary(self):
        def completion(route, payload):
            self.assertEqual(route, "/completion")
            self.assertEqual(payload["prompt"], [0, 0, 7])
            self.assertFalse(payload["cache_prompt"])
            stream = io.BytesIO()
            for n in (1, 1027, 2050):
                timing = {"predicted_ms": (n - 1) * 40, "predicted_n": n}
                event = {"tokens_predicted": n, "timings": timing}
                stream.write(b"data: " + json.dumps(event).encode() + b"\n")
            stream.seek(0)
            return stream

        with patch.object(bench, "fetch", side_effect=[{}, [{"n_ctx": 534528}]]), \
                patch.object(bench, "request", side_effect=completion):
            with self.assertRaisesRegex(RuntimeError, "two 1024-token windows below"):
                bench.run(self.folder, "probe", 3, 32768, False, stop_below=30, keep_suffix=True)
        out = self.folder / "probe"
        windows = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
        self.assertEqual([w["end_token"] for w in windows], [1024, 2048])
        self.assertTrue(all(w["interpolated"] and w["tps"] == 25 for w in windows))
        stopped = json.loads((out / "stopped.json").read_text())
        self.assertEqual(stopped["observed_tokens"], 2050)
        self.assertFalse((out / "result.json").exists())

    def test_all_cold_trials_count_and_an_incomplete_run_prevents_passing(self):
        for group, length in [("standard", 16384), ("high", 32768)]:
            for i, rate in enumerate([30, 38, 44, 46], 1):
                out = self.folder / f"{group}-cold-{i}"
                out.mkdir()
                bench.save(out / "settings.json", {
                    "input": 500000, "output": length, "model": "nano", "slot_ctx": 534528,
                    "temperature": 0, "seed": 42, "ignore_eos": True, "cache_prompt": False,
                    "prompt_sha256": self.digest, "input_sha256": self.digest, "start_epoch": 0,
                })
                bench.save(out / "result.json", {
                    "valid": True, "input": 500000, "output": length, "truncated": False, "stop_type": "limit",
                    "ttft_s": 1, "total_s": 1 + length / rate, "end_epoch": 1 + length / rate,
                    "timings": {"cache_n": 0, "prompt_n": 500000, "predicted_n": length,
                                "prompt_ms": 1000, "predicted_ms": length / rate * 1000,
                                "predicted_per_second": rate},
                })
                with (out / "windows.jsonl").open("w") as stream:
                    for n in range(1024, length + 1, 1024):
                        print(json.dumps({"end_token": n, "tps": rate}), file=stream)

        def summary():
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                bench.summarize(self.folder, None, 40)
            return json.loads(captured.getvalue())

        full = summary()
        self.assertTrue(full["speed_requirement_met"])
        self.assertEqual(full["standard"]["median_decode_tps"], 41)
        (self.folder / "high-cold-5").mkdir()
        partial = summary()
        self.assertFalse(partial["speed_requirement_met"])
        self.assertEqual(partial["high"]["incomplete"], ["high-cold-5"])


if __name__ == "__main__":
    unittest.main()
