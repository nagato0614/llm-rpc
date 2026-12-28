import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class TokenGraphTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        script = Path(__file__).resolve().parents[1] / "nano-token-graph.sh"
        if not script.exists():
            script = script.parent.parent / script.name
        code = script.read_text().split("<<'PY'\n", 1)[1].split("\ntry:\n    follow()", 1)[0]
        self.g = {}
        with patch.object(sys, "argv", ["-", str(self.root / "legacy.log")]):
            exec(code, self.g)
        self.g["unit_pid"] = lambda unit: 12 if unit == "nano-fast.service" else None

    def process(self, pid, started, cmd="Nano", fd=2):
        folder = self.root / str(pid)
        (folder / "fd").mkdir(parents=True)
        (folder / "cmdline").write_text(cmd)
        (folder / "stat").write_text(f"{pid} (llama-server) " + "0 " * 19 + str(started))
        log = folder / "server.log"
        log.touch()
        (folder / "fd" / str(fd)).symlink_to(log)
        return log

    def test_newest_live_nano_excludes_services_and_missing_logs(self):
        self.process(12, 50)
        self.process(11, 40, "other")
        self.process(10, 30).unlink()
        newest = self.process(9, 20, fd=1)
        older = self.process(13, 10)
        self.g["command_output"] = lambda *args: "9 10 11 12 13 14"
        detect = self.g["test_server"]
        self.g["test_server"] = lambda excluded: detect(excluded, self.root)
        select = self.g["select_source"]
        self.assertEqual(select(), (9, newest, True))
        (newest.parent / "fd/1").unlink()
        self.assertEqual(select(), (13, older, True))
        self.g["args"].log = newest
        self.assertEqual(select().log, newest)
        self.g["args"].log = None
        older.unlink()
        self.assertEqual(select(), (12, None, False))
        self.g["command_output"] = lambda *args: ""
        self.g["unit_pid"] = lambda unit: 42 if unit == "mistral-nano.service" else None
        self.assertEqual(select(), (42, self.g["legacy_log"], False))

    def test_live_switch_and_return(self):
        g = self.g
        a, b = self.process(1, 1), self.process(2, 2)
        a.write_text("| task 3 | eval time = 100 ms / 2 tokens, 20 tokens per second\n")
        b.write_text("| task 4 | n_gen = 33, tg = 11.50 t/s\n")
        fast = g["Source"](12, None)
        sources = [fast, g["Source"](1, a, True), g["Source"](2, b, True), fast]
        views = []
        clock = Mock()
        clock.monotonic.return_value = 0
        clock.sleep.side_effect = lambda _: setattr(clock.monotonic, "return_value", clock.monotonic() + 3)
        monitor = Mock()
        monitor.sample.return_value = ((0, 0, 0, 0), [])
        g.update(live=True, time=clock, ResourceMonitor=lambda: monitor,
                 select_source=Mock(side_effect=sources + [KeyboardInterrupt()]),
                 profile_label=lambda pid: "F", consume_journal=Mock(return_value="cursor"),
                 render=lambda *args: views.append((args[2], len(g["history"]))))
        with self.assertRaises(KeyboardInterrupt):
            g["follow"]()
        self.assertEqual([v[1] for v in views], [0, 1, 0, 0])
        self.assertIn("11.50 tok/s", views[2][0])
        self.assertNotIn("生成中", views[3][0])
        self.assertEqual([c.args[0] for c in monitor.sample.call_args_list], [12, 1, 2, 12])
        self.assertEqual([c.args for c in g["consume_journal"].call_args_list], [(None, False)] * 2)


if __name__ == "__main__":
    unittest.main()
