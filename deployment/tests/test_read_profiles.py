"""Exercise the launcher guards without contacting a server."""

import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "start-codex-nano.sh"


class ReadProfileTests(unittest.TestCase):
    def launch(self, run, *args):
        env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "NANO_READ_RUN": run}
        return subprocess.run(
            ["/bin/bash", str(SCRIPT), *args],
            text=True,
            capture_output=True,
            env=env,
            timeout=3,
            check=False,
        )

    def test_help(self):
        result = self.launch("", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("mtp1|mtp2", result.stdout)

    def test_invalid_eval_args(self):
        for profile in ("mtp1", "mtp2"):
            for run, args in [
                ("", ["exec"]),
                ("long-../x", ["exec"]),
                ("long-test", ["--kv-reuse", "on", "exec"]),
                ("long-test", ["--status"]),
                ("long-test", ["--stop"]),
            ]:
                with self.subTest(run=run, profile=profile, args=args):
                    result = self.launch(run, "--profile", profile, *args)
                    self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
