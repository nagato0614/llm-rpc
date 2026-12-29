"""Synthetic arithmetic tests only. No model or service required."""

import array
import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path


class TestRows(unittest.TestCase):
    def test_known_distributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tool = path / "check"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    Path(__file__).with_name("rows.cpp"),
                    "-o",
                    tool,
                ],
                check=True,
            )
            x = array.array("f", [2, 1] + [-1000] * (262144 - 2))
            y = array.array("f", [1, 2] + [-1000] * (262144 - 2))
            z = array.array("f", [v + 4 for v in x])
            (path / "ref").write_bytes(x.tobytes() * 3)
            (path / "cand").write_bytes((x + y + z).tobytes())
            (path / "ids").write_text("0\n0\n0\n")
            out = subprocess.check_output(
                [tool, path / "ref", path / "cand", path / "ids"]
            )
            same, swap, offset = map(json.loads, out.splitlines())
            self.assertEqual(same[19], 262144)
            self.assertEqual(same[9:12], [0, 0, 0])
            self.assertEqual(offset[9:12], [0, 0, 0])
            self.assertEqual(offset[15:18], [4, 4, 0])
            p = 1 / (1 + math.exp(-1))
            self.assertAlmostEqual(swap[1], p)
            self.assertAlmostEqual(swap[2], 1 - p)
            self.assertEqual(swap[5], 2)
            self.assertEqual(swap[7:9], [1, 2])
            self.assertAlmostEqual(swap[9], 2 * p - 1)
            self.assertAlmostEqual(
                swap[10], math.log(2) + p * math.log(p) + (1 - p) * math.log(1 - p)
            )
            self.assertAlmostEqual(swap[11], 2 * p - 1)
            self.assertAlmostEqual(swap[14], 1)
            self.assertEqual(swap[19], 262142)
            self.assertEqual([r[0] for r in swap[-1]], [1, 0, *range(2, 10)])
