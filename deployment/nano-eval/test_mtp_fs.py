import unittest
from pathlib import Path
import tempfile
from mtp_summary import measure, widths, cycles


class MTPTests(unittest.TestCase):
    def test_tail(self):
        row = measure(
            dict(
                cycles=100,
                conditional=[0.6, 0.5],
                pos=[60, 30],
                tail=1,
                mean=1.9,
                decode=47.75,
                timings=dict(predicted_ms=4000),
            )
        )
        self.assertAlmostEqual(row["model_tps"], 47.5)
        self.assertAlmostEqual(row["model_with_tail"], 47.75)

    def test_timing(self):
        # Nested head launch and final sync must not be counted twice.
        g = [
            ("draft", 0, 3_000_000, 1, 1),
            ("head", 100, 2_000_000, 1, 0),
            ("verify", 3_000_000, 20_000_000, 1, 18000),
            ("head", 23_000_000, 1_500_000, 1, 0),
            ("accept", 24_500_000, 400_000, 1, 0),
            ("remove", 24_900_000, 50000, 0, 1),
            ("draft", 25_000_000, 3_000_000, 1, 2),
        ]
        d = cycles(g)
        self.assertEqual(d["hist"], {"0/1": 1})
        self.assertAlmostEqual(d["times"]["other"], 0.05)
        self.assertAlmostEqual(d["times"]["catchup"], 1.5)

    def test_width_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "oracle.log"
            text = ""
            for w in range(1, 5):
                text += "MTPTRACE start 0 0 0 0\n"
                for i in range(1, 97, w):
                    text += f"MTPTRACE verify 1 30000000 {i} 500\n"
                    if w > 1:
                        text += f"MTPTRACE accept 1 10 {w-1} {w-1}\n"
            log.write_text(text)
            self.assertEqual(widths(log)[1]["budget50"], 10)
            log.write_text(text.replace("10 2 2", "10 2 0"))
            with self.assertRaises(AssertionError):
                widths(log)


if __name__ == "__main__":
    unittest.main()
