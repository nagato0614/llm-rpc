import runpy
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
FORK = BASE.parent if BASE.name == "deployment" else BASE / "src-cache"
TUNER = runpy.run_path(str(FORK / "scripts/moe-cache-tune.py"))
SIMULATE = runpy.run_path(str(BASE / "scripts/replay-moe-policy.py"))["simulate"]


class ReplayPolicyTest(unittest.TestCase):
    def setUp(self):
        group = TUNER["Group"]()
        group.layers = [0, 1]
        group.n_expert = 32
        group.split = group.split_sum = 1
        group.host_bytes = group.dev_host_bytes = 64 * 65536
        group.alignment = 64
        group.nb2 = [65536]
        group.expert_bytes = 65536
        # Two MoE layers share 45 permanent slots in the reference configuration.
        records = [(il, 2, ((t + il) % 32, (t + il + 5) % 32))
                   for t in range(256) for il in group.layers]
        self.trace = (2, 2, [group], records)

    def test_reference_replay(self):
        row = SIMULATE(TUNER, self.trace, 3, 0.5, 128, 0, False, 64, 32)
        up, host = TUNER["replay"](self.trace, 3, 0.5, 64)
        self.assertEqual(row["steps"], 192)
        self.assertEqual(row["bytes_per_token"], up * 2**30)
        self.assertEqual(row["cpu_per_token"], host * 2**30 / 65536)

    def test_scratch_counts_as_upload_and_reserves_capacity(self):
        row = SIMULATE(TUNER, self.trace, 3, 0.5, 128, 1000, False, 64, 32, 96)
        self.assertEqual(row["steps"], 32)
        layers = row["layers"].values()
        self.assertGreater(sum(r["temporary"] for r in layers), 0)
        self.assertEqual(sum(r["resident_end"] for r in layers), row["slots"] - row["scratch"])
        for r in layers:
            self.assertEqual(r["hits"] + r["fills"] + r["cpu"], 2*r["steps"])
            self.assertEqual(r["replacements"] + r["temporary"], r["fills"])

    def test_prefill_excluded_from_decode_interval(self):
        self.trace[3][:0] = [(il, 2, (1, 2, 3, 4)) for il in (0, 1)]
        row = SIMULATE(TUNER, self.trace, 3, 0.5, 128, 1, True, 0, 32, 12)
        self.assertEqual(row["steps"], 10)
        with self.assertRaises(ValueError):
            SIMULATE(TUNER, self.trace, 3, 0.5, 128, 1, True, 1024, 32)

    def test_protect_only_resident_experts_from_prior_decode(self):
        for il in (0, 1):
            self.trace[3].append((il, 2, tuple(range(32))))
        for il in (0, 1):
            self.trace[3].append((il, 2, (0, 1)))
        row = SIMULATE(TUNER, self.trace, 3, 0.5, 128, 0, True, 272, 32, protect=0.9)
        self.assertEqual(row["steps"], 1)
        self.assertEqual(row["peak_protected"], row["slots"] - 32)
