import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'scripts/analyze-expert-overlap.py'
spec = importlib.util.spec_from_file_location('expert_overlap', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class OverlapEvidenceTests(unittest.TestCase):
    def test_disjoint_jobs_do_not_overlap(self):
        self.assertEqual(module.guaranteed_overlap(0, 10, 20, 30, 2), 0)

    def test_central_overlap_is_insufficient(self):
        self.assertGreater(module.overlap(0, 10, 8, 15), 0)
        self.assertEqual(module.guaranteed_overlap(0, 10, 8, 15, 3), 0)

    def test_small_kernel_inside_wide_command_is_evidence(self):
        self.assertEqual(module.guaranteed_overlap(0, 100, 40, 41, 20), 1)

    def test_zero_clock_error_matches_direct_intersection(self):
        self.assertEqual(module.guaranteed_overlap(5, 20, 15, 25, 0), 5)

    def test_more_uncertainty_cannot_increase_evidence(self):
        values = [module.guaranteed_overlap(0, 10, 4, 9, x) for x in range(11)]
        self.assertEqual(values, sorted(values, reverse=True))


if __name__ == '__main__':
    unittest.main()
