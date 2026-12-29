import runpy
import unittest
from pathlib import Path
from cd_analysis import length, overlap, summary
from fiddler import select, resources
from fiddler_build import calibrate


class FiddlerTests(unittest.TestCase):
    def test_stable_shortcut(self):
        profiles = runpy.run_path(str(Path(__file__).resolve().parents[1]/"nano-profiles.py"))
        data = profiles["DATA"]
        self.assertEqual([data[k] for k in ("stable","fastest","legacy")],["FSM1","D","A"])
        self.assertEqual(profiles["mapping"]("FSM1"), profiles["mapping"]("FS"))
        self.assertEqual(profiles["features"]("FSM1"), profiles["features"]("FS"))
        self.assertEqual(profiles["mapping"]("FS"),profiles["mapping"]("F"))
        features = profiles["features"]
        self.assertEqual(features("FS"),dict(features("F"),NANO_PREFILL_SHORTCUT="1"))
        for key in ("A","B","C","D","F"):
            self.assertNotIn("NANO_PREFILL_SHORTCUT",features(key))
        self.assertEqual(features("FS")["NANO_SHORTCUT"],"shared")
        self.assertEqual(features("FS")["GGML_OP_OFFLOAD_MIN_BATCH"],"33")
        self.assertEqual([data["config"]["FS"][k] for k in ("cache","ubatch")],[5120,32])

    def test_mtp1(self):
        profiles = runpy.run_path(str(Path(__file__).resolve().parents[1]/"nano-profiles.py"))
        draft = profiles["draft_args"]
        verify = profiles["verify_speculation"]
        for key in ("A", "B", "C", "D", "F", "FS"):
            self.assertEqual(draft(key), [])
            verify(key, [], [{"speculative": False}])
        args = draft("FSM1")
        self.assertEqual(args[args.index("--spec-draft-n-max")+1], "1")
        verify("FSM1", args, [{"speculative": True}])
        with self.assertRaises(SystemExit):
            verify("FSM1", args, [{"speculative": False}])
        with self.assertRaises(SystemExit):
            verify("FSM1", [], [{"speculative": True}])
        with self.assertRaises(SystemExit):
            verify("FS", args, [{"speculative": True}])

    def test_intervals(self):
        cpu=[(10,30),(20,40)]
        gpu=[(0,10),(25,35),(30,50)]
        self.assertEqual(length(cpu+gpu),50)
        self.assertEqual(overlap(cpu,gpu),15)
        self.assertEqual(overlap(cpu,[]),0)

    def test_separate_inputs(self):
        rows=[dict(kind=kind,n=8192,variant="C",pp=dict(rx=x))
              for kind,x in [("fixed",5),("mixed",15),("fixed",1),("fixed",2)]]
        self.assertEqual(summary(rows)["fixed8192C"]["pp.rx"],[2,1,5])

    def test_decision(self):
        raw = "\n".join(f"768 4096 {n} 3342336 {2*n} 1 2 9 11" for n in (1,2,4,8,16,32))
        self.assertEqual(calibrate(raw)["768 4096"]["mask"],"1"*5+"0"*27)
        with self.assertRaises(ValueError):
            calibrate(raw.splitlines()[0])

    def test_gate(self):
        def decide(b,c):
            return select([dict(variant=v,prefill=p) for v,s in zip("ABC",([10,11,12],b,c))
                           for p in s],"ABC")
        self.assertEqual(decide([13,14,15],[7,8,9]),(["B"],False))
        self.assertEqual(decide([12,14,15],[7,8,10]),([],True))
        self.assertEqual(decide([13,14,15],[17,16,15]),(["B","C"],False))

    def test_boundaries(self):
        samples = [[i,10*i,3,200,70,4000,5000] for i in range(4)]
        self.assertEqual(resources(samples,1,3,10)["rx"]["mib_token"],3)
        self.assertEqual(resources(samples,3,4,2)["rx"]["mib_token"],15)


if __name__=="__main__":
    unittest.main()
