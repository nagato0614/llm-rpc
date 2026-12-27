import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import analysis
import client
import data
import lab
import policy

class Tests(unittest.TestCase):
    def test_selection(self):
        dec = policy.plan(4,["decode"])
        self.assertEqual([c["count"] for c in dec],[16384,32768])
        self.assertEqual(len(policy.plan(4,["ttft"])),25)
        self.assertEqual(len(policy.plan(4,["e2e"])),9)
        self.assertEqual(len(policy.plan(4,["work"])),1)
        self.assertNotIn(8192,[c["n"] for c in policy.plan(2,["decode"],"long")])
        self.assertEqual(policy.plan(4,["e2e"])[4]["target"],2520)

    def test_gate(self):
        c = policy.case("restore",500000,2048,metric="decode",target=40)
        self.assertTrue(policy.decision(c,[38,39])["impossible"])
        self.assertFalse(policy.decision(c,[39,40])["impossible"])
        row = dict(case=c,**policy.decision(c,[39,40,41]),**policy.compare("decode",[30]*3,[39,40,41]))
        valid = policy.reliability([(40,41),(30,30)])
        self.assertEqual(policy.promote([row],{"decode":valid}),["decode"])
        self.assertEqual(policy.promote([row],{}),[])
        self.assertFalse(policy.reliability([(30,40),(40,30)])["passed"])
        self.assertFalse(policy.compare("ttft",[1,1.1,1],[.96,.99,.97])["improved"])
        self.assertTrue(policy.compare("work",[1]*3,[2]*3)["regression"])

    def test_pipeline(self):
        runner = lab.Lab.__new__(lab.Lab)
        runner.cfg = {"calibration":{"decode":[[40,40],[31,31]]}}
        levels = []
        def evaluate(level,metrics,change):
            levels.append(level)
            return [dict(case=policy.plan(level,metrics)[-1],passed=True,regression=False,improved=True)]
        runner.evaluate = evaluate
        report = runner.pipeline(["decode"],"decode")
        self.assertEqual(levels,list(range(5)))
        self.assertFalse(report["auto_adopt"])
        levels.clear()
        runner.cfg["calibration"] = {}
        runner.pipeline(["decode"],"decode")
        self.assertEqual(levels,[0,1,2])

    def test_quality(self):
        row = dict(kl=.001,top1=True,nll_ref=0,nll_trial=.01)
        self.assertTrue(policy.quality_pass([row])["passed"])
        for key,value in (("kl",.00101),("top1",False),("nll_trial",.0101)):
            self.assertFalse(policy.quality_pass([dict(row,**{key:value})])["passed"])
        self.assertTrue(policy.score('{"foo":1}',{"foo":1}))
        self.assertFalse(policy.score('{"foo":true}',{"foo":1}))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def fail(_):
                raise InterruptedError()
            with self.assertRaises(InterruptedError):
                lab.cached(root,"x",fail)
            self.assertEqual(len(list(root.glob("*/failure.txt"))),1)
            lab.cached(root,"x",lambda _:{"value":1})
            self.assertEqual(lab.cached(root,"x",fail)[0],{"value":1})
            (root/"x/result.json").write_text('{"key":"x","hash":"bad","result":{}}')
            with self.assertRaises(ValueError):
                lab.cached(root,"x",fail)

    def test_data(self):
        def tokenize(text,bos):
            return ([0] if bos else [])+list(text.encode())
        for kind in data.CASES:
            case,answer = data.fixture(kind,8192,tokenize)
            self.assertEqual(len(case["prompt"]),8192)
            self.assertEqual(data.fixture(kind,8192,tokenize)[0],case)
            self.assertNotIn("answer",case)
        case,_ = data.fixture("search",256,tokenize)
        for pos,marker in zip(case["positions"],data.SEARCH):
            self.assertEqual(case["prompt"][pos:pos+len(marker)+2],tokenize("\n"+marker+"\n",False))
        self.assertEqual(sum(data.response_sizes()),100000)
        self.assertEqual(len(data.response_sizes()),67)

    def test_work(self):
        turns = [dict(prompt=[1,2],fixed=[3]*500),dict(prompt=[1,2,3,4],fixed=[5]*600)]
        calls = []
        def run(ids,count,possible,fixed,control):
            calls.append((count,possible))
            return dict(input=len(ids),cached=possible,possible=possible,recomputed=0,generated=count,
                        prefill_s=1,decode_s=1,e2e=2,ttft=1),fixed
        result = client.replay(turns,1000,None,run)
        self.assertEqual(calls,[(500,0),(500,3)])
        self.assertEqual(result["generated"],1000)
        self.assertEqual(result["cached"],3)

    def test_stream(self):
        def events(n,ms):
            for i in range(1,n+1):
                yield 1+i/1000,dict(tokens=[i],stop=False,timings=dict(predicted_ms=ms*i/n))
            yield 4,dict(tokens=[],stop=True,stop_type="limit",tokens_evaluated=2,tokens_predicted=n,
                         truncated=False,timings=dict(predicted_n=n,cache_n=0,prompt_n=2,prompt_ms=10,predicted_ms=ms))
        with patch("client.time.monotonic",return_value=100):
            result,_ = client.stream(events(2048,80000),0,[1,2],2048,0)
            self.assertEqual(result["ttft"],1.001)
            self.assertEqual(result["decode"],2047/80)
            self.assertEqual(result["e2e"],100)
            with self.assertRaises(RuntimeError):
                client.stream(events(2048,80000),0,[1,2],2048,0,stop=True)
            with self.assertRaises(ValueError):
                client.stream(events(2,20),0,[1,2],2,0,fixed=[3,4])

    def test_sampling_hook(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory)
            (control/"samples").write_bytes(struct.pack("<6q",7,1000,100,8,2000,100))
            events = [(1,dict(tokens=[8],tokens_predicted=2,stop=False)),
                      (2,dict(tokens=[],stop=True,stop_type="limit",tokens_evaluated=1,tokens_predicted=2,
                              truncated=False,timings=dict(predicted_n=2,cache_n=0,prompt_n=1,prompt_ms=1,predicted_ms=1)))]
            row,tokens = client.stream(events,0,[1],2,0,[7,8],control=control)
            self.assertEqual(tokens,[7,8])
            self.assertIsNone(row["sse_intervals_ms"])
            self.assertEqual(row["sampler_intervals_ms"]["p50"],.001)

    def test_critical(self):
        spans = [dict(id="x",begin=0,end=2,op="cpu",after=[]),
                 dict(id="y",begin=0,end=3,op="gpu",after=[]),
                 dict(id="z",begin=3,end=5,op="join",after=["x","y"])]
        self.assertEqual(analysis.critical(spans)["path"],["y","z"])
        self.assertEqual(analysis.critical(spans)["critical_ms"],5)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def slot(action,name):
                if action=="save":
                    (root/name).write_bytes(b"kv")
                    return {"n_saved":2}
                return {"n_restored":2,"timings":{"restore_ms":3}}
            with patch("client.slot",slot):
                client.snapshot(root,[1,2],"A",True)
                self.assertEqual(client.snapshot(root,[1,2],"A",False)["restore_ms"],3)
                with self.assertRaises(FileNotFoundError):
                    client.snapshot(root,[1,2],"B",False)
                next(root.glob("*.bin")).write_bytes(b"xx")
                with self.assertRaises(ValueError):
                    client.snapshot(root,[1,2],"A",False)

    def test_overlap(self):
        self.assertEqual(policy.trace([dict(begin=0,end=5,op="cpu"),dict(begin=2,end=7,op="gpu")]),
                         {"cpu":2,"overlap":3,"gpu":2})

if __name__=="__main__":
    unittest.main()
