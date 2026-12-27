"""Offline gate and recovery tests. Network tests bind only a private loopback port."""
import copy
import io
from contextlib import redirect_stdout
import fcntl
import json
from pathlib import Path
import socket
import tempfile
import unittest

import client
import data
import evaluate
import lab
import policy

class Evaluation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = copy.deepcopy(policy.DEFAULT)
        self.cfg.update(mode="candidate",selected="D",profile="fastest",mock=True,root=str(self.root),
                        calibration={m:[[40,40],[35,35]] for m in policy.METRICS})
        policy.configure(self.cfg)
        self.addCleanup(policy.configure,policy.DEFAULT)

    def session(self):
        return evaluate.Session(self.root,self.cfg,policy.stages(self.cfg),{"commit":"test"})

    def exercise(self,modify=None):
        session = self.session()
        def measure(row):
            c = row["case"]
            if row["level"] in (0,1,3):
                result = dict(passed=True)
            else:
                metric = c["metric"]
                value = c["target"] or 100
                a = [value*(1-.1*policy.direction(metric))]*3
                b = [value*(1+.1*policy.direction(metric))]*3
                result = dict(case=c,**policy.decision(c,b),**policy.compare(metric,a,b))
            return modify(row,result) if modify else result
        session.measure = measure
        return session,session.pipeline()

    def test_prefill100_bounds_and_cutoff(self):
        _,self.cfg = evaluate.options(["--mode","candidate","--change","prefill100","--profile","B","--dry-run"])
        stages = policy.stages(self.cfg)
        self.assertTrue(all(c["n"]<=100000 for rows in stages.values() for c in rows))
        self.assertEqual({(c["n"]-c["extra"],c["extra"]) for c in stages[4] if c["mode"]=="restore"
                          and c["metric"]=="prefill"},
                         {(n,k) for k in (128,512,2048) for n in (8192,60000,100000-k)})
        def noise(row,result):
            if row["level"]==2:
                result["improved"] = False
            return result
        session,code = self.exercise(noise)
        self.assertEqual(code,"CUTOFF")
        self.assertTrue(all(r["status"]=="SKIPPED" for r in session.rows if r["level"]>=3))

    def test_prefill_sequence(self):
        calls = []
        def run(ids,count,possible=0,fixed=None,control=None,stop=False):
            calls.append((len(ids),possible))
            return dict(cached=possible,prefill_s=1,decode_s=2,ttft=1,e2e=3),fixed or [1]
        result = client.prefill_sequence([1]*66273,[2]*256,None,False,run)
        self.assertEqual(calls[0],(60000,0))
        self.assertEqual([n-k for n,k in calls[1:]],list(policy.PREFILL_TURNS))
        self.assertEqual(result["prefill"],6273/7)
        self.assertLessEqual(calls[-1][0],100000)

    def test_moe_host_profile(self):
        import analysis
        row, = analysis.moe_host(["NANO_MOE_HOST 4 32 32 320 120 40 0 40 0 140 4480 1024 100 12 45"])
        self.assertEqual((row["unique"],row["duplicate_fraction"],row["mean_reuse_tokens"]),(160,.5,32))
        self.assertRaises(ValueError,analysis.moe_host,["NANO_MOE_HOST 4 32"])

    def test_explain_is_read_only(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(evaluate.main(["--explain","--mode","candidate","--target","decode","--profile","fastest"]),0)
        self.assertIn("L4 はL0・L1",out.getvalue())
        self.assertIn("L4 | 新規 | 0 | 500000 | 32768 | Decode速度",out.getvalue())
        self.assertNotIn("| E2E",out.getvalue())

    def test_explain_quick_and_prefill100(self):
        for args,expected in (
                ([],["46回起動","履歴再利用 | 256 | 34 | 1","Prefill速度、TTFT、同じ試行を共有","正解JSON"]),
                (["--change","prefill100","--mode","candidate","--profile","B"],
                 ["KV復元 | 60000 | 512 | 1","KV復元 | 97952 | 2048 | 1","7連続 | 60000 | 6273 | 256×7"])):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(evaluate.main(["--explain",*args]),0)
            for text in expected:
                self.assertIn(text,out.getvalue())
            self.assertNotIn("500000",out.getvalue())
            self.assertNotIn("250000",out.getvalue())

    def test_layer_replay_requires_both_phases_and_every_tap(self):
        lines = []
        for phase in ("prefill","decode"):
            lines.extend([f"phase {phase} 1024","cache 1 3","tap sequence 1"])
            for layer in policy.LAYERS:
                lines.append(f"layer {layer} 100")
                for name in ("l_out","ffn_moe_topk","ffn_moe_slots"):
                    lines.append(f"tap {name}-{layer} 1")
        text = "\n".join(lines)
        self.assertTrue(lab.layer_result(text)["passed"])
        self.assertFalse(lab.layer_result(text.replace("tap sequence 1","tap sequence 0"))["passed"])
        self.assertFalse(lab.layer_result(text.replace("tap l_out-4 1","tap l_out-4 0"))["passed"])
        self.assertFalse(lab.layer_result(text.replace("tap l_out-4 1\n",""))["passed"])
        with self.assertRaises(ValueError):
            lab.layer_result(text.split("phase decode")[0])

        with self.assertRaises(ValueError):
            lab.layer_result(text.replace("cache 1 3","",1).replace("phase decode", "phase decode\ncache 1 3"))
        with self.assertRaises(ValueError):
            lab.layer_result(text.replace("tap l_out-4 1","tap l_out-4 0\ntap l_out-4 1"))

    def test_quick_runs_layer_replay_without_l0_capture(self):
        self.cfg.update(mode="quick",mock=False,target="decode")
        session,code = self.exercise()
        self.assertEqual(code,"PASSED")
        self.assertEqual([r["status"] for r in session.rows[:3]],["SKIPPED","PASSED","PASSED"])
        self.assertEqual(session.rows[2]["case"]["n"],256)

    def test_quick_stage_limit(self):
        _, self.cfg = evaluate.options(["--through","L2","--target","decode"])
        session,code = self.exercise()
        self.assertEqual(code,"PASSED")
        self.assertEqual([r["level"] for r in session.rows],[0,1,2])
        self.assertIsNone(session.state["quality_passed"])
        self.assertFalse(session.state["adoption"])
        with self.assertRaises(ValueError):
            evaluate.options(["--mode","full","--through","L2"])

    def test_all_stages_and_reports(self):
        session,code = self.exercise()
        self.assertEqual(code,"PASSED")
        self.assertEqual(session.state["eligible"],sorted(policy.METRICS))
        self.assertFalse(session.state["adoption"])
        self.assertEqual(session.finish(code),0)
        for suffix in ("json","csv","md"):
            self.assertTrue((session.path/f"report.{suffix}").stat().st_size)
        self.assertEqual(lab.load(session.path/"report.json")["completed"],len(session.rows))

    def test_candidate_gates_are_independent(self):
        def regress(row,r):
            if row["case"]["metric"]=="decode" and row["level"]==2:
                r.update(regression=True,improved=False)
            return r
        session,code = self.exercise(regress)
        self.assertEqual(code,"CUTOFF")
        self.assertTrue(all(r["status"]=="SKIPPED" for r in session.rows if r["level"]==4 and r["case"]["metric"]=="decode"))
        self.assertTrue(all(r["status"]=="PASSED" for r in session.rows if r["level"]==4 and r["case"]["metric"]=="ttft"))
        self.cfg["calibration"] = {}
        session,code = self.exercise()
        self.assertEqual(code,"CUTOFF")
        self.assertFalse(session.state["eligible"])

    def test_noise_and_long(self):
        def noise(row,r):
            if row["level"]==2:
                r.update(improved=False)
            return r
        session,code = self.exercise(noise)
        self.assertEqual(code,"CUTOFF")
        self.assertTrue(any(r.get("reason")=="within measurement noise" for r in session.rows))
        self.cfg["change"] = "long"
        session,code = self.exercise(noise)
        self.assertTrue(all(r["case"]["n"]>=100000 or r["case"]["mode"] in ("work","function","tool")
                            for r in session.rows if r["level"] in (2,3)))
        self.assertFalse(any(r.get("reason")=="within measurement noise" for r in session.rows))

    def test_baseline_continues(self):
        self.cfg["mode"] = "baseline"
        def failure(row,r):
            if row["level"]==2:
                r.update(regression=True,improved=False)
            if row["level"]==3:
                r.update(passed=False)
            return r
        session,code = self.exercise(failure)
        self.assertEqual(code,"QUALITY_FAILED")
        self.assertFalse(session.stages[4])
        self.assertTrue(all(r["status"]=="PASSED" for r in session.rows if r["level"]==2))
        self.assertFalse(any(r["case"]["n"]==500000 for r in session.rows))

    def test_quality_and_reference(self):
        for flag,code in (("passed","QUALITY_FAILED"),("inconclusive","INCONCLUSIVE")):
            def failure(row,r):
                if row["level"]==3:
                    r.update(passed=False)
                    if flag=="inconclusive":
                        r[flag] = True
                return r
            session,actual = self.exercise(failure)
            self.assertEqual(actual,code)
            self.assertTrue(all(r["status"]=="SKIPPED" for r in session.rows if r["level"]==4))

    def test_boundary_and_impossible(self):
        for c in policy.stages(self.cfg)[4]:
            t = c["target"]
            self.assertTrue(policy.decision(c,[t]*3)["passed"])
            bad = t-.1*policy.direction(c["metric"])
            self.assertTrue(policy.decision(c,[bad,bad])["impossible"])
            self.assertFalse(policy.decision(c,[bad,t])["impossible"])
        self.cfg["repeats"] = 5
        c = policy.case("cold",500000,16384,metric="decode",target=40)
        self.assertFalse(policy.decision(c,[39,39])["impossible"])
        self.assertTrue(policy.decision(c,[39,39,39])["impossible"])

    def test_slow_windows(self):
        def stream(speeds):
            ms = 0
            for i,speed in enumerate(speeds):
                ms += (1023 if i==0 else 1024)*1000/speed
                yield i+1,dict(tokens=[1],tokens_predicted=(i+1)*1024,stop=False,timings={"predicted_ms":ms})
        with self.assertRaises(client.SlowDecode) as err:
            client.stream(stream([29,30,29,29]),0,[1],4096,0,stop=True)
        self.assertEqual(len(err.exception.windows),4)
        self.cfg["cutoff"]["slow"] = False
        with self.assertRaisesRegex(ValueError,"incomplete"):
            client.stream(stream([29,29]),0,[1],2048,0,stop=True)

    def test_cache_invalidation_and_resume(self):
        c = policy.case("cold",256,512,metric="decode")
        key = lab.key_for(c,{"model":"a"},{},0,False)
        self.assertNotEqual(key,lab.key_for(c,{"model":"b"},{},0,False))
        self.assertNotEqual(key,lab.key_for(c,{"model":"a"},{"ids":"b"},0,False))
        self.cfg["warmup"] = [20,32]
        self.assertNotEqual(key,lab.key_for(c,{"model":"a"},{},0,False))
        session = self.session()
        session.rows[0]["status"] = "RUNNING"
        session.finish("INTERRUPTED","test")
        self.assertEqual(lab.load(session.path/"state.json")["rows"][0]["status"],"INTERRUPTED")
        config = self.root/"config.json"
        data.write(config,{"root":str(self.root)})
        mock = self.root/"mock"
        mock.mkdir()
        with (mock/"evaluation.lock").open("a") as file:
            fcntl.flock(file,fcntl.LOCK_EX)
            self.assertEqual(evaluate.main(["--config",str(config),"--mock"]),23)

    def test_invalid_streams_and_prefill_progress(self):
        event = dict(tokens=[1],stop=True,stop_type="limit",tokens_evaluated=1,tokens_predicted=1,truncated=False,
                     timings=dict(predicted_n=1,cache_n=0,prompt_n=1,prompt_ms=1,predicted_ms=1))
        for change in ({"truncated":True},{"tokens_predicted":0},{"timings":dict(event["timings"],cache_n=1)},
                       {"timings":dict(event["timings"],prompt_ms=float("nan"))},
                       {"timings":dict(event["timings"],predicted_ms=float("inf"))}):
            with self.assertRaises(ValueError):
                client.stream(iter([(1,dict(event,**change))]),0,[1],1,0)
        progress = [(i*100,dict(prompt_progress={"processed":i})) for i in range(1,6)]
        client.stream(iter(progress+[(501,event)]),0,[1],1,0)
        with self.assertRaises(TimeoutError):
            client.stream(iter([progress[0],(500,progress[0][1])]),0,[1],1,0)

    def test_missing_micro_and_formal_cutoff(self):
        def fail(row,result):
            if row["level"]==1:
                return dict(passed=False,missing=["cache"])
            return result
        session,code = self.exercise(fail)
        self.assertEqual(code,"INCONCLUSIVE")
        self.assertFalse(session.state["micro_complete"])
        def cutoff(row,result):
            if row["level"]==4 and row["case"]["metric"]=="decode":
                result.update(impossible=True,samples=[29,29],passed=None)
            return result
        session,code = self.exercise(cutoff)
        self.assertEqual(code,"CUTOFF")
        self.assertTrue(any(r.get("reason")=="median target mathematically unreachable" for r in session.rows))

    def test_real_loopback_cleanup(self):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1",0))
            except PermissionError:
                self.skipTest("loopback unavailable")
            self.cfg["port"] = sock.getsockname()[1]
        self.cfg["timeout"]["startup"] = 2
        for fault in ("oom","exit","timeout","ok"):
            folder = self.root/fault
            folder.mkdir()
            model = dict(mock=True,server="mock",libraries="",args=[],slots=str(self.root),fault=fault)
            def request(control):
                if fault=="ok":
                    raise InterruptedError("test")
            with self.assertRaises((RuntimeError,ValueError,TimeoutError,InterruptedError)) as error:
                client.isolated(model,folder,request)
            if fault=="oom":
                self.assertIn("OOM",str(error.exception))
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                sock.bind(("127.0.0.1",self.cfg["port"]))

if __name__=="__main__":
    unittest.main()
