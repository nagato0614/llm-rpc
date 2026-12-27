import math
import unittest
from pathlib import Path
import client
import evaluate
import policy


class Acceptance(unittest.TestCase):
    def test_smoke_plan(self):
        _,cfg = evaluate.options(["--config",str(Path(__file__).with_name("smoke.json"))])
        self.addCleanup(policy.configure,policy.DEFAULT)
        stages = policy.stages(cfg)
        self.assertFalse(stages[4])
        self.assertEqual({(c["n"],c["count"]) for c in stages[2] if c["metric"]=="decode"},{(256,64),(1024,128)})
        self.assertTrue(any(c["mode"]=="restore" for c in stages[2]))
        self.assertEqual([c["count"] for c in stages[3]],[32,32])

    def test_thresholds(self):
        for c in policy.plan(4,policy.METRICS):
            t = c["target"]
            if t is None:
                continue
            d = policy.direction(c["metric"])
            for delta in (-1,0,1):
                x = t+delta*d*1e-9
                self.assertEqual(policy.decision(c,[x]*3)["passed"],delta>=0)
            for x in (0,-1,math.nan,math.inf):
                self.assertRaises(ValueError,policy.decision,c,[x]*3)

    def test_quality_limits(self):
        for key,limit in policy.DEFAULT["quality"].items():
            for delta in (-1,0,1):
                x = limit+delta*1e-9
                rows = [dict(kl=0,top1=1,nll_ref=0,nll_trial=0) for _ in range(1000)]
                if key=="p99":
                    for row in rows[-12:]:
                        row["kl"] = x
                else:
                    for row in rows:
                        row["nll_trial" if key=="nll" else key] = x
                self.assertEqual(policy.quality_pass(rows)["passed"],delta<=0 if key!="top1" else delta>=0)

    def test_windows(self):
        for speeds,stop in [([29,29],True),([29,31],False),([29,31,29],False),
                            ([31,29,29],True),([30,30],False),([29,30,29],False)]:
            ms = 0
            events = []
            for i,speed in enumerate(speeds):
                ms += (1023 if i==0 else 1024)*1000/speed
                events.append((i+1,dict(tokens=[1],tokens_predicted=(i+1)*1024,stop=False,timings={"predicted_ms":ms})))
            with self.assertRaises(client.SlowDecode if stop else ValueError) as error:
                client.stream(events,0,[1],len(speeds)*1024,0,stop=True)
            if not stop:
                self.assertIn("incomplete",str(error.exception))

    def test_statistics(self):
        values = client.distribution([0,10,20,30,40])
        self.assertEqual((values["mean"],values["p50"],values["p95"],values["p99"]),(20,20,38,39.6))
        spans = [dict(begin=0,end=10,op="cpu"),dict(begin=4,end=12,op="gpu")]
        self.assertEqual(policy.trace(spans),dict(cpu=4,overlap=6,gpu=2))

    def test_bad_config_and_result(self):
        import tempfile
        import lab
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = path/"config.json"
            for raw in ('{','{"retry":-1}','{"port":70000}','{"unknown":true}','{"smoke":true,"mode":"full"}'):
                cfg.write_text(raw)
                self.assertRaises(ValueError,evaluate.options,["--config",str(cfg)])
            _,folder = lab.cached(path,"test",lambda _:dict(value=1))
            (folder/"result.json").write_text('{"key":"test","result":{},"hash":"wrong"}')
            self.assertRaises(ValueError,lab.cached,path,"test",lambda _:None)

    def test_preflight_failures(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import environment
        cfg = policy.DEFAULT.copy()
        with patch.object(environment.sys,"platform","linux"), patch("shutil.which",return_value="/bin/true"):
            with patch("shutil.disk_usage",return_value=SimpleNamespace(free=0)):
                self.assertRaisesRegex(ValueError,"disk space",environment.preflight,cfg,Path("."))
            with patch("shutil.disk_usage",return_value=SimpleNamespace(free=2**40)):
                with patch("socket.socket.bind",side_effect=OSError("address in use")):
                    self.assertRaisesRegex(OSError,"address in use",environment.preflight,cfg,Path("."))
                with patch("socket.socket.bind"),patch("subprocess.check_output",side_effect=["A4000,16000,1","123"]):
                    self.assertRaisesRegex(ValueError,"GPU busy",environment.preflight,cfg,Path("."))

    def test_retry_limit(self):
        from unittest.mock import Mock,patch
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            session = evaluate.Session(Path(tmp),dict(policy.DEFAULT,mock=True,selected="A"),{}, {})
            session.lab = Mock(models=[{}],manifest={},root=Path(tmp))
            session.original = Mock(side_effect=ConnectionResetError("connection lost"))
            with patch("time.sleep"):
                self.assertRaises(ConnectionResetError,session.sample,policy.case("cold",256,64),0,0)
            self.assertEqual(session.original.call_count,policy.DEFAULT["retry"]+1)

    def test_interrupt_resume(self):
        """Interrupt after L0 and verify only unfinished samples execute."""
        import signal
        import tempfile
        import lab
        import simulation
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)/"config.json"
            cfg.write_text('{"root":"'+tmp+'","through":"L1"}')
            args = ["--config",str(cfg),"--mock"]
            original = lab.Lab.sample
            def interrupt(runner,c,*args):
                if c["mode"]=="layer":
                    signal.raise_signal(signal.SIGINT)
                return original(runner,c,*args)
            def prepare(session):
                runner = lab.Lab.__new__(lab.Lab)
                runner.root = session.root/"results"
                runner.root.mkdir(exist_ok=True)
                runner.manifest = {}
                runner.models = [dict(mock=True,profile=i) for i in range(2)]
                runner.execute = lambda *args: dict(passed=True)
                return runner
            for sig in (signal.SIGINT,signal.SIGTERM):
                self.addCleanup(signal.signal,sig,signal.getsignal(sig))
            with patch.object(simulation,"prepare",prepare):
                with patch.object(lab.Lab,"sample",interrupt):
                    self.assertEqual(evaluate.main(args),21)
                state = Path(tmp)/"mock/status.json"
                self.assertEqual(lab.load(state)["status"],"INTERRUPTED")
                self.assertEqual(evaluate.main(args+["--resume"]),0)
                self.assertEqual(lab.load(state)["reused"],2)

    def test_batch_cutoff(self):
        from unittest.mock import patch
        with patch.object(evaluate,"main",side_effect=[12,0]) as run:
            code = evaluate.batch(["--mode","candidate","--candidates","B","D"],["B","D"])
            self.assertEqual(code,12)
            self.assertEqual([c.args[0][-1] for c in run.call_args_list],["B","D"])

    def test_measured_calibration(self):
        def row(count,values):
            return dict(case=policy.case("cold",8192,count,metric="prefill" if count==1 else "e2e"),
                        details=[[dict(prefill=value) for _ in range(3)] for value in values])
        short = row(1,[100,120])
        self.assertEqual(policy.measured_calibration([short]),{})
        for values,expected in (([101,121],True),([120,100],False),([100,150],False)):
            result = policy.measured_calibration([short,row(512,values)])
            self.assertEqual(result["prefill"]["passed"],expected)
        self.assertEqual(policy.measured_calibration([short,row(512,[100,120])])["prefill"]["error"],0)

    def test_smoke_workload(self):
        import data
        turns = data.workload(lambda text,bos:list(text.encode()),smoke=True)
        self.assertEqual([len(t["fixed"]) for t in turns],[64,64])
        self.assertEqual([len(t["prompt"]) for t in turns],[256,512])
        self.assertEqual(sum(len(turn["fixed"]) for turn in data.prefix(turns,128)),128)

    def test_cuda_and_startup_failures(self):
        from unittest.mock import patch,Mock
        import tempfile
        model = dict(mock=True,server="mock",libraries="",args=[],slots="/tmp")
        for message in ("CUDA error: launch failure","out of memory"):
            with tempfile.TemporaryDirectory() as tmp:
                proc = Mock()
                proc.poll.return_value = 1
                def start(*args,stdout,**kwargs):
                    print(message,file=stdout,flush=True)
                    return proc
                with patch("socket.socket.bind"),patch("subprocess.Popen",side_effect=start):
                    with self.assertRaisesRegex(RuntimeError,"CUDA/OOM"):
                        client.isolated(model,Path(tmp),lambda _:None)
                proc.terminate.assert_called_once()
                proc.wait.assert_called_once_with(30)

    def test_binary_and_initial_state_identity(self):
        import lab
        case = policy.case("restore",1024,128,metric="decode")
        model = dict(artifacts={"server":"one"},identity={"source":"revision1"})
        key = lab.key_for(case,model,{"initial":"empty"},0,False)
        for change in (dict(artifacts={"server":"two"}),dict(identity={"source":"revision2"})):
            self.assertNotEqual(key,lab.key_for(case,dict(model,**change),{"initial":"empty"},0,False))
        self.assertNotEqual(key,lab.key_for(case,model,{"initial":"warm"},0,False))
        self.assertNotEqual(key,lab.key_for(case,model,{"initial":"empty"},1,False))

    def test_prefill_promotion(self):
        ref = [240,240,240]
        trial = [255,255,255]
        rows = [dict(case=policy.case("cold",8192,1,metric="prefill"),**policy.compare("prefill",ref,trial)),
                dict(case=policy.case("restore",500000,2048,metric="decode"),passed=False,regression=False)]
        calibration = {m:policy.reliability([(240,240),(255,255)]) for m in ("prefill","decode")}
        self.assertEqual(policy.promote(rows,calibration),["prefill"])

    def test_calibration_requests(self):
        cfg = dict(policy.DEFAULT,mode="candidate",target="prefill")
        plan = policy.stages(cfg)[2]
        self.assertEqual([c["count"] for c in plan if c["n"]==8192],[1,64])
        cfg["calibration"] = {"prefill":[[100,100],[110,110]]}
        self.assertEqual([c["count"] for c in policy.stages(cfg)[2] if c["n"]==8192],[1])

    def test_noise_at_decode_gate(self):
        case = policy.case("restore",500000,2048,metric="decode",target=40)
        row = dict(case=case,passed=True,improved=False,regression=False)
        self.assertEqual(policy.promote([row],{"decode":{"passed":True}}),[])

    def test_restore_prefix(self):
        import lab
        ids = list(range(1024))
        self.assertEqual(lab.restore_prefix(ids),ids[:990])
        self.assertEqual(lab.restore_prefix(ids)+ids[-34:],ids)
        self.assertRaises(ValueError,lab.restore_prefix,ids[:34])

    def test_learning_state_record(self):
        import lab
        lines = []
        for phase in ("prefill","decode"):
            lines.extend([f"phase {phase} 4096","cache 1 4","learning 1 1024","tap sequence 1"])
            for layer in policy.LAYERS:
                lines.append(f"layer {layer} 5")
                for tap in ("l_out","ffn_moe_topk","ffn_moe_slots"):
                    lines.append(f"tap {tap}-{layer} 1")
        result = lab.layer_result("\n".join(lines))
        self.assertEqual([c["learning_bytes"] for c in result["cache"]],[1024,1024])
        self.assertRaises(ValueError,lab.layer_result,"\n".join(lines).replace("learning 1 1024","learning 1 -1"))

    def test_smoke_isolates_teacher_forcing(self):
        from unittest.mock import Mock,patch
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(policy.DEFAULT,selected="A",mock=False,smoke=True,target="decode")
            session = evaluate.Session(Path(tmp),cfg,policy.stages(cfg),{})
            session.lab = Mock(models=[{},{}],root=Path(tmp))
            def measure(row):
                self.assertEqual(bool(session.lab.smoke_control),row["level"]==2)
                return dict(passed=True,case=row["case"],improved=False,regression=False)
            session.lab.smoke_control = None
            session.measure = measure
            with patch.object(client,"isolated",side_effect=lambda model,folder,run:run(folder)):
                self.assertEqual(session.pipeline(),"PASSED")
            self.assertTrue(all(row["status"]=="PASSED" for row in session.rows))

    def test_telemetry_ready(self):
        import tempfile
        import threading
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"telemetry.jsonl"
            ready = threading.Event()
            stop = Mock()
            stop.is_set.side_effect = [False,True]
            client.telemetry(stop,out,None,[],True,ready)
            self.assertTrue(ready.is_set())
            self.assertEqual(client.summarize_telemetry(out)["samples"],1)

    def test_attention_negative(self):
        import attention
        ref = [0.25,0.5,-0.25]
        good = [0.25,0.50019,-0.25]
        weight = [0.25,0.5,0.25]
        verify = lambda gpu,upstream: attention.compare_mixed(ref,gpu,upstream,ref,weight,good)
        result = verify(good,good)
        self.assertEqual(result["original"]["failed"],[1])
        self.assertTrue(result["passed"])
        self.assertFalse(verify([0.25,0.5002,-0.25],good)["passed"])
        bad = [0.25,0.51,-0.25]
        self.assertFalse(verify(bad,bad)["passed"])
        self.assertRaises(ValueError,verify,[float("nan"),0.5,-0.25],good)

    def test_acceptance_scope(self):
        _,cfg = evaluate.options(["--acceptance"])
        self.addCleanup(policy.configure,policy.DEFAULT)
        self.assertEqual((cfg["mode"],cfg["target"],cfg["smoke"]),("quick","all",True))
        self.assertFalse(policy.stages(cfg)[4])
        self.assertRaises(ValueError,evaluate.options,["--acceptance","--mock"])
