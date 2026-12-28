import copy
import shutil
import subprocess
import records
import client
import tempfile
import unittest
from pathlib import Path

import evaluate
import history
import policy
import stages
import reporting
import lighthouse
import replay
import trial
import storage
import move_results
import environment
import data
import lab
from unittest.mock import patch


class FullEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.addCleanup(policy.configure,policy.DEFAULT)

    def test_unqualified_reference(self):
        _, cfg = evaluate.options(["--mode","candidate","--profile","B","--change","prefill100","--dry-run"])
        cfg.update(exhaustive=True,run_id="test")
        policy.configure(cfg)
        session = evaluate.Session(self.root,cfg,policy.stages(cfg),{"version":"test"})
        def measure(row):
            level = row["level"]
            if level<2:
                return dict(passed=False,mismatches=["test"])
            if level==3:
                return dict(passed=False)
            case = row["case"]
            values = [1,1,1]
            return dict(case=case,**policy.decision(case,values),**policy.compare(case["metric"],values,values))
        session.measure = measure
        self.assertEqual(session.pipeline(),"QUALITY_FAILED")
        self.assertTrue(session.state["complete"])
        self.assertFalse(session.state["formal"])
        self.assertFalse(session.state["adoption"])
        self.assertTrue(all("result" in r for r in session.rows))
        self.assertTrue(all(r["reference_only"] for r in session.rows if r["level"]==4))

    @unittest.skipUnless(shutil.which("pigz"),"requires pigz")
    def test_archive_reuse_and_cleanup(self):
        with patch.object(records,"enabled",return_value=True):
            store = stages.Store(self.root,"one")
            def acquire(path):
                (path/"raw").write_bytes(b"measurements")
                return {"count":1}
            _,_,path = store.get("sample",[1],acquire)
            self.assertTrue(records.archive_path(path).is_file())
            self.assertFalse(path.exists())
            with records.unpack(path) as temp:
                self.assertEqual((temp/"raw").read_bytes(),b"measurements")
            self.assertFalse(temp.exists())
            self.assertEqual(store.inspect("sample",[1])[0],"reuse")
            records.archive_path(path).write_bytes(b"damaged")
            self.assertEqual(store.inspect("sample",[1])[0],"rerun")

    def test_failed_archive_keeps_original(self):
        folder = self.root/"raw"
        folder.mkdir()
        (folder/"input").write_bytes(b"data")
        with patch("records.subprocess.run",side_effect=[None,subprocess.CalledProcessError(1,"tar")]):
            self.assertRaises(subprocess.CalledProcessError,records.pack,folder)
        self.assertEqual((folder/"input").read_bytes(),b"data")
        self.assertFalse(records.archive_path(folder).exists())

    @unittest.skipUnless(shutil.which("pigz"),"requires pigz")
    def test_archived_snapshot(self):
        def slot(action,name):
            path = self.root/name
            if action=="save":
                path.write_bytes(b"kv")
                return {"n_saved":2}
            self.assertEqual(path.read_bytes(),b"kv")
            return {"n_restored":2,"timings":{"restore_ms":3}}
        with patch.object(records,"enabled",return_value=True), patch.object(client,"slot",slot):
            client.snapshot(self.root,[1,2],"A",True)
            self.assertEqual(client.snapshot(self.root,[1,2],"A",False)["restore_ms"],3)
            self.assertEqual(list(self.root.glob("*.bin")),[])
            self.assertEqual(len(list(self.root.glob("*.tar.gz"))),1)

    def test_stage_reuse(self):
        store = stages.Store(self.root,"one")
        def acquire(path):
            (path/"raw").write_text("data")
            return {"measured":True,"passed":False}
        _,info,path = store.get("sample",[1],acquire)
        self.assertEqual(info["action"],"new")
        store.run_id = "two"
        _,info,_ = store.get("sample",[1],acquire)
        self.assertEqual((info["action"],info["origin"]),("reuse","one"))
        self.assertEqual(store.inspect("sample",[2])[0],"new")
        self.assertEqual(store.inspect("L5",[1])[0],"new")
        (path/"raw").write_text("invalid")
        self.assertEqual(store.get("sample",[1],acquire)[1]["action"],"rerun")
        (path/"checkpoint.json").unlink()
        self.assertEqual(store.inspect("sample",[1])[0],"rerun")
        store.force = True
        self.assertEqual(store.inspect("sample",[1])[0],"new")

    def test_migration_checks_before_linking(self):
        src = self.root/"local"
        dst = self.root/"external"
        src.mkdir()
        dst.mkdir()
        (src/"result").write_text("good")
        (dst/"result").write_text("bad")
        with patch.object(move_results,"ROOT",self.root), patch.object(storage,"volume",return_value=dst):
            self.assertRaises(ValueError,move_results.transfer,"results",src,dst)
            self.assertEqual((src/"result").read_text(),"good")
            (dst/"result").write_text("good")
            move_results.transfer("results",src,dst)
            self.assertTrue(src.is_symlink())
            self.assertEqual((src/"result").read_text(),"good")

    def test_storage_routing(self):
        mount = self.root/"disk"
        mount.mkdir()
        state = self.root/"local"
        root = state/"nano-acceptance"/"accept-1"
        root.mkdir(parents=True)
        with patch.object(storage,"STATE",state), patch.object(storage,"volume",return_value=mount):
            storage.route_evaluation(root,True)
            (root/"results/result.json").write_text("data")
            self.assertEqual((mount/"nano-acceptance/accept-1/results/result.json").read_text(),"data")
            self.assertFalse((root/"helpers").exists())
            storage.route_evaluation(root,True)
            (root/"inputs").unlink()
            (root/"inputs").mkdir()
            self.assertRaises(ValueError,storage.route_evaluation,root,True)

    def test_git_source_from_launcher_directory(self):
        with patch.object(trial.subprocess,"check_output",return_value=b"source") as command:
            self.assertEqual(trial.git_source("HEAD","client.py"),b"source")
            self.assertEqual(command.call_args.args[0][2],str(Path(trial.__file__).resolve().parents[2]))

    def test_full_input_answers(self):
        path = self.root/"input"
        with patch.object(data,"archive",return_value=([1]*256,{})), \
             patch.object(data,"fixture",return_value=({"prompt":[2]*8192},"answer")):
            environment.build_full_inputs(path,self.root,None,"model",[256],[policy.case("function",8192,512,kind="game")])
        answers = lab.load(path/"answers.json")
        manifest = lab.load(path/"manifest.json")
        self.assertEqual(answers["game-8192"],"answer")
        self.assertEqual(manifest["answers"],data.digest(answers))
        self.assertEqual(set(manifest["files"]),{"archive-256","game-8192"})

    def test_replay_hook(self):
        case = dict(prompt=[1]*512,fixed=[2]*128,prefix=0)
        def isolated(model,path,fn,hook):
            return fn(self.root)
        with patch.object(replay.client,"isolated",side_effect=isolated), \
             patch.object(replay.client,"complete",return_value=({"cached":0},case["fixed"])) as complete:
            replay.run(self.root,{},case,"fixed")
            self.assertEqual(complete.call_args_list[0].kwargs["control"],self.root)
            self.assertEqual(complete.call_args_list[1].args[-1],self.root)
            replay.run(self.root,{},case,"natural")
            self.assertIsNone(complete.call_args_list[2].kwargs["control"])

    def test_large_input_timeout(self):
        folder = self.root/"test"
        original = policy.SETTINGS["timeout"]["stall"]
        def check(*args,**kwargs):
            self.assertGreater(policy.SETTINGS["timeout"]["stall"],100000/90)
            raise TimeoutError()
        with patch.object(lighthouse,"verify",return_value={}), patch.object(lighthouse,"isolate"), \
             patch.object(lighthouse.client,"isolated",side_effect=check):
            self.assertRaises(TimeoutError,lighthouse.develop,folder,{})
        self.assertEqual(policy.SETTINGS["timeout"]["stall"],original)

    def test_context_guard(self):
        request = {"model":"nano-local"}
        with patch.object(lighthouse.client,"fetch",return_value={"input_tokens":100001}):
            self.assertRaises(ValueError,lighthouse.bound_request,request,200000)
        with patch.object(lighthouse.client,"fetch",return_value={"input_tokens":33658}):
            self.assertEqual(lighthouse.bound_request(request,200000),33658)
            self.assertEqual(request["max_output_tokens"],66342)

    def test_empty_codex_home(self):
        folder = self.root/"trial"
        with patch.object(lighthouse,"ST",self.root), patch.object(lighthouse.subprocess,"run"):
            for name in ("REQUIREMENTS.md","index.html"):
                (self.root/name).write_text("fixture")
            lighthouse.isolate(folder)
        self.assertTrue((folder/"home/codex").is_dir())
        self.assertFalse(list((folder/"home/codex").iterdir()))
        self.assertFalse((folder/"work/index.js").exists())

    def test_report(self):
        summary = dict(stages={},commit="test",id="test",start=0,end=1,complete=False,decision="FAIL",path="test")
        self.assertIn("Nano",reporting.render(summary))
        agent = dict(requests=[dict(input=10,cached=0,generated=20,e2e=2)],limit="200000",partial_st=32)
        self.assertIn("32/32（参考）",reporting.render(dict(summary,agent=agent)))
        self.assertRaises(ValueError,reporting.render,dict(summary,path="Bearer secret"))

    def test_alignment(self):
        source = dict(id="test",sha256="hash",start=0,end=10,commands=[],tool_s=0,
                      rows=[dict(index=0,end=4,input=10,cached=0,generated=2,reasoning=0,unknown=2,phase="test")])
        timing = [dict(task="0",end=4,decode_tokens=2,prefill_tokens=10,prefill=1,decode=1)]
        record = history.aggregate(source,timing)
        self.assertEqual(record["summary"]["decode_tps"],2)
        self.assertEqual(history.window(record,1,5)["summary"]["generated"],2)
        self.assertRaises(ValueError,history.window,record,5,9)
        timing[0]["end"] = 10.007
        source["rows"][0]["end"] = 10
        result = history.aggregate(source,timing)
        self.assertEqual(history.window(result,0,10)["summary"]["requests"],1)
        timing[0]["end"] = source["rows"][0]["end"] = 4
        for field,value in (("end",10),("decode_tokens",3),("prefill_tokens",11),("decode",0)):
            invalid = copy.deepcopy(timing)
            invalid[0][field] = value
            self.assertRaises(ValueError,history.aggregate,source,invalid)
        self.assertRaises(ValueError,history.aggregate,source,timing+timing)
        self.assertRaises(ValueError,history.aggregate,source,[])
