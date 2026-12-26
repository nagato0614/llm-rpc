#!/usr/bin/env python3
"""Repeat an actual Nano Codex edit/test task; verify tests were not modified."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
SOURCE='def clamp(value, low, high):\n    return min(low, max(value, high))\n'
TEST='''import unittest
from clamp import clamp
class ClampTests(unittest.TestCase):
    def test_inside(self): self.assertEqual(clamp(4, 0, 10), 4)
    def test_below(self): self.assertEqual(clamp(-3, 0, 10), 0)
    def test_above(self): self.assertEqual(clamp(23, 0, 10), 10)
    def test_equal(self): self.assertEqual(clamp(4, 2, 2), 2)
    def test_negative(self): self.assertEqual(clamp(-8, -10, -2), -8)
    def test_reversed(self):
        with self.assertRaises(ValueError): clamp(4, 10, 0)
if __name__ == '__main__': unittest.main()
'''
PROMPT='Fix clamp.py. clamp(value, low, high) must bound value inclusively and raise ValueError if low > high. Inspect files, change only clamp.py, run python3 -m unittest -v, and report the result. Do not change tests or use networking or other agents.'
parser=argparse.ArgumentParser();parser.add_argument('condition');parser.add_argument('--runs',type=int,default=3);args=parser.parse_args()
stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
log=ROOT/'logs'/('codex-edit-'+args.condition+'-'+stamp);log.mkdir()
rows=[]
for i in range(args.runs):
    work=ROOT/'agent-tests'/('%s-%s-%d'%(args.condition,stamp,i+1));work.mkdir(parents=True)
    (work/'clamp.py').write_text(SOURCE);(work/'test_clamp.py').write_text(TEST)
    command=[sys.executable,str(ROOT/'scripts/codex-nano.py'),'exec','--strict-config','--no-subagents','--no-read-memories',
      '--skip-git-repo-check','--color','never','--json','-C',str(work),'-o',str(log/('final-%d.txt'%(i+1))),PROMPT]
    started=time.perf_counter();timed_out=False
    with (log/('events-%d.jsonl'%(i+1))).open('w') as out,(log/('stderr-%d.txt'%(i+1))).open('w') as err:
        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
        try:code=proc.wait(timeout=900)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(proc.pid,signal.SIGTERM);code=proc.wait(timeout=20)
    elapsed=time.perf_counter()-started
    result=subprocess.run([sys.executable,'-m','unittest','-v'],cwd=work,capture_output=True,text=True)
    (log/('verification-%d.txt'%(i+1))).write_text(result.stdout+result.stderr)
    unchanged=(work/'test_clamp.py').read_text()==TEST
    usage=None
    for line in (log/('events-%d.jsonl'%(i+1))).read_text().splitlines():
        try:event=json.loads(line)
        except ValueError:continue
        if event.get('type')=='turn.completed':usage=event.get('usage')
    row={'condition':args.condition,'run':i+1,'elapsed_s':elapsed,'codex_exit':code,'timeout':timed_out,
      'verification_exit':result.returncode,'tests_unchanged':unchanged,'usage':usage,
      'success':code==0 and result.returncode==0 and unchanged,'workspace':str(work)}
    rows.append(row);(log/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(row),flush=True)
print('CODEX_RESULTS',log,flush=True)
