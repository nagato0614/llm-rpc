"""Offline acceptance tests with a machine-readable result per case."""
import io
from contextlib import redirect_stdout
import json
import time
import sys
import inspect
import ast
import textwrap
import unittest
from pathlib import Path


class Results(unittest.TestResult):
    def startTest(self,test):
        super().startTest(test)
        self.started = time.monotonic()

    def record(self,test,actual,reason=""):
        method = getattr(test,test._testMethodName,None)
        source = inspect.getsource(method) if method else ""
        tree = ast.parse(textwrap.dedent(source))
        checks = [ast.unparse(node) for node in ast.walk(tree)
                  if isinstance(node,ast.Call) and getattr(node.func,"attr","").startswith("assert")]
        inputs = [ast.unparse(node) for node in ast.walk(tree)
                  if isinstance(node,ast.Assign)]
        inputs.extend(ast.unparse(node.iter) for node in ast.walk(tree) if isinstance(node,ast.For))
        print(json.dumps(dict(id=test.id(),description=test.shortDescription() or test._testMethodName,
                              input=inputs,expected=checks,actual=actual,
                              status="PASS" if actual=="ok" else "FAIL",reason=reason,
                              seconds=round(time.monotonic()-self.started,6)),ensure_ascii=False),file=self.output,flush=True)

    def addSuccess(self,test):
        super().addSuccess(test)
        self.record(test,"ok")

    def addError(self,test,err):
        super().addError(test,err)
        self.record(test,"error",self.errors[-1][1])

    def addFailure(self,test,err):
        super().addFailure(test,err)
        self.record(test,"failure",self.failures[-1][1])

    def addSkip(self,test,reason):
        super().addSkip(test,reason)
        self.record(test,"skipped",reason)


def run():
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).parent))
    result = Results()
    result.output = sys.stdout
    with redirect_stdout(io.StringIO()):
        suite.run(result)
    return int(not result.wasSuccessful() or bool(result.skipped) or not result.testsRun)
