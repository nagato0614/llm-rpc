import ctypes as ct
import json
import time
from pathlib import Path


def sample(p, out):
    nv = ct.CDLL("libnvidia-ml.so.1")
    dev = ct.c_void_p()
    if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(dev)):
        return
    rates = (ct.c_uint * 2)()
    kb = ct.c_uint()
    prev = None
    while p.poll() is None:
        cpu = list(
            map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9])
        )
        m = {
            l.split(":")[0]: int(l.split()[1]) / 1024
            for l in Path("/proc/meminfo").read_text().splitlines()
            if l.startswith(("MemAvailable", "SwapFree"))
        }
        if prev and sum(cpu) > sum(prev):
            m["cpu"] = 100 * (1 - (cpu[3] - prev[3]) / (sum(cpu) - sum(prev)))
        prev = cpu
        if not nv.nvmlDeviceGetUtilizationRates(dev, ct.byref(rates)):
            m["gpu"] = rates[0]
        for i, k in enumerate(("tx_kibs", "rx_kibs")):
            if not nv.nvmlDeviceGetPcieThroughput(dev, i, ct.byref(kb)):
                m[k] = kb.value
        with out.open("a") as f:
            print(json.dumps(dict(ts=time.time(), **m)), file=f)
        time.sleep(2)
