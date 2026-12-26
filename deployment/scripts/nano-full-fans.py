#!/usr/bin/python3 -I
"""Hold the Linux Nano host's controllable fans at full speed until stdin closes."""
import ctypes as ct
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys


class Nvidia:
    def __init__(self):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.call("nvmlInit_v2")
        self.devices = []
        for index in range(self.value("nvmlDeviceGetCount_v2")):
            handle = ct.c_void_p()
            self.call("nvmlDeviceGetHandleByIndex_v2", index, ct.byref(handle))
            self.devices.append(handle)

    def call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result:
            error = self.lib.nvmlErrorString
            error.restype = ct.c_char_p
            raise RuntimeError(f"{name}: {error(result).decode()}")

    def value(self, name, *args):
        out = ct.c_uint()
        self.call(name, *args, ct.byref(out))
        return out.value


def inventory(gpu):
    fans = []
    for index, device in enumerate(gpu.devices):
        for fan in range(gpu.value("nvmlDeviceGetNumFans", device)):
            policy = gpu.value("nvmlDeviceGetFanControlPolicy_v2", device, fan)
            if policy not in (0, 1):
                raise RuntimeError(f"GPU {index} fan {fan}: unknown policy {policy}")
            speed = gpu.value("nvmlDeviceGetTargetFanSpeed", device, fan)
            fans.append(dict(gpu=index, fan=fan, mode=policy, speed=speed))
    for path in sorted(Path("/sys/class/hwmon").glob("hwmon*/pwm[0-9]*")):
        if not re.fullmatch(r"pwm\d+", path.name):
            continue
        mode = Path(str(path) + "_enable")
        if not mode.exists():
            print(f"{path}: 制御モードを確認できないため対象外", file=sys.stderr)
            continue
        fans.append(dict(pwm=str(path.resolve()), mode=int(mode.read_text()), speed=int(path.read_text())))
    return fans


def set_fan(gpu, item, full):
    mode, speed = item["mode"], item["speed"]
    if "gpu" in item:
        device, fan = gpu.devices[item["gpu"]], item["fan"]
        if not full and mode == 0:
            gpu.call("nvmlDeviceSetDefaultFanSpeed_v2", device, fan)
        else:
            target = 100 if full else speed
            gpu.call("nvmlDeviceSetFanSpeed_v2", device, fan, target)
            if gpu.value("nvmlDeviceGetTargetFanSpeed", device, fan) != target:
                raise RuntimeError(f"GPU fan {fan}: target readback mismatch")
    else:
        pwm = Path(item["pwm"])
        control = Path(str(pwm) + "_enable")
        if full:
            control.write_text("1")
            pwm.write_text("255")
            if int(pwm.read_text()) != 255 or int(control.read_text()) != 1:
                raise RuntimeError(f"{pwm}: target readback mismatch")
        else:
            if mode == 1:
                pwm.write_text(str(speed))
            control.write_text(str(mode))


def restore(gpu, state):
    failures = []
    for fan in reversed(json.loads(state.read_text())):
        try:
            set_fan(gpu, fan, False)
        except (OSError, RuntimeError) as error:
            failures.append(str(error))
    if failures:
        raise RuntimeError("ファン設定の復元失敗: " + ", ".join(failures))
    state.unlink()


def exclusive_if_idle(lease):
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def hold(gpu):
    if os.geteuid() != 0:
        raise RuntimeError("ファン制御にはLinux側の管理者権限が必要です")
    os.umask(0o077)
    runtime = Path("/run/nano-full-fans")
    runtime.mkdir(mode=0o700, exist_ok=True)
    state = runtime / "previous.json"
    # Serialize transitions; shared locks are released by the kernel on process exit.
    with (runtime / "mutex").open("a") as mutex, (runtime / "sessions").open("a") as lease:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        if exclusive_if_idle(lease):
            if state.exists():
                restore(gpu, state)
            fans = inventory(gpu)
            if not fans:
                raise RuntimeError("制御可能なファンが見つかりません")
            pending = []
            try:
                for fan in fans:
                    pending.append(fan)
                    tmp = state.with_suffix(".tmp")
                    tmp.write_text(json.dumps(pending))
                    tmp.replace(state)
                    set_fan(gpu, fan, True)
            except BaseException:
                if state.exists():
                    restore(gpu, state)
                raise
        else:
            fans = json.loads(state.read_text())
        fcntl.flock(lease, fcntl.LOCK_SH)
        fcntl.flock(mutex, fcntl.LOCK_UN)
        try:
            n_gpu = sum("gpu" in fan for fan in fans)
            print(f"100%設定済み: GPUファン {n_gpu}基、Linux公開PWM {len(fans)-n_gpu}系統", file=sys.stderr)
            if len(fans) == n_gpu:
                print("ケース・CPUファンのPWM制御端子はLinuxに公開されていません。", file=sys.stderr)
            print("READY", flush=True)
            while sys.stdin.buffer.read(1):
                pass
        finally:
            fcntl.flock(mutex, fcntl.LOCK_EX)
            fcntl.flock(lease, fcntl.LOCK_UN)
            if exclusive_if_idle(lease):
                restore(gpu, state)


if __name__ == "__main__":
    try:
        gpu = Nvidia()
        if sys.argv[1:] == ["--probe"]:
            print(json.dumps(inventory(gpu)))
        elif sys.argv[1:]:
            sys.exit("usage: nano-full-fans [--probe]")
        else:
            def terminate(signum, frame):
                raise SystemExit(128 + signum)
            for sig in (signal.SIGHUP, signal.SIGTERM):
                signal.signal(sig, terminate)
            hold(gpu)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"nano-full-fans: {error}")
