"""Reuse the C/D CUPTI callbacks for a bounded, decode-only capture."""

from pathlib import Path
import subprocess
from fiddler_build import HERE, ROOT, SRC

w = ROOT / "mtp-fs-test"
text = (HERE / "cd_trace.cpp").read_text()
head = text[: text.index('extern "C" int32_t llama_process')]
head = head.replace('#include "timed.inc"', '#include "mtp_hook.cpp"').replace("%.85s", "%.220s")
head = head.replace("k->streamId,k->name", "k->graphId,k->name")
body = text[text.index("        fp=fopen") : text.index("    return run(ctx,type,batch);")]
tail = text[text.index("static void finish_trace() {") :]
src = head + """
static void start_trace() {
    const auto & path=dir;
    if (!state) {
""" + body + "}\n" + tail.replace("lookup<", "next<")
src = src.replace(
    "static void finish_trace();", "static void start_trace();\nstatic void finish_trace();"
)
hook = "#define MTP_CAPTURE\n" + (HERE / "mtp_hook.cpp").read_text()
(w / "capture.cpp").write_text(src.replace('#include "mtp_hook.cpp"', hook))
subprocess.run(
    [
        "g++",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-O2",
        *["-I" + str(SRC / i) for i in ["include", "common", "ggml/include"]],
        "-I/usr/local/cuda/include",
        w / "capture.cpp",
        "-ldl",
        "-o",
        w / "capture.so",
        "-L/usr/local/cuda/lib64",
        "-Wl,-rpath,/usr/local/cuda/lib64",
        "-lcupti",
    ],
    check=True,
)
