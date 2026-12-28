"""Export aggregates only, never raw prompts, weights, logits, traces or process logs."""

from pathlib import Path
import hashlib, json, statistics
from mtp_summary import collect, tf_detail

here = Path(__file__).resolve().parent
w = Path.home() / "project/llm/nano-mac-rpc/mtp-fs-test"
report = collect(w, here)
old = json.loads((here / "SHORTCUT-CD.json").read_text())
report["fs"]["mixed"] = {
    k: old["speed"]["mixed8192D"][k][0] for k in ("prefill", "decode", "ttft", "e2e", "k")
}
report["config"] = dict(
    source="d6db43f68694bea70c3eb0ca6f83e305a7a41972",
    profile="FS",
    ctx=534528,
    slots=1,
    cache_mib=5120,
    batch=256,
    ubatch=32,
    threads=8,
    kv="q8_0",
    cpu_share=0.5,
    placement="split",
    seed=42,
    temperature=0,
    draft_sha256="62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e",
    target_ids_sha256=hashlib.sha256((w / "reference.ids").read_bytes()).hexdigest(),
)
report["medians"] = {}
report["matched"] = {}
report["functions"] = {}
for d in (1, 2):
    rows = [r for r in report["runs"] if r["n"] == 8192 and r["kind"] == "fixed" and r["depth"] == d]
    assert len(rows) == 3 and all(not r["stopped"] for r in rows)
    med = {
        k: statistics.median(r[k] for r in rows)
        for k in (
            "prefill",
            "decode",
            "ttft",
            "e2e",
            "rate",
            "mean",
            "cycle_ms_including_tail",
            "model_tps",
        )
    }
    med["ms_per_token"] = 1000 / med["decode"]
    med["save_ms_per_cycle"] = {
        str(n): med["cycle_ms_including_tail"] - 1000 * med["mean"] / n for n in (50, 60)
    }
    report["medians"][d] = med
    report["matched"][d] = tf_detail(w, d, "tf0")
    file = w / f"functions{d}.json"
    if d == 1 and not file.exists():
        file = w / "functions.json"
    report["functions"][d] = json.loads(file.read_text())
    kernel = json.loads((w / f"kernels{d}.json").read_text())
    report[f"diagnostic{d}"] = kernel.pop("cycle")
    report[f"profile{d}"] = kernel
report["notes"] = [
    "quality compares against a different warm-up history, tf0 is FS repeated with the candidate history. matched uses tf0.",
    "PP and TG rates in tokens/s, ttft and e2e in seconds, kernel and cycle times in ms.",
    "L1 depth 2 missed the 128 boundary, aggregate rules out two consecutive slow intervals.",
    "diagnostic1 and 3 use 512 inputs, diagnostic2 uses 8192. Diagnostic timers add synchronization.",
    "Counters cover 95 confirmed decode tokens. CUPTI capture spans samples 16 to 48. GPU times overlap.",
]
print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
