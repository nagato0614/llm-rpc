"""Aggregate CUPTI activity without treating concurrently executing kernels as serial."""

from collections import Counter, defaultdict
from mtp_summary import groups, cycles
import json, sys
from pathlib import Path


def union(intervals):
    end, total = 0, 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total / 1e6


def category(name):
    for substring, key in [
        ("cache_fill", "fill"),
        ("cache_assign", "assign"),
        ("cache_book", "book"),
        ("mul_mat_vec_q_moeIL9ggml_type39E", "MMVQ-MXFP4"),
        ("mul_mat_vec_qIL9ggml_type8E", "MMVQ-Q8"),
        ("mul_mat_vec_qIL9ggml_type11E", "MMVQ-Q3K"),
        ("mul_mat_vec_q", "MMVQ-other"),
        ("mmq_few", "MMQ-FEW"),
        ("mul_mat_q", "MMQ"),
        ("gated_delta_net", "GDP"),
        ("flash_attn", "Attention"),
        ("indexer", "Indexer"),
        ("quantize_q8", "quantize_q8"),
        ("host_call", "host_call"),
        ("host_add", "host_add"),
    ]:
        if substring in name:
            return key
    return "other"


def aggregate(log, trace):
    kernels = []
    cpu = []
    graph_ids = Counter()
    for line in trace.open():
        if line.startswith("K "):
            _, a, b, cid, graph, name = line.split()
            graph_ids[graph] += 1
            kernels.append((int(a), int(b), cid, name))
        if line.startswith("S ") and " CPU " in line:
            _, a, b, *_ = line.split()
            cpu.append((int(a), int(b)))
    totals = Counter()
    calls = Counter()
    raw = Counter()
    ids = defaultdict(list)
    for a, b, cid, name in kernels:
        key = category(name)
        totals[key] += (b - a) / 1e6
        raw[name] += (b - a) / 1e6
        calls[key] += 1
        if key == "MMVQ-Q8":
            ids[cid].append((a, b))
    gpu = [(a, b) for a, b, _, _ in kernels]
    g = groups(log)[0]
    q8 = sorted(x for seq in ids.values() for x in seq)
    outputs = []
    for key, t, ns, step, sync in g:
        if key == "verify":
            batch = [(a, b) for a, b in q8 if t <= a < t + ns]
            if batch:
                outputs.append(batch[-1])
    parts = [
        list(map(int, line.split()[1:]))
        for line in log.read_text().splitlines()
        if line.startswith("MTP_COUNT ")
    ]
    k, h, f, c, b = [r - l for l, r in zip(*parts)]
    selected = sum(280 * (1 + d) for key, t, ns, d, a in g if key == "accept")
    # No unbatched tail in the captured requests unless accounted below.
    selected += 280 * (k - sum(1 + a for key, t, ns, d, a in g if key == "accept"))
    assert 0 < h + f + c <= selected and outputs
    return dict(
        cycle=cycles(g),
        kernel_ms=totals,
        graph_ids=graph_ids,
        counts=calls,
        top_kernels_ms=dict(raw.most_common(24)),
        window_cycles=len(outputs),
        output_q8_estimate_ms=union(outputs),
        q8_correlations=len(ids),
        cpu_split_ms=union(cpu),
        gpu_busy_ms=union(gpu),
        overlap_ms=union(cpu) + union(gpu) - union(cpu + gpu),
        elapsed_ms=(max(b for a, b in gpu + cpu) - min(a for a, b in gpu + cpu)) / 1e6,
        counters=dict(
            confirmed=k,
            hits=h,
            fills=f,
            cpu=c,
            selected=selected,
            hit=h / (h + f + c),
            duplicate=1 - (h + f + c) / selected,
            expert_mib_token=b / 2**20 / k,
        ),
    )


if __name__ == "__main__":
    print(json.dumps(aggregate(*map(Path, sys.argv[1:])), indent=2))
