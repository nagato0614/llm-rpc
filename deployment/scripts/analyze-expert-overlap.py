#!/usr/bin/env python3
"""Compare actual Metal command intervals with CUDA kernels, retaining clock-offset uncertainty."""
import argparse
import json
from pathlib import Path
import re
import sqlite3


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def guaranteed_overlap(a, b, c, d, bound):
    return min(overlap(a, b, c - bound, d - bound), overlap(a, b, c + bound, d + bound))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--clock', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    calibrations = [json.loads(path.read_text()) for path in args.clock]
    if any(value.get('clock') != 'CLOCK_MONOTONIC' for value in calibrations):
        raise RuntimeError('Clock probes must use CLOCK_MONOTONIC on both hosts')
    bounds = []
    for value in calibrations:
        lo = max(sample['offset_min_ns'] for sample in value['samples'])
        hi = min(sample['offset_max_ns'] for sample in value['samples'])
        if lo > hi:
            raise RuntimeError('Clock samples disagree within a probe')
        bounds.append((lo, hi))
    lower = min(lo for lo, hi in bounds)
    upper = max(hi for lo, hi in bounds)
    offset = (lower + upper)/2
    uncertainty = (upper - lower)/2/1000
    db = sqlite3.connect(args.profile.resolve().as_uri() + '?mode=ro', uri=True)
    origin = db.execute('SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    kernels = [((start + origin + offset)/1000, (end + origin + offset)/1000)
               for start, end in db.execute('SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL')]
    text = args.log.read_text(errors='replace')
    launches = re.findall(r'nano_expert_parallel: request=(\d+) layer=3 launch_us=(\d+) counts=(\d+)/(\d+)/(\d+)(?: tokens=(\d+))?', text)
    joins = {int(i): int(end) for i, end in re.findall(r'nano_expert_parallel: request=(\d+) join_us=(\d+)', text)}
    remote = {int(i): (int(begin), int(end)) for i, begin, end in re.findall(
        r'nano_expert_parallel: request=(\d+) bank=RPC0\[127\.0\.0\.1:50052\] begin_us=(\d+) end_us=(\d+)', text)}
    metal = [(name, float(begin), float(end), float(error)) for name, begin, end, error in re.findall(
        r'metal_gpu_trace: tensor=(\S+) start_us=([\d.]+) end_us=([\d.]+) clock_error_us=([\d.]+)', text)]
    rows = []
    for request, begin, mac_count, cuda_count, cpu_count, tokens in launches:
        request, begin = int(request), int(begin)
        if request not in joins or request not in remote:
            continue
        end = joins[request]
        gpu_begin, gpu_end = remote[request]
        local = [(name, a, b, e) for name, a, b, e in metal if begin <= a and b <= end]
        cuda = [(a, b) for a, b in kernels if gpu_begin - uncertainty <= a and b <= gpu_end + uncertainty]
        if not cuda:
            raise RuntimeError(f'No CUDA kernels inside request {request}: inspect profile clock mapping')
        central, robust, expert_robust = 0.0, 0.0, 0.0
        for name, a, b, error in local:
            bound = uncertainty + error
            for c, d in cuda:
                central = max(central, overlap(a, b, c, d))
                guaranteed = guaranteed_overlap(a, b, c, d, bound)
                robust = max(robust, guaranteed)
                if name == 'nano_expert_result':
                    expert_robust = max(expert_robust, guaranteed)
        rows.append({'request': request, 'tokens': int(tokens or 1),
                     'counts': list(map(int, [mac_count, cuda_count, cpu_count])),
                     'metal_commands': len(local), 'cuda_kernels': len(cuda),
                     'central_overlap_us': central, 'guaranteed_overlap_us': robust,
                     'guaranteed_expert_overlap_us': expert_robust})
    if not rows:
        raise RuntimeError('No matching fixed-expert requests in the profile and log')
    result = {'clock': 'CLOCK_MONOTONIC',
              'clock_model': 'offset remains within the pre/post probe envelope; no host sleep or clock jumps', 'mac_minus_linux_ns': offset,
              'clock_uncertainty_us': uncertainty, 'profile_system_clock_ns': origin,
              'source_log': str(args.log), 'source_profile': str(args.profile),
              'clock_probes': [str(path) for path in args.clock], 'rows': rows,
              'requests_with_guaranteed_overlap': sum(row['guaranteed_overlap_us'] > 0 for row in rows),
              'requests_with_guaranteed_expert_overlap': sum(row['guaranteed_expert_overlap_us'] > 0 for row in rows)}
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ['rows', 'clock_probes']}, indent=2))


if __name__ == '__main__':
    main()
