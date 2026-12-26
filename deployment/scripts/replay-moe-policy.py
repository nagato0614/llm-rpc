#!/usr/bin/env python3
"""Compare cache admission on the same Nano MCT1 routing trace. All counts are estimates."""
import argparse
import collections
import json
import itertools
import math
from pathlib import Path
import runpy


# Use the allocation, eviction, carry and zero-slot rules of the checked-out fork.
def simulate(tuner, trace, mib, share, half_life, threshold, split, skip, offload, stop=math.inf, protect=0.0):
    n_layer, used, groups, records = trace
    if len(groups) != 1:
        raise ValueError("Expected a single Linux Nano cache group")
    group = groups[0]
    zero = min(used, 64) if share else 0
    slots = tuner['n_slots_of'](group, mib, zero, used)
    scratch = used if threshold > 0 else 0
    if slots - scratch < min(used * tuner['MAX_BATCH'], group.n_expert):
        raise ValueError("Insufficient cache slots for this trace")

    # Phase 0 is a multi-token prefill. MCT1 cannot disambiguate single-token prefills.
    def history_score(phase, il, key):
        value, last = histories[phase].get(key, (0.0, 0))
        return value * 2.0 ** (-(clocks[phase][il] - last) / half_life)

    class Cache(tuner['ClassLRU']):
        CRF_HALF_LIFE = half_life

        def is_selected(self, il, key):
            return key in protected or super().is_selected(il, key)

        def use(self, il, key):
            if protect and current_phase and not split:
                histories[1][key] = history_score(1, il, key) + 1, clocks[1][il]
            if not split:
                return super().use(il, key)
            # Each history ages only when its phase runs. Keep one set of resident slots.
            value = history_score(current_phase, il, key) + 1
            histories[current_phase][key] = value, clocks[current_phase][il]
            self.crf[key] = max(1.0, self.decayed_crf(il, key))
            self.last_use[key] = self.clock[il]

        def decayed_crf(self, il, key):
            if not split:
                return super().decayed_crf(il, key)
            return history_score(1, il, key) + 0.25 * history_score(0, il, key)

    histories = [{}, {}]
    clocks = [[0] * n_layer for _ in range(2)]
    cache = Cache(group.layers, group.n_expert, slots - scratch)
    protected = set()
    last_phase = None
    peak_protected = 0
    carry = [0] * n_layer
    share_q = math.floor(tuner['f32'](share) * 65536 + 0.5)
    layers = collections.defaultdict(collections.Counter)
    for il, count, ids in records:
        if count != used or count <= 0:
            raise ValueError('Unexpected selected expert count')
        nt = len(ids) // count
        if len(ids) != nt * count or not 0 < nt <= tuner['MAX_BATCH']:
            raise ValueError("Unsupported routing record")
        if il not in cache.clock or any(e < 0 or e >= group.n_expert for e in ids):
            raise ValueError("Invalid layer or expert")
        # Count completed one-token steps in the requested suffix; advance state for all records.
        measure = skip <= cache.clock[il] < stop and nt == 1
        current_phase = int(nt == 1)
        if protect and current_phase != last_phase:
            protected.clear()
            if not current_phase:
                # Reserve enough unprotected slots for every expert a prefill layer can select.
                limit = min(int(cache.n_slots * protect), cache.n_slots - min(used * tuner['MAX_BATCH'], group.n_expert))
                ranked = sorted((history_score(1, k // group.n_expert, k), k)
                                for k in cache.key_of if k in histories[1])
                if limit > 0:
                    protected.update(k for _, k in ranked[-limit:])
                peak_protected = max(peak_protected, len(protected))
            last_phase = current_phase
        temp_used = 0

        def place(layer, expert, victim):
            nonlocal temp_used
            old = cache.key_of[victim]
            if old >= 0 and temp_used < scratch:
                old_layer = old // group.n_expert
                incoming = cache.crf[layer * group.n_expert + expert]
                if incoming < threshold * cache.decayed_crf(old_layer, old):
                    temp_used += 1
                    return None
            return victim

        def cpu(misses):
            if nt >= offload or cache.n_filled != cache.n_slots:
                return 0
            value = misses * share_q + carry[il]
            carry[il] = value & 65535
            return value >> 16

        before = cache.n_filled
        fills, host = cache.plan(il, ids, count, zero, cpu, place if scratch else None)
        clocks[current_phase][il] += nt
        if measure:
            layers[il].update(steps=1, hits=len(set(ids)) - fills - host,
                              fills=fills, cpu=host, temporary=temp_used,
                              replacements=fills - temp_used - (cache.n_filled - before))
    if set(layers) != set(group.layers) or len({v['steps'] for v in layers.values()}) != 1:
        raise ValueError("Missing or unequal decode sample counts across layers")
    steps = next(iter(layers.values()))['steps']
    total = sum(layers.values(), collections.Counter())
    if total['hits'] + total['fills'] + total['cpu'] != used * len(layers) * steps:
        raise ValueError("Incomplete decode routing")
    for il in group.layers:
        layers[il]['resident_end'] = sum(s < cache.n_slots for s in cache.slot_map[il])
    return dict(mib=mib, share=share, half_life=half_life, admission=threshold, split=split,
                slots=slots, scratch=scratch, protect=protect, peak_protected=peak_protected, steps=steps,
                bytes_per_token=total['fills'] * group.expert_bytes / steps,
                cpu_per_token=total['cpu']/steps, layers=layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tuner', type=Path)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--skip', required=True, type=int, help='number of warm-up tokens per layer')
    parser.add_argument('--stop', type=int, help='exclusive end of the measured token interval per layer')
    parser.add_argument('--mib', nargs='+', type=int, default=[5120, 6144, 6656])
    parser.add_argument('--share', nargs='+', type=float, default=[0.5])
    parser.add_argument('--half-life', nargs='+', type=float, default=[128])
    parser.add_argument('--admission', nargs='+', type=float, default=[0, 1])
    parser.add_argument('--split', action='store_true', help='compare combined and phase-specific histories')
    parser.add_argument('--protect', type=float, default=0.0,
                        help='fraction of slots reserved for previous decode hits during prefill')
    parser.add_argument('--offload', type=int, default=32, help='CUDA batch threshold for disabling CPU share')
    args = parser.parse_args()
    if (not 0 <= args.protect <= 1 or args.skip < 0 or (args.stop is not None and args.stop <= args.skip) or min(args.mib) <= 0 or args.offload < 1 or
        any(not 0 <= v <= 1 for v in args.share) or
        any(not math.isfinite(v) or v <= 0 for v in args.half_life) or
        any(not math.isfinite(v) or v < 0 for v in args.admission)):
        parser.error('Invalid replay parameters')
    tuner = runpy.run_path(str(args.tuner))
    trace = tuner['read_trace'](args.trace)
    phases = [False, True] if args.split else [False]
    for params in itertools.product(args.mib, args.share, args.half_life, args.admission, phases):
        result = simulate(tuner, trace, *params, args.skip, args.offload, args.stop or math.inf, args.protect)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
