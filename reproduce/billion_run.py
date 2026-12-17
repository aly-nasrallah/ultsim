"""One Pauli string through a random circuit generated on the fly: no circuit is stored.

    python reproduce/billion_run.py --qubits 1e9 --gates 2e12 --chunk 1e10 --seed 1 --out reproduce/results/billion.json

The circuit is the one of Circuit.random_stream (three splitmix64 draws per gate); the
memory is the string itself (one byte per qubit): 1 GB at 10^9 qubits, 100 GB at 10^11.  The rate is reported after every
chunk and the JSON rewritten, so a run that is killed still leaves its timings.  stim
cannot run this circuit without storing it (24 TB at 2e12 gates); the comparison at
sizes where the circuit fits is the `pauli` task of benchmark_ultsim.py.
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ultsim.py: one folder up
import ultsim as ult  # noqa: E402

BIG = 4 * 10**9        # strings longer than this are filled in chunks (the 10^9 run keeps its one-call string)
CHUNK = 10**9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", default="1e9")
    ap.add_argument("--gates", default="2e12")
    ap.add_argument("--chunk", default="1e10", help="gates per kernel call (one progress line each)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results_billion.json")
    args = ap.parse_args()
    n, t, chunk = int(float(args.qubits)), int(float(args.gates)), int(float(args.chunk))
    gate_set = ("h", "s", "sdg", "x", "y", "z", "cx")
    print(f"ultsim {ult.BACKEND}, extension {ult._EXT is not None}  |  {platform.processor() or platform.machine()}", flush=True)
    print(f"n = {n:,} qubits, t = {t:,} gates, chunks of {chunk:,}", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    codes = string_buffer(n)                                      # the string: one byte per qubit
    if n <= BIG:
        codes[:] = rng.integers(0, 4, n, dtype=np.uint8)
    else:                                                         # no second n-byte array in memory
        for start in range(0, n, CHUNK):
            k = min(CHUNK, n - start)
            codes[start:start + k] = rng.integers(0, 4, k, dtype=np.uint8)
    weight0 = int(np.count_nonzero(codes))
    ops = np.array([ult._gate_opcode(g) for g in gate_set], np.int32)
    state = np.array([args.seed], np.uint64)
    phase, done, log = 0, 0, []
    print(f"string built in {time.perf_counter() - t0:.1f} s (weight {weight0:,})", flush=True)
    t_run = time.perf_counter()
    while done < t:
        k = min(chunk, t - done)
        t1 = time.perf_counter()
        phase = int(ult._LIB.ult_propagate_stream(ult._ptr(codes), phase, n, k, ult._ptr(ops), len(ops),
                                                  ult._ptr(state), ult._ptr(ult._TABLES_C)))
        if phase < 0:
            raise RuntimeError("kernel refused the gate set")
        dt = time.perf_counter() - t1
        done += k
        entry = {"gates_done": done, "chunk_seconds": dt, "ns_per_gate": dt / k * 1e9,
                 "elapsed_seconds": time.perf_counter() - t_run}
        log.append(entry)
        print(f"  {done:>16,} gates  {entry['ns_per_gate']:6.2f} ns/gate  elapsed {entry['elapsed_seconds'] / 3600:7.3f} h",
              flush=True)
        write(args, n, t, phase, log, codes if done == t else None, weight0)
    total = time.perf_counter() - t_run
    print(f"done: {t:,} gates in {total:.0f} s ({total / t * 1e9:.2f} ns/gate), final weight "
          f"{int(np.count_nonzero(codes)):,}, phase i^{phase}", flush=True)


def string_buffer(n):
    """n bytes in a page-aligned mapping, backed by huge pages where the kernel offers them:
    at 10^9 qubits every gate touches a random byte of a 1 GB string, and 2 MB pages keep
    the address translation out of the way of the prefetches."""
    import mmap
    mm = mmap.mmap(-1, n)
    if hasattr(mm, "madvise") and hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            mm.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            pass
    return np.frombuffer(mm, np.uint8)


def write(args, n, t, phase, log, codes, weight0):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e6 if platform.system() == "Linux" else rss / 1e9
    out = {"qubits": n, "gates": t, "seed": args.seed, "phase": phase, "initial_weight": weight0,
           "threads": ult.get_threads(), "max_rss_gb": rss_gb, "progress": log}
    if codes is not None:
        out["final_weight"] = int(np.count_nonzero(codes))
        out["total_seconds"] = log[-1]["elapsed_seconds"]
        out["ns_per_gate"] = out["total_seconds"] / t * 1e9
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
