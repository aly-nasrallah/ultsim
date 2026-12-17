"""Every qubit measured after a random circuit (20 gates per qubit by default): one concrete shot, timed per phase.

    python reproduce/million_run.py --qubits 1e6 --gates 2e7 --chunk 1e4 --seed 1 --out reproduce/results/million.json [--stim-gates]

The configuration is n^2/2 bytes (500 GB at 1e6).  The gate pass is timed on its own,
then the measurements run in chunks with a progress line and a rewrite of the JSON after
each, so a run that is killed still leaves the timing of what it did.  --stim-gates runs
stim's TableauSimulator on the same gates afterwards (its measurements would take months).
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np

from memory import make_free

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ultsim.py: one folder up
import ultsim as ult  # noqa: E402

GATES = ("h", "s", "sdg", "x", "y", "z", "cx")


def rss_gb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if platform.system() == "Linux" else rss / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", default="1e6")
    ap.add_argument("--gates", default="2e7")
    ap.add_argument("--chunk", default="1e4", help="measurements per kernel call (one progress line each)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results_million.json")
    ap.add_argument("--stim-gates", action="store_true", help="afterwards, time stim on the gates alone")
    args = ap.parse_args()
    n, t, chunk = int(float(args.qubits)), int(float(args.gates)), int(float(args.chunk))
    res = {"qubits": n, "gates": t, "seed": args.seed, "threads": ult.get_threads(),
           "cpu": platform.processor() or platform.machine(), "phases": {}, "progress": []}
    print(f"ultsim {ult.BACKEND}, extension {ult._EXT is not None}, {ult.get_threads()} threads  |  "
          f"configuration {n * n / 2 / 1e9:.0f} GB", flush=True)

    def save():
        res["max_rss_gb"] = rss_gb()
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)

    t0 = time.perf_counter()
    c = ult.Circuit.random(n, t, GATES, seed=args.seed)
    res["phases"]["circuit_seconds"] = time.perf_counter() - t0
    print(f"circuit of {t:,} gates built in {res['phases']['circuit_seconds']:.1f} s", flush=True)

    t0 = time.perf_counter()                        # untimed by the phases below: free the memory first
    make_free(n * n / 2 * 1.02)                     # (the system gives back its file cache slowly)
    res["phases"]["prefault_seconds"] = time.perf_counter() - t0
    print(f"memory made free in {res['phases']['prefault_seconds']:.0f} s", flush=True)
    t0 = time.perf_counter()
    cfg = ult.StabilizerConfiguration(n, symbolic=False, seed=args.seed)
    res["phases"]["allocate_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cfg.run(c)
    res["phases"]["gates_seconds"] = time.perf_counter() - t0
    print(f"gate pass: {res['phases']['gates_seconds']:.1f} s  (rss {rss_gb():.0f} GB)", flush=True)
    save()

    t_meas = time.perf_counter()
    for start in range(0, n, chunk):
        mc = ult.Circuit(n)
        for q in range(start, min(n, start + chunk)):
            mc.measure(q)
        t1 = time.perf_counter()
        cfg.run(mc)
        dt = time.perf_counter() - t1
        done = min(n, start + chunk)
        entry = {"measured": done, "random_so_far": int(cfg._nsym[0]), "chunk_seconds": dt,
                 "us_per_measurement": dt / (done - start) * 1e6, "elapsed_seconds": time.perf_counter() - t_meas}
        res["progress"].append(entry)
        print(f"  {done:>9,} measured  {entry['us_per_measurement']:8.1f} us each  random {entry['random_so_far']:,}  "
              f"elapsed {entry['elapsed_seconds'] / 3600:6.3f} h", flush=True)
        save()
    res["phases"]["measurements_seconds"] = time.perf_counter() - t_meas
    res["random_outcomes"] = int(cfg._nsym[0])
    np.save(args.out.replace(".json", "_outcomes.npy"), cfg._rec_value[:n].astype(np.uint8))
    print(f"all {n:,} qubits measured in {res['phases']['measurements_seconds'] / 3600:.2f} h "
          f"({res['random_outcomes']:,} random outcomes)", flush=True)
    save()
    del cfg

    if args.stim_gates:
        import stim
        t0 = time.perf_counter()
        sc = c.to_stim()
        res["phases"]["stim_circuit_seconds"] = time.perf_counter() - t0
        s = stim.TableauSimulator()
        t0 = time.perf_counter()
        s.do_circuit(sc)
        res["phases"]["stim_gates_seconds"] = time.perf_counter() - t0
        print(f"stim gate pass: {res['phases']['stim_gates_seconds']:.1f} s", flush=True)
        save()


if __name__ == "__main__":
    main()
