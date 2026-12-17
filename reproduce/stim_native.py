"""How much of stim's time is its build?  stim from pip is compiled for SSE2 (the AVX2 wheel has been
switched off upstream, stim issue 432), ultsim with -march=native.  This times the same circuits, one
thread, on pip's stim and on stim compiled from the same source with -march=native.

    python3 reproduce/stim_native.py make <folder> [--only a,b]           write the circuits (benchmark's)
    python3 reproduce/stim_native.py compare <folder> <path> [--only a,b]  path: holds the compiled package
    python3 reproduce/stim_native.py time <file> <kind>                   one timing, a fresh process
"""
import json
import os
import subprocess
import sys
import time

# name, what is timed, rounds (the long ones once: the difference is what matters, not the noise)
CASES = [("measure_10000", "sim", 3), ("measure_30000", "sim", 1), ("scrambled_10000", "sim", 1),
         ("tableau_30000", "sim", 3), ("tableau_100000", "sim", 1), ("generators_10000", "tableau", 3),
         ("pauli_1000000", "pauli", 3), ("qec_1000", "sim", 3), ("qec_10000", "sim", 3), ("qec_30000", "sim", 1),
         ("surface_61", "sim", 3), ("surface_101", "sim", 1), ("random_1000", "sim", 3), ("random_3000", "sim", 1)]


def selected(only):
    return [c for c in CASES if not only or c[0] in only]


def make(folder, only):
    import numpy as np
    import stim
    import benchmark_ultsim as b
    ult = b.ult
    os.makedirs(folder, exist_ok=True)
    for name, _, _ in selected(only):
        family, n = name.split("_")
        n = int(n)
        if family == "measure":
            sc = b.measured_circuit(n, range(n), n).to_stim()
        elif family == "scrambled":
            sc = b.measured_circuit(n, range(n), n, b.SCRAMBLED_PER_QUBIT).to_stim()
        elif family in ("tableau", "generators", "pauli"):
            sc = ult.Circuit.random(n, 20 * n, b.GATES, seed=n).to_stim()
        elif family == "qec":
            sc = stim.Circuit(b.repetition_code(n, 10)[1])
        elif family == "surface":
            sc = stim.Circuit.generated("surface_code:rotated_memory_z", distance=n, rounds=n)
        else:
            sc = stim.Circuit(b.stim_random_circuit(n, np.random.default_rng(n))[1])
        sc.to_file(os.path.join(folder, name + ".stim"))
        print(f"  {name}: {sc.num_qubits} qubits, {sc.num_measurements} measurements", flush=True)


def time_one(path, kind):
    import stim
    sc = stim.Circuit.from_file(path)
    if kind == "sim":
        s = stim.TableauSimulator()
        t0 = time.perf_counter()
        s.do_circuit(sc)
    elif kind == "tableau":
        t0 = time.perf_counter()
        stim.Tableau.from_circuit(sc)
    else:
        P = stim.PauliString.random(sc.num_qubits)
        t0 = time.perf_counter()
        P.after(sc)
    seconds = time.perf_counter() - t0
    print(json.dumps({"seconds": seconds, "file": stim.__file__}))


def run(path, kind, native):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if native:
        env["PYTHONPATH"] = native
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "time", path, kind], capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(p.stderr[-500:])
    return json.loads(p.stdout)


def compare(folder, native, only):
    print(f"{'circuit':<18}{'pip (SSE2)':>12}{'native':>12}   native is", flush=True)
    shown = False
    for name, kind, rounds in selected(only):
        path = os.path.join(folder, name + ".stim")
        best = {"pip": float("inf"), "native": float("inf")}
        for r in range(rounds):
            for build in (("pip", "native") if r % 2 == 0 else ("native", "pip")):
                out = run(path, kind, native if build == "native" else None)
                best[build] = min(best[build], out["seconds"])
                if not shown and build == "native":
                    assert native in out["file"], ("the compiled stim was not loaded", out["file"])
                    print(f"(compiled stim loaded from {out['file']})", flush=True)
                    shown = True
        print(f"{name:<18}{best['pip']:12.3f}{best['native']:12.3f}   {best['pip'] / best['native']:6.2f}x faster", flush=True)


def main():
    args = sys.argv[1:]
    only = None
    if "--only" in args:
        i = args.index("--only")
        only = set(args[i + 1].split(","))
        del args[i:i + 2]
    if args[0] == "make":
        make(args[1], only)
    elif args[0] == "compare":
        compare(args[1], args[2], only)
    else:
        time_one(args[1], args[2])


if __name__ == "__main__":
    main()
