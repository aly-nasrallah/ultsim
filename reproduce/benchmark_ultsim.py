"""Benchmarks of ultsim against stim (the C++ reference) and Qiskit, when installed.

    python reproduce/benchmark_ultsim.py --out reproduce/results/mac --full   # the laptop run (about an hour)
    python reproduce/benchmark_ultsim.py --out results               # quick run (a few minutes)
    python reproduce/benchmark_ultsim.py --server                    # large machine: tens of GB, several hours
    python reproduce/benchmark_ultsim.py --only pauli measure --threads 16 --budget 600

Tasks (n qubits, t = 20 n random gates from {h, s, sdg, x, y, z, cx}):
  pauli       U Q U^dag for one Pauli string Q            (Section 2, Prop. 2.9)
  tableau     all 2n rows Dx_i, Dz_i of the configuration  (rule G)
  measure     the circuit, then every qubit measured        (Section 3, Thm. 3.12)
  measure_k   the circuit, then 1000 random qubits measured (per-measurement cost at large n)
  scrambled   a fully scrambled state, t = 200 n gates, then every qubit measured: with 20 gates
              per qubit each stabilizer spans about 27 qubits, with 200 it has weight 3n/4
  generators  all n stabilizer generators U Z_j U^dag       (Section 4.3)
  threads     ultsim alone: circuit + measurements on 1, 2, 4, ... threads
  qec         repetition-code memory: r rounds of parity measurements with reset,
              mostly deterministic outcomes (rule M1), then the data qubits measured
  surface     stim's rotated surface-code memory circuit, distance d, d rounds (the circuit
              family of the stim paper), first sample and 1000 samples
  random_stim the random-circuit family of the stim paper: n layers of random H/S/I, a random
              CNOT pairing, 5% of the qubits measured in random bases, all measured at the end

Every method gets the same circuit, already built in its own format (building
it is not timed), and results are compared between methods before being kept.
A method is skipped at sizes where its time, extrapolated from the previous
size, would exceed --budget seconds, or where its memory would not fit.  A skipped
run still leaves a row in the CSV: note "extrapolated" with the estimated time (growth
exponent from the method's last two measured sizes, in the column exponent), or note
"memory NNN GB" with the memory it would need.
Results go to <out>/<task>.csv and <out>/<task>.png and .pdf; the machine, the library
versions and the stim build that was loaded go to <out>/environment.json.
"""

from __future__ import annotations

import argparse
import re
import csv
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

from memory import make_free

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ultsim.py: one folder up
import ultsim as ult  # noqa: E402

try:
    import qiskit
    from qiskit.quantum_info import Clifford, StabilizerState
    HAVE_QISKIT = True
except Exception:
    HAVE_QISKIT = False
try:
    from qiskit_aer import AerSimulator
    HAVE_AER = HAVE_QISKIT
except Exception:
    HAVE_AER = False
try:
    import stim
    HAVE_STIM = True
except Exception:
    HAVE_STIM = False

GATES = ("h", "s", "sdg", "x", "y", "z", "cx")
QISKIT_MAX_N = 30000      # Qiskit circuit objects with 20 n gates; larger ones need GBs of RAM (server: 10^5)
K_MEASURE = 1000          # measurements of the measure_k task
SCRAMBLED_PER_QUBIT = 200  # gates per qubit of the scrambled task: stabilizer weight 3n/4 at every size measured


# -----------------------------------------------------------------------------
# machine and libraries
# -----------------------------------------------------------------------------
def cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def ram_bytes() -> int:
    """Memory available to us: the Slurm allocation when inside a job, else the machine's RAM."""
    try:
        if os.environ.get("SLURM_MEM_PER_NODE"):
            return int(os.environ["SLURM_MEM_PER_NODE"]) * 2**20
        if os.environ.get("SLURM_MEM_PER_CPU") and os.environ.get("SLURM_CPUS_PER_TASK"):
            return int(os.environ["SLURM_MEM_PER_CPU"]) * int(os.environ["SLURM_CPUS_PER_TASK"]) * 2**20
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def stim_build() -> str | None:
    """Which stim binary was loaded: _stim_avx2 / _stim_sse2 / _stim_polyfill (no SIMD)."""
    if not HAVE_STIM:
        return None
    mods = [m for m in sys.modules if "_stim_" in m]
    return ", ".join(sorted(mods)) or "unknown"


def aer_version() -> str | None:
    if not HAVE_AER:
        return None
    try:
        import qiskit_aer
        return qiskit_aer.__version__
    except Exception:
        return "unknown"


def environment() -> dict:
    return {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "cores": os.cpu_count(),
        "ram_gb": round(ram_bytes() / 1e9, 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ultsim_backend": ult.BACKEND,
        "ultsim_threads": ult.get_threads(),
        "cpus_allowed": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,   # taskset pin
        "stim": stim.__version__ if HAVE_STIM else None,
        "stim_build": stim_build(),
        "stim_file": stim.__file__ if HAVE_STIM else None,     # the compiled build has the same module name
        "qiskit": qiskit.__version__ if HAVE_QISKIT else None,
        "qiskit_aer": aer_version(),
        "slurm": {k: os.environ[k] for k in ("SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE") if k in os.environ},
    }


PREFAULT_MIN = 32e9        # bytes: smaller allocations come fast enough


def prefault(nbytes) -> float:
    """Make the memory of a large run free, untimed (see memory.py).  Returns the seconds it took."""
    if nbytes < PREFAULT_MIN:
        return 0.0
    t0 = time.perf_counter()
    make_free(nbytes)
    return time.perf_counter() - t0


def fits(nbytes: float) -> bool:
    ram = ram_bytes()
    return ram == 0 or nbytes <= 0.85 * ram


def tableau_bytes(n: int, measurements: int = 0, symbols=None) -> float:
    """Memory of a configuration / tableau (ours or stim's): 2n x 2n bits.  A symbolic run
    adds one bit per symbol (random outcome; default: every measurement) to each of the 2n
    adjoint rows and to each record row (kept twice: in the configuration and in the
    detached record), the width rounded up to the next power of two."""
    b = n * n / 2 + 64 * n
    if measurements:
        symbols = measurements if symbols is None else symbols
        words = 1 << max(0, ((symbols + 63) // 64) - 1).bit_length()     # capacity doubles: 1, 2, 4, ... words
        b += (2 * n + 2 * measurements) * words * 8                      # adjoint rows, record, its detached copy
    return b


# -----------------------------------------------------------------------------
# timing framework
# -----------------------------------------------------------------------------
def timed(f, reps=1):
    best, out = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t0)
    return best, out


def stim_label(P):
    return str(P).replace("I", "_")


class Method:
    """power: growth exponent used to extrapolate the time to the next size.
    setup(n, circuit) -> callable that runs the method (or None to skip).
    max_n: cap for methods whose circuit objects get too large (Qiskit), or that cannot go further.
    limit: why the method cannot go beyond max_n (written to the CSV); None: a cap of ours, no row.
    mem(n) -> bytes the method needs at size n (skipped when it does not fit)."""

    def __init__(self, power, setup, max_n=None, mem=None, limit=None):
        self.power, self.setup, self.max_n, self.mem, self.limit = power, setup, max_n, mem, limit


class Budget:
    """Skip a method once its extrapolated time exceeds the budget."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.last = {}
        self.history = {}

    def allows(self, method, n, power):
        if method not in self.last:
            return True
        n0, t0 = self.last[method]
        return t0 * (n / n0) ** power <= self.seconds

    def record(self, method, n, seconds):
        self.last[method] = (n, seconds)
        self.history.setdefault(method, []).append((n, seconds))

    def estimate(self, method, n, power):
        """Estimated time at size n and the exponent used: the growth measured between the
        method's last two sizes (kept within [1, 4]), else the method's nominal power."""
        pts = self.history.get(method, [])
        if not pts:
            return None, None
        p = power
        if len(pts) >= 2:
            (n1, t1), (n2, t2) = pts[-2], pts[-1]
            if n2 > n1 and t1 > 0 and t2 > 0:
                p = min(4.0, max(1.0, math.log(t2 / t1) / math.log(n2 / n1)))
        n0, t0 = pts[-1]
        return t0 * (n / n0) ** p, p


FIELDS = ["task", "n", "gates", "measurements", "method", "threads", "seconds", "note", "exponent"]


def write_csv(name, rows, outdir):
    with open(outdir / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


RESUME = False             # --resume: keep what an earlier run of the task left in the output folder
REDO = []                  # --redo task:prefix[,task:prefix...]: the rows of that task ("*": any) whose method starts so are run again


def earlier_rows(name, outdir):
    """{(size in the CSV, method): row} of an earlier run of this task (--resume), else empty."""
    path = outdir / f"{name}.csv"
    if not RESUME or not path.exists():
        return {}
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if any(t in ("*", name) and r["method"].startswith(pre) for t, pre in REDO):
                continue
            for key in ("n", "gates", "measurements", "threads"):
                r[key] = int(r[key])
            r["seconds"] = float(r["seconds"]) if r["seconds"] else ""
            rows[r["n"], r["method"]] = r
    return rows


def run_task(name, sizes, methods, budget, outdir, check=None, circuit_of=None, measurements_of=None,
             shrink=None, n_report=None):
    """Run every method at every size; methods: {label: Method}; check(n, results) validates outputs.

    circuit_of(n) builds the circuit (default: 20 n random gates); measurements_of(n) is
    recorded in the CSV.  shrink(label, n, out) replaces a result by a small digest right after
    it is timed, so that two large results are never in memory at once.  n_report(n) is the
    size written to the CSV when it is not n (qubits for a code distance).  Results of one size
    are dropped before the next size starts, and the CSV is rewritten after every method, so a
    job stopped at its time limit loses only the run in progress.  With --resume the rows already
    there are kept and only the rest runs (their results cannot be compared again: a size that
    is finished this way is not checked).
    """
    rows, earlier = [], earlier_rows(name, outdir)
    print(f"\n=== {name} ===", flush=True)
    for n in sizes:
        c = circuit_of(n) if n_report else None        # the size in the CSV may come from the circuit
        rep_n = n_report(n) if n_report else n
        to_run = [label for label, m in methods.items() if (rep_n, label) not in earlier
                  and not (m.max_n and n > m.max_n and not m.limit)]
        if to_run and c is None:
            c = circuit_of(n) if circuit_of else ult.Circuit.random(n, 20 * n, GATES, seed=n)
        results, line = {}, [f"n={n:>8}"]
        reused = False
        meas = (measurements_of(n) if measurements_of else c.num_measurements) if c is not None else 0
        threads_of = lambda label: ult.get_threads() if label.startswith("ultsim (C") else 1
        for label, m in methods.items():
            old = earlier.get((rep_n, label))
            if old is not None:
                rows.append(old)
                reused = True
                if old["note"]:
                    line.append(f"{label}: {old['note']} (earlier run)")
                else:
                    budget.record(label, n, old["seconds"])
                    line.append(f"{label}: {old['seconds'] * 1e3:.3g} ms (earlier run)")
                continue
            if m.max_n and n > m.max_n:
                line.append(f"{label}: {m.limit or 'skipped'}")
                if m.limit:
                    rows.append({"task": name, "n": rep_n, "gates": c.num_gates, "measurements": meas, "method": label,
                                 "threads": threads_of(label), "seconds": "", "note": m.limit})
                continue
            if m.mem and not fits(m.mem(n)):
                need = m.mem(n) / 1e9
                line.append(f"{label}: skipped (memory, {need:.3g} GB)")
                rows.append({"task": name, "n": rep_n, "gates": c.num_gates, "measurements": meas, "method": label,
                             "threads": threads_of(label), "seconds": "", "note": f"memory {need:.3g} GB"})
                continue
            if not budget.allows(label, n, m.power):
                est, p = budget.estimate(label, n, m.power)
                line.append(f"{label}: skipped (budget, ~{est:.3g} s)")
                rows.append({"task": name, "n": rep_n, "gates": c.num_gates, "measurements": meas, "method": label,
                             "threads": threads_of(label), "seconds": est, "note": "extrapolated",
                             "exponent": round(p, 2)})
                continue
            fn = m.setup(n, c)
            if fn is None:
                continue
            if label not in budget.last and label.startswith("ultsim") and n <= 20000:
                fn()                                   # warm-up (thread pool) before the first timing
            prev = budget.last.get(label, (0, 0.0))[1]
            warm = prefault(m.mem(n)) if m.mem else 0.0       # untimed: free the memory first
            if warm > 1.0:
                print(f"    ({label}: {m.mem(n) / 1e9:.0f} GB made free in {warm:.0f} s before timing)", flush=True)
            seconds, out = timed(fn, reps=7 if prev < 0.002 else 3 if prev < 2.0 else 1)
            budget.record(label, n, seconds)
            if shrink is not None:
                out = shrink(label, n, out)
            results[label] = out
            del out, fn                                # no stray reference: results.clear() must free the memory
            rows.append({"task": name, "n": rep_n, "gates": c.num_gates, "measurements": meas,
                         "method": label, "threads": threads_of(label), "seconds": seconds})
            write_csv(name, rows, outdir)
            line.append(f"{label}: {seconds * 1e3:.3g} ms")
        if check and not reused:
            check(n, results)
        print("  " + " | ".join(line), flush=True)
        results.clear()
        del c
        write_csv(name, rows, outdir)
    return rows


def shots_of(method):
    """The number of shots in a method name ('... 1000 shots'), None for a single run."""
    m = re.search(r"(\d+) shots", method)
    return int(m.group(1)) if m else None


PLOT_FONT = 15     # points.  The paper prints the two panels 5.9 in wide, where this text is 7.4 pt high


def wrapped(text, width):
    """A title or label longer than `width` characters, on two lines: broken near the middle, after a comma or a colon if one is there."""
    if len(text) <= width:
        return text
    breaks = [i for i, c in enumerate(text) if c == " " and max(i, len(text) - i - 1) <= width]
    if not breaks:
        return textwrap.fill(text, width)
    i = min(breaks, key=lambda i: (max(i, len(text) - i - 1), text[i - 1] not in ",:/"))
    return text[:i] + "\n" + text[i + 1:]


def keep_axis_numbers(ax, values=()):
    """The axes keep the numbers they have with small text (matplotlib prints fewer when the text is larger).
    Only an x axis shorter than a decade, where they would run into each other, gets 1, 2 and 5 times the powers of ten."""
    from matplotlib import ticker
    if values and max(values) < 10 * min(values):
        ax.xaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ticker.LogFormatterSciNotation(minor_thresholds=(math.inf, math.inf)))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    for axis in (ax.xaxis, ax.yaxis):
        for locator in (axis.get_major_locator(), axis.get_minor_locator()):
            if isinstance(locator, ticker.LogLocator):
                locator.set_params(numticks=9)
            elif isinstance(locator, ticker.MaxNLocator):
                locator.set_params(nbins=9)


def legend_below(fig, ax):
    """Put the legend of `ax` in a band under the plots, in as many columns as fit, and lay the plots out above it."""
    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        fig.tight_layout()
        return
    renderer = fig.canvas.get_renderer()

    def draw(ncol):
        return fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=0.9 * PLOT_FONT, frameon=False)

    ncol = min(len(labels), 4)
    leg = draw(ncol)
    while ncol > 1 and leg.get_window_extent(renderer).width > 0.97 * fig.bbox.width:
        leg.remove()
        ncol -= 1
        leg = draw(ncol)
    rows = -(-len(labels) // ncol)
    if -(-len(labels) // rows) < ncol:                         # as many rows, in fewer and fuller columns
        leg.remove()
        leg = draw(-(-len(labels) // rows))
    band = leg.get_window_extent(renderer).height / fig.dpi   # inches
    fig.set_figheight(fig.get_figheight() + band)
    fig.tight_layout(rect=(0, band / fig.get_figheight(), 1, 1))


def plot(name, rows, outdir, title, xlabel="number of qubits n   (t = 20 n gates)"):
    """Left: time against n (log-log).  Right: speed-up of the ultsim variants over stim.  One legend, under both."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    plt.rcParams["font.size"] = PLOT_FONT
    rows = [dict(r, n=int(r["n"]), seconds=float(r["seconds"])) for r in rows if not r.get("note")]
    methods = [m for m in dict.fromkeys(r["method"] for r in rows) if "pure Python" not in m]
    refs = {}                                              # like with like: single run / the same number of shots
    for m in methods:
        if m.startswith("stim"):
            refs.setdefault(shots_of(m), m)
    ref = refs.get(None) or next(iter(refs.values()), None)      # the single-run stim method, else any stim method
    fig, axes = plt.subplots(1, 2 if ref else 1, figsize=(12, 4.9) if ref else (6, 4.9))
    ax = axes[0] if ref else axes
    for i, method in enumerate(methods):
        pts = [(r["n"], r["seconds"]) for r in rows if r["method"] == method]
        ax.loglog(*zip(*pts), marker="osD^v<>p"[i % 8], color=f"C{i % 10}", label=method)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("time (s)")
    ax.set_title(wrapped(title, 40))
    ax.grid(True, which="both", linestyle=":", linewidth=0.5)
    keep_axis_numbers(ax, [r["n"] for r in rows])
    if ref:
        ax2 = axes[1]
        for i, method in enumerate(methods):
            if not method.startswith("ultsim (C"):
                continue
            ref_m = refs.get(shots_of(method))
            if ref_m is None:
                continue
            ref_t = {r["n"]: r["seconds"] for r in rows if r["method"] == ref_m}
            pts = [(r["n"], ref_t[r["n"]] / r["seconds"]) for r in rows if r["method"] == method and r["n"] in ref_t]
            if pts:
                ax2.semilogx(*zip(*pts), marker="osD^v<>p"[i % 8], color=f"C{i % 10}")    # as in the left panel
        ax2.axhline(1.0, color="gray", linestyle=":", linewidth=1)
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel(wrapped("speed-up over stim at the same number of shots" if len(refs) > 1
                               else f"speed-up over {ref}", 30))
        ax2.set_ylim(bottom=0)
        ax2.set_title("speed-up over stim (linear scale)")
        ax2.grid(True, which="both", linestyle=":", linewidth=0.5)
        keep_axis_numbers(ax2, [r["n"] for r in rows])
    legend_below(fig, ax)
    fig.savefig(outdir / f"{name}.png", dpi=200)
    fig.savefig(outdir / f"{name}.pdf")               # vector copy for the paper
    plt.close(fig)


PLOT_TITLES = {
    "pauli": ("One Pauli string: U Q U$^\\dagger$", None),
    "tableau": ("Stabilizer tableau / configuration (2n rows)", None),
    "measure": ("Circuit, then every qubit measured", None),
    "measure_k": (f"Circuit, then {K_MEASURE} random qubits measured", None),
    "scrambled": ("Fully scrambled state, then every qubit measured",
                  f"number of qubits n   (t = {SCRAMBLED_PER_QUBIT} n gates)"),
    "generators": ("All n generators U Z$_j$ U$^\\dagger$", None),
    "qec": ("Repetition code, 10 rounds of parity measurements with reset", "number of qubits n = 2d - 1"),
    "surface": ("Rotated surface-code memory, distance d, d rounds (stim's circuit)", "number of qubits n"),
    "random_stim": ("Random circuits with interspersed measurements (stim's family)", "number of qubits n (n layers)"),
}


def plot_threads(rows, outdir):
    """The thread-scaling figure (time against threads, dotted: ideal scaling), PNG and PDF."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.size"] = PLOT_FONT
        fig, ax = plt.subplots(figsize=(6, 4.9))
        for i, n in enumerate(dict.fromkeys(r["n"] for r in rows)):
            pts = [(int(r["threads"]), float(r["seconds"])) for r in rows if r["n"] == n]
            ax.loglog(*zip(*pts), marker="osD^v<>p"[i % 8], label=f"n = {n}")
            t1 = pts[0][1]
            ax.loglog([p[0] for p in pts], [t1 / p[0] for p in pts], linestyle=":", color="gray")
        ticks = sorted({int(r["threads"]) for r in rows})
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("threads  (dotted: ideal scaling)")
        ax.set_ylabel("time (s)")
        ax.set_title(wrapped("Circuit + measurements: thread scaling (ultsim)", 40))
        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        keep_axis_numbers(ax)
        legend_below(fig, ax)
        fig.savefig(outdir / "threads.png", dpi=200)
        fig.savefig(outdir / "threads.pdf")
        plt.close(fig)
    except Exception:
        pass


def replot(results_dir):
    """Redraw the figures of an earlier run from its CSV files."""
    outdir = Path(results_dir)
    for f in sorted(outdir.glob("*.csv")):
        task = f.stem
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        if rows and task == "threads":
            plot_threads(rows, outdir)
            print("redrew", outdir / "threads.pdf")
            continue
        if not rows or task not in PLOT_TITLES:
            continue
        title, xlabel = PLOT_TITLES[task]
        plot(task, rows, outdir, title, **({"xlabel": xlabel} if xlabel else {}))
        print("redrew", outdir / f"{task}.pdf")


def evaluate_outcomes(outcomes, vals):
    """Outcomes of every measurement given the values of the random ones (as SimulationResult.evaluate)."""
    out = [0] * len(outcomes)
    for o in outcomes:
        out[o.index] = int(vals[o.index]) & 1 if o.random else (o.value + sum(out[k] for k in o.parity_symbols)) & 1
    return out


def with_backend(backend, threads=None):
    """Decorator-like helper: run fn under a backend / thread count and restore them."""
    def wrap(fn):
        def run():
            old_b, old_t = ult.set_backend(backend), ult.get_threads()
            if threads:
                ult.set_threads(threads)
            try:
                return fn()
            finally:
                ult.set_backend(old_b)
                ult.set_threads(old_t)
        return run
    return wrap


# -----------------------------------------------------------------------------
def task_pauli(sizes, budget, outdir):
    rng = np.random.default_rng(0)
    Q = {}

    def q_of(n):
        if n not in Q:
            Q.clear()
            Q[n] = ult.PauliString.from_codes(rng.integers(0, 4, n, dtype=np.uint8).tobytes())
        return Q[n]

    def ours(backend):
        return lambda n, c: with_backend(backend)(lambda P=q_of(n): ult.conjugate(P, c))

    circuit_mem = lambda n: 20 * n * 80                    # 20 n gates: ours (two copies), stim's text and circuit
    methods = {"ultsim (C)": Method(1, ours("c"), mem=circuit_mem)} if ult._LIB is not None else {}
    methods["ultsim (pure Python)"] = Method(1, ours("python"), 10**7, mem=circuit_mem)
    if HAVE_STIM:
        methods["stim PauliString.after"] = Method(1, lambda n, c: (lambda P=stim.PauliString(stim_label(q_of(n))),
                                                                    sc=c.to_stim(): P.after(sc)), mem=circuit_mem,
                                                   max_n=2**24, limit="limit: stim takes at most 2^24 qubits")
    if HAVE_QISKIT:
        methods["Qiskit Pauli.evolve(circuit)"] = Method(
            1, lambda n, c: (lambda P=q_of(n).to_qiskit(), qc=c.to_qiskit(): P.evolve(qc, frame="s")), QISKIT_MAX_N)

    def check(n, res):
        ref = res.get("ultsim (C)") or res.get("ultsim (pure Python)")
        for k, v in res.items():
            if k.startswith("stim"):
                assert str(v).replace("_", "I") == str(ref), k
            elif "Qiskit Pauli" in k:
                assert v == ref.to_qiskit(), k
    rows = run_task("pauli", sizes, methods, budget, outdir, check)
    plot("pauli", rows, outdir, "One Pauli string: U Q U$^\\dagger$")
    return rows


def task_tableau(sizes, budget, outdir):
    def ours(threads, backend="c"):
        return lambda n, c: with_backend(backend, threads)(lambda: ult.StabilizerConfiguration(n).run(c))

    mem = lambda n: tableau_bytes(n)
    methods = {}
    if ult._LIB is not None:
        methods[f"ultsim (C, {ult.get_threads()} threads)"] = Method(2, ours(ult.get_threads()), mem=mem)
        methods["ultsim (C, 1 thread)"] = Method(2, ours(1), mem=mem)
    methods["ultsim (pure Python)"] = Method(2, ours(1, "python"), 10**5, mem=mem)
    if HAVE_STIM:
        def stim_setup(n, c):
            sc = c.to_stim()
            def run():
                s = stim.TableauSimulator()
                s.do_circuit(sc)
                return s
            return run
        methods["stim TableauSimulator"] = Method(2, stim_setup, mem=mem)
    if HAVE_QISKIT:
        methods["Qiskit Clifford(circuit)"] = Method(2, lambda n, c: (lambda qc=c.to_qiskit(): Clifford(qc)), QISKIT_MAX_N)

    def shrink(label, n, out):
        if n <= QISKIT_MAX_N:
            return out
        if label.startswith("ultsim"):
            step = max(1, out.X.shape[0] // 512)
            return ("digest", out.X[::step].copy(), out.Z[::step].copy(), np.array(out.sgn, copy=True))
        return None                                    # stim's simulator: compared only up to n = 3000

    def check(n, res):
        cfgs = [v for k, v in res.items() if k.startswith("ultsim")]
        if cfgs and isinstance(cfgs[0], tuple):       # digests of large configurations
            for d in cfgs[1:]:
                assert all(np.array_equal(a, b) for a, b in zip(d[1:], cfgs[0][1:]))
            return
        for cfg in cfgs[1:]:
            assert np.array_equal(cfg.X, cfgs[0].X) and np.array_equal(cfg.sgn, cfgs[0].sgn)
        if cfgs and "stim TableauSimulator" in res and n <= 3000:
            T = res["stim TableauSimulator"].current_inverse_tableau().inverse()
            for j in range(0, n, max(1, n // 5)):
                assert str(T.z_output(j)).replace("_", "I") == str(cfgs[0].stabilizer(j))
        if cfgs and "Qiskit Clifford(circuit)" in res:
            xb, zb, k = cfgs[0].to_arrays()
            cl = res["Qiskit Clifford(circuit)"]
            assert np.array_equal(xb[n:], cl.stab_x) and np.array_equal(k[n:] // 2, cl.stab_phase)
    rows = run_task("tableau", sizes, methods, budget, outdir, check, shrink=shrink)
    plot("tableau", rows, outdir, "Stabilizer tableau / configuration (2n rows)")
    return rows


def measured_circuit(n, qubits, seed, per_qubit=20):
    """The random circuit of size n (per_qubit * n gates), then the given qubits measured."""
    c = ult.Circuit.random(n, per_qubit * n, GATES, seed=seed)
    for q in qubits:
        c.measure(int(q))
    return c


def _measure_methods(symbolic_mem, concrete_mem, with_python):
    """Methods shared by `measure` and `measure_k`; results are kept small (records only)."""
    def ours(symbolic, backend="c"):
        def setup(n, c):
            def run():
                res = ult.simulate(c, symbolic=symbolic, seed=1)
                out = (res.values.copy(), res.record if symbolic else None)   # record: packed, detached
                del res                               # frees the configuration (n^2/2 bytes)
                return out
            return with_backend(backend)(run)
        return setup

    methods = {}
    if ult._LIB is not None:
        methods["ultsim (C) one shot"] = Method(3, ours(False), mem=concrete_mem)
        methods["ultsim (C) symbolic, all branches"] = Method(3, ours(True), mem=symbolic_mem)
    if with_python:
        methods["ultsim (pure Python) one shot"] = Method(3, ours(False, "python"), 10**4, mem=concrete_mem)
    if HAVE_STIM:
        def stim_setup(n, c):
            sc = c.to_stim()
            def run():
                s = stim.TableauSimulator()
                s.do_circuit(sc)
                return np.array(s.current_measurement_record(), np.uint8), None
            return run
        methods["stim TableauSimulator"] = Method(3, stim_setup, mem=concrete_mem)
    return methods


def check_branches(n, res):
    """Every one-shot record (ours, stim's) must be a branch of the symbolic run."""
    sym = res.get("ultsim (C) symbolic, all branches")
    if sym is None:
        return
    rec = sym[1]
    for k, (vals, _) in res.items():
        vals = [int(x) for x in vals]
        assert rec.evaluate(vals) == vals, k


def task_measure(sizes, budget, outdir):
    methods = _measure_methods(lambda n: tableau_bytes(n, n), lambda n: tableau_bytes(n), True)
    if HAVE_AER:
        sim = AerSimulator(method="stabilizer")
        methods["Qiskit Aer stabilizer (1 shot)"] = Method(
            3, lambda n, c: (lambda qc=c.to_qiskit(): (np.array(
                [int(b) for b in next(iter(sim.run(qc, shots=1).result().get_counts()))[::-1]], np.uint8), None)),
            QISKIT_MAX_N)
    if HAVE_QISKIT:
        methods["Qiskit StabilizerState.measure"] = Method(
            3, lambda n, c: (lambda qc=ult.Circuit.random(n, 20 * n, GATES, seed=n).to_qiskit():
                             (StabilizerState(qc).measure(), None)), QISKIT_MAX_N)

    def check(n, res):
        check_branches(n, {k: v for k, v in res.items() if not k.startswith("Qiskit StabilizerState")})
    rows = run_task("measure", sizes, methods, budget, outdir, check,
                    circuit_of=lambda n: measured_circuit(n, range(n), n))
    plot("measure", rows, outdir, "Circuit, then every qubit measured")
    return rows


def task_scrambled(sizes, budget, outdir):
    """Every qubit measured after SCRAMBLED_PER_QUBIT gates per qubit, a fully scrambled state:
    every outcome random and about half of the columns hit by every collapse."""
    methods = _measure_methods(lambda n: tableau_bytes(n, n), lambda n: tableau_bytes(n), False)
    rows = run_task("scrambled", sizes, methods, budget, outdir, check_branches,
                    circuit_of=lambda n: measured_circuit(n, range(n), n, SCRAMBLED_PER_QUBIT))
    title, xlabel = PLOT_TITLES["scrambled"]
    plot("scrambled", rows, outdir, title, xlabel=xlabel)
    return rows


def task_measure_k(sizes, budget, outdir):
    k = K_MEASURE
    methods = _measure_methods(lambda n: tableau_bytes(n, k), lambda n: tableau_bytes(n), False)
    for m in methods.values():
        m.power = 2                                       # k fixed: the cost per measurement is O(n^2)

    def circuit_of(n):
        qubits = np.random.default_rng(n).choice(n, size=min(k, n), replace=False)
        return measured_circuit(n, qubits, n)
    rows = run_task("measure_k", sizes, methods, budget, outdir, check_branches, circuit_of,
                    measurements_of=lambda n: min(k, n))
    plot("measure_k", rows, outdir, f"Circuit, then {k} random qubits measured")
    return rows


def task_generators(sizes, budget, outdir):
    def ours(n, c):
        def run():
            rows = ult.PauliRows(n, n)
            q = np.arange(n)
            rows.Z[q, q >> 6] = np.uint64(1) << (q & 63).astype(np.uint64)
            return rows.apply(c)
        return run

    mem = lambda n: n * n / 4 + 64 * n
    methods = {"ultsim (C) all n at once": Method(2, ours, mem=mem)} if ult._LIB is not None else {}
    if HAVE_STIM:
        def stim_setup(n, c):
            sc = c.to_stim()
            def run():
                s = stim.TableauSimulator()
                s.do_circuit(sc)
                return s.current_inverse_tableau().inverse()
            return run
        methods["stim TableauSimulator + inverse"] = Method(2, stim_setup, mem=lambda n: 2 * tableau_bytes(n))
        methods["stim Tableau.from_circuit"] = Method(2, lambda n, c: (lambda sc=c.to_stim(): stim.Tableau.from_circuit(sc)),
                                                      mem=lambda n: tableau_bytes(n))
    if HAVE_QISKIT:
        methods["Qiskit Clifford(circuit)"] = Method(2, lambda n, c: (lambda qc=c.to_qiskit(): Clifford(qc)), QISKIT_MAX_N)

    def shrink(label, n, out):
        """Seven of the n generators as strings (the n x n table itself is freed right away)."""
        sample = range(0, n, max(1, n // 7))
        if label.startswith("ultsim"):
            return [str(out.row(j)) for j in sample]
        if label == "stim Tableau.from_circuit":
            return [str(out.z_output(j)).replace("_", "I") for j in sample]
        return None                                 # stim's inverse tableau, Qiskit: not compared

    def check(n, res):
        rows = res.get("ultsim (C) all n at once")
        T = res.get("stim Tableau.from_circuit")
        if rows is not None and T is not None:
            assert rows == T
    rows = run_task("generators", sizes, methods, budget, outdir, check, shrink=shrink)
    plot("generators", rows, outdir, "All n generators U Z$_j$ U$^\\dagger$")
    return rows


def task_threads(sizes, budget, outdir):
    """ultsim alone: the measured circuit on 1, 2, 4, ... threads (sizes: list of (n, k))."""
    if ult._LIB is None:
        return []
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    counts = [t for t in (1, 2, 4, 8, 16, 32, 64, 128, 256) if t <= usable]
    if counts[-1] != usable:
        counts.append(usable)
    rows, earlier = [], earlier_rows("threads", outdir)
    print("\n=== threads ===", flush=True)
    old = ult.get_threads()
    try:
        for n, k in sizes:
            kept = [r for (m, _), r in earlier.items() if m == n]
            if kept and len(kept) == len(counts):   # fewer: an incomplete set, all again
                rows.extend(kept)
                print(f"  n={n:>8}: {len(kept)} thread counts from the earlier run", flush=True)
                write_csv("threads", rows, outdir)
                continue
            if not fits(tableau_bytes(n)):
                print(f"  n={n}: skipped (memory)", flush=True)
                continue
            qubits = range(n) if k >= n else np.random.default_rng(n).choice(n, size=k, replace=False)
            c = measured_circuit(n, qubits, n)
            line = [f"n={n:>8} ({c.num_measurements} measurements)"]
            for T in counts:
                ult.set_threads(T)
                fn = lambda: ult.simulate(c, symbolic=False, seed=1).num_random
                fn()
                label = f"ultsim (C, {T} threads)"
                seconds, _ = timed(fn, reps=3 if n <= 3000 else 1)
                rows.append({"task": "threads", "n": n, "gates": c.num_gates, "measurements": c.num_measurements,
                             "method": label, "threads": T, "seconds": seconds})
                line.append(f"{T} thr: {seconds * 1e3:.3g} ms")
            print("  " + " | ".join(line), flush=True)
            write_csv("threads", rows, outdir)
    finally:
        ult.set_threads(old)
    plot_threads(rows, outdir)
    return rows


def repetition_code(d, rounds):
    """X-basis memory of the distance-d repetition code: d data qubits in |+>, d-1 ancillas,
    `rounds` rounds of Z_i Z_{i+1} parity measurements with reset, then the data measured.
    Returns (ultsim.Circuit, stim program text).  Round 1 has d-1 random outcomes, the later
    rounds repeat them (deterministic), the final data measurement has one random outcome."""
    n = 2 * d - 1
    data, anc = list(range(d)), list(range(d, n))
    c = ult.Circuit(n)
    for q in data:
        c.h(q)
    lines = ["H " + " ".join(map(str, data))]
    for _ in range(rounds):
        for i, a in enumerate(anc):
            c.cx(i, a)
        for i, a in enumerate(anc):
            c.cx(i + 1, a)
        lines.append("CX " + " ".join(f"{i} {a}" for i, a in enumerate(anc)))
        lines.append("CX " + " ".join(f"{i + 1} {a}" for i, a in enumerate(anc)))
        for a in anc:
            c.reset(a)                                        # measure, flip back to |0> when 1
        lines.append("MR " + " ".join(map(str, anc)))
    for q in data:
        c.measure(q)
    lines.append("M " + " ".join(map(str, data)))
    return c, "\n".join(lines)


def task_qec(sizes, budget, outdir, rounds=10):
    """sizes: code distances d (n = 2d - 1 qubits)."""
    built = {}

    def circuit_of(d):
        if d not in built:
            built.clear()
            built[d] = repetition_code(d, rounds)
        return built[d][0]

    def ours(symbolic):
        def setup(d, c):
            def run():
                res = ult.simulate(c, symbolic=symbolic, seed=1)
                out = (res.values.copy(), res.record if symbolic else None)
                del res
                return out
            return with_backend("c")(run)
        return setup

    mem = lambda d: tableau_bytes(2 * d - 1)
    methods = {}
    if ult._LIB is not None:
        methods["ultsim (C) one shot"] = Method(2, ours(False), mem=mem)
        methods["ultsim (C) symbolic, all branches"] = Method(2, ours(True),
                                                             mem=lambda d: tableau_bytes(2 * d - 1, rounds * d, d))
    if HAVE_STIM:
        def stim_setup(d, c):
            sc = stim.Circuit(built[d][1])
            def run():
                s = stim.TableauSimulator()
                s.do_circuit(sc)
                return np.array(s.current_measurement_record(), np.uint8), None
            return run
        methods["stim TableauSimulator (MR)"] = Method(2, stim_setup, mem=mem)

    rows = run_task("qec", sizes, methods, budget, outdir, check_branches, circuit_of,
                    measurements_of=lambda d: rounds * (d - 1) + d, n_report=lambda d: 2 * d - 1)
    plot("qec", rows, outdir, f"Repetition code, {rounds} rounds of parity measurements with reset",
         xlabel="number of qubits n = 2d - 1")
    return rows


def task_surface(sizes, budget, outdir):
    """stim's rotated surface-code memory (Z basis), distance d, d rounds; sizes: distances."""
    if not HAVE_STIM:
        return []
    built, nq, nm = {}, {}, {}

    def circuit_of(d):
        if d not in built:
            built.clear()
            sc = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d)
            built[d] = (ult.Circuit.from_stim(sc), sc)
            nq[d], nm[d] = sc.num_qubits, sc.num_measurements
        return built[d][0]

    def ours(symbolic, shots=0):
        def setup(d, c):
            def run():
                res = ult.simulate(c, symbolic=symbolic, seed=1)
                for k in range(shots // 1000):          # chunks of 1000 shots, as stim's sampler batches them
                    res.sample(1000, seed=2 + k)
                out = (res.values.copy(), res.record if symbolic else None, c.stim_record)
                del res
                return out
            return with_backend("c")(run)
        return setup

    def stim_first(d, c):
        sc = built[d][1]
        def run():
            s = stim.TableauSimulator()
            s.do_circuit(sc)
            return np.array(s.current_measurement_record(), np.uint8), None, None
        return run

    def stim_bulk(shots):
        def setup(d, c):
            sc = built[d][1]
            def run():
                sampler = sc.compile_sampler(seed=2)
                for _ in range(shots // 1000):
                    out = sampler.sample(1000)
                return out[0].astype(np.uint8), None, None
            return run
        return setup

    mem = lambda d: tableau_bytes(2 * d * d + 2 * d)       # stim numbers the qubits with gaps
    mem_sym = lambda d: tableau_bytes(2 * d * d + 2 * d, (d * d - 1) * d + d * d, d * d)   # d^2 - 1 random outcomes
    methods = {}
    if ult._LIB is not None:
        methods["ultsim (C) one shot"] = Method(3, ours(False), mem=mem)
        methods["ultsim (C) symbolic, all branches"] = Method(3, ours(True), mem=mem_sym)
        methods["ultsim (C) symbolic + 1000 shots"] = Method(3, ours(True, 1000), mem=mem_sym)
        methods["ultsim (C) symbolic + 100000 shots"] = Method(3, ours(True, 100000), mem=mem_sym)
    methods["stim TableauSimulator"] = Method(3, stim_first, mem=mem)
    methods["stim sampler, 1000 shots"] = Method(3, stim_bulk(1000), mem=mem)
    methods["stim sampler, 100000 shots"] = Method(3, stim_bulk(100000), mem=mem)

    def check(d, res):
        sym = res.get("ultsim (C) symbolic, all branches")
        if sym is None:
            return
        record, order = sym[1], sym[2]
        for k, (vals, _, _) in res.items():
            if k.startswith("stim"):                       # stim's record -> our outcome numbers
                full = [0] * record.num_measurements
                for j, v in zip(order, vals):
                    full[j] = int(v)
                got = record.evaluate(full)
                assert [got[j] for j in order] == [int(v) for v in vals], k
            else:
                vals = [int(x) for x in vals]
                assert record.evaluate(vals) == vals, k
    rows = run_task("surface", sizes, methods, budget, outdir, check, circuit_of,
                    measurements_of=lambda d: nm[d], n_report=lambda d: nq[d])
    plot("surface", rows, outdir, "Rotated surface-code memory, distance d, d rounds (stim's circuit)",
         xlabel="number of qubits n (distance d: n = 2d^2 - 1 used)")
    return rows


def stim_random_circuit(n, rng):
    """The random-circuit family of the stim paper: n layers, each a random H/S/I on every
    qubit, a random pairing of the qubits joined by CNOTs, and 5% of the qubits measured in
    a random basis; at the end every qubit is measured in a random basis.  Returns (ultsim
    circuit, stim program text) with measurement records in the same order."""
    c = ult.Circuit(n)
    lines = []
    basis_to = {"Z": ((), ()), "X": (("h",), ("h",)), "Y": (("sdg", "h"), ("h", "s"))}

    def measure(qubits):
        groups = {"X": [], "Y": [], "Z": []}
        for q in qubits:
            groups["XYZ"[rng.integers(3)]].append(int(q))
        for bsel in "XYZ":                                 # same record order on both sides
            for q in groups[bsel]:
                to_z, back = basis_to[bsel]
                for g in to_z:
                    c.append(g, q)
                c.measure(q)
                for g in back:
                    c.append(g, q)
            if groups[bsel]:
                lines.append(("M" if bsel == "Z" else "M" + bsel) + " " + " ".join(map(str, groups[bsel])))

    for _ in range(n):
        choice = rng.integers(3, size=n)
        for name, code in (("H", 0), ("S", 1)):
            qs = np.flatnonzero(choice == code)
            for q in qs:
                c.append(name.lower(), int(q))
            if len(qs):
                lines.append(f"{name} " + " ".join(map(str, qs)))
        perm = rng.permutation(n)
        pairs = [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(n // 2)]
        for a, bq in pairs:
            c.cx(a, bq)
        if pairs:
            lines.append("CX " + " ".join(f"{a} {bq}" for a, bq in pairs))
        k = max(1, int(round(0.05 * n)))
        measure(rng.choice(n, size=k, replace=False))
    measure(range(n))
    return c, "\n".join(lines)


def task_random_stim(sizes, budget, outdir):
    built = {}

    def circuit_of(n):
        if n not in built:
            built.clear()
            built[n] = stim_random_circuit(n, np.random.default_rng(n))
        return built[n][0]

    methods = _measure_methods(lambda n: tableau_bytes(n, n * n // 20 + n), lambda n: tableau_bytes(n), False)
    if HAVE_STIM:
        def stim_setup(n, c):
            sc = stim.Circuit(built[n][1])
            def run():
                s = stim.TableauSimulator()
                s.do_circuit(sc)
                return np.array(s.current_measurement_record(), np.uint8), None
            return run
        methods["stim TableauSimulator"] = Method(3, stim_setup, mem=lambda n: tableau_bytes(n))
    rows = run_task("random_stim", sizes, methods, budget, outdir, check_branches, circuit_of)
    plot("random_stim", rows, outdir, "Random circuits with interspersed measurements (stim's family)",
         xlabel="number of qubits n (n layers)")
    return rows


# -----------------------------------------------------------------------------
def summary(all_rows):
    print("\n=== speed-ups at the largest size every method finished ===")
    all_rows = [r for r in all_rows if not r.get("note")]          # measured runs only
    for task in dict.fromkeys(r["task"] for r in all_rows):
        rows = [r for r in all_rows if r["task"] == task]
        ours = [r for r in rows if r["method"].startswith("ultsim (C")]
        if not ours:
            continue
        for other in dict.fromkeys(r["method"] for r in rows):
            if other.startswith("ultsim"):
                continue
            like = [r for r in ours if shots_of(r["method"]) == shots_of(other)]   # like with like: same number of shots
            for n in sorted({r["n"] for r in rows if r["method"] == other}, reverse=True):
                cand = [r for r in like if r["n"] == n]
                if cand:
                    break
            else:
                continue
            best = min(cand, key=lambda r: r["seconds"])      # fastest variant at the largest common size
            t_o = next(r["seconds"] for r in rows if r["method"] == other and r["n"] == n)
            ratio = t_o / best["seconds"]
            if ratio >= 1:
                print(f"  {task:<10} n={n:<8} {best['method']} is {ratio:8.1f}x faster than {other}")
            else:
                print(f"  {task:<10} n={n:<8} {other} is {1 / ratio:8.1f}x faster than {best['method']}")


PRESETS = {
    "quick": dict(budget=15.0,
                  pauli=[100, 300, 1000, 3000, 10000, 30000],
                  tableau=[100, 300, 1000, 3000, 6000],
                  measure=[100, 300, 1000, 2000],
                  measure_k=[2000, 5000],
                  scrambled=[100, 300, 1000],
                  generators=[100, 300, 1000, 3000],
                  threads=[(3000, 3000)],
                  qec=[50, 200],
                  surface=[3, 5, 7],
                  random_stim=[100, 300]),
    "full": dict(budget=60.0,
                 pauli=[100, 300, 1000, 3000, 10000, 30000, 100000, 300000],
                 tableau=[100, 300, 1000, 3000, 10000, 20000],
                 measure=[100, 300, 1000, 3000, 6000, 10000],
                 measure_k=[3000, 10000, 20000],
                 scrambled=[300, 1000, 3000, 6000, 10000],
                 generators=[100, 300, 1000, 3000, 10000],
                 threads=[(3000, 3000), (10000, 10000)],
                 qec=[100, 1000, 3000],
                 surface=[5, 9, 15, 25, 41],
                 random_stim=[300, 1000, 3000]),
    "server": dict(budget=7200.0,                  # one node: 64 cores, ~1 TB (configurations up to 500 GB)
                   pauli=[1000, 10000, 100000, 1000000, 10000000, 100000000],
                   tableau=[1000, 10000, 30000, 100000, 300000, 1000000, 1200000],
                   measure=[1000, 3000, 10000, 30000, 100000, 300000, 500000],
                   measure_k=[100000, 300000, 500000, 1000000, 1200000],
                   scrambled=[1000, 3000, 10000, 30000, 100000, 300000, 500000],
                   generators=[1000, 10000, 100000, 300000, 1000000, 1500000],
                   threads=[(10000, 10000), (100000, 2000)],
                   qec=[1000, 10000, 100000, 200000, 500000],
                   surface=[25, 41, 61, 81, 101, 151, 201, 301],
                   random_stim=[3000, 10000, 30000]),
}

TASKS = {"pauli": task_pauli, "tableau": task_tableau, "measure": task_measure, "measure_k": task_measure_k,
         "scrambled": task_scrambled,
         "generators": task_generators, "threads": task_threads, "qec": task_qec,
         "surface": task_surface, "random_stim": task_random_stim}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="larger sizes (about an hour)")
    ap.add_argument("--server", action="store_true", help="large machine: tens of GB and hours")
    ap.add_argument("--only", nargs="*", default=None, help="subset of: " + " ".join(TASKS))
    ap.add_argument("--budget", type=float, default=None, help="seconds per run before a method is skipped")
    ap.add_argument("--threads", type=int, default=None, help="threads for the C kernels (default: ultsim's)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--replot", metavar="DIR", help="only redraw the figures of an earlier run from its CSVs")
    ap.add_argument("--resume", action="store_true", help="keep the rows an earlier run left in --out, run only the rest")
    ap.add_argument("--redo", metavar="TASK:PREFIX[,TASK:PREFIX...]",
                    help="with --resume: run again the rows of TASK (or *) whose method starts with PREFIX (empty: every method)")
    args = ap.parse_args()
    global RESUME, REDO
    RESUME = args.resume
    if args.redo:
        if any(":" not in part for part in args.redo.split(",")):
            ap.error("--redo takes TASK:PREFIX pairs, e.g. pauli:ultsim or tableau:ultsim,threads:")
        REDO = [tuple(part.split(":", 1)) for part in args.redo.split(",")]
    if args.replot:
        replot(args.replot)
        return

    preset = PRESETS["server" if args.server else "full" if args.full else "quick"]
    if args.server:
        global QISKIT_MAX_N
        QISKIT_MAX_N = 10**5                       # 1 TB holds Qiskit's circuits; its time decides
    if args.threads:
        ult.set_threads(args.threads)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    budget_s = args.budget or preset["budget"]
    env = environment()
    with open(outdir / "environment.json", "w") as f:
        json.dump(env, f, indent=2)
    print(f"ultsim backend: {env['ultsim_backend']}, threads: {env['ultsim_threads']}  |  stim: {env['stim']} "
          f"({env['stim_build']})  qiskit: {env['qiskit']}  aer: {env['qiskit_aer']}\n"
          f"{env['cpu']}, {env['cores']} cores, {env['ram_gb']} GB RAM  |  budget {budget_s:.0f} s per run",
          flush=True)

    all_rows = []
    for name, fn in TASKS.items():
        if args.only and name not in args.only:
            continue
        all_rows += fn(preset[name], Budget(budget_s), outdir)
    summary(all_rows)
    print(f"\nCSV files, plots and environment.json written to {outdir.resolve()}")


if __name__ == "__main__":
    main()
