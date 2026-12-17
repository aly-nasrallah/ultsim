"""Write the benchmark results of benchmark_ultsim.py into the paper's main.tex, as its tables.

    python reproduce/make_tables.py reproduce/results/mac                         # the laptop tables
    python reproduce/make_tables.py reproduce/results/server --suffix server      # the cluster node
    python reproduce/make_tables.py reproduce/results/server2 --suffix server2    # the second machine
    python reproduce/make_tables.py --combine reproduce/results/mac reproduce/results/server reproduce/results/server2
                                      # one table per task with the rows grouped by machine (the paper's layout)

For every task CSV a LaTeX tabular is made (times in ms, three significant digits, "--" where a
method was skipped), plus speedups<suffix> with the speed-up of the fastest
ultsim variant at the largest common size, and environment<suffix>, one sentence describing the
machine.  Each one is written into main.tex (default ../paper/main.tex, --paper) between the comment
lines "% generated table <name>: begin" and "... end", replacing what was there, so that the paper is one
self-contained file; a table the paper does not include is not written anywhere.  The first time, the
block replaces the command \\benchtable{<name>}.  The figures (PDF) that main.tex includes with
\\benchfig{<name>} are copied to the paper's figures/ folder.
"""

import argparse
import re
import csv
import json
import shutil
from collections import OrderedDict
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "paper"      # <project>/paper, beside UltSim/
SHORT = {                                   # method labels as they appear in the tables
    "ultsim (C)": "ultsim",
    "ultsim (C) one shot": "ultsim, one shot",
    "ultsim (C) symbolic, all branches": "ultsim, symbolic",
    "ultsim (C) all n at once": "ultsim",
    "ultsim (pure Python)": "ultsim (Python)",
    "ultsim (pure Python) one shot": "ultsim (Python)",
    "stim PauliString.after": "stim",
    "stim TableauSimulator": "stim",
    "stim TableauSimulator (MR)": "stim",
    "ultsim (C) symbolic + 1000 shots": "ultsim, symbolic + 1000 shots",
    "ultsim (C) symbolic + 100000 shots": "ultsim, symbolic + $10^5$ shots",
    "stim sampler, 1000 shots": "stim sampler, 1000 shots",
    "stim sampler, 100000 shots": "stim sampler, $10^5$ shots",
    "stim Tableau.from_circuit": "stim (Tableau)",
    "stim TableauSimulator + inverse": "stim (simulator)",
    "Qiskit Pauli.evolve(circuit)": "Qiskit evolve",
    "Qiskit Clifford(circuit)": "Qiskit Clifford",
    "Qiskit Aer stabilizer (1 shot)": "Qiskit Aer",
    "Qiskit StabilizerState.measure": "Qiskit StabilizerState",
}
TITLES = {
    "pauli": "One Pauli string $U Q U^\\dagger$ through $t = 20n$ gates.",
    "tableau": "The full configuration ($2n$ rows), no measurements.",
    "measure": "The circuit, then every qubit measured.",
    "measure_k": "The circuit, then 1000 random qubits measured.",
    "scrambled": "A fully scrambled state ($t = 200n$ gates), then every qubit measured.",
    "generators": "All $n$ stabilizer generators $U Z_j U^\\dagger$.",
    "threads": "Thread scaling of ultsim (circuit and measurements).",
    "qec": "Repetition-code memory, 10 rounds of parity measurements with reset.",
    "surface": "Rotated surface-code memory (stim's circuit), distance $d$, $d$ rounds.",
    "random_stim": "Random circuits with interspersed measurements (the stim paper's family).",
}


def fmt(seconds):
    """ms with three significant digits; s above a second, h above an hour, d above two days,
    y above a year (no exponents)."""
    if seconds >= 365 * 86400:
        y = seconds / (365 * 86400)
        return f"{y:.0f}\\,y" if y >= 10 else f"{y:.2g}\\,y"
    if seconds >= 2 * 86400:
        d = seconds / 86400
        return f"{d:.0f}\\,d" if d >= 10 else f"{d:.2g}\\,d"
    if seconds >= 3600:
        return f"{seconds / 3600:.2g}\\,h"
    if seconds >= 100:
        return f"{seconds:.0f}\\,s"
    if seconds >= 1:
        return f"{seconds:.3g}\\,s"
    return f"{seconds * 1e3:.3g}"


def short(label):
    if label in SHORT:
        return SHORT[label]
    if label.startswith("ultsim (C, ") and "thread" in label:
        return "ultsim, " + label[len("ultsim (C, "):-1]
    return label


def cell(r):
    """A measured time; an extrapolated one in parentheses; "mem." where the run would not fit;
    "n/a" beyond what the program can represent."""
    note = (r.get("note") or "").strip()
    if note.startswith("memory"):
        return "mem."
    if note.startswith("limit"):
        return "n/a"
    if note == "extrapolated":
        return f"({fmt(float(r['seconds']))})"
    return fmt(float(r["seconds"]))


def measured(rows):
    return [r for r in rows if not (r.get("note") or "").strip()]


def table(task, rows, out):
    methods = [m for m in OrderedDict.fromkeys(r["method"] for r in rows)
               if "pure Python" not in m]      # the Python engine is a reference, not a contender
    sizes = sorted({int(r["n"]) for r in rows})
    t = {(int(r["n"]), r["method"]): cell(r) for r in rows}
    cols = "r" + "r" * len(methods)
    lines = ["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{" + cols + "}", "\\toprule",
             "$n$ & " + " & ".join(short(m) for m in methods) + " \\\\", "\\midrule"]
    for n in sizes:
        cells = [t[(n, m)] if (n, m) in t else "--" for m in methods]
        if all(c in ("--", "mem.") for c in cells):            # a size no method could run says nothing
            continue
        lines.append(f"{n} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    out.write_text("\n".join(lines) + "\n")


def threads_table(rows, out):
    sizes = list(OrderedDict.fromkeys(int(r["n"]) for r in rows))
    counts = sorted({int(r["threads"]) for r in rows})
    t = {(int(r["n"]), int(r["threads"])): float(r["seconds"]) for r in rows}
    lines = ["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{r" + "r" * len(counts) + "}", "\\toprule",
             "$n$ & " + " & ".join(f"{c} thr." for c in counts) + " \\\\", "\\midrule"]
    for n in sizes:
        cells = []
        for c in counts:
            if (n, c) in t:
                sp = t[(n, counts[0])] / t[(n, c)]
                cells.append(f"{fmt(t[(n, c)])} ({sp:.1f}$\\times$)")
            else:
                cells.append("--")
        lines.append(f"{n} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    out.write_text("\n".join(lines) + "\n")


def shots_of(method):
    """The number of shots in a method name ('... 1000 shots'), None for a single run."""
    m = re.search(r"(\d+) shots", method)
    return int(m.group(1)) if m else None


def speedups(all_rows, out):
    lines = ["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{llrrr}", "\\toprule",
             "task & reference & $n$ & \\ultsim\\ (fastest variant) & speed-up \\\\", "\\midrule"]
    for task, rows in all_rows.items():
        if task == "threads":
            continue
        rows = measured(rows)                                  # speed-ups from measured runs only
        ours = [r for r in rows if r["method"].startswith("ultsim (C")]
        if not ours:
            continue
        for other in OrderedDict.fromkeys(r["method"] for r in rows):
            if other.startswith("ultsim"):
                continue
            like = [r for r in ours if shots_of(r["method"]) == shots_of(other)]   # like with like: same number of shots
            for n in sorted({int(r["n"]) for r in rows if r["method"] == other}, reverse=True):
                cand = [r for r in like if int(r["n"]) == n]
                if cand:
                    break
            else:
                continue
            best = min(cand, key=lambda r: float(r["seconds"]))   # fastest variant at the largest common size
            t_o = next(float(r["seconds"]) for r in rows if r["method"] == other and int(r["n"]) == n)
            t_u = float(best["seconds"])
            ratio = t_o / t_u
            tname = task.replace("_", "\\_")
            cell = f"{ratio:.1f}$\\times$" if ratio >= 1 else f"{ratio:.2g}$\\times$ (\\stim\\ {1 / ratio:.1f}$\\times$ ahead)"
            lines.append(f"{tname} & {short(other)} & {n} & {fmt(t_u)} & {cell} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    out.write_text("\n".join(lines) + "\n")


def environment_sentence(env):
    cpu = env.get("cpu", "unknown CPU")
    cores, ram = env.get("cores"), env.get("ram_gb")
    stim_b = env.get("stim_build") or ""
    if "stim_native_build" in (env.get("stim_file") or ""):          # our build from source (reproduce/stim_native.py)
        simd = "compiled from source with -march=native"
    else:
        simd = ("the prebuilt package's portable build without vector instructions" if "polyfill" in stim_b else
                "the prebuilt package's AVX2 build" if "avx2" in stim_b else "the prebuilt package's SSE2 build" if "sse2" in stim_b
                else "unknown build")
    th = env.get("ultsim_threads")
    gib = round(float(ram) * 1e9 / 2 ** 30)                          # memory as allocated: 8 GiB, 600 GiB, 1000 GiB
    if env.get("slurm") or env.get("cpus_allowed"):                   # a job: the allocation, not the whole node
        where = (f"{cpu} ({cores} hardware threads), of which the job had {env.get('cpus_allowed') or th}, "
                 f"with {gib}\\,GiB of memory. It ran ultsim with {th} threads, ")
    else:
        where = f"{cpu}, {cores} cores, {gib}\\,GiB RAM. It ran ultsim with {th} threads, "
    s = where + f"stim {env.get('stim')} ({simd}, single-threaded)"
    if env.get("qiskit"):
        s += f" and Qiskit {env['qiskit']}"
        if isinstance(env.get("qiskit_aer"), str):        # older runs recorded only true/false
            s += f" with Qiskit Aer {env['qiskit_aer']}"
    return s + "."


class Capture:
    """Stands in for the output path of the table functions: keeps the text instead of writing a file."""
    text = ""

    def write_text(self, text):
        self.text = text


def inline(tex, name, body):
    """Put `body` into main.tex as the generated block `name` (replacing the earlier block, or the
    \\benchtable{name} command the first time).  Returns False when the paper does not include it."""
    begin = f"% generated table {name}: begin  (written by UltSim/reproduce/make_tables.py, do not edit by hand)"
    end = f"% generated table {name}: end"
    block = f"{begin}\n{body.rstrip()}\n{end}\n"
    s = tex.read_text()
    if begin in s:
        i, j = s.index(begin), s.index(end) + len(end) + 1
        s = s[:i] + block + s[j:]
    elif f"\\benchtable{{{name}}}" in s:
        s = s.replace(f"\\benchtable{{{name}}}", block, 1)
    else:
        return False
    tex.write_text(s)
    return True


# ---------------------------------------------------------------------------------------------
# One table per task, rows grouped by machine (laptop, cluster node, second machine)
# ---------------------------------------------------------------------------------------------
GROUPS = ["laptop, 4 threads", "cluster node, 120 threads", "second machine, 64 threads"]


def canon(method):
    """The column a method belongs to, the same on every machine ("all threads" whatever their number)."""
    m = re.match(r"ultsim \(C, (\d+) threads?\)", method)
    if m:
        return "ultsim, 1 thread" if int(m.group(1)) == 1 else "ultsim, all threads"
    return short(method)


def keep(method):
    return "pure Python" not in method


def group_rows(sets, task):
    """[(group label, rows)] for a task: the second machine only at sizes the cluster did not reach."""
    out, cluster_sizes = [], set()
    for i, (label, data) in enumerate(zip(GROUPS, sets)):
        rows = [r for r in data.get(task, []) if keep(r["method"])]
        if i == 1:                                      # sizes the cluster node measured (not its "mem." rows)
            cluster_sizes = {int(r["n"]) for r in measured(rows)}
        if i == 2:
            rows = [r for r in rows if int(r["n"]) not in cluster_sizes and int(r["n"]) > max(cluster_sizes or {0})]
        if rows:
            out.append((label, rows))
    return out


def header(c):
    """A column header on two lines when it has a comma ('ultsim, symbolic + 1000 shots') or is long
    ('Qiskit StabilizerState'), so that a table of six or more columns fits the line width."""
    if ", " in c:
        a, b = c.split(", ", 1)
        if " + " in b:                                    # 'symbolic + 1000 shots' on two more lines
            b1, b2 = b.split(" + ", 1)
            return f"\\makecell[r]{{{a},\\\\{{}}{b1} +\\\\{{}}{b2}}}"
        return f"\\makecell[r]{{{a},\\\\{{}}{b}}}"
    if len(c) > 14 and " " in c:
        a, b = c.rsplit(" ", 1)
        return f"\\makecell[r]{{{a}\\\\{{}}{b}}}"
    return c


DROP_COLUMNS = {"surface": {"ultsim, symbolic"}}     # the symbolic run alone has no stim counterpart there


def combined_table(task, sets, out):
    groups = group_rows(sets, task)
    cols = []
    for _, rows in groups:
        for m in OrderedDict.fromkeys(r["method"] for r in rows):
            if canon(m) not in cols and canon(m) not in DROP_COLUMNS.get(task, ()):
                cols.append(canon(m))
    K = len(cols) + 1
    wide = len(cols) > 6
    lines = (["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{r" + "r" * len(cols) + "}"] if wide else
             ["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}r" + "r" * len(cols) + "@{}}"])
    lines += ["\\toprule", "$n$ & " + " & ".join(header(c) if len(cols) >= 5 else c for c in cols) + " \\\\"]
    for label, rows in groups:
        t = {(int(r["n"]), canon(r["method"])): cell(r) for r in rows}
        lines += ["\\midrule", f"\\multicolumn{{{K}}}{{l}}{{\\emph{{{label}}}}} \\\\"]
        for n in sorted({int(r["n"]) for r in rows}):
            cells = [t.get((n, c), "--") for c in cols]
            if all(c in ("--", "mem.") for c in cells):
                continue
            lines.append(f"{n} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule"] + (["\\end{tabular}", "\\end{adjustbox}"] if wide else ["\\end{tabular*}", "\\end{adjustbox}"])
    out.write_text("\n".join(lines) + "\n")


def combined_threads_table(sets, out):
    """One row per thread count, one column per machine and size: time (speed-up over one thread)."""
    groups = group_rows(sets, "threads")
    columns = []                                           # (header, {threads: seconds})
    for label, rows in groups:
        machine = label.split(",")[0]
        for n in list(OrderedDict.fromkeys(int(r["n"]) for r in rows)):
            t = {int(r["threads"]): float(r["seconds"]) for r in rows if int(r["n"]) == n and r["seconds"]}
            columns.append((f"\\makecell[r]{{{machine},\\\\$n={n}$}}", t))
    counts = sorted({c for _, t in columns for c in t})
    lines = ["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}r" + "r" * len(columns) + "@{}}", "\\toprule",
             "threads & " + " & ".join(h for h, _ in columns) + " \\\\", "\\midrule"]
    for c in counts:
        cells = []
        for _, t in columns:
            base = t.get(min(t)) if t else None
            cells.append(f"{fmt(t[c])} ({base / t[c]:.1f}$\\times$)" if c in t and base else "--")
        lines.append(f"{c} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{adjustbox}"]
    out.write_text("\n".join(lines) + "\n")


SUMMARY_NAMES = {                                   # task names as the paper's paragraphs call them
    "pauli": "one Pauli string", "tableau": "gates alone", "measure": "every qubit measured",
    "measure_k": "1000 qubits measured", "scrambled": "scrambled state",
    "generators": "all $n$ generators", "qec": "repetition code", "surface": "surface code",
    "random_stim": "\\stim's random circuits",
}


def combined_speedups(sets, out, which=0):
    """The summary of one machine (which = 0 laptop, 1 cluster node): for each task, the speed-up at the largest
    size every method finished, with the ultsim variant it was taken from and its time."""
    lines = ["\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{llrrr}", "\\toprule",
             "task & reference & $n$ & \\ultsim\\ (fastest variant) & speed-up \\\\", "\\midrule"]
    data = sets[which]
    for task in [k for k in TITLES if k in data]:       # the paper's order, with the paper's names
        rows = data[task]
        if task == "threads":
            continue
        rows = [r for r in measured(rows) if keep(r["method"])]
        ours = [r for r in rows if r["method"].startswith("ultsim (C")]
        if not ours:
            continue
        for other in OrderedDict.fromkeys(r["method"] for r in rows):
            if other.startswith("ultsim"):
                continue
            like = [r for r in ours if shots_of(r["method"]) == shots_of(other)]
            for n in sorted({int(r["n"]) for r in rows if r["method"] == other}, reverse=True):
                cand = [r for r in like if int(r["n"]) == n]
                if cand:
                    break
            else:
                continue
            best = min(cand, key=lambda r: float(r["seconds"]))
            t_o = next(float(r["seconds"]) for r in rows if r["method"] == other and int(r["n"]) == n)
            t_u = float(best["seconds"])
            ratio = t_o / t_u
            variant = canon(best["method"])
            variant = (variant[len("ultsim, "):] if variant.startswith("ultsim, ")
                       else {"ultsim (C)": "single string", "ultsim (C) all n at once": "all $n$ rows"}.get(best["method"], "--"))
            sp = (f"{ratio:.0f}$\\times$" if ratio >= 100 else f"{ratio:.1f}$\\times$" if ratio >= 1
                  else f"{ratio:.2g}$\\times$ (\\stim\\ {1 / ratio:.1f}$\\times$ ahead)")
            lines.append(f"{SUMMARY_NAMES.get(task, task)} & {short(other)} & {n} & {fmt(t_u)} & {sp} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    out.write_text("\n".join(lines) + "\n")


def load_results(res):
    data = {}
    for f in sorted(Path(res).glob("*.csv")):
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            data[f.stem] = rows
    return data


def main_combined(paths, paper):
    tex = paper / "main.tex"
    (paper / "figures").mkdir(exist_ok=True)
    source = tex.read_text()
    sets = [load_results(p) for p in paths]
    written, figures, unused = [], [], []
    tasks = [t for t in TITLES if any(t in d for d in sets)]
    for task in tasks:
        cap = Capture()
        if task == "threads":
            combined_threads_table(sets, cap)
        else:
            combined_table(task, sets, cap)
        (written if inline(tex, task, cap.text) else unused).append(task)
    for which, name in ((0, "speedups"), (1, "speedups_server")):
        cap = Capture()
        combined_speedups(sets, cap, which)
        (written if inline(tex, name, cap.text) else unused).append(name)
    for path, suf in zip(paths, ["", "_server", "_server2"]):
        env_file = Path(path) / "environment.json"
        if env_file.exists():
            env = json.loads(env_file.read_text())
            (written if inline(tex, f"environment{suf}", environment_sentence(env)) else unused).append(f"environment{suf}")
        for task in tasks:
            if f"\\benchfig{{{task}{suf}}}" in source:
                for ext in ("pdf", "png"):
                    fig = Path(path) / f"{task}.{ext}"
                    if fig.exists():
                        shutil.copy(fig, paper / "figures" / f"{task}{suf}.{ext}")
                        figures.append(f"{task}{suf}.{ext}")
                        break
    print(f"written into {tex}:", written)
    print("figures copied:", figures)
    if unused:
        print("not in the paper (nothing written):", unused)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", help="folder written by benchmark_ultsim.py")
    ap.add_argument("--suffix", default="", help="appended to the table names, e.g. 'server'")
    ap.add_argument("--combine", nargs=3, metavar=("LAPTOP", "CLUSTER", "SECOND"),
                    help="three result folders: one table per task, rows grouped by machine")
    ap.add_argument("--paper", default=str(PAPER), help="the paper's folder with main.tex and figures/")
    args = ap.parse_args()
    if args.combine:
        main_combined(args.combine, Path(args.paper))
        return
    if not args.results:
        ap.error("a results folder or --combine is needed")
    res, paper = Path(args.results), Path(args.paper)
    tex = paper / "main.tex"
    suf = f"_{args.suffix}" if args.suffix else ""
    (paper / "figures").mkdir(exist_ok=True)
    source = tex.read_text()
    written, figures, unused = [], [], []
    all_rows = {}
    for f in sorted(res.glob("*.csv")):
        task = f.stem
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        all_rows[task] = rows
        cap = Capture()
        (threads_table if task == "threads" else lambda r, out: table(task, r, out))(rows, cap)
        (written if inline(tex, f"{task}{suf}", cap.text) else unused).append(f"{task}{suf}")
        if f"\\benchfig{{{task}{suf}}}" in source:
            for ext in ("pdf", "png"):                # the vector figure for the paper; PNG only if there is no PDF
                fig = res / f"{task}.{ext}"
                if fig.exists():
                    shutil.copy(fig, paper / "figures" / f"{task}{suf}.{ext}")
                    figures.append(f"{task}{suf}.{ext}")
                    break
    cap = Capture()
    speedups(all_rows, cap)
    (written if inline(tex, f"speedups{suf}", cap.text) else unused).append(f"speedups{suf}")
    env_file = res / "environment.json"
    if env_file.exists():
        env = json.loads(env_file.read_text())
        (written if inline(tex, f"environment{suf}", environment_sentence(env)) else unused).append(f"environment{suf}")
    print(f"written into {tex}:", written)
    print("figures copied:", figures)
    if unused:
        print("not in the paper (nothing written):", unused)


if __name__ == "__main__":
    main()
