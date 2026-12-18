# ultsim

ultsim simulates stabilizer circuits: Clifford gates, measurements in the computational basis and
Pauli corrections controlled by measurement outcomes. It implements, as written, the rewrite rules of

> A. Nasrallah and Y. Kholodov, *ultsim: an ultra-fast simulator of stabilizer circuits with
> measurement, built on canonical ZX rewriting*, arXiv:2612.28715.

The outcomes can be kept as symbols. One run of a circuit then covers every outcome branch and
returns a complete set of independent detectors, and shots are sampled from its record without
simulating again.

On a 120-thread server ultsim measures every qubit of a 10^5-qubit state in 21 seconds against
2.2 hours for stim, 386 times faster. On a laptop it measures every qubit after a 10^4-qubit random
circuit in under a second, 8 to 15 times faster than stim, and up to 31 times on stim's own
benchmark circuits. The paper has the rules, the proofs, the representation behind this speed and
all the timings. The Heisenberg rules appeared in the preprint arXiv:2301.05717.

## Use

ultsim is one file, `ultsim.py`, with its C kernels beside it. It needs Python 3, numpy and a C
compiler. Install numpy and start Python in this folder:

    pip install numpy                  # ultsim needs numpy and a C compiler
    pip install -r requirements.txt    # stim, Qiskit and matplotlib too, for the tests, the benchmarks and the tour

The first import compiles the C kernels with the C compiler of the machine, the command `cc`.
It takes a second or two and happens once. If the machine has no C compiler, install one first:

    xcode-select --install                           # macOS
    sudo apt install build-essential python3-dev     # Debian and Ubuntu

To check that the C kernels are in use:

    import ultsim as ult
    print(ult.BACKEND)                               # c

If it prints `python`, no compiler was found. ultsim then runs a pure-Python version of the same
algorithms, which is tens to hundreds of times slower. ultsim was run on Linux and on macOS.

### A first run

    import ultsim as ult

    c = ult.Circuit(2).h(0).cx(0, 1)       # a Bell pair
    c.measure(0)
    c.measure(1)

    res = ult.simulate(c)                  # one symbolic run for every outcome branch
    print(res.detectors)                   # ['s1 ⊕ s0 = 0']
    print(res.sample(4, seed=7))           # four shots: 11, 11, 00, 11

    one = ult.simulate(c, symbolic=False, seed=7)          # one concrete run
    print(one.values)                                      # [1 1]

    print(ult.conjugate("XZ", ult.Circuit(2).cx(0, 1)))    # -YY, rule R8 of the paper

### The main calls

    ult.Circuit(n)                          a circuit on n qubits, numbered from 0
    c.h(q)  c.s(q)  c.sdg(q)                one-qubit Clifford gates
    c.x(q)  c.y(q)  c.z(q)                  Pauli gates
    c.cx(a, b)  c.cz(a, b)  c.swap(a, b)    two-qubit gates, the control first for cx
    j = c.measure(q)                        measure qubit q, where j is the number of the outcome
    c.cpauli({q: "X"}, j)                   apply X to qubit q if outcome j is 1
    c.reset(q)                              measure qubit q and flip it back to 0

    ult.simulate(c)                         a symbolic run: detectors, sample(shots), outcomes
    ult.simulate(c, symbolic=False)         one concrete run: values
    ult.conjugate(Q, c)                     the Pauli string U Q U† for a circuit of gates
    ult.conjugate_many([Q1, Q2], c)         the same for many strings at once
    ult.expectation(Q, c)                   the expectation of Q in the state the circuit prepares: 1, -1 or 0
    ult.stabilizer_generators(c)            the generators of the stabilizer group of that state
    ult.set_threads(k)                      the number of threads of the C kernels

    ult.Circuit.from_stim(sc)      c.to_stim()        a stim circuit, in and out
    ult.Circuit.from_qiskit(qc)    c.to_qiskit()      a Qiskit circuit, in and out

A Pauli string is a label such as `"XIZ"`, X on qubit 0 and Z on qubit 2, with a sign in front if
wanted. Every call is described in `ultsim.py`, and `help(ult.simulate)` prints its description.

### A circuit from stim

    import stim

    sc = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    c = ult.Circuit.from_stim(sc)
    res = ult.simulate(c)
    print(res.num_measurements, res.num_random, len(res.detectors))    # 50 8 42
    shots = res.sample(1000, seed=0)[:, c.stim_record]                 # the 33 columns of stim's own record

ultsim counts a reset as a measurement followed by a flip. So it has 50 outcomes here where stim
records 33.

### A correction controlled by an outcome

    c = ult.Circuit(1).h(0)
    j = c.measure(0)                       # a random outcome
    c.cpauli({0: "X"}, j)                  # flip the qubit back if it was 1
    c.measure(0)

    res = ult.simulate(c)
    print([o.expression() for o in res.outcomes])    # ['s0 = random (M2, pivot 0)', 's1 = 0   (M1)']

`ultsim_demo.ipynb` is a longer tour: the rules, one rewriting step by step, the examples of the
paper, and detectors checked against stim.

## Files

    ultsim.py              the simulator
    ultsim_kernels.c       its C kernels
    ultsim_ext.c           the compiled extension that holds a configuration
    ultsim_demo.ipynb      the tour
    requirements.txt       numpy, and what the tests and the benchmarks compare against
    tests/test_ultsim.py   the tests
    reproduce/             the benchmarks of the paper and their results

## Tests

    python3 tests/test_ultsim.py

Every rule is checked against matrices. Random circuits are checked against dense matrices and
state vectors, the C kernels against the pure-Python engine bit for bit, and the results against
stim and Qiskit when they are installed.

## Benchmarks

    python3 reproduce/benchmark_ultsim.py --out my_results            # small sizes, a few minutes
    python3 reproduce/benchmark_ultsim.py --full --out my_results     # the laptop sizes of the paper, about an hour
    python3 reproduce/benchmark_ultsim.py --server --out my_results   # the server sizes, up to 720 GB of memory

A run writes one CSV file and one plot per task, and `environment.json` with the machine and the
versions. `--only` picks tasks. `--budget` is the number of seconds one run may take before a
method is skipped at larger sizes. `--resume` continues a run that was stopped. `--replot` redraws
the plots of a finished run.

### The results of the paper

    reproduce/results/mac/        the laptop, an Apple M2, 4 threads
    reproduce/results/server/     the cluster node, an AMD EPYC 9555, 120 threads
    reproduce/results/server2/    the second machine, an AMD EPYC 7663, 64 threads

Each folder holds the CSV file and the plot of every task, and `runs/` holds the records of the
largest runs. The software was stim 1.16.0 and Qiskit 2.5.2, with Qiskit Aer 0.17.2 on the laptop
and 0.18.2 on the servers. The tables of the paper are written from the three folders:

    python3 reproduce/make_tables.py --combine reproduce/results/mac reproduce/results/server reproduce/results/server2 --paper <folder of the paper's main.tex>

### The server runs

On the servers the benchmark ran in seven steps, with `ULTSIM_THREADS` set to the number of threads
and `OMP_NUM_THREADS=1`:

    1   python3 reproduce/benchmark_ultsim.py --server --only pauli tableau generators threads
    2   python3 reproduce/benchmark_ultsim.py --server --only measure measure_k --budget 21600
    3   python3 reproduce/benchmark_ultsim.py --server --only scrambled --budget 21600
    4   python3 reproduce/benchmark_ultsim.py --server --only qec surface
        python3 reproduce/benchmark_ultsim.py --server --only random_stim --budget 20000
    5   python3 reproduce/million_run.py --qubits 1000000 --gates 20000000 --chunk 10000 --stim-gates
    6   python3 reproduce/billion_run.py --qubits 1000000000 --gates 2000000000000 --chunk 10000000000
        python3 reproduce/billion_run.py --qubits 100000000000 --gates 2000000000000 --chunk 10000000000
    7   python3 reproduce/million_run.py --qubits 1000000 --gates 200000000 --chunk 10000 --stim-gates

The cluster node ran steps 1 to 5 and the second machine all seven. Step 6 uses one thread. On the
second machine the 64 threads were pinned with `taskset` to the 32 cores of one socket, with
`ULTSIM_NUMA_INTERLEAVE=0`.

### stim on the servers

On x86 the stim package from pip is built for SSE2. On the two servers stim 1.16.0 was compiled from
its source for the CPU: in its `setup.py` the flags `-msse2 -mno-avx2` were replaced by
`-march=native`, and the build was put first on `PYTHONPATH`. `reproduce/stim_native.py` times both
builds on the circuits of the benchmark. On the laptop stim is the package from pip, which runs
there without vector instructions.

## How to cite

If you use ultsim in your work, please cite the paper:

    @misc{nasrallah2026ultsim,
      author = {Nasrallah, Aly and Kholodov, Yaroslav},
      title  = {ultsim: an ultra-fast simulator of stabilizer circuits with measurement,
                built on canonical {ZX} rewriting},
      year   = {2026},
      eprint = {2612.28715},
      archivePrefix = {arXiv},
      primaryClass = {quant-ph}
    }
