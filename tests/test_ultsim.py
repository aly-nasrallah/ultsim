"""Verification suite for ultsim.

    python test_ultsim.py          (or: python -m pytest test_ultsim.py)

Checks, in order:
  * every rule of Table 1 (and the derived gates) against 2x2 / 4x4 matrices,
  * the bit-parallel engine against the rule table, rule by rule,
  * conjugation of random Pauli strings by random circuits against dense U Q U^dag,
  * two circuits in which the order of the gates and the pairing of two C(X) matter,
  * correct layering, confluence (random rewrite orders) and the 2t bound,
  * measurements, corrections and detectors against a dense state-vector simulation
    and against a literal implementation of Def. 3.6 / 3.14 (up to 200 qubits),
  * one-shot (concrete) runs as branches of the symbolic run (Prop. 3.15),
  * the C kernels (1 and 8 threads) against the pure-Python engine, bit for bit,
  * the worked examples of the paper (Lemma 3.5, eq. 6, Ex. 3.7, 3.17, parent Hamiltonians of GHZ and graph states),
  * Qiskit and stim, when installed.
Run as a script, every test runs on both engines (C and pure Python).
"""

import itertools
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ultsim.py: one folder up
import ultsim as ult  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

try:
    from qiskit.quantum_info import Clifford, StabilizerState
    HAVE_QISKIT = True
except Exception:          # pragma: no cover
    HAVE_QISKIT = False

try:
    import stim
    HAVE_STIM = True
except Exception:          # pragma: no cover
    HAVE_STIM = False

ALL_GATES = ("h", "s", "sdg", "x", "y", "z", "cx", "cz", "swap")

# -----------------------------------------------------------------------------
# dense reference (qubit 0 = leftmost tensor factor, as in the Pauli labels)
# -----------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], complex)
PY = np.array([[0, -1j], [1j, 0]], complex)
PZ = np.diag([1, -1]).astype(complex)
PAULI = {0: I2, 1: PX, 2: PZ, 3: PY}
P0, P1 = np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)
ONE_QUBIT = {"h": np.array([[1, 1], [1, -1]]) / np.sqrt(2), "s": np.diag([1, 1j]),
             "sdg": np.diag([1, -1j]), "x": PX, "y": PY, "z": PZ}


def kron_list(mats):
    out = np.array([[1]], complex)
    for m in mats:
        out = np.kron(out, m)
    return out


def embed(n, ops):
    return kron_list([ops.get(q, I2) for q in range(n)])


def pauli_matrix(P):
    return (1, 1j, -1, -1j)[P.phase] * kron_list([PAULI[c] for c in P.codes])


def gate_matrix(name, qubits, n):
    if name == "cx":
        c, t = qubits
        return embed(n, {c: P0}) + embed(n, {c: P1, t: PX})
    if name == "cz":
        a, b = qubits
        return embed(n, {a: P0}) + embed(n, {a: P1, b: PZ})
    if name == "swap":
        a, b = qubits
        return sum(embed(n, {a: m, b: m}) for m in (I2, PX, PY, PZ)) / 2
    return embed(n, {qubits[0]: ONE_QUBIT[name]})


def circuit_unitary(c):
    U = np.eye(2 ** c.num_qubits, dtype=complex)
    for o in c:
        U = gate_matrix(o.name, o.qubits, c.num_qubits) @ U
    return U


def random_pauli(n, rng, phase=True):
    return ult.PauliString.from_codes(bytes(rng.randrange(4) for _ in range(n)),
                                     rng.randrange(4) if phase else 0)


# -----------------------------------------------------------------------------
# 1. rules
# -----------------------------------------------------------------------------
def test_table1_is_the_paper_table():
    names = [r[0] for g in ("h", "s", "cx") for r in ult.TABLE1[g].values()]
    assert names == ["H1", "H2", "H3", "PH1", "PH2", "PH3"] + [f"R{i}" for i in range(1, 16)]
    minus = sorted(r[0] for g in ("h", "s", "cx") for r in ult.TABLE1[g].values() if r[1] < 0)
    assert minus == ["H3", "PH3", "R11", "R8"]          # "the sign is -1 exactly for H3, PH3, R8, R11"
    assert len(ult.TABLE1["cx"]) == 15                    # all non-identity two-qubit strings


def test_rules_against_matrices():
    for g, table in ult.RULES.items():
        arity = len(next(iter(table)))
        C = gate_matrix(g, tuple(range(arity)), arity)
        for q_in, (name, k, q_out) in table.items():
            lhs = C @ pauli_matrix(ult.pauli(q_in)) @ C.conj().T
            rhs = (1, 1j, -1, -1j)[k] * pauli_matrix(ult.pauli(q_out))
            assert np.allclose(lhs, rhs), (g, name, q_in, q_out, k)


def test_bitset_engine_matches_rules():
    for g, table in ult.RULES.items():
        arity = len(next(iter(table)))
        labels = list(table)
        rows = ult.PauliRows.from_paulis(labels).apply_gate(g, *range(arity))
        for got, q_in in zip(rows.to_paulis(), labels):
            _, k, q_out = table[q_in]
            assert got == ult.PauliString.from_codes(ult.pauli(q_out).codes, k), (g, q_in, got)


# -----------------------------------------------------------------------------
# 2. single conjugated Pauli strings
# -----------------------------------------------------------------------------
def test_conjugate_against_dense():
    rng = random.Random(7)
    for trial in range(400):
        n = rng.randint(1, 5)
        gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        c = ult.Circuit.random(n, rng.randint(0, 40), gates, seed=rng.randrange(2**32))
        Q = random_pauli(n, rng)
        U, Qm = circuit_unitary(c), pauli_matrix(Q)
        fwd = ult.conjugate(Q, c)
        assert np.allclose(pauli_matrix(fwd), U @ Qm @ U.conj().T), (trial, str(c), Q, fwd)
        adj = ult.conjugate(Q, c, adjoint=True)
        assert np.allclose(pauli_matrix(adj), U.conj().T @ Qm @ U), (trial, str(c), Q, adj)
        assert ult.conjugate(Q, c.inverse()) == adj
        assert ult.conjugate_many([Q], c)[0] == fwd
        assert ult.conjugate_many([Q], c, adjoint=True)[0] == adj
        d = ult.HeisenbergDiagram(Q, c)
        for order in ("time", "layers", "random"):
            assert d.rewrite(order, seed=trial).normal_form == fwd
        assert d.rewrite(strict=True).normal_form == fwd


def test_gate_order_and_cx_pairing():
    # S(1) happens after CX(0,1)
    c = ult.Circuit(2).h(0).cx(0, 1).s(1)
    U = circuit_unitary(c)
    for label in ("XI", "IX", "ZI", "IZ", "YY", "XZ"):
        Q = ult.pauli(label)
        assert np.allclose(pauli_matrix(ult.conjugate(Q, c)), U @ pauli_matrix(Q) @ U.conj().T)
    # two C(X) in one column must not be cross-paired
    c = ult.Circuit(4).cx(0, 3).cx(1, 2)
    assert ult.conjugate("XIII", c) == "+XIIX"
    # inverse() / adjoint must not touch the circuit
    one = ult.Circuit(1).s(0)
    one.inverse()
    ult.conjugate_many(["X"], one, adjoint=True)
    assert one[0].name == "s"
    assert ult.conjugate("IXII", c) == "+IXXI"
    assert ult.conjugate("IIZI", c) == "+IZZI"
    assert ult.conjugate("IIIZ", c) == "+ZIIZ"


def test_many_cnots_per_layer():
    rng = random.Random(3)
    n = 8
    for _ in range(5):
        c = ult.Circuit(n)
        for _layer in range(6):
            perm = list(range(n))
            rng.shuffle(perm)
            for i in range(0, n, 2):                       # n/2 disjoint C(X) in one layer
                c.cx(perm[i], perm[i + 1])
            for q in range(n):
                c.append(rng.choice(["h", "s", "sdg", "x", "y", "z"]), q)
        U = circuit_unitary(c)
        assert max(len(L) for L in c.layers()) >= n // 2
        for _ in range(5):
            Q = random_pauli(n, rng)
            assert np.allclose(pauli_matrix(ult.conjugate(Q, c)), U @ pauli_matrix(Q) @ U.conj().T)


def test_layers_respect_time_order():
    rng = random.Random(11)
    for _ in range(50):
        c = ult.Circuit.random(rng.randint(2, 30), rng.randint(1, 300), ALL_GATES, seed=rng.randrange(2**32))
        ops = c.operations()
        layer_of = {}
        for L, layer in enumerate(c.layers()):
            used = [q for i in layer for q in ops[i].qubits]
            assert len(used) == len(set(used))             # disjoint wires inside a layer
            for i in layer:
                layer_of[i] = L
        last = {}
        for o in ops:                                      # strictly later on every wire
            for q in o.qubits:
                assert layer_of[o.index] > last.get(q, -1)
                last[q] = layer_of[o.index]


def test_confluence_and_rewrite_bound():
    rng = random.Random(5)
    for _ in range(30):
        n = rng.randint(2, 12)
        c = ult.Circuit.random(n, rng.randint(1, 200), ALL_GATES, seed=rng.randrange(2**32))
        d = ult.HeisenbergDiagram(random_pauli(n, rng), c)
        ref = d.rewrite("time")
        assert ref.scheme_rewrites == len(c)
        assert ref.total_rewrites <= 2 * len(c)
        for s in range(10):
            assert d.rewrite("random", seed=s).normal_form == ref.normal_form
        strict = d.rewrite(strict=True)
        allowed = {"A1"} | {r[0] for g in ("h", "s", "cx") for r in ult.TABLE1[g].values()}
        assert {st.rule for st in strict.steps} <= allowed
        assert strict.total_rewrites <= 2 * strict.scheme_rewrites


def test_rejects_non_clifford():
    try:
        ult.Circuit(1).append("t", 0)
    except ult.NonCliffordGateError:
        pass
    else:
        raise AssertionError("T gate accepted")


# -----------------------------------------------------------------------------
# 3. measurements: symbolic rewriting against a dense state-vector simulation
# -----------------------------------------------------------------------------
def check_branches(c):
    """Every branch of the symbolic run is checked against the state vector."""
    n = c.num_qubits
    res = ult.simulate(c)
    cfg = res.configuration
    assert cfg.is_proper()
    rand = [o.index for o in res.outcomes if o.random]
    for bits in itertools.product((0, 1), repeat=len(rand)):
        vals = res.evaluate(dict(zip(rand, bits)))
        psi = np.zeros(2 ** n, complex)
        psi[0] = 1
        for o in c:
            if o.name == "measure":
                rec = res.outcomes[o.measurement]
                proj = embed(n, {o.qubits[0]: P1 if vals[o.measurement] else P0})
                prob = np.vdot(psi, proj @ psi).real
                if rec.random:
                    assert abs(prob - 0.5) < 1e-9, ("M2 outcome should be uniform", prob)
                else:
                    assert abs(prob - 1) < 1e-9, ("M1 outcome should be certain", prob)
                psi = proj @ psi / np.sqrt(prob)
            elif o.name == "cpauli":
                if vals[o.measurement]:
                    psi = pauli_matrix(o.pauli) @ psi
            else:
                psi = gate_matrix(o.name, o.qubits, n) @ psi
        for i in range(n):                                  # final stabilizer rows fix psi
            S = pauli_matrix(cfg.row_with_outcomes(n + i, vals))
            assert np.allclose(S @ psi, psi)


def random_measured_circuit(rng, n, rounds):
    """Scrambling layers, then a few measurements, then multi-qubit Pauli corrections."""
    c = ult.Circuit(n)
    for _ in range(rounds):
        c.extend(ult.Circuit.random(n, rng.randint(n, 4 * n), ALL_GATES, seed=rng.randrange(2**32)))
        for q in rng.sample(range(n), rng.randint(1, min(3, n))):
            c.measure(q)
        for _ in range(rng.randint(0, 2)):
            c.cpauli(random_pauli(n, rng, phase=False), rng.randrange(c.num_measurements))
    return c


def test_measurements_against_statevector():
    rng = random.Random(2024)
    for _ in range(150):
        n = rng.randint(1, 5)
        gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        c = ult.Circuit.random(n, rng.randint(1, 35), gates, seed=rng.randrange(2**32),
                              measure_prob=0.3, correction_prob=0.5)
        if c.num_measurements <= 8:
            check_branches(c)
    checked = 0
    while checked < 120:
        c = random_measured_circuit(rng, rng.randint(2, 6), rng.randint(1, 4))
        if ult.simulate(c).num_random <= 8:
            check_branches(c)
            checked += 1


class ReferenceConfiguration:
    """Def. 3.6 / 3.14 written out literally: rows are PauliStrings, products are M0."""

    def __init__(self, n):
        self.n = n
        self.Dx = [[ult.PauliString.single(n, i, "X"), 0] for i in range(n)]
        self.Dz = [[ult.PauliString.single(n, i, "Z"), 0] for i in range(n)]
        self.records = []                                  # (random, value, parity, pivot)

    def gate(self, o):
        one = ult.Circuit(self.n).append(o.name, *o.qubits)
        for row in self.Dx + self.Dz:
            row[0] = ult.conjugate(row[0], one)

    def measure(self, a):
        n, j = self.n, len(self.records)
        Za = ult.PauliString.single(n, a, "Z")
        A = [i for i in range(n) if ult.commutation_index(self.Dz[i][0], Za)]
        if A:                                              # M2
            p = min(A)
            G, tg = self.Dz[p][0], self.Dz[p][1]
            for i in A:
                if i != p:
                    self.Dz[i] = [G * self.Dz[i][0], self.Dz[i][1] ^ tg]
            for i in range(n):
                if ult.commutation_index(self.Dx[i][0], Za):
                    self.Dx[i] = [G * self.Dx[i][0], self.Dx[i][1] ^ tg]
            self.Dx[p] = [G, tg]
            self.Dz[p] = [Za, 1 << j]
            self.records.append((True, 0, 0, p))
        else:                                              # M1
            E, t = ult.PauliString.identity(n), 0
            for i in range(n):
                if ult.commutation_index(self.Dx[i][0], Za):
                    E, t = E * self.Dz[i][0], t ^ self.Dz[i][1]
            assert E.codes == Za.codes and E.phase in (0, 2)
            self.records.append((False, E.phase // 2, t, None))

    def correct(self, Q, k):                               # M3
        rnd, val, par, _ = self.records[k]
        sym, c = (1 << k, 0) if rnd else (par, val)
        for row in self.Dx + self.Dz:
            if ult.commutation_index(Q, row[0]):
                row[0] = ult.PauliString.from_codes(row[0].codes, row[0].phase + 2 * c)
                row[1] ^= sym


def test_measurement_rules_against_reference():
    rng = random.Random(99)
    for trial in range(60):
        n = rng.randint(1, 12)
        gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        c = ult.Circuit.random(n, rng.randint(1, 15 * n), gates, seed=rng.randrange(2**32),
                              measure_prob=0.2, correction_prob=0.6)
        if n > 1 and trial % 2:
            c = random_measured_circuit(rng, n, rng.randint(1, 5))
        ref = ReferenceConfiguration(n)
        for o in c:
            if o.name == "measure":
                ref.measure(o.qubits[0])
            elif o.name == "cpauli":
                ref.correct(o.pauli, o.measurement)
            else:
                ref.gate(o)
        cfg = ult.simulate(c).configuration
        assert [(o.random, o.value, o.parity, o.pivot) for o in cfg.outcomes] == ref.records
        rows = cfg.to_paulis()
        for r, (P, t) in enumerate(ref.Dx + ref.Dz):
            assert rows[r] == P and cfg.tau_mask(r) == t, (trial, r, rows[r], P, cfg.tau_mask(r), t)


def sparse_wide_circuit(rng, n, groups):
    """Bell/GHZ groups on random qubits, local Cliffords, then every qubit measured in a
    random order: sparse rows spread over several 64-bit words (M1 with gaps)."""
    c = ult.Circuit(n)
    for _ in range(groups):
        qs = rng.sample(range(n), rng.randint(2, min(5, n)))
        c.h(qs[0])
        for q in qs[1:]:
            c.cx(qs[0], q)
        for q in qs:
            c.append(rng.choice(["h", "s", "sdg", "x", "y", "z"]), q)
    order = list(range(n))
    rng.shuffle(order)
    for q in order:
        c.measure(q)
        if rng.random() < 0.3:
            c.cpauli(ult.PauliString.single(n, rng.randrange(n), rng.choice("XYZ")),
                     rng.randrange(c.num_measurements))
    return c


def test_sparse_wide_circuits_against_reference():
    rng = random.Random(4242)
    for n, groups in [(70, 20), (100, 40), (150, 60), (200, 50)]:
        c = sparse_wide_circuit(rng, n, groups)
        ref = ReferenceConfiguration(n)
        for o in c:
            if o.name == "measure":
                ref.measure(o.qubits[0])
            elif o.name == "cpauli":
                ref.correct(o.pauli, o.measurement)
            else:
                ref.gate(o)
        cfg = ult.simulate(c).configuration
        assert [(o.random, o.value, o.parity, o.pivot) for o in cfg.outcomes] == ref.records, n
        rows = cfg.to_paulis()
        for r, (P, t) in enumerate(ref.Dx + ref.Dz):
            assert rows[r] == P and cfg.tau_mask(r) == t, (n, r)


def test_adjoint_columns_and_row_scalars():
    """Column q of the configuration is U^dag Z_q U / U^dag X_q U with its scalar; the rows,
    with the scalars recovered from the adjoint ones, are U X_i U^dag / U Z_i U^dag;
    after a random measurement of a, U^dag Z_a U = (-1)^{s_j} Z_p (pivot p)."""
    rng = random.Random(31)
    for trial in range(14):
        n = rng.choice([1, 2, 3, 7, 63, 64, 65, 130, 300])
        gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        c = ult.Circuit.random(n, rng.randint(1, 8 * n + 5), gates, seed=rng.randrange(2**32))
        cfg = ult.StabilizerConfiguration(n).run(c)
        for q in rng.sample(range(n), min(n, 12)):
            for letter in "ZX":
                want = ult.conjugate(ult.PauliString.single(n, q, letter), c, adjoint=True)
                assert cfg.adjoint_row(q, letter) == want, (trial, q, letter)
        assert cfg.stabilizers() == ult.conjugate_many([ult.PauliString.single(n, i, "Z") for i in range(n)], c)
        assert cfg.destabilizers() == ult.conjugate_many([ult.PauliString.single(n, i, "X") for i in range(n)], c)
        for _ in range(3):
            a = rng.randrange(n)
            o = cfg.measure(a)
            if o.random:
                assert cfg.adjoint_row(a, "Z") == ult.PauliString.single(n, o.pivot, "Z")
                assert cfg.adjoint_symbols(a, "Z") == [o.index]
            else:
                assert cfg.adjoint_row(a, "Z").letters.replace("I", "") .replace("Z", "") == ""
        assert cfg.is_proper()


def test_expectation_values():
    """<0|U^dag Q U|0> against the state vector, for circuits and for configurations after
    measurements, and the symbolic form evaluated on a branch."""
    rng = random.Random(8)
    for trial in range(60):
        n = rng.randint(1, 6)
        gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        c = ult.Circuit.random(n, rng.randint(1, 30), gates, seed=rng.randrange(2**32),
                              measure_prob=0.25 if trial % 2 else 0.0, correction_prob=0.5)
        con = ult.simulate(c, symbolic=False, seed=trial)
        sym = ult.simulate(c)
        vals = [int(x) for x in con.values]
        psi = np.zeros(2 ** n, complex)
        psi[0] = 1
        for o in c:                                        # the state of this branch
            if o.name == "measure":
                proj = embed(n, {o.qubits[0]: P1 if vals[o.measurement] else P0})
                psi = proj @ psi
                psi /= np.linalg.norm(psi)
            elif o.name == "cpauli":
                if vals[o.measurement]:
                    psi = pauli_matrix(o.pauli) @ psi
            else:
                psi = gate_matrix(o.name, o.qubits, n) @ psi
        for _ in range(6):
            Q = random_pauli(n, rng, phase=False)
            want = int(round(np.vdot(psi, pauli_matrix(Q) @ psi).real))
            assert con.configuration.expectation(Q) == want, (trial, str(Q), want)
            assert sym.configuration.expectation(Q, outcomes=vals) == want, (trial, str(Q))
            if c.is_unitary():
                assert ult.expectation(Q, c) == want
        a = rng.randrange(n)
        p0 = con.configuration.probability(a)
        assert abs(p0 - np.vdot(psi, embed(n, {a: P0}) @ psi).real) < 1e-9
    if HAVE_STIM:
        c = ult.Circuit.random(60, 900, ALL_GATES, seed=11, measure_prob=0.1)
        cfg = ult.simulate(c, symbolic=False, seed=1).configuration
        s = stim.TableauSimulator()
        s.do_circuit(c.to_stim())                          # stim's outcomes are its own branch, so
        for _ in range(20):                                # compare on a fresh unitary circuit
            pass
        u = ult.Circuit.random(60, 900, ALL_GATES, seed=12)
        su = stim.TableauSimulator()
        su.do_circuit(u.to_stim())
        cfg = ult.StabilizerConfiguration(60).run(u)
        for _ in range(30):
            Q = random_pauli(60, rng, phase=False)
            assert cfg.expectation(Q) == su.peek_observable_expectation(stim.PauliString(str(Q))), str(Q)
            assert ult.expectation(Q, u) == cfg.expectation(Q)


def test_concrete_runs_are_branches_of_the_symbolic_run():
    rng = random.Random(77)
    for trial in range(40):
        n = rng.randint(2, 90)
        c = (random_measured_circuit(rng, n, rng.randint(1, 6)) if trial % 2 else
             ult.Circuit.random(n, 10 * n, ALL_GATES, seed=trial, measure_prob=0.1, correction_prob=0.5))
        sym = ult.simulate(c)
        con = ult.simulate(c, symbolic=False, seed=trial)
        vals = [int(v) for v in con.values]
        assert [o.random for o in con.outcomes] == [o.random for o in sym.outcomes]
        assert sym.evaluate(vals) == vals                  # same outcomes on this branch
        scfg, ccfg = sym.configuration, con.configuration
        crow = ccfg.to_paulis()
        for r in range(2 * n):                             # substituted rows = concrete rows
            assert scfg.row_with_outcomes(r, vals) == crow[r], (trial, r)


def test_concrete_runs_against_statevector():
    rng = random.Random(5)
    for trial in range(60):
        n = rng.randint(1, 6)
        gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        c = (random_measured_circuit(rng, n, rng.randint(1, 4)) if n > 1 and trial % 2 else
             ult.Circuit.random(n, rng.randint(1, 40), gates, seed=trial, measure_prob=0.3, correction_prob=0.5))
        res = ult.simulate(c, symbolic=False, seed=trial)
        vals = [int(v) for v in res.values]
        psi = np.zeros(2 ** n, complex)
        psi[0] = 1
        for o in c:
            if o.name == "measure":
                proj = embed(n, {o.qubits[0]: P1 if vals[o.measurement] else P0})
                prob = np.vdot(psi, proj @ psi).real
                expect = 0.5 if res.outcomes[o.measurement].random else 1.0
                assert abs(prob - expect) < 1e-9, (trial, prob, expect)
                psi = proj @ psi / np.sqrt(prob)
            elif o.name == "cpauli":
                if vals[o.measurement]:
                    psi = pauli_matrix(o.pauli) @ psi
            else:
                psi = gate_matrix(o.name, o.qubits, n) @ psi
        for P in res.configuration.stabilizers():
            assert np.allclose(pauli_matrix(P) @ psi, psi)


def test_sampling_matches_evaluate():
    c = ult.Circuit.random(6, 60, ALL_GATES, seed=4, measure_prob=0.25, correction_prob=0.5)
    res = ult.simulate(c)
    shots = res.sample(200, seed=0)
    for row in shots:
        assert list(row) == res.evaluate(row)


def test_c_and_python_backends_agree():
    """The C kernels and the pure-Python engine give bit-identical results,
    including sizes that straddle the 64-bit word boundaries."""
    if ult._LIB is None:
        return
    rng = random.Random(31)
    old, old_threads = ult.BACKEND, ult.get_threads()
    try:
        for n in (1, 2, 5, 31, 32, 33, 63, 64, 65, 100, 130, 257, 700):
            gates = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
            for trial in range(4):
                seed = rng.randrange(2**32)
                if n > 1 and trial == 2:
                    c = random_measured_circuit(random.Random(seed), n, 6)
                elif n > 1 and trial == 3:
                    c = sparse_wide_circuit(random.Random(seed), n, max(2, n // 4))
                else:
                    c = ult.Circuit.random(n, 12 * n + 20, gates, seed=seed, measure_prob=0.1, correction_prob=0.5)
                Q = random_pauli(n, rng)
                unitary = ult.Circuit(n)
                unitary._ops = ult.array("i", [v for o in ult.Circuit._triples(c._ops) if o[0] < ult.OP_MEASURE for v in o])
                got = {}
                for backend, threads, direct in (("c", 1, None), ("c", 8, None), ("c", 8, "0"), ("python", 1, None)):
                    ult.set_backend(backend)
                    ult.set_threads(threads)
                    if direct is None:          # "0": force the blocked gate pass of large tables
                        os.environ.pop("ULTSIM_DIRECT_MB", None)
                    else:
                        os.environ["ULTSIM_DIRECT_MB"] = direct
                    cfg = ult.simulate(c).configuration
                    con = ult.simulate(c, symbolic=False, seed=seed).configuration
                    m = cfg._m
                    got[backend, threads, direct] = (
                        cfg.X.tobytes(), cfg.Z.tobytes(), cfg.sgn.tobytes(), cfg.atau.tobytes(),
                        cfg._rec_random[:m].tobytes(), cfg._rec_value[:m].tobytes(),
                        cfg._rec_pivot[:m].tobytes(), cfg._rec_parity[:m].tobytes(),
                        con.X.tobytes(), con.Z.tobytes(), con.sgn.tobytes(), con._rec_value[:m].tobytes(),
                        str(ult.conjugate(Q, unitary)), str(ult.conjugate(Q, unitary, adjoint=True)),
                        [str(p) for p in ult.conjugate_many([Q, Q * Q], unitary, adjoint=True)])
                assert got["c", 1, None] == got["python", 1, None], (n, trial, "c vs python")
                assert got["c", 8, None] == got["python", 1, None], (n, trial, "8 threads vs python")
                assert got["c", 8, "0"] == got["python", 1, None], (n, trial, "8 threads, blocked pass, vs python")
    finally:
        os.environ.pop("ULTSIM_DIRECT_MB", None)
        ult.set_backend(old)
        ult.set_threads(old_threads)


# -----------------------------------------------------------------------------
# 4. the worked examples of the paper
# -----------------------------------------------------------------------------
def test_wide_columns_c_against_python():
    """Columns wide enough for the sparse rows and the test on the pivot lines, with sparse and
    dense rows: the C kernels against the pure Python engine, everything the run leaves behind."""
    if ult._LIB is None:
        return
    d = 420
    n = 2 * d - 1
    sparse = ult.Circuit(n)
    for q in range(d):
        sparse.h(q)
    for _ in range(3):
        for i in range(d - 1):
            sparse.cx(i, d + i)
            sparse.cx(i + 1, d + i)
        for i in range(d - 1):
            sparse.reset(d + i)
    for q in range(d):
        sparse.measure(q)
    dense = ult.Circuit.random(800, 16000, ("h", "s", "sdg", "x", "y", "z", "cx", "cz", "swap"), seed=23,
                               measure_prob=0.02, correction_prob=0.1)
    for q in range(800):
        dense.measure(q)
    old = ult.set_backend("c")
    try:
        for c in (sparse, dense):
            for symbolic in (False, True):
                out = []
                for backend in ("c", "python"):
                    ult.set_backend(backend)
                    r = ult.simulate(c, symbolic=symbolic, seed=4)
                    cfg = r.configuration
                    out.append((cfg.X.tobytes(), cfg.Z.tobytes(), cfg.sgn.tobytes(), r.values.tobytes()))
                assert out[0] == out[1], ("wide columns", symbolic)
    finally:
        ult.set_backend(old)


def test_big_tables_are_mapped_and_freed():
    """Tables above the size where they become mappings of their own: a run, a copy that goes on
    alone, repeated allocation of the same size, and the same outcomes each time."""
    if ult._LIB is None or ult.BACKEND != "c":
        return
    n = 12000
    c = ult.Circuit.random(n, 2 * n, ("h", "s", "cx"), seed=5)
    for q in range(300):
        c.measure(q)
    more = ult.Circuit(n)
    for q in range(300, 500):
        more.measure(q)
    first = None
    for _ in range(3):
        cfg = ult.StabilizerConfiguration(n, symbolic=False, seed=9)
        cfg.run(c)
        d = cfg.copy()
        d.run(more)
        cfg.run(more)
        state = (cfg.X.tobytes(), cfg.Z.tobytes(), cfg.sgn.tobytes())
        if first is None:
            first = state
        assert state == first
        assert (d.X.tobytes(), d.Z.tobytes()) == (cfg.X.tobytes(), cfg.Z.tobytes())
        del cfg, d


def test_lemma_3_5_example():
    prod, n1 = ult.pauli_product(ult.pauli("ZXI"), ult.pauli("ZZX"))
    assert prod == "-iIYX" and n1 == 1                     # D (.) D' = -i (1 x Y x X), eps = 1


def test_rule_M3_example():
    Q, D = ult.pauli("ZX"), ult.pauli("XX")                  # eq. (6)
    assert ult.commutation_index(Q, D) == 1
    assert Q * D * Q == -D


def test_example_3_7_bell_pair():
    c = ult.Circuit(2).h(0).cx(0, 1)
    cfg = ult.StabilizerConfiguration(2).run(c)
    assert cfg.destabilizers() == [ult.pauli("ZI"), ult.pauli("IX")]
    assert cfg.stabilizers() == [ult.pauli("XX"), ult.pauli("ZZ")]
    r0 = cfg.measure(0)
    assert r0.random and r0.pivot == 0
    assert cfg.destabilizers() == [ult.pauli("XX"), ult.pauli("IX")]
    assert cfg.stabilizers() == [ult.pauli("ZI"), ult.pauli("ZZ")] and cfg.row_symbols(2) == [0]
    r1 = cfg.measure(1)
    assert not r1.random and r1.value == 0 and r1.parity_symbols == [0]
    assert r1.detector() == "s1 ⊕ s0 = 0"


def test_example_3_17_repeated_parity():
    # data qubits 0, 1 in |+>|+>, ancillas 2, 3; measure Z0 Z1 twice
    c = ult.Circuit(4).h(0).h(1).cx(0, 2).cx(1, 2)
    cfg = ult.StabilizerConfiguration(4).run(c)
    assert [str(p) for p in cfg.destabilizers()] == ["+ZIII", "+IZII", "+IIXI", "+IIIX"]
    assert [str(p) for p in cfg.stabilizers()] == ["+XIXI", "+IXXI", "+ZZZI", "+IIIZ"]
    cfg.measure(2)
    assert [str(p) for p in cfg.destabilizers()] == ["+XIXI", "+IZII", "+XIII", "+IIIX"]
    assert [str(p) for p in cfg.stabilizers()] == ["+IIZI", "+XXII", "+ZZZI", "+IIIZ"]
    assert cfg.row_symbols(4) == [0]
    cfg.run(ult.Circuit(4).cx(0, 3).cx(1, 3))
    assert [str(p) for p in cfg.destabilizers()] == ["+XIXX", "+IZII", "+XIIX", "+IIIX"]
    assert [str(p) for p in cfg.stabilizers()] == ["+IIZI", "+XXII", "+ZZZI", "+ZZIZ"]
    r = cfg.measure(3)
    assert not r.random and r.detector() == "s1 ⊕ s0 = 0"


def test_ghz_parent_hamiltonian():
    c = ult.Circuit(3).h(0).cx(0, 1).cx(1, 2)
    H = ult.parent_hamiltonian(c)
    assert H[0][0] == 1.5 and H[0][1] == "+III"
    assert [str(P) for _, P in H[1:]] == ["+XXX", "+ZZI", "+IZZ"]
    assert all(coef == -0.5 for coef, _ in H[1:])
    n = 8                                                  # n-qubit GHZ
    c = ult.Circuit(n).h(0)
    for j in range(n - 1):
        c.cx(j, j + 1)
    gens = ult.stabilizer_generators(c)
    assert gens[0] == "+" + "X" * n
    for j in range(1, n):
        assert gens[j] == "+" + "I" * (j - 1) + "ZZ" + "I" * (n - j - 1)


def test_graph_state_generators():
    rng = random.Random(8)
    n = 9
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.35]
    c = ult.Circuit(n)
    for q in range(n):
        c.h(q)
    for i, j in edges:
        c.cz(i, j)
    for strict in (False, True):
        gens = ult.stabilizer_generators(c.expand_to_generators() if strict else c)
        for j in range(n):
            expect = ["I"] * n
            expect[j] = "X"
            for a, b in edges:
                if j in (a, b):
                    expect[b if a == j else a] = "Z"
            assert gens[j] == "+" + "".join(expect)


# -----------------------------------------------------------------------------
# 5. Qiskit
# -----------------------------------------------------------------------------
def test_qiskit_pauli_evolve():
    if not HAVE_QISKIT:
        return
    rng = random.Random(42)
    for n, t in [(5, 50), (40, 2000), (120, 5000)]:
        c = ult.Circuit.random(n, t, ALL_GATES, seed=n)
        qc = c.to_qiskit()
        assert ult.Circuit.from_qiskit(qc).to_instructions() == c.to_instructions()
        for _ in range(5):
            Q = random_pauli(n, rng)
            assert Q.to_qiskit().evolve(qc, frame="s") == ult.conjugate(Q, c).to_qiskit()
            assert Q.to_qiskit().evolve(qc, frame="h") == ult.conjugate(Q, c, adjoint=True).to_qiskit()


def test_qiskit_clifford_tableau():
    if not HAVE_QISKIT:
        return
    for n, t in [(3, 30), (30, 1000), (80, 4000)]:
        c = ult.Circuit.random(n, t, ALL_GATES, seed=t)
        cliff = Clifford(c.to_qiskit())
        xb, zb, k = ult.StabilizerConfiguration(n).run(c).to_arrays()
        assert np.array_equal(xb[:n], cliff.destab_x) and np.array_equal(zb[:n], cliff.destab_z)
        assert np.array_equal(xb[n:], cliff.stab_x) and np.array_equal(zb[n:], cliff.stab_z)
        assert np.array_equal(k[:n] // 2, cliff.destab_phase) and np.array_equal(k[n:] // 2, cliff.stab_phase)


def test_qiskit_measurement_distribution():
    if not HAVE_QISKIT:
        return
    rng = random.Random(9)
    for _ in range(20):
        n = rng.randint(2, 7)
        c = ult.Circuit.random(n, rng.randint(5, 60), ALL_GATES, seed=rng.randrange(2**32))
        probs = StabilizerState(c.to_qiskit()).probabilities_dict()
        support_qiskit = {key[::-1] for key, p in probs.items() if p > 1e-12}
        m = c.copy()
        for q in range(n):
            m.measure(q)
        res = ult.simulate(m)
        rand = [o.index for o in res.outcomes if o.random]
        ours = {"".join(map(str, res.evaluate(dict(zip(rand, bits)))))
                for bits in itertools.product((0, 1), repeat=len(rand))}
        assert ours == support_qiskit
        assert all(abs(p - 2.0 ** -len(rand)) < 1e-9 for p in probs.values() if p > 1e-12)


# -----------------------------------------------------------------------------
# 6. stim
# -----------------------------------------------------------------------------
def test_stim_pauli_and_tableau():
    if not HAVE_STIM:
        return
    rng = random.Random(77)
    for n, t in [(50, 3000), (500, 30000)]:
        c = ult.Circuit.random(n, t, ALL_GATES, seed=t)
        sc = c.to_stim()
        for _ in range(3):
            Q = random_pauli(n, rng, phase=False)
            ref = stim.PauliString(str(Q)).after(sc)
            got = ult.conjugate(Q, c)
            assert str(ref).replace("_", "I") == str(got), (str(ref), str(got))
        T = stim.Tableau.from_circuit(sc)
        cfg = ult.StabilizerConfiguration(n).run(c)
        for q in rng.sample(range(n), 10):
            assert str(T.x_output(q)).replace("_", "I") == str(cfg.destabilizer(q))
            assert str(T.z_output(q)).replace("_", "I") == str(cfg.stabilizer(q))


def gf2_rank(rows):
    rows = [int("".join(map(str, r)), 2) for r in rows]
    rank = 0
    for bit in reversed(range(max((r.bit_length() for r in rows), default=0))):
        piv = next((r for r in rows if (r >> bit) & 1), None)
        if piv is None:
            continue
        rows = [r ^ piv if (r >> bit) & 1 else r for r in rows if r != piv]
        rank += 1
    return rank


def test_from_stim():
    """stim -> ultsim: a round trip of our own circuits, and stim's generated surface-code
    memory circuits, whose detectors (from the symbolic run) must hold on stim's samples."""
    if not HAVE_STIM:
        return
    rng = random.Random(3)
    for trial in range(10):
        n = rng.randint(2, 12)
        c = ult.Circuit.random(n, rng.randint(5, 60), ALL_GATES, seed=trial, measure_prob=0.2, correction_prob=0.5)
        back = ult.Circuit.from_stim(c.to_stim())
        assert np.array_equal(back.ops_array(), c.ops_array()) and back._paulis == c._paulis
        assert back.stim_record == list(range(c.num_measurements))
    for d, rounds in ((3, 3), (5, 2), (5, 5)):
        sc = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds)
        c = ult.Circuit.from_stim(sc)
        assert len(c.stim_record) == sc.num_measurements
        res = ult.simulate(c)
        outcomes = res.outcomes
        shots = sc.compile_sampler(seed=d).sample(200).astype(np.uint8)
        rec = c.stim_record
        for row in shots[:50]:                             # every stim shot is a branch of our run
            full = [0] * len(outcomes)
            for j, v in zip(rec, row):
                full[j] = int(v)
            got = res.evaluate(full)
            assert [got[j] for j in rec] == [int(v) for v in row]
        # the surface-code detectors of stim's circuit are parities that our run fixes
        dets = sc.compile_detector_sampler(seed=1).sample(100)
        assert not dets.any()                              # noiseless: stim's detectors are all 0
        con = ult.simulate(c, symbolic=False, seed=7)
        vals = [int(x) for x in con.values]
        assert res.evaluate(vals) == vals


def test_stim_detectors_hold_on_stim_samples():
    if not HAVE_STIM:
        return
    for seed in range(6):
        c = ult.Circuit.random(25, 600, ALL_GATES, seed=seed, measure_prob=0.15, correction_prob=0.5)
        res = ult.simulate(c)
        shots = c.to_stim().compile_sampler(seed=seed).sample(400).astype(np.uint8)
        for o in res.outcomes:                              # every detector holds on every stim shot
            if not o.random:
                pred = (o.value + shots[:, o.parity_symbols].sum(axis=1)) & 1
                assert np.array_equal(pred, shots[:, o.index]), o.expression()
        # the stim outcomes span an affine space of dimension = number of M2 measurements
        assert gf2_rank((shots ^ shots[0])[1:]) == res.num_random


def test_streamed_random_circuit():
    """conjugate_random (gates generated on the fly in C) equals conjugate() on the same
    circuit built explicitly by Circuit.random_stream, for both backends, and chunked runs
    continue the same circuit."""
    rng = random.Random(5)
    for n, t in ((2, 60), (5, 300), (100, 2000), (257, 5000)):
        gs = ALL_GATES if n > 1 else ("h", "s", "sdg", "x", "y", "z")
        Q = random_pauli(n, rng)
        seed = rng.randrange(2**64)
        c = ult.Circuit.random_stream(n, t, gs, seed)
        assert c.num_gates == t
        want = ult.conjugate(Q, c)
        assert ult.conjugate_random(Q, t, gs, seed) == want, (n, t)
        state = [seed]                                      # two chunks: the same circuit
        half = ult.conjugate_random(Q, t // 2, gs, state=state)
        assert ult.conjugate_random(half, t - t // 2, gs, state=state) == want, (n, t, "chunked")


def test_extension_and_ctypes_builds_agree():
    """The compiled extension and the one-file ctypes build give the same records and
    configuration (the extension draws the concrete outcomes with its own generator, so
    the comparison is on the symbolic run, whose result is unique, and on a shot checked
    to be one of its branches)."""
    if ult._EXT is None:
        return
    import subprocess
    import sys as _sys
    code = (
        "import numpy as np, ultsim as ult\n"
        "assert ult._EXT is None\n"
        "c = ult.Circuit.random(70, 900, ('h', 's', 'sdg', 'x', 'y', 'z', 'cx', 'cz', 'swap'), seed=11, measure_prob=0.15, correction_prob=0.5)\n"
        "r = ult.simulate(c); cfg = r.configuration; m = cfg._m; Wa = (int(cfg._nsym[0]) + 63) >> 6\n"
        "print(repr((cfg.X.tobytes().hex(), cfg.Z.tobytes().hex(), cfg.sgn.tobytes().hex(), cfg.atau[:, :Wa].tobytes().hex(),\n"
        "            cfg._rec_random[:m].tobytes().hex(), cfg._rec_value[:m].tobytes().hex(), cfg._rec_pivot[:m].tobytes().hex(),\n"
        "            cfg._rec_parity[:m, :Wa].tobytes().hex())))\n")
    env = dict(os.environ, ULTSIM_EXT="0", ULTSIM_BACKEND="")
    out = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr[-2000:]
    theirs = eval(out.stdout.strip())
    c = ult.Circuit.random(70, 900, ("h", "s", "sdg", "x", "y", "z", "cx", "cz", "swap"), seed=11, measure_prob=0.15, correction_prob=0.5)
    r = ult.simulate(c)
    cfg = r.configuration
    m = cfg._m
    Wa = (int(cfg._nsym[0]) + 63) >> 6
    ours = (cfg.X.tobytes().hex(), cfg.Z.tobytes().hex(), cfg.sgn.tobytes().hex(), cfg.atau[:, :Wa].tobytes().hex(),
            cfg._rec_random[:m].tobytes().hex(), cfg._rec_value[:m].tobytes().hex(), cfg._rec_pivot[:m].tobytes().hex(),
            cfg._rec_parity[:m, :Wa].tobytes().hex())
    assert ours == theirs, "extension and ctypes builds disagree"
    shot = ult.simulate(c, symbolic=False, seed=3).values.tolist()
    assert r.evaluate(shot) == shot


# -----------------------------------------------------------------------------

def _copy_check():
    """Copy a symbolic and a concrete configuration, run the copy and the original further.
    Symbolic: copy and original end identical.  Concrete: each is a branch of the symbolic
    run of the whole circuit (the ctypes build gives the copy a generator of its own, the
    extension copies the generator's state: the outcomes may differ, the branch must hold).
    Returns the copies' stabilizers (symbolic, concrete) for a cross-build comparison."""
    out = []
    c = ult.Circuit(4); c.h(0); c.cx(0, 1); c.measure(0); c.h(2); c.cx(2, 3); c.measure(2); c.s(3)
    more = ult.Circuit(4); more.h(1); more.measure(1); more.cx(3, 0); more.measure(0); more.measure(3)
    whole = c.copy(); whole.extend(more)
    reference = ult.simulate(whole, symbolic=True, seed=5).record
    for symbolic in (True, False):
        cfg = ult.simulate(c, symbolic=symbolic, seed=5).configuration
        before = [str(s) for s in cfg.stabilizers()]
        d = cfg.copy()
        d.run(more)
        assert [str(s) for s in cfg.stabilizers()] == before, "the original moved when the copy ran"
        cfg.run(more)
        assert cfg._m == d._m == reference.num_measurements
        for e in (cfg, d):
            vals = [int(x) for x in e._rec_value[:e._m]]
            assert reference.evaluate(vals) == vals, "not a branch of the symbolic run"
        if symbolic:
            Wa = (int(cfg._nsym[0]) + 63) >> 6
            assert [str(s) for s in cfg.stabilizers()] == [str(s) for s in d.stabilizers()]
            assert int(cfg._nsym[0]) == int(d._nsym[0])
            assert np.array_equal(cfg._rec_value[:cfg._m], d._rec_value[:d._m])
            assert np.array_equal(cfg._rec_random[:cfg._m], d._rec_random[:d._m])
            assert np.array_equal(cfg._rec_parity[:cfg._m, :Wa], d._rec_parity[:d._m, :Wa])
            assert np.array_equal(cfg.atau[:, :Wa], d.atau[:, :Wa])
        out.append([str(s) for s in d.stabilizers()])
    return out


def test_configuration_copy_on_both_builds():
    """StabilizerConfiguration.copy() is a deep, independent copy on the extension build and
    on the ctypes build (where the symbolic rows and the record parity are real buffers that
    the copy must carry too): the copy and the original run on identically, and neither moves
    when the other runs.  The symbolic result is the same on both builds."""
    ours = _copy_check()
    if ult._EXT is None:
        return
    import subprocess
    import sys as _sys
    env = dict(os.environ, ULTSIM_EXT="0", ULTSIM_BACKEND="")
    out = subprocess.run([_sys.executable, "-c", "import test_ultsim; print(repr(test_ultsim._copy_check()))"],
                         capture_output=True, text=True, env=env, cwd=str(HERE))
    assert out.returncode == 0, out.stderr[-2000:]
    theirs = eval(out.stdout.strip().splitlines()[-1])
    assert theirs[0] == ours[0], (theirs[0], ours[0])      # the symbolic run is unique across builds


if __name__ == "__main__":
    import sys
    import time
    backends = ["c", "python"] if ult._LIB is not None else ["python"]
    print(f"qiskit available: {HAVE_QISKIT}   stim available: {HAVE_STIM}   backends: {backends}")
    failed = 0
    for backend in backends:
        ult.set_backend(backend)
        print(f"--- backend: {backend}")
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                t0 = time.perf_counter()
                try:
                    fn()
                    print(f"PASS  {name}  ({time.perf_counter() - t0:.2f}s)")
                except Exception as exc:          # report and continue
                    failed += 1
                    print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print("all tests passed" if not failed else f"{failed} test(s) failed")
    sys.exit(1 if failed else 0)
