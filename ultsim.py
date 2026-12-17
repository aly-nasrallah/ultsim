"""
ultsim -- ultra-fast simulator for Clifford (stabilizer) circuits, built on the
canonical ZX rewrite system of

    A. Nasrallah and Y. Kholodov,
    "ultsim: an ultra-fast simulator of stabilizer circuits with measurement,
    built on canonical ZX rewriting".

The Heisenberg rules appeared in the preprint arXiv:2301.05717.

What is implemented
-------------------
* The Heisenberg rewrite system R_H of Table 1: the scheme rules A1, H1-H3,
  PH1-PH3, R1-R15 for the generators H, P (= S) and C(X) (= CX), and N1-N3
  for products of Pauli boxes and scalars.  A Heisenberg diagram (eq. 1)

        lambda . C_k ... C_1  Q  C_1^dag ... C_k^dag

  is reduced to its unique normal form lambda' Q' = U Q U^dag, U = C_k ... C_1.
  C_1 is the FIRST gate in time: it is the innermost conjugate pair and is
  rewritten first.  (`conjugate`, `HeisenbergDiagram`)
* Stabilizer configurations (Def. 3.1): the 2n rows Dx_i = U X_i U^dag and
  Dz_i = U Z_i U^dag, rule G, and the measurement rules M0-M3 (Def. 3.6) with
  symbolic outcomes and detectors (Def. 3.14, Prop. 3.15, Cor. 3.16).
  (`StabilizerConfiguration`, `simulate`)
* Parent Hamiltonians of stabilizer states (arXiv:2301.05717).

Clifford gates only: h, s (= P), sdg (= P^dag), x, y, z, cx (= C(X)), cz, swap,
measure, and Pauli corrections controlled by a measurement outcome.  T gates and
other non-Clifford gates are rejected on purpose.

Speed
-----
The sequential loops (one rewrite per conjugate pair, rule G on all rows, rules
M1-M3) run in C (ultsim_kernels.c), compiled automatically on first import and
called through ctypes, so a C compiler is required.  The same algorithms are
kept in pure Python as a reference for the tests.  `BACKEND` tells which engine
is active; `set_backend` switches.
Long runs of gates and large measurements use several threads (`set_threads`;
default: the performance cores, or $ULTSIM_THREADS).

A stabilizer configuration is stored column by column, and read column-wise its
bits are the adjoint diagrams U^dag Z_q U, U^dag X_q U (the symplectic inverse of a
tableau is its transpose).  The scalars kept are those of the adjoint diagrams,
which makes a deterministic measurement (rule M1) an O(1) read and lets rule M2
update the columns independently, batching consecutive measurements.  The rows
Dx_i, Dz_i of Def. 3.1 with their scalars are available on demand.

How the conjugate pairs are indexed
-----------------------------------
Every operation is stored with its position in the circuit and its qubits
(control first for cx).  The rewriter never reconstructs a gate from a drawing:
the k-th conjugate pair is (C_k, C_k^dag) and its support is read from the
stored operation.  Drawings use an ASAP layering in which a gate is placed
strictly after the previous gate on each of its wires, and
every two-qubit gate in a layer carries its own label, so several C(X) boxes in
one column cannot be confused.

Conventions
-----------
* Pauli labels: character q acts on qubit q ("XIZ" = X on qubit 0, Z on qubit 2).
  Qiskit writes labels the other way round; see PauliString.to_qiskit_label().
* A Pauli box is coded by its symplectic bits, code = x | (z << 1):
  I = 0, X = 1, Z = 2, Y = 3.  Scalars lambda in {+1, +i, -1, -i} are stored as
  the exponent k of lambda = i**k.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import random as _random
import subprocess
import sys
import warnings
from array import array
from dataclasses import dataclass
from itertools import product as _product
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "PauliString", "pauli", "pauli_product", "commutation_index",
    "Circuit", "Operation", "NonCliffordGateError",
    "TABLE1", "RULES", "GENERATOR_DECOMPOSITION",
    "conjugate", "conjugate_many", "expectation", "HeisenbergDiagram", "RewriteStep", "RewriteResult",
    "PauliRows", "StabilizerConfiguration", "Outcome", "SimulationResult", "simulate",
    "stabilizer_generators", "parent_hamiltonian",
    "BACKEND", "set_backend", "build_kernels", "set_threads", "get_threads",
]

# =============================================================================
# 1. Pauli boxes, scalars and Pauli strings (normal forms, Prop. 2.7)
# =============================================================================

I_CODE, X_CODE, Z_CODE, Y_CODE = 0, 1, 2, 3
LETTERS = "IXZY"                      # LETTERS[code]
CODE_OF = {"I": 0, "X": 1, "Z": 2, "Y": 3, "1": 0}
_PREFIX = ("+", "+i", "-", "-i")      # lambda = i**k

# Rules N1/N2 on one wire: sigma_a sigma_b = i**k sigma_(a xor b).
# N2: equal boxes cancel (k = 0).  N1: XY = iZ, YZ = iX, ZX = iY, reversed order gives -i.
_MUL_PHASE = [[0] * 4 for _ in range(4)]
for (_a, _b), _k in {("X", "Y"): 1, ("Y", "Z"): 1, ("Z", "X"): 1,
                     ("Y", "X"): 3, ("Z", "Y"): 3, ("X", "Z"): 3}.items():
    _MUL_PHASE[CODE_OF[_a]][CODE_OF[_b]] = _k
_MUL_PHASE_FLAT = np.array([_MUL_PHASE[a][b] for a in range(4) for b in range(4)], np.int64)


def _parse_label(label: str) -> tuple[int, bytearray]:
    s = label.replace(" ", "").replace("⊗", "").replace("*", "")
    k = 0
    if s and s[0] in "+-":
        k = 2 if s[0] == "-" else 0
        s = s[1:]
    if s[:1] in ("i", "j"):
        k += 1
        s = s[1:]
    try:
        codes = bytearray(CODE_OF[ch] for ch in s.upper())
    except KeyError as exc:
        raise ValueError(f"invalid Pauli label {label!r}") from exc
    return k & 3, codes


class PauliString:
    """A normal form  lambda . sigma_0 x ... x sigma_{n-1},  lambda in {+1, +i, -1, -i}.

    `codes[q]` is the Pauli box on wire q (0=I, 1=X, 2=Z, 3=Y), `phase` the
    exponent k of lambda = i**k.
    """

    __slots__ = ("codes", "phase")

    def __init__(self, label: str = ""):
        self.phase, self.codes = _parse_label(label)

    @classmethod
    def from_codes(cls, codes, phase: int = 0) -> "PauliString":
        p = cls.__new__(cls)
        p.codes = bytearray(codes)
        p.phase = int(phase) & 3
        return p

    @classmethod
    def _adopt(cls, codes: bytearray, phase: int = 0) -> "PauliString":
        """from_codes without the copy: `codes` becomes the string's own buffer."""
        p = cls.__new__(cls)
        p.codes = codes
        p.phase = int(phase) & 3
        return p

    @classmethod
    def identity(cls, n: int) -> "PauliString":
        return cls.from_codes(bytes(n))

    @classmethod
    def single(cls, n: int, qubit: int, letter: str) -> "PauliString":
        """The string with `letter` on `qubit` and identity elsewhere, e.g. Z_j."""
        codes = bytearray(n)
        codes[qubit] = CODE_OF[letter.upper()]
        return cls.from_codes(codes)

    # -- basic properties -----------------------------------------------------
    @property
    def num_qubits(self) -> int:
        return len(self.codes)

    @property
    def letters(self) -> str:
        return "".join(LETTERS[c] for c in self.codes)

    @property
    def sign(self) -> complex:
        return (1, 1j, -1, -1j)[self.phase]

    def support(self) -> list[tuple[int, int]]:
        """[(qubit, code)] for the non-identity boxes."""
        codes = np.frombuffer(bytes(self.codes), np.uint8)
        idx = np.flatnonzero(codes)
        return list(zip(idx.tolist(), codes[idx].tolist()))

    def weight(self) -> int:
        return sum(1 for c in self.codes if c)

    def is_hermitian(self) -> bool:
        return self.phase % 2 == 0

    def copy(self) -> "PauliString":
        return PauliString.from_codes(self.codes, self.phase)

    # -- algebra (rule M0 = N1, N2, N3 wire by wire) ---------------------------
    def __mul__(self, other: "PauliString") -> "PauliString":
        return pauli_product(self, other)[0]

    def __neg__(self) -> "PauliString":
        return PauliString.from_codes(self.codes, self.phase + 2)

    def commutes_with(self, other: "PauliString") -> bool:
        return commutation_index(self, other) == 0

    # -- comparison / printing --------------------------------------------------
    def __eq__(self, other) -> bool:
        if isinstance(other, str):
            other = PauliString(other)
        return isinstance(other, PauliString) and self.phase == other.phase and self.codes == other.codes

    def __hash__(self) -> int:
        return hash((self.phase, bytes(self.codes)))

    def __str__(self) -> str:
        return _PREFIX[self.phase] + self.letters

    def __repr__(self) -> str:
        return f"PauliString('{self}')"

    def to_label(self) -> str:
        return str(self)

    # -- Qiskit interoperability (Qiskit labels put qubit 0 on the right) ---------
    def to_qiskit_label(self) -> str:
        return ("", "i", "-", "-i")[self.phase] + self.letters[::-1]

    def to_qiskit(self):
        from qiskit.quantum_info import Pauli
        return Pauli(self.to_qiskit_label())

    @classmethod
    def from_qiskit(cls, p) -> "PauliString":
        label = p.to_label()
        k = 0
        if label.startswith("-"):
            k, label = 2, label[1:]
        if label.startswith("i"):
            k, label = k + 1, label[1:]
        return cls.from_codes(bytearray(CODE_OF[ch] for ch in label[::-1]), k)


def pauli(label: str) -> PauliString:
    """Shorthand: pauli("-XIZ")."""
    return PauliString(label)


def pauli_product(D: PauliString, Dp: PauliString) -> tuple[PauliString, int]:
    """D (.) D' by rule M0 (N1, N2 on each wire, N3 for the scalars), Lemma 3.3.

    Returns (D (.) D', number of wires on which N1 fired).  The parity of the
    second number is the commutation index epsilon(D, D') of Lemma 3.5.
    """
    if D.num_qubits != Dp.num_qubits:
        raise ValueError("Pauli strings act on different numbers of qubits")
    a = np.frombuffer(bytes(D.codes), np.uint8)
    b = np.frombuffer(bytes(Dp.codes), np.uint8)
    ph = _MUL_PHASE_FLAT[(a.astype(np.intp) << 2) | b]
    n1 = int(np.count_nonzero(ph))
    k = D.phase + Dp.phase + int(ph.sum())
    return PauliString.from_codes((a ^ b).tobytes(), k), n1


def commutation_index(D: PauliString, Dp: PauliString) -> int:
    """epsilon(D, D') of Def. 3.4: parity of the wires with distinct non-identity boxes."""
    return pauli_product(D, Dp)[1] & 1


def _as_pauli(Q, n: int) -> PauliString:
    P = Q if isinstance(Q, PauliString) else PauliString(Q)
    if P.num_qubits != n:
        raise ValueError(f"Pauli string has {P.num_qubits} qubits, circuit has {n}")
    return P


def _sparse_pauli(Q, n: int) -> tuple[tuple, bytes]:
    """(qubits, codes) of the non-identity boxes of Q, which may be a PauliString, a
    label, a dict {qubit: letter or code} or pairs (qubit, letter or code).  The sparse
    form keeps a correction on a few qubits small whatever the circuit size."""
    if isinstance(Q, (PauliString, str)):
        sup = _as_pauli(Q, n).support()
    else:
        items = Q.items() if isinstance(Q, dict) else list(Q)
        sup = []
        for q, c in items:
            q = int(q)
            if not 0 <= q < n:
                raise IndexError(f"qubit {q} out of range for {n} qubits")
            c = CODE_OF[c.upper()] if isinstance(c, str) else int(c)
            if not 0 <= c <= 3:
                raise ValueError(f"Pauli code {c} is not one of 0..3")
            if c:
                sup.append((q, c))
        sup.sort()
        if len({q for q, _ in sup}) != len(sup):
            raise ValueError("a qubit appears twice in the Pauli string")
    return tuple(q for q, _ in sup), bytes(c for _, c in sup)


def _dense_pauli(sparse: tuple, n: int) -> PauliString:
    codes = bytearray(n)
    for q, c in zip(*sparse):
        codes[q] = c
    return PauliString.from_codes(codes)


def _flat_paulis(paulis: list) -> tuple:
    """Flat (qubits, codes, offsets) arrays of sparse Pauli strings for the C kernels."""
    offsets = np.zeros(len(paulis) + 1, np.int64)
    if not paulis:
        return _EMPTY_PQ, _EMPTY_PC, offsets
    offsets[1:] = np.cumsum([len(qs) for qs, _ in paulis])
    pq = np.fromiter((q for qs, _ in paulis for q in qs), np.int32, int(offsets[-1]))
    pc = np.frombuffer(b"".join(cs for _, cs in paulis), np.uint8)
    return pq, pc, offsets


_EMPTY_PQ = np.zeros(1, np.int32)
_EMPTY_PC = np.zeros(1, np.uint8)
_EMPTY_BITS = np.zeros(1, np.int8)
_EMPTY_BITS_PTR = _EMPTY_BITS.ctypes.data


# =============================================================================
# 2. The rules of Table 1
# =============================================================================

# Table 1 of the paper, verbatim:   C Q C^dag  ->  sign . Q'      (name, sign, Q')
TABLE1 = {
    "h": {"Z": ("H1", +1, "X"), "X": ("H2", +1, "Z"), "Y": ("H3", -1, "Y")},
    "s": {"X": ("PH1", +1, "Y"), "Z": ("PH2", +1, "Z"), "Y": ("PH3", -1, "X")},
    "cx": {
        "XI": ("R1", +1, "XX"), "IX": ("R2", +1, "IX"), "XX": ("R3", +1, "XI"),
        "ZI": ("R4", +1, "ZI"), "IZ": ("R5", +1, "ZZ"), "ZZ": ("R6", +1, "IZ"),
        "ZX": ("R7", +1, "ZX"), "XZ": ("R8", -1, "YY"), "YI": ("R9", +1, "YX"),
        "IY": ("R10", +1, "ZY"), "YY": ("R11", -1, "XZ"), "XY": ("R12", +1, "YZ"),
        "YX": ("R13", +1, "YI"), "YZ": ("R14", +1, "XY"), "ZY": ("R15", +1, "IY"),
    },
}

# The other Clifford gates written over the generators {H, P, C(X)} (Section 2.5),
# as (generator, local qubits...) in time order.  All identities are exact.
GENERATOR_DECOMPOSITION = {
    "sdg": [("s", 0), ("s", 0), ("s", 0)],                            # P^dag = P^3
    "z": [("s", 0), ("s", 0)],                                        # Z = P^2
    "x": [("h", 0), ("s", 0), ("s", 0), ("h", 0)],                    # X = H P^2 H
    "y": [("s", 0), ("s", 0), ("h", 0), ("s", 0), ("s", 0), ("h", 0)],  # Y = i X Z
    "cz": [("h", 1), ("cx", 0, 1), ("h", 1)],                         # (1 x H) C(X) (1 x H)
    "swap": [("cx", 0, 1), ("cx", 1, 0), ("cx", 0, 1)],
}


def _build_rules() -> dict:
    """RULES[gate][Q] = (rule name, k, Q') with  C Q C^dag = i**k Q'  (k in {0, 2})."""
    rules = {}
    for g in ("h", "s"):
        tab = {"I": ("A1", 0, "I")}
        for q, (name, sgn, out) in TABLE1[g].items():
            tab[q] = (name, 0 if sgn > 0 else 2, out)
        rules[g] = tab
    tab = {"II": ("A1", 0, "II")}
    for q, (name, sgn, out) in TABLE1["cx"].items():
        tab[q] = (name, 0 if sgn > 0 else 2, out)
    rules["cx"] = tab
    # Derived gates: compose the generator rules (sound because each step is).
    for g, seq in GENERATOR_DECOMPOSITION.items():
        arity = 2 if g in ("cz", "swap") else 1
        tab = {}
        for lab in _product("IXYZ", repeat=arity):
            q_in = "".join(lab)
            cur, k = list(q_in), 0
            for gen, *qs in seq:
                _, kk, out = rules[gen]["".join(cur[q] for q in qs)]
                for q, ch in zip(qs, out):
                    cur[q] = ch
                k += kk
            q_out = "".join(cur)
            name = "A1" if set(q_in) == {"I"} else f"{g}[{q_in}]"
            tab[q_in] = (name, k & 3, q_out)
        rules[g] = tab
    return rules


RULES = _build_rules()

# -- opcodes (shared with ultsim_kernels.c) ----------------------------------------
OP_H, OP_S, OP_SDG, OP_X, OP_Y, OP_Z, OP_CX, OP_CZ, OP_SWAP, OP_MEASURE, OP_CPAULI = range(11)
_GATE_OPCODE = {"h": OP_H, "s": OP_S, "sdg": OP_SDG, "x": OP_X, "y": OP_Y, "z": OP_Z,
                "cx": OP_CX, "cz": OP_CZ, "swap": OP_SWAP}
_OPCODE_NAME = {v: k for k, v in _GATE_OPCODE.items()}
_OPCODE_NAME.update({OP_MEASURE: "measure", OP_CPAULI: "cpauli"})
_TWO_QUBIT = (OP_CX, OP_CZ, OP_SWAP)
_DAGGER_OPCODE = {OP_S: OP_SDG, OP_SDG: OP_S}
_ALIASES = {"p": "s", "pdg": "sdg", "p†": "sdg", "sdag": "sdg", "s_dag": "sdg",
            "cnot": "cx", "c(x)": "cx"}
_IGNORED = {"id", "i", "barrier", "delay"}


class NonCliffordGateError(ValueError):
    """Raised for gates outside the Clifford group (e.g. T)."""


def _gate_opcode(name: str) -> int:
    key = name.lower()
    key = _ALIASES.get(key, key)
    if key in _GATE_OPCODE:
        return _GATE_OPCODE[key]
    raise NonCliffordGateError(
        f"gate {name!r} is not supported: this simulator is restricted to Clifford gates "
        f"{sorted(_GATE_OPCODE)} (non-Clifford gates such as T are not handled here)")


def _build_fast_tables(dagger: bool = False):
    """Flat lookup tables of RULES for the inner loop of `conjugate`."""
    sq_code, sq_ph = bytearray(24), [0] * 24
    for op in range(OP_CX):
        src = _DAGGER_OPCODE.get(op, op) if dagger else op
        for c in range(4):
            _, k, out = RULES[_OPCODE_NAME[src]][LETTERS[c]]
            sq_code[(op << 2) | c] = CODE_OF[out]
            sq_ph[(op << 2) | c] = k
    tq_a, tq_b, tq_ph = bytearray(48), bytearray(48), [0] * 48
    for op in _TWO_QUBIT:
        for ca in range(4):
            for cb in range(4):
                _, k, out = RULES[_OPCODE_NAME[op]][LETTERS[ca] + LETTERS[cb]]
                j = ((op - OP_CX) << 4) | (ca << 2) | cb
                tq_a[j], tq_b[j], tq_ph[j] = CODE_OF[out[0]], CODE_OF[out[1]], k
    return bytes(sq_code), tuple(sq_ph), bytes(tq_a), bytes(tq_b), tuple(tq_ph)


_FAST = _build_fast_tables()
_FAST_DAGGER = _build_fast_tables(dagger=True)


def _flat_tables(t) -> np.ndarray:
    """The same tables as one 192-byte buffer for the C kernel."""
    return np.frombuffer(t[0] + bytes(t[1]) + t[2] + t[3] + bytes(t[4]), np.uint8).copy()


_TABLES_C = _flat_tables(_FAST)
_TABLES_C_DAGGER = _flat_tables(_FAST_DAGGER)


# =============================================================================
# 3. C kernels (ultsim_kernels.c), with a pure-Python reference
# =============================================================================

_HERE = Path(__file__).resolve().parent
_KERNEL_SRC = _HERE / "ultsim_kernels.c"
_LIB_NAME = "_ultsim_kernels" + (".dll" if sys.platform == "win32" else ".so")


def _kernel_lib_path() -> Path:
    if os.access(_HERE, os.W_OK):
        return _HERE / _LIB_NAME
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ultsim"
    cache.mkdir(parents=True, exist_ok=True)
    return cache / _LIB_NAME


def build_kernels(force: bool = False, verbose: bool = False) -> Path | None:
    """Compile ultsim_kernels.c into a shared library (cc -O3 -shared -fPIC).

    The compiler is $CC (default `cc`).  Returns the library path, or None when
    no compiler worked (ultsim then runs in pure Python).
    """
    lib = _kernel_lib_path()
    if not force and lib.exists() and lib.stat().st_mtime >= _KERNEL_SRC.stat().st_mtime:
        return lib
    cc = os.environ.get("CC", "cc")
    tmp = lib.with_name(f"{lib.name}.{os.getpid()}.tmp")
    errors = []
    for extra in (["-march=native"], ["-mcpu=native"], []):
        cmd = [cc, "-O3", "-std=c99", "-shared", "-fPIC", "-pthread", *extra, "-o", str(tmp), str(_KERNEL_SRC)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:
            errors.append(f"{cc}: {exc}")
            break
        if res.returncode == 0:
            os.replace(tmp, lib)
            if verbose:
                print("built", lib, "with", " ".join(cmd))
            return lib
        errors.append(res.stderr.strip())
    if tmp.exists():
        tmp.unlink()
    if verbose:
        print("could not build the C kernels:\n" + "\n".join(errors))
    return None


_EXT_SRC = _HERE / "ultsim_ext.c"
_EXT = None                       # the extension module, when it built (see build_extension)


def _ext_path() -> Path:
    import sysconfig
    name = "_ultsim_ext" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
    return _HERE / name if os.access(_HERE, os.W_OK) else _kernel_lib_path().with_name(name)


def build_extension(force: bool = False, verbose: bool = False) -> Path | None:
    """Compile ultsim_ext.c with the kernels into a Python extension module: the Python
    side of a configuration (buffers, record growth, the call) in C.  Needs the Python
    headers; without them ultsim uses the one-file ctypes build.  Returns the module path
    or None."""
    import sysconfig
    inc = sysconfig.get_paths().get("include")
    if not inc or not (Path(inc) / "Python.h").exists() or not _EXT_SRC.exists():
        return None
    lib = _ext_path()
    newest = max(_KERNEL_SRC.stat().st_mtime, _EXT_SRC.stat().st_mtime)
    if not force and lib.exists() and lib.stat().st_mtime >= newest:
        return lib
    cc = os.environ.get("CC", "cc")
    tmp = lib.with_name(f"{lib.name}.{os.getpid()}.tmp")
    link = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []
    errors = []
    for extra in (["-march=native"], ["-mcpu=native"], []):
        cmd = [cc, "-O3", "-std=c99", "-shared", "-fPIC", "-pthread", *extra, *link, "-I", inc,
               "-o", str(tmp), str(_EXT_SRC), str(_KERNEL_SRC)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:
            errors.append(f"{cc}: {exc}")
            break
        if res.returncode == 0:
            os.replace(tmp, lib)
            if verbose:
                print("built", lib, "with", " ".join(cmd))
            return lib
        errors.append(res.stderr.strip())
    if tmp.exists():
        tmp.unlink()
    if verbose:
        print("could not build the extension (falling back to ctypes):\n" + "\n".join(errors))
    return None


def _load_kernels():
    global _EXT
    if os.environ.get("ULTSIM_BACKEND", "").lower() == "python":
        return None
    lib = None
    if os.environ.get("ULTSIM_EXT", "1") != "0":        # ULTSIM_EXT=0: the one-file ctypes build only
        path = build_extension()
        if path is not None:
            try:
                spec = importlib.util.spec_from_file_location("_ultsim_ext", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                lib = ctypes.CDLL(str(path))            # the same object file: one copy of the kernels
                _EXT = mod
            except Exception:
                lib, _EXT = None, None
    for force in ((False, True) if lib is None else ()):
        path = build_kernels(force=force)
        if path is None:
            break
        try:
            lib = ctypes.CDLL(str(path))
            break
        except OSError:          # e.g. a library built for another machine
            continue
    if lib is None:
        warnings.warn("ultsim: C kernels unavailable (no working C compiler); using pure Python",
                      RuntimeWarning, stacklevel=2)
        return None
    P, I64, I32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    lib.ult_propagate.argtypes = [P, I64, P, I64, I32, P]
    lib.ult_propagate.restype = I64
    lib.ult_propagate_stream.argtypes = [P, I64, I64, I64, P, I64, P, P]   # codes, phase, n, gates, gate set, |set|, state, tables
    lib.ult_propagate_stream.restype = I64
    lib.ult_run.argtypes = [P, P, P, I64, I64, P, I64, P]      # X, Z, sign, n, W, ops, nops, err_index
    lib.ult_run.restype = I32
    lib.ult_run_adj.argtypes = [P, P, P, P, P,       # X, Z, sgn, atau, yc
                               I64, I64, I64,       # n, Wh, Wm
                               P, I64,              # ops, nops
                               P, P, P,             # correction Paulis: qubits, codes, offsets
                               I64, I64, P,         # m_next, k_offset, outcome_bits
                               P, P, P, P, P,       # records: random, value, pivot, qubit, parity
                               P, P,                # rec_sym (symbol number of each outcome), nsym (in/out)
                               P]                   # err_index
    lib.ult_run_adj.restype = I32
    lib.ult_run_adj_p.argtypes = [P]
    lib.ult_run_adj_p.restype = I32
    lib.ult_init.argtypes = [P, P, I64, I64]
    lib.ult_init.restype = None
    lib.ult_sample_bits.argtypes = [P, I64, I64, P, I64, P, P, I64, P]   # parity, m, Wa, rb, Ws, value, sym, S, out
    lib.ult_sample_bits.restype = I32
    lib.ult_forward_signs.argtypes = [P, P, P, P, I64, I64, I64, P, P]
    lib.ult_forward_signs.restype = I32
    lib.ult_expectation.argtypes = [P, P, P, P, I64, I64, I64, P, P, I64, P, P]
    lib.ult_expectation.restype = I32
    lib.ult_set_threads.argtypes = [I32]
    lib.ult_set_threads.restype = I32
    lib.ult_get_threads.restype = I32
    lib.ult_default_threads.restype = I32
    return lib


_LIB = _load_kernels()
BACKEND = "c" if _LIB is not None else "python"


def set_threads(n: int | None = None) -> int:
    """Number of threads of the C kernels.

    Default: $ULTSIM_THREADS, else the performance cores (Apple silicon) or the
    online processors.  Only long runs of gates and large measurements are split
    over threads; a single Pauli string is always propagated by one thread.
    Returns the value set.
    """
    if _LIB is None:
        return 1
    if n is None:
        n = int(os.environ.get("ULTSIM_THREADS", 0)) or int(_LIB.ult_default_threads())
    return int(_LIB.ult_set_threads(int(n)))


def get_threads() -> int:
    return int(_LIB.ult_get_threads()) if _LIB is not None else 1


set_threads()


def set_backend(name: str) -> str:
    """Select 'c' (default when the kernels compiled) or 'python'.  Returns the old one."""
    global BACKEND
    name = name.lower()
    if name not in ("c", "python"):
        raise ValueError("backend must be 'c' or 'python'")
    if name == "c" and _LIB is None:
        raise RuntimeError("the C kernels are not available; see build_kernels(verbose=True)")
    old, BACKEND = BACKEND, name
    return old


def _use_c() -> bool:
    return BACKEND == "c"


_CONFIG_VIEWS = frozenset(("X", "Z", "sgn", "yc", "_nsym", "_err", "_rec_random", "_rec_value",
                           "_rec_pivot", "_rec_qubit", "_rec_sym", "_pv"))
# extension-backed storage: attribute -> (buffer index, dtype, shape of the view)
_EXT_VIEWS = {"X": (0, np.uint64, lambda c: (c.n, c.W)), "Z": (1, np.uint64, lambda c: (c.n, c.W)),
              "sgn": (2, np.uint8, None), "yc": (3, np.uint8, None),
              "atau": (4, np.uint64, lambda c: (2 * c.n, c.Wm)),
              "_rec_random": (5, np.uint8, None), "_rec_value": (6, np.uint8, None),
              "_rec_pivot": (7, np.int64, None), "_rec_qubit": (8, np.int64, None), "_rec_sym": (9, np.int64, None),
              "_rec_parity": (10, np.uint64, lambda c: (c._cap, c.Wm)),
              "_nsym": (11, np.int64, None), "_err": (11, np.int64, None)}
_KERNEL_ERRORS = {1: "a row product was not Hermitian: the configuration is not proper",
                  2: "measurements need a StabilizerConfiguration (use simulate())",
                  3: "unknown operation",
                  4: "out of memory",
                  5: "no room for a new outcome symbol (the symbolic rows are widened and the run resumed)"}
_NO_SYMBOLS = 5


def _ptr(a) -> int | None:
    return None if a is None else a.ctypes.data


# =============================================================================
# 4. Circuits
# =============================================================================

@dataclass(frozen=True)
class Operation:
    """One operation with its explicit position and qubits (control first for cx)."""
    index: int
    name: str
    qubits: tuple
    pauli: PauliString | None = None      # for "cpauli"
    measurement: int | None = None        # for "measure": its outcome number j; for "cpauli": k

    def __str__(self) -> str:
        if self.name == "cpauli":
            return f"#{self.index} if s{self.measurement}: {self.pauli}"
        if self.name == "measure":
            return f"#{self.index} measure q{self.qubits[0]} -> s{self.measurement}"
        return f"#{self.index} {self.name}(" + ",".join(f"q{q}" for q in self.qubits) + ")"


_CHUNK = 1 << 16


class Circuit:
    """A Clifford circuit stored as flat (opcode, a, b) int32 triples in time order.

    For cx the triple is (OP_CX, control, target).  `measure(q)` adds a
    computational-basis measurement (its outcome symbol is s_j, j = 0, 1, ...),
    `cpauli(Q, k)` applies the Pauli string Q when outcome k equals 1 (rule M3).
    """

    def __init__(self, num_qubits: int):
        self.num_qubits = int(num_qubits)
        self._ops = array("i")            # flat (opcode, a, b) triples, b = -1 if unused
        self._paulis: list[tuple] = []     # corrections, sparse: (qubits, codes)
        self._pauli_arrays = None          # cached flat form of _paulis for the C kernels
        self.num_measurements = 0

    # -- building -------------------------------------------------------------------
    def _check(self, q: int) -> int:
        q = int(q)
        if not 0 <= q < self.num_qubits:
            raise IndexError(f"qubit {q} out of range for {self.num_qubits} qubits")
        return q

    def append(self, name: str, *qubits) -> "Circuit":
        """Append a gate by name, e.g. append('cx', 0, 3).  Returns self."""
        if len(qubits) == 1 and isinstance(qubits[0], (list, tuple)):
            qubits = tuple(qubits[0])
        key = name.lower()
        if key in _IGNORED:
            return self
        if key == "measure":
            self.measure(*qubits)
            return self
        op = _gate_opcode(name)
        if op in _TWO_QUBIT:
            if len(qubits) != 2:
                raise ValueError(f"{name} acts on 2 qubits, got {qubits}")
            a, b = self._check(qubits[0]), self._check(qubits[1])
            if a == b:
                raise ValueError(f"{name} needs two distinct qubits, got {a} twice")
            self._ops.extend((op, a, b))
        else:
            if len(qubits) != 1:
                raise ValueError(f"{name} acts on 1 qubit, got {qubits}")
            self._ops.extend((op, self._check(qubits[0]), -1))
        return self

    def h(self, q): return self.append("h", q)
    def s(self, q): return self.append("s", q)
    def sdg(self, q): return self.append("sdg", q)
    def x(self, q): return self.append("x", q)
    def y(self, q): return self.append("y", q)
    def z(self, q): return self.append("z", q)
    def cx(self, control, target): return self.append("cx", control, target)
    def cz(self, a, b): return self.append("cz", a, b)
    def swap(self, a, b): return self.append("swap", a, b)

    def measure(self, q: int) -> int:
        """Measure qubit q in the computational basis; returns the outcome number j."""
        self._ops.extend((OP_MEASURE, self._check(q), -1))
        self.num_measurements += 1
        return self.num_measurements - 1

    def cpauli(self, Q, k: int) -> "Circuit":
        """Apply the Pauli string Q if the outcome of measurement k is 1 (rule M3).

        Q: a PauliString or label ("IXZ"), or sparse: {qubit: "X"} / [(qubit, "Z"), ...].
        """
        sparse = _sparse_pauli(Q, self.num_qubits)
        if not 0 <= k < self.num_measurements:
            raise ValueError(f"measurement {k} does not precede this correction")
        self._paulis.append(sparse)
        self._pauli_arrays = None
        self._ops.extend((OP_CPAULI, len(self._paulis) - 1, k))
        return self

    def reset(self, q: int) -> int:
        """Reset qubit q to |0>: measure it and apply X when the outcome is 1.  Returns
        the outcome number of the measurement."""
        j = self.measure(q)
        self.cpauli({q: X_CODE}, j)
        return j

    def extend(self, other: "Circuit") -> "Circuit":
        """Append the operations of `other` (same number of qubits)."""
        if other.num_qubits != self.num_qubits:
            raise ValueError("circuits act on different numbers of qubits")
        arr = other.ops_array().copy()
        cp = arr[:, 0] == OP_CPAULI
        arr[cp, 1] += len(self._paulis)
        arr[cp, 2] += self.num_measurements
        self._ops.frombytes(arr.tobytes())
        self._paulis.extend(other._paulis)
        self._pauli_arrays = None
        self.num_measurements += other.num_measurements
        return self

    def pauli_arrays(self) -> tuple:
        """(qubits int32, codes uint8, offsets int64) of all corrections, flat; cached."""
        if self._pauli_arrays is None:
            arrays = _flat_paulis(self._paulis)
            self._pauli_arrays = arrays + (tuple(a.ctypes.data for a in arrays),)
        return self._pauli_arrays[:3]

    def _pauli_ptrs(self) -> tuple:
        """Addresses of pauli_arrays() (kept alive by the circuit)."""
        self.pauli_arrays()
        return self._pauli_arrays[3]

    # -- inspection -------------------------------------------------------------------
    @staticmethod
    def _triples(ops):
        it = iter(ops)
        return zip(it, it, it)

    def __len__(self) -> int:
        return len(self._ops) // 3

    @property
    def num_gates(self) -> int:
        """Number of unitary gates (measurements and corrections excluded)."""
        return int(np.count_nonzero(self.ops_array()[:, 0] < OP_MEASURE))

    def is_unitary(self) -> bool:
        return len(self) == 0 or int(self.ops_array()[:, 0].max()) < OP_MEASURE

    def ops_array(self) -> np.ndarray:
        """View of the operations as an (m, 3) int32 array of (opcode, a, b)."""
        if not self._ops:
            return np.zeros((0, 3), np.intc)
        return np.frombuffer(self._ops, dtype=np.intc).reshape(-1, 3)

    def _operation(self, index: int, op: int, a: int, b: int, meas_counter: int | None = None) -> Operation:
        if op == OP_CPAULI:
            qs, _ = self._paulis[a]
            return Operation(index, "cpauli", qs, _dense_pauli(self._paulis[a], self.num_qubits), b)
        if op == OP_MEASURE:
            return Operation(index, "measure", (a,), None, meas_counter)
        qs = (a, b) if op in _TWO_QUBIT else (a,)
        return Operation(index, _OPCODE_NAME[op], qs)

    def operations(self) -> list[Operation]:
        out, j = [], 0
        for idx, (op, a, b) in enumerate(self._triples(self._ops)):
            out.append(self._operation(idx, op, a, b, j))
            if op == OP_MEASURE:
                j += 1
        return out

    def __iter__(self):
        return iter(self.operations())

    def __getitem__(self, index: int) -> Operation:
        index = range(len(self))[index]
        op, a, b = self._ops[3 * index: 3 * index + 3]
        j = None
        if op == OP_MEASURE:
            j = int(np.count_nonzero(self.ops_array()[:index, 0] == OP_MEASURE))
        return self._operation(index, op, a, b, j)

    def to_instructions(self) -> list[tuple[str, list[int]]]:
        """The operations as a list [(name, [qubits])], in time order."""
        return [(o.name, list(o.qubits)) for o in self.operations()]

    def __repr__(self) -> str:
        return (f"Circuit(num_qubits={self.num_qubits}, operations={len(self)}, "
                f"measurements={self.num_measurements})")

    def __str__(self) -> str:
        lines = [repr(self)]
        lines += ["  " + str(o) for o in self.operations()[:200]]
        if len(self) > 200:
            lines.append(f"  ... ({len(self) - 200} more)")
        return "\n".join(lines)

    # -- transformations -------------------------------------------------------------
    def copy(self) -> "Circuit":
        c = Circuit(self.num_qubits)
        c._ops = array("i", self._ops)
        c._paulis = list(self._paulis)
        c.num_measurements = self.num_measurements
        return c

    def inverse(self) -> "Circuit":
        """U^dag: reversed order, S <-> S^dag.  Unitary circuits only."""
        if not self.is_unitary():
            raise ValueError("inverse() needs a unitary circuit")
        inv = Circuit(self.num_qubits)
        inv._ops.frombytes(_dagger_ops(self.ops_array()).tobytes())
        return inv

    def expand_to_generators(self) -> "Circuit":
        """The same circuit written over {h, s, cx} only (Section 2.5)."""
        out = Circuit(self.num_qubits)
        out._paulis = list(self._paulis)
        out.num_measurements = self.num_measurements
        for op, a, b in self._triples(self._ops):
            name = _OPCODE_NAME.get(op)
            if name in GENERATOR_DECOMPOSITION:
                local = (a, b)
                for gen, *qs in GENERATOR_DECOMPOSITION[name]:
                    out._ops.extend((_GATE_OPCODE[gen], local[qs[0]], local[qs[1]] if len(qs) == 2 else -1))
            else:
                out._ops.extend((op, a, b))
        return out

    # -- layering ----------------------------------------------------------------------
    def _op_qubits(self, op: int, a: int, b: int) -> tuple:
        if op == OP_CPAULI:
            return self._paulis[a][0]
        return (a, b) if op in _TWO_QUBIT else (a,)

    def layers(self) -> list[list[int]]:
        """ASAP layers of operation indices.

        A gate goes to layer 1 + (last layer used on any of its wires), never into an
        earlier hole, so the time order on every wire is kept, and the operations of
        one layer act on disjoint wires (their rewrites commute).
        Measurements and corrections keep their relative order.
        """
        depth = [0] * self.num_qubits
        barrier = 0                       # measurements / corrections stay in program order
        out: list[list[int]] = []
        for idx, (op, a, b) in enumerate(self._triples(self._ops)):
            qs = self._op_qubits(op, a, b)
            L = max([depth[q] for q in qs] + [0])
            if op >= OP_MEASURE:
                L = max(L, barrier)
                barrier = L + 1
            for q in qs:
                depth[q] = L + 1
            while len(out) <= L:
                out.append([])
            out[L].append(idx)
        return out

    def depth(self) -> int:
        return len(self.layers())

    def _rewrite_order(self, order: str, seed=None) -> list[int]:
        """Order in which the conjugate pairs are rewritten.

        'time'   : innermost pair first (C_1, C_2, ...),
        'layers' : layer by layer (all redexes of a layer are disjoint),
        'random' : a uniformly random applicable redex at each step.
        By confluence (Thm. 2.8) every order gives the same normal form.
        """
        m = len(self)
        if order == "time":
            return list(range(m))
        if order == "layers":
            return [i for layer in self.layers() for i in layer]
        if order != "random":
            raise ValueError("order must be 'time', 'layers' or 'random'")
        rng = _random.Random(seed)
        qs_of = [self._op_qubits(op, a, b) for op, a, b in self._triples(self._ops)]
        wire: list[list[int]] = [[] for _ in range(self.num_qubits)]
        for idx, qs in enumerate(qs_of):
            for q in qs:
                wire[q].append(idx)
        ptr = [0] * self.num_qubits
        waiting = [len(qs) for qs in qs_of]
        for q in range(self.num_qubits):
            if wire[q]:
                waiting[wire[q][0]] -= 1
        ready = [i for i in range(m) if waiting[i] == 0]
        seq = []
        while ready:
            i = ready.pop(rng.randrange(len(ready)))
            seq.append(i)
            for q in qs_of[i]:
                ptr[q] += 1
                if ptr[q] < len(wire[q]):
                    nxt = wire[q][ptr[q]]
                    waiting[nxt] -= 1
                    if waiting[nxt] == 0:
                        ready.append(nxt)
        return seq

    # -- construction helpers ----------------------------------------------------------
    @classmethod
    def from_instructions(cls, num_qubits: int, instrs: Iterable) -> "Circuit":
        """From a list [(name, [qubits]), ...] in time order."""
        c = cls(num_qubits)
        for name, qubits in instrs:
            c.append(name, *qubits)
        return c

    @classmethod
    def random_stream(cls, num_qubits: int, num_gates: int,
                      gate_set: Sequence[str] = ("h", "s", "sdg", "x", "y", "z", "cx"), seed: int = 0) -> "Circuit":
        """The circuit that `conjugate_random` generates on the fly, built explicitly.

        Gate i is (gate_set[g], a, b) with g, a, b three successive splitmix64 outputs
        of `seed`, reduced to [0, |gate_set|), [0, n) and [0, n-1) (b skips a) by the
        multiply-high reduction; a single-qubit gate ignores b.  Meant for sizes that fit
        in memory; the streaming kernel needs none.
        """
        n = int(num_qubits)
        ops = np.array([_gate_opcode(g) for g in gate_set], np.intc)
        if n < 2 and np.isin(ops, _TWO_QUBIT).any():
            raise ValueError("two-qubit gates need at least 2 qubits")
        r = _splitmix64(np.arange(1, 3 * num_gates + 1, dtype=np.uint64), seed).reshape(num_gates, 3)
        out = np.empty((num_gates, 3), np.intc)
        out[:, 0] = ops[_range64(r[:, 0], len(ops))]
        out[:, 1] = _range64(r[:, 1], n)
        b = _range64(r[:, 2], max(n - 1, 1))
        b += b >= out[:, 1]
        out[:, 2] = np.where(np.isin(out[:, 0], _TWO_QUBIT), b, -1)
        c = cls(n)
        c._ops.frombytes(out.tobytes())
        return c

    @classmethod
    def random(cls, num_qubits: int, num_gates: int,
               gate_set: Sequence[str] = ("h", "s", "sdg", "x", "y", "z", "cx"),
               seed=None, measure_prob: float = 0.0, correction_prob: float = 0.0) -> "Circuit":
        """Random Clifford circuit: each gate drawn uniformly from gate_set.

        Two-qubit gates act on a uniformly random ordered pair of distinct qubits.
        With measure_prob > 0 a measurement of a random qubit replaces a gate with that
        probability; with correction_prob > 0 a random single-qubit Pauli correction
        conditioned on a random earlier outcome follows it.
        """
        rng = np.random.default_rng(seed)
        n = int(num_qubits)
        ops = np.array([_gate_opcode(g) for g in gate_set], np.intc)
        if n < 2 and np.isin(ops, _TWO_QUBIT).any():
            raise ValueError("two-qubit gates need at least 2 qubits")
        c = cls(n)
        if not (measure_prob or correction_prob):
            out = np.empty((num_gates, 3), np.intc)           # column by column: no 64-bit temporaries
            out[:, 0] = ops[rng.integers(0, len(ops), num_gates, dtype=np.int32)]
            out[:, 1] = rng.integers(0, n, num_gates, dtype=np.int32)
            b = rng.integers(0, max(n - 1, 1), num_gates, dtype=np.int32)
            b += b >= out[:, 1]
            b[~np.isin(out[:, 0], _TWO_QUBIT)] = -1
            out[:, 2] = b
            del b
            c._ops.frombytes(out.tobytes())
            return c
        for _ in range(num_gates):
            if measure_prob and rng.random() < measure_prob:
                c.measure(int(rng.integers(n)))
                if correction_prob and rng.random() < correction_prob:
                    c.cpauli({int(rng.integers(n)): int(rng.integers(1, 4))}, int(rng.integers(c.num_measurements)))
                continue
            op = int(ops[rng.integers(len(ops))])
            if op in _TWO_QUBIT:
                a = int(rng.integers(n))
                b = int(rng.integers(n - 1))
                c._ops.extend((op, a, b + (b >= a)))
            else:
                c._ops.extend((op, int(rng.integers(n)), -1))
        return c

    # -- other libraries -------------------------------------------------------------
    @classmethod
    def from_qiskit(cls, qc) -> "Circuit":
        """Convert a qiskit.QuantumCircuit (Clifford gates and measurements)."""
        c = cls(qc.num_qubits)
        for inst in qc.data:
            name = inst.operation.name
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if name in _IGNORED:
                continue
            if name == "measure":
                c.measure(qs[0])
            elif name in _GATE_OPCODE:
                c.append(name, *qs)
            else:
                raise NonCliffordGateError(f"Qiskit instruction {name!r} is not supported "
                                           "(Clifford gates and measurements only)")
        return c

    def to_qiskit(self):
        """Equivalent qiskit.QuantumCircuit (measurement j writes classical bit j)."""
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(self.num_qubits, self.num_measurements)
        j = 0
        for op, a, b in self._triples(self._ops):
            if op == OP_MEASURE:
                qc.measure(a, j)
                j += 1
            elif op == OP_CPAULI:
                with qc.if_test((qc.clbits[b], 1)):
                    for q, code in zip(*self._paulis[a]):
                        getattr(qc, LETTERS[code].lower())(q)
            elif op in _TWO_QUBIT:
                getattr(qc, _OPCODE_NAME[op])(a, b)
            else:
                getattr(qc, _OPCODE_NAME[op])(a)
        return qc

    # stim gates with a direct or decomposed counterpart (name -> our gate names)
    _STIM_ONE = {"H": ("h",), "H_XZ": ("h",), "S": ("s",), "SQRT_Z": ("s",), "S_DAG": ("sdg",),
                 "SQRT_Z_DAG": ("sdg",), "X": ("x",), "Y": ("y",), "Z": ("z",), "I": (),
                 "SQRT_X": ("h", "s", "h"), "SQRT_X_DAG": ("h", "sdg", "h")}
    _STIM_TWO = {"CX": "cx", "CNOT": "cx", "ZCX": "cx", "CZ": "cz", "ZCZ": "cz", "SWAP": "swap"}
    _STIM_BASIS = {"Z": ((), ()), "X": (("h",), ("h",)), "Y": (("sdg", "h"), ("h", "s"))}   # (to Z, back)
    _STIM_SKIP = {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "MPAD"}

    @classmethod
    def from_stim(cls, sc) -> "Circuit":
        """Circuit from a stim.Circuit: Clifford gates, M/MX/MY, R/RX/RY, MR/MRX/MRY and
        measurement-record-controlled Paulis; annotations (DETECTOR, TICK, ...) are ignored and
        noise is refused.  A measurement in another basis is a basis change, a Z measurement
        and the change undone.  stim's R records no outcome; here a reset is a measurement
        and a conditional flip, so `c.stim_record` lists the outcome numbers that make up
        stim's measurement record, in stim's order."""
        n = sc.num_qubits
        c = cls(n)
        rec = []
        for inst in sc.flattened():
            name = inst.name
            if name in cls._STIM_SKIP:
                continue
            ts = inst.targets_copy()
            if any(t.is_inverted_result_target or t.is_sweep_bit_target or t.is_combiner for t in ts):
                raise NotImplementedError(f"stim target form of {name} is not supported")
            qs = [t.value for t in ts]
            if name in cls._STIM_ONE:
                for q in qs:
                    for g in cls._STIM_ONE[name]:
                        c.append(g, q)
            elif name in cls._STIM_TWO or name == "CY":
                letter = {"cx": "X", "cz": "Z"}.get(cls._STIM_TWO.get(name), "Y")
                for ta, tb in zip(ts[::2], ts[1::2]):         # stim fuses gates: pairs may mix
                    if ta.is_measurement_record_target:        # CX rec[-k] q : rule M3
                        if name == "SWAP":
                            raise NotImplementedError("record-controlled SWAP")
                        c.cpauli({tb.value: letter}, rec[len(rec) + ta.value])
                    elif name == "CY":
                        c.sdg(tb.value).cx(ta.value, tb.value).s(tb.value)
                    else:
                        c.append(cls._STIM_TWO[name], ta.value, tb.value)
            elif name in ("M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY", "R", "RZ", "RX", "RY"):
                basis = name[-1] if name[-1] in "XY" else "Z"
                to_z, back = cls._STIM_BASIS[basis]
                for q in qs:
                    for g in to_z:
                        c.append(g, q)
                    if name.startswith("R"):
                        c.reset(q)
                    elif name.startswith("MR"):
                        rec.append(c.reset(q))
                    else:
                        rec.append(c.measure(q))
                    for g in back:
                        c.append(g, q)
            else:
                raise NotImplementedError(f"stim instruction {name} (noise, or a gate outside ultsim's set)")
        c.stim_record = rec
        return c

    def to_stim(self):
        """Equivalent stim.Circuit (corrections use measurement-record controls)."""
        import stim
        names = {OP_H: "H", OP_S: "S", OP_SDG: "S_DAG", OP_X: "X", OP_Y: "Y", OP_Z: "Z",
                 OP_CX: "CX", OP_CZ: "CZ", OP_SWAP: "SWAP"}
        chunks, lines, j = [], [], 0                      # chunks: a 10^8-gate circuit must not hold 10^8 strings
        for op, a, b in self._triples(self._ops):
            if op == OP_MEASURE:
                lines.append(f"M {a}")
                j += 1
            elif op == OP_CPAULI:
                ctrl = {X_CODE: "CX", Y_CODE: "CY", Z_CODE: "CZ"}
                for q, code in zip(*self._paulis[a]):
                    lines.append(f"{ctrl[code]} rec[{b - j}] {q}")
            elif op in _TWO_QUBIT:
                lines.append(f"{names[op]} {a} {b}")
            else:
                lines.append(f"{names[op]} {a}")
            if len(lines) >= 1_000_000:
                chunks.append("\n".join(lines))
                lines = []
        chunks.append("\n".join(lines))
        return stim.Circuit("\n".join(chunks))


def _dagger_ops(arr: np.ndarray) -> np.ndarray:
    """Operations of U^dag: reversed, with S <-> S^dag (always a new array)."""
    out = np.array(arr[::-1], dtype=np.intc, copy=True)
    s, sdg = out[:, 0] == OP_S, out[:, 0] == OP_SDG
    out[s, 0], out[sdg, 0] = OP_SDG, OP_S
    return out


# =============================================================================
# 5. Heisenberg diagrams: one conjugated Pauli string (Section 2)
# =============================================================================

def _run_codes(codes: bytearray, k: int, triples, tables) -> int:
    """Fire the scheme rule of every conjugate pair, innermost first.  O(1) per pair."""
    sqc, sqp, tqa, tqb, tqp = tables
    for op, a, b in triples:
        if op < OP_CX:
            j = (op << 2) | codes[a]
            codes[a] = sqc[j]
            k += sqp[j]
        elif op < OP_MEASURE:
            j = ((op - OP_CX) << 4) | (codes[a] << 2) | codes[b]
            codes[a] = tqa[j]
            codes[b] = tqb[j]
            k += tqp[j]
        else:
            raise ValueError("measurements are not part of a Heisenberg diagram; "
                             "use simulate() / StabilizerConfiguration")
    return k & 3


def _splitmix64(idx: np.ndarray, seed: int) -> np.ndarray:
    """Outputs number idx (1-based) of the splitmix64 stream of `seed` (vectorised)."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & ((1 << 64) - 1)) + idx.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _range64(r: np.ndarray, n: int) -> np.ndarray:
    """floor(r * n / 2^64) for uint64 r and n < 2^32 (the multiply-high reduction)."""
    n = np.uint64(n)
    hi = (r >> np.uint64(32)) * n
    lo = (r & np.uint64(0xFFFFFFFF)) * n
    return ((hi + (lo >> np.uint64(32))) >> np.uint64(32)).astype(np.int64)


def conjugate_random(Q, num_gates: int, gate_set: Sequence[str] = ("h", "s", "sdg", "x", "y", "z", "cx"),
                     seed: int = 0, *, state: list | None = None) -> PauliString:
    """U Q U^dag for a random circuit of `num_gates` gates generated on the fly from `seed`
    (the circuit of Circuit.random_stream, never stored): the memory is the string itself,
    so 10^9 qubits and 10^12 gates are within reach of one core.

    `state`, a one-element list, carries the generator between calls, so that a long run
    can be done in chunks: pass the same list again to continue the same circuit.
    """
    n = Q.num_qubits if isinstance(Q, PauliString) else len(Q)
    P = _as_pauli(Q, n)
    if state is None:
        state = [int(seed) & ((1 << 64) - 1)]
    if _use_c():
        ops = np.array([_gate_opcode(g) for g in gate_set], np.int32)
        codes = bytearray(P.codes)                 # the one copy: it becomes the result's buffer
        view = np.frombuffer(codes, np.uint8)      # the kernel writes through this view
        st = np.array([state[0]], np.uint64)
        k = _LIB.ult_propagate_stream(_ptr(view), P.phase, n, int(num_gates), _ptr(ops), len(ops), _ptr(st),
                                      _ptr(_TABLES_C))
        if k < 0:
            raise ValueError("bad gate set or too few qubits for a two-qubit gate")
        state[0] = int(st[0])
        return PauliString._adopt(codes, int(k))
    c = Circuit.random_stream(n, num_gates, gate_set, state[0])
    state[0] = (state[0] + 3 * int(num_gates) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)   # 3 draws per gate
    return conjugate(P, c)


def conjugate(Q, circuit: Circuit, *, adjoint: bool = False) -> PauliString:
    """Normal form of the Heisenberg diagram of U Q U^dag (adjoint=True: U^dag Q U).

    Each gate is one rewrite of Table 1 applied at the position stored in the
    circuit, so the cost is O(1) per gate and O(n + t) in total.
    """
    P = _as_pauli(Q, circuit.num_qubits)
    codes = bytearray(P.codes)                     # the one copy: it becomes the result's buffer
    if _use_c():
        view = np.frombuffer(codes, np.uint8)      # the kernel writes through this view
        ops = circuit.ops_array()
        k = _LIB.ult_propagate(_ptr(view), P.phase, _ptr(ops), len(ops), int(adjoint),
                              _ptr(_TABLES_C_DAGGER if adjoint else _TABLES_C))
        if k < 0:
            raise ValueError(f"operation {-1 - k} is a measurement: measurements are not part of "
                             "a Heisenberg diagram; use simulate() / StabilizerConfiguration")
        return PauliString._adopt(codes, k)
    if not adjoint:
        k = _run_codes(codes, P.phase, Circuit._triples(circuit._ops), _FAST)
    else:
        rev = circuit.ops_array()[::-1]
        k = P.phase
        for start in range(0, len(rev), _CHUNK):
            k = _run_codes(codes, k, rev[start:start + _CHUNK].tolist(), _FAST_DAGGER)
    return PauliString._adopt(codes, k)


def expectation(Q, circuit: Circuit):
    """<0^n| U^dag Q U |0^n> for the state U|0^n> prepared by a unitary circuit: the
    observable is rewritten back through the circuit (Heisenberg picture) and its
    expectation in |0^n> is its scalar if only Z and identity boxes remain, else 0.
    Returns +1, -1 or 0 (a complex number when Q itself carries a scalar +-i)."""
    P = conjugate(Q, circuit, adjoint=True)
    if any(c & 1 for c in P.codes):
        return 0
    val = (1, 1j, -1, -1j)[P.phase]
    return int(val.real) if val.imag == 0 else val


@dataclass(frozen=True)
class RewriteStep:
    step: int           # position in the rewrite sequence (1-based)
    gate_index: int     # position of the conjugate pair in the circuit (0 = innermost)
    gate: str
    qubits: tuple
    rule: str           # A1, H1-H3, PH1-PH3, R1-R15, or a derived-gate rule
    before: str         # Pauli boxes enclosed by the pair, on its support
    after: str          # result with its sign, e.g. "-YY"

    def __str__(self) -> str:
        gate = f"{self.gate}(" + ",".join(f"q{q}" for q in self.qubits) + ")"
        return f"{self.step:>4}  pair #{self.gate_index:<5} {gate:<14} {self.rule:<9} {self.before} -> {self.after}"


@dataclass
class RewriteResult:
    normal_form: PauliString
    steps: list
    scheme_rewrites: int     # applications of the scheme (2): one per conjugate pair
    scalar_fusions: int      # applications of N3: one per scalar -1 produced

    @property
    def total_rewrites(self) -> int:
        return self.scheme_rewrites + self.scalar_fusions

    def report(self, max_steps: int = 50) -> str:
        lines = [str(s) for s in self.steps[:max_steps]]
        if len(self.steps) > max_steps:
            lines.append(f"   ... ({len(self.steps) - max_steps} more rewrites)")
        t = self.scheme_rewrites
        lines.append(f"normal form: {self.normal_form}")
        lines.append(f"rewrites: {t} scheme + {self.scalar_fusions} N3 = {self.total_rewrites}"
                     f"  (bound 2t = {2 * t}, Prop. 2.9)")
        return "\n".join(lines)


class HeisenbergDiagram:
    """The Heisenberg diagram  lambda . C_k ... C_1 Q C_1^dag ... C_k^dag  of Def. 2.3."""

    def __init__(self, Q, circuit: Circuit):
        if not circuit.is_unitary():
            raise ValueError("a Heisenberg diagram is built from a unitary Clifford circuit")
        self.Q = _as_pauli(Q, circuit.num_qubits)
        self.circuit = circuit

    def normal_form(self) -> PauliString:
        return conjugate(self.Q, self.circuit)

    def rewrite(self, order: str = "time", seed=None, strict: bool = False) -> RewriteResult:
        """Rewrite to normal form, recording every rule application.

        order  : 'time', 'layers' or 'random' (see Circuit._rewrite_order)
        strict : first write the circuit over {H, P, C(X)}, so that only the rules
                 of Table 1 fire and the count matches Prop. 2.9 literally.
        """
        circ = self.circuit.expand_to_generators() if strict else self.circuit
        ops = circ.operations()
        codes = bytearray(self.Q.codes)
        k = self.Q.phase
        steps, fusions = [], 0
        for s, idx in enumerate(circ._rewrite_order(order, seed), 1):
            o = ops[idx]
            before = "".join(LETTERS[codes[q]] for q in o.qubits)
            rule, kk, out = RULES[o.name][before]
            for q, ch in zip(o.qubits, out):
                codes[q] = CODE_OF[ch]
            k += kk
            fusions += kk != 0
            steps.append(RewriteStep(s, idx, o.name, o.qubits, rule, before, ("-" if kk else "+") + out))
        return RewriteResult(PauliString.from_codes(codes, k), steps, len(steps), fusions)

    def draw(self, max_qubits: int = 24, max_layers: int = 10) -> str:
        """Text drawing in the paper's orientation (matrix-product order, time flows
        right to left on the left half):  C_k ... C_1 | Q | C_1^dag ... C_k^dag.

        Columns are ASAP layers L1 (first in time, next to Q) ... LD.  Two-qubit gates
        in the same layer are tagged a, b, c, ... so each control is tied to its target.
        """
        circ, n = self.circuit, self.circuit.num_qubits
        ops = circ.operations()
        layers = circ.layers()
        D = len(layers)
        shown = layers[:max_layers]

        def column(layer, dagger):
            col = ["·"] * n
            two = [i for i in layer if len(ops[i].qubits) == 2]
            tags = {i: (chr(ord("a") + t % 26) if len(two) > 1 else "") for t, i in enumerate(two)}
            for i in layer:
                o = ops[i]
                if o.name in ("cx", "cz", "swap"):
                    a, b = o.qubits
                    sym = {"cx": ("●", "⊕"), "cz": ("●", "●"),
                           "swap": ("×", "×")}[o.name]
                    col[a], col[b] = sym[0] + tags[i], sym[1] + tags[i]
                else:
                    name = {"s": "sdg", "sdg": "s"}.get(o.name, o.name) if dagger else o.name
                    col[o.qubits[0]] = name
            return col

        left = [column(L, False) for L in reversed(shown)]
        right = [column(L, True) for L in shown]
        lhead = [f"L{d}" for d in range(len(shown), 0, -1)]
        rhead = [f"L{d}†" for d in range(1, len(shown) + 1)]
        w = max([len(c) for col in left + right for c in col] + [len(h) for h in lhead + rhead]) + 1
        rows = min(n, max_qubits)
        qw = len(f"q{rows - 1}") + 1
        more = "… " if D > len(shown) else ""
        head = (" " * qw + " " + " " * len(more) + "".join(h.ljust(w) for h in lhead)
                + "│ Q │ " + "".join(h.ljust(w) for h in rhead))
        lines = [f"lambda = {_PREFIX[self.Q.phase]}1    (U = C_k...C_1 on the left, "
                 f"U^dag on the right; depth {D})", head]
        for q in range(rows):
            lines.append(f"q{q}".ljust(qw) + " " + more + "".join(col[q].ljust(w) for col in left)
                         + f"│ {LETTERS[self.Q.codes[q]]} │ "
                         + "".join(col[q].ljust(w) for col in right) + more)
        if n > rows:
            lines.append(f"... ({n - rows} more qubits)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.draw()


# =============================================================================
# 6. Many Pauli strings at once: bit-packed rows (rule G on every row)
# =============================================================================
#
# Storage: X[q, w], Z[q, w] (uint64): bit r % 64 of word w = r // 64 is the x / z
# bit of row r on qubit q; sign[w], imag[w]: rows carrying -1 / i.  Gates touch
# two columns of W = ceil(R/64) words per qubit.

def _pack_rows(bits: np.ndarray, W: int) -> np.ndarray:
    """(k, R) 0/1 array -> (k, W) uint64 with bit r of row i at word r//64, bit r%64."""
    k = bits.shape[0]
    packed = np.packbits(np.ascontiguousarray(bits, dtype=np.uint8), axis=1, bitorder="little")
    out = np.zeros((k, 8 * W), np.uint8)
    out[:, :packed.shape[1]] = packed
    return out.view("<u8").astype(np.uint64)


def _unpack_rows(words: np.ndarray, R: int) -> np.ndarray:
    """(k, W) uint64 -> (k, R) uint8 bits."""
    b = np.ascontiguousarray(words, dtype="<u8").view(np.uint8)
    return np.unpackbits(b, axis=1, bitorder="little")[:, :R]


def _rows_to_ints(A: np.ndarray) -> list:
    nb = 8 * A.shape[1]
    raw = np.ascontiguousarray(A, dtype="<u8").tobytes()
    return [int.from_bytes(raw[i * nb:(i + 1) * nb], "little") for i in range(A.shape[0])]


def _ints_to_rows(vals: list, W: int) -> np.ndarray:
    nb = 8 * W
    raw = b"".join(v.to_bytes(nb, "little") for v in vals)
    return np.frombuffer(raw, dtype="<u8").reshape(len(vals), W).astype(np.uint64)


def _bit_indices(m: int) -> list[int]:
    """Positions of the set bits of a non-negative integer."""
    if not m:
        return []
    nb = (m.bit_length() + 7) >> 3
    bits = np.unpackbits(np.frombuffer(m.to_bytes(nb, "little"), np.uint8), bitorder="little")
    return np.flatnonzero(bits).tolist()


def _apply_bitset_ops(X: list, Z: list, sign: int, triples) -> int:
    """Pure-Python twin of apply_gate() in ultsim_kernels.c (columns as Python ints).

    Rule G followed by the row-wise rewrite, for all rows at once:
      H     : H1-H3       X<->Z,           sign ^= x.z      (H Y H = -Y)
      S = P : PH1-PH3     z ^= x,          sign ^= x.z      (P Y P^dag = -X)
      CX    : R1-R15      x_t ^= x_c, z_c ^= z_t,
                          sign ^= x_c.z_t.not(x_t xor z_c) (R8, R11)
    """
    for op, a, b in triples:
        if op == OP_CX:
            xc = X[a]; zc = Z[a]; xt = X[b]; zt = Z[b]
            sign ^= xc & zt & ~(xt ^ zc)
            X[b] = xt ^ xc
            Z[a] = zc ^ zt
        elif op == OP_H:
            xa = X[a]; za = Z[a]
            sign ^= xa & za
            X[a] = za
            Z[a] = xa
        elif op == OP_S:
            xa = X[a]; za = Z[a]
            sign ^= xa & za
            Z[a] = za ^ xa
        elif op == OP_SDG:
            xa = X[a]; za = Z[a]
            sign ^= xa & ~za
            Z[a] = za ^ xa
        elif op == OP_X:
            sign ^= Z[a]
        elif op == OP_Z:
            sign ^= X[a]
        elif op == OP_Y:
            sign ^= X[a] ^ Z[a]
        elif op == OP_CZ:
            xa = X[a]; za = Z[a]; xb = X[b]; zb = Z[b]
            sign ^= xa & xb & (za ^ zb)
            Z[a] = za ^ xb
            Z[b] = zb ^ xa
        elif op == OP_SWAP:
            X[a], X[b] = X[b], X[a]
            Z[a], Z[b] = Z[b], Z[a]
        else:
            raise ValueError(_KERNEL_ERRORS[2])
    return sign


class PauliRows:
    """R Pauli strings on n qubits, bit-packed column-wise (see the storage note above).

    A Clifford gate is applied to all R rows at once (rule G + Table 1), touching
    O(R/64) machine words.
    """

    def __init__(self, num_qubits: int, num_rows: int):
        self.n = int(num_qubits)
        self.R = int(num_rows)
        self.W = max(1, (self.R + 63) >> 6)
        self.X = np.zeros((self.n, self.W), np.uint64)
        self.Z = np.zeros((self.n, self.W), np.uint64)
        self.sign = np.zeros(self.W, np.uint64)      # rows carrying -1
        self.imag = np.zeros(self.W, np.uint64)      # rows carrying i (unchanged by conjugation)

    @classmethod
    def from_paulis(cls, paulis: Sequence) -> "PauliRows":
        ps = [p if isinstance(p, PauliString) else PauliString(p) for p in paulis]
        if not ps:
            raise ValueError("no Pauli strings given")
        n = ps[0].num_qubits
        if any(p.num_qubits != n for p in ps):
            raise ValueError("Pauli strings act on different numbers of qubits")
        rows = cls(n, len(ps))
        codes = np.frombuffer(b"".join(bytes(p.codes) for p in ps), np.uint8).reshape(len(ps), n)
        rows.X = _pack_rows((codes & 1).T, rows.W)
        rows.Z = _pack_rows((codes >> 1).T, rows.W)
        ks = np.array([p.phase for p in ps], np.uint8)
        rows.sign = _pack_rows(((ks >> 1) & 1)[None, :], rows.W)[0]
        rows.imag = _pack_rows((ks & 1)[None, :], rows.W)[0]
        return rows

    def to_arrays(self):
        """(x bits (R, n), z bits (R, n), phase exponents (R,)) as numpy arrays."""
        xb = _unpack_rows(self.X, self.R).T
        zb = _unpack_rows(self.Z, self.R).T
        s = _unpack_rows(self.sign[None, :], self.R)[0]
        i = _unpack_rows(self.imag[None, :], self.R)[0]
        return xb, zb, ((2 * s + i) & 3).astype(np.uint8)

    def to_paulis(self) -> list[PauliString]:
        xb, zb, k = self.to_arrays()
        codes = (xb | (zb << 1)).astype(np.uint8)
        return [PauliString.from_codes(codes[r].tobytes(), int(k[r])) for r in range(self.R)]

    def _bit(self, vec: np.ndarray, r: int) -> int:
        return int((int(vec[r >> 6]) >> (r & 63)) & 1)

    def row(self, r: int) -> PauliString:
        w, s = r >> 6, np.uint64(r & 63)
        codes = ((self.X[:, w] >> s) & np.uint64(1)) | (((self.Z[:, w] >> s) & np.uint64(1)) << np.uint64(1))
        return PauliString.from_codes(codes.astype(np.uint8).tobytes(),
                                      2 * self._bit(self.sign, r) + self._bit(self.imag, r))

    def apply_gate(self, name: str, *qubits) -> "PauliRows":
        op = _gate_opcode(name)
        b = qubits[1] if op in _TWO_QUBIT else -1
        return self._apply_ops(np.array([[op, qubits[0], b]], np.intc))

    def apply(self, circuit: Circuit, *, adjoint: bool = False) -> "PauliRows":
        """Conjugate every row by the unitary circuit: U row U^dag (or U^dag row U)."""
        if circuit.num_qubits != self.n:
            raise ValueError("circuit and rows act on different numbers of qubits")
        arr = circuit.ops_array()
        return self._apply_ops(_dagger_ops(arr) if adjoint else arr)

    def _apply_ops(self, arr: np.ndarray) -> "PauliRows":
        arr = np.ascontiguousarray(arr, dtype=np.intc)
        if _use_c():
            err = np.zeros(1, np.int64)
            rc = _LIB.ult_run(_ptr(self.X), _ptr(self.Z), _ptr(self.sign), self.n, self.W,
                             _ptr(arr), len(arr), _ptr(err))
            if rc:
                raise ValueError(f"operation {int(err[0])}: {_KERNEL_ERRORS.get(rc, rc)}")
            return self
        X, Z = _rows_to_ints(self.X), _rows_to_ints(self.Z)
        sign = _rows_to_ints(self.sign[None, :])[0]
        for start in range(0, len(arr), _CHUNK):
            sign = _apply_bitset_ops(X, Z, sign, arr[start:start + _CHUNK].tolist())
        self.X, self.Z = _ints_to_rows(X, self.W), _ints_to_rows(Z, self.W)
        self.sign = _ints_to_rows([sign], self.W)[0]
        return self


def conjugate_many(paulis: Sequence, circuit: Circuit, *, adjoint: bool = False) -> list[PauliString]:
    """U P U^dag for many Pauli strings P at once (bit-parallel over the strings)."""
    return PauliRows.from_paulis(paulis).apply(circuit, adjoint=adjoint).to_paulis()


# =============================================================================
# 7. Stabilizer configurations and measurement (Section 3)
# =============================================================================

@dataclass(frozen=True)
class Outcome:
    """Result of measurement number j, with outcome symbol s_j.

    random=True  : rule M2 fired, s_j is a fresh uniformly random bit.
    random=False : rule M1 fired, s_j = value xor (xor of s_k for k in `parity`),
                   i.e. the detector  s_j + tau_j = value  of Def. 3.14.
    """
    index: int
    qubit: int
    random: bool
    value: int = 0
    parity: int = 0               # bitmask over earlier (random) outcome symbols
    pivot: int | None = None      # M2: pivot p (0-based stabilizer index)

    @property
    def parity_symbols(self) -> list[int]:
        return _bit_indices(self.parity)

    def expression(self) -> str:
        if self.random:
            return f"s{self.index} = random (M2, pivot {self.pivot})"
        terms = [f"s{k}" for k in self.parity_symbols] + ([str(self.value)] if self.value or not self.parity else [])
        return f"s{self.index} = " + " ⊕ ".join(terms) + "   (M1)"

    def detector(self) -> str | None:
        if self.random:
            return None
        lhs = " ⊕ ".join([f"s{self.index}"] + [f"s{k}" for k in self.parity_symbols])
        return f"{lhs} = {self.value}"


class _AdjointEngine:
    """Pure-Python twin of the configuration kernels of ultsim_kernels.c.

    Columns are Python ints over n bits.  Xz[q], Xx[q] are the z and x bits of
    U^dag Z_q U (column q of X: its destabilizer half and its stabilizer half),
    Zz[q], Zx[q] those of U^dag X_q U.  sgn and tau are indexed q (Z_q side) and
    n + q (X_q side); tau is None in concrete mode.
    """

    def __init__(self, n, Xz, Xx, Zz, Zx, sgn, tau):
        self.n = n
        self.Xz, self.Xx, self.Zz, self.Zx = Xz, Xx, Zz, Zx
        self.sgn, self.tau = sgn, tau

    @staticmethod
    def _phase(ax, az, bx, bz) -> int:
        """k with (ax, az) . (bx, bz) = i**k (bits XORed): rule N1 on every wire."""
        odd = (ax & bz) ^ (az & bx)                      # anticommuting wires
        minus = odd & (bz ^ (ax & ~(az ^ bx ^ bz)))      # ... with phase -i
        return (odd.bit_count() + 2 * minus.bit_count()) & 3

    def gates(self, triples) -> None:
        """Rule G: U^dag P U -> U^dag (C^dag P C) U for every column."""
        n, Xz, Xx, Zz, Zx, sgn, tau = self.n, self.Xz, self.Xx, self.Zz, self.Zx, self.sgn, self.tau
        for op, a, b in triples:
            if op == OP_CX:                              # Z_t -> Z_c Z_t ; X_c -> X_c X_t
                k1 = self._phase(Xx[a], Xz[a], Xx[b], Xz[b])
                k2 = self._phase(Zx[a], Zz[a], Zx[b], Zz[b])
                if (k1 | k2) & 1:
                    raise RuntimeError(_KERNEL_ERRORS[1])
                Xx[b] ^= Xx[a]; Xz[b] ^= Xz[a]
                Zx[a] ^= Zx[b]; Zz[a] ^= Zz[b]
                sgn[b] ^= sgn[a] ^ (k1 == 2)
                sgn[n + a] ^= sgn[n + b] ^ (k2 == 2)
                if tau is not None:
                    tau[b] ^= tau[a]
                    tau[n + a] ^= tau[n + b]
            elif op == OP_H:                             # Z_a <-> X_a
                Xz[a], Zz[a] = Zz[a], Xz[a]
                Xx[a], Zx[a] = Zx[a], Xx[a]
                sgn[a], sgn[n + a] = sgn[n + a], sgn[a]
                if tau is not None:
                    tau[a], tau[n + a] = tau[n + a], tau[a]
            elif op == OP_S or op == OP_SDG:             # X_a -> -i X_a Z_a   (S^dag: +i X_a Z_a)
                k = self._phase(Zx[a], Zz[a], Xx[a], Xz[a])
                if not k & 1:
                    raise RuntimeError(_KERNEL_ERRORS[1])
                Zx[a] ^= Xx[a]; Zz[a] ^= Xz[a]
                sgn[n + a] ^= sgn[a] ^ (k == (3 if op == OP_S else 1))
                if tau is not None:
                    tau[n + a] ^= tau[a]
            elif op == OP_X:
                sgn[a] ^= 1
            elif op == OP_Z:
                sgn[n + a] ^= 1
            elif op == OP_Y:
                sgn[a] ^= 1
                sgn[n + a] ^= 1
            elif op == OP_CZ:                            # X_a -> X_a Z_b ; X_b -> X_b Z_a
                k1 = self._phase(Zx[a], Zz[a], Xx[b], Xz[b])
                k2 = self._phase(Zx[b], Zz[b], Xx[a], Xz[a])
                if (k1 | k2) & 1:
                    raise RuntimeError(_KERNEL_ERRORS[1])
                Zx[a] ^= Xx[b]; Zz[a] ^= Xz[b]
                Zx[b] ^= Xx[a]; Zz[b] ^= Xz[a]
                sgn[n + a] ^= sgn[b] ^ (k1 == 2)
                sgn[n + b] ^= sgn[a] ^ (k2 == 2)
                if tau is not None:
                    tau[n + a] ^= tau[b]
                    tau[n + b] ^= tau[a]
            elif op == OP_SWAP:
                for L in (Xz, Xx, Zz, Zx):
                    L[a], L[b] = L[b], L[a]
                sgn[a], sgn[b] = sgn[b], sgn[a]
                sgn[n + a], sgn[n + b] = sgn[n + b], sgn[n + a]
                if tau is not None:
                    tau[a], tau[b] = tau[b], tau[a]
                    tau[n + a], tau[n + b] = tau[n + b], tau[n + a]
            else:
                raise ValueError(_KERNEL_ERRORS[2])

    def measure(self, a: int, sym: int, outcome: int = 0) -> tuple:
        """Rules M1 / M2 for qubit a; a random outcome gets symbol number `sym`
        (`outcome` is its value in concrete mode)."""
        A = self.Xx[a]                                   # stabilizer rows anticommuting with Z_a
        if not A:                                        # M1: the scalar of U^dag Z_a U
            return False, self.sgn[a], (self.tau[a] if self.tau is not None else 0), -1
        ip = (A & -A).bit_length() - 1                   # pivot p = min A
        bit = 1 << ip
        B = self.Xz[a]                                   # destabilizer rows anticommuting with Z_a
        Am, Bm = A ^ bit, B & ~bit
        rec = (ip, bit, Am, Bm, ((B >> ip) & 1) ^ ((Am & Bm).bit_count() & 1))
        # column a first, X_p^f left out: it must come out as Z_p, and f then makes
        # its scalar s_j, i.e. Dz_p = (-1)^{s_j} Z_a
        zn = self._collapse(self.Xx, self.Xz, a, a, rec, None, 0)
        if not (zn and self.Xx[a] == 0 and self.Xz[a] == bit):
            raise RuntimeError(_KERNEL_ERRORS[1])
        fnum = (outcome if self.tau is None else 0) ^ self.sgn[a]
        fvec = 0
        self.sgn[a] ^= fnum
        if self.tau is not None:
            fvec = self.tau[a] ^ (1 << sym)
            self.tau[a] ^= fvec
        self._collapse(self.Zx, self.Zz, a, self.n + a, rec, fnum, fvec)
        for q in range(self.n):
            if q != a:
                self._collapse(self.Xx, self.Xz, q, q, rec, fnum, fvec)
                self._collapse(self.Zx, self.Zz, q, self.n + q, rec, fnum, fvec)
        return True, (outcome if self.tau is None else 0), 0, ip

    def _collapse(self, XS, ZS, q, sidx, rec, fnum, fvec) -> int:
        """C^dag R C for the adjoint row R = (XS[q], ZS[q]) with scalar index sidx, where
        C = [CX(p->k), k in A'] [CZ(p, j), j in B'] h_p X_p^f (see ultsim_kernels.c).
        fnum None leaves out X_p^f.  Returns the z bit on wire p after h_p."""
        ip, bit, Am, Bm, yflag = rec
        x, z = XS[q], ZS[q]
        xp, zp = (x >> ip) & 1, (z >> ip) & 1
        flips = 0
        t1 = z & Am
        m = t1.bit_count()
        if xp:                                           # CX's: x_k ^= 1, signs
            flips ^= ((t1 & x) if zp else (t1 ^ (t1 & x))).bit_count() & 1
            flips ^= (m >> 1) & 1
            x ^= Am
        zp2 = zp ^ (m & 1)                               # z_p ^= sum z_k
        t2 = x & Bm
        mx = t2.bit_count()
        if xp:                                           # CZ's: z_j ^= 1, signs
            flips ^= ((t2 ^ (t2 & z)) if zp2 else (t2 & z)).bit_count() & 1
            flips ^= (mx >> 1) & 1
            z ^= Bm
        zp3 = zp2 ^ (mx & 1)                             # z_p ^= sum x_j
        if yflag:                                        # (S H)^dag: X -> Y -> Z -> X
            xn, zn = xp ^ zp3, xp
        else:                                            # H: X <-> Z, Y -> -Y
            xn, zn = zp3, xp
            flips ^= xp & zp3
        XS[q] = (x & ~bit) | (xn << ip)
        ZS[q] = (z & ~bit) | (zn << ip)
        if fnum is not None:                             # X_p^f flips rows with z on wire p
            flips ^= fnum & zn
            if zn and fvec:
                self.tau[sidx] ^= fvec
        self.sgn[sidx] ^= flips
        return zn

    def correct(self, sparse: tuple, sym: int, c: int) -> None:
        """Rule M3: Q applied when s_k = c xor sym is 1 flips the columns anticommuting with Q."""
        n = self.n
        for q, code in zip(*sparse):
            if code & 1:                                 # X or Y on q: anticommutes with Z_q
                self.sgn[q] ^= c
                if sym:
                    self.tau[q] ^= sym
            if code & 2:                                 # Z or Y on q: anticommutes with X_q
                self.sgn[n + q] ^= c
                if sym:
                    self.tau[n + q] ^= sym

    def expectation(self, qs, cs) -> tuple:
        """(z-type?, N1 phase exponent, sign parity, symbolic part) of prod_q adjoint columns of Q."""
        n = self.n
        px = pz = k = s = t = 0
        for q, c in zip(qs, cs):
            if c & 1:
                k += self._phase(px, pz, self.Zx[q], self.Zz[q])
                px ^= self.Zx[q]; pz ^= self.Zz[q]
                s ^= self.sgn[n + q]
                if self.tau is not None:
                    t ^= self.tau[n + q]
            if c & 2:
                k += self._phase(px, pz, self.Xx[q], self.Xz[q])
                px ^= self.Xx[q]; pz ^= self.Xz[q]
                s ^= self.sgn[q]
                if self.tau is not None:
                    t ^= self.tau[q]
            if c == 3:
                k += 1
        return px == 0, k & 3, s, t

    def forward(self) -> tuple:
        """Scalars (sign bits, symbolic parts) of the rows Dx_i, Dz_i (see ult_forward_signs)."""
        n, tau = self.n, self.tau
        signs, taus = [0] * (2 * n), [0] * (2 * n)
        for r in range(2 * n):
            i = r if r < n else r - n
            XH, ZH = (self.Xz, self.Zz) if r < n else (self.Xx, self.Zx)
            px = pz = k = s = t = 0
            for q in range(n):
                xq, zq = (XH[q] >> i) & 1, (ZH[q] >> i) & 1
                if xq:                                   # . U^dag X_q U
                    k += self._phase(px, pz, self.Zx[q], self.Zz[q])
                    px ^= self.Zx[q]; pz ^= self.Zz[q]
                    s ^= self.sgn[n + q]
                    if tau is not None:
                        t ^= tau[n + q]
                if zq:                                   # . U^dag Z_q U
                    k += self._phase(px, pz, self.Xx[q], self.Xz[q])
                    px ^= self.Xx[q]; pz ^= self.Xz[q]
                    s ^= self.sgn[q]
                    if tau is not None:
                        t ^= tau[q]
                k += xq & zq                             # Y_q = i X_q Z_q
            k &= 3
            if k & 1 or (px, pz) != ((1 << i, 0) if r < n else (0, 1 << i)):
                raise RuntimeError(_KERNEL_ERRORS[1])
            signs[r] = s ^ (k == 2)
            taus[r] = t
        return signs, taus


class StabilizerConfiguration:
    """The configuration D = (Dx_1..Dx_n ; Dz_1..Dz_n) of Def. 3.1.

    Rows 0..n-1 are the destabilizer rows Dx_i, rows n..2n-1 the stabilizer rows
    Dz_i.  Initially D0 represents |0...0>: Dx_i = X_i, Dz_i = Z_i.

    Storage.  The bits are kept column by column (qubit q: the x bits of all rows
    in X[q], the z bits in Z[q]; Wh words for the destabilizer rows and Wh for the
    stabilizer rows, interleaved in groups of four words -- see ultsim_kernels.c).
    Read column-wise the very same bits are the adjoint diagrams U^dag Z_q U
    (column q of X) and U^dag X_q U (column q of Z), and the scalars kept are those
    of the adjoint diagrams: `sgn` (2n sign bits) and, in symbolic mode, `atau`
    (their symbolic parts).  Rule M1 is then an O(1) read and rule M2 updates every
    column on its own.  The scalars of the rows themselves are recovered on demand
    (`row`, `stabilizers`, `tau_mask`, ...).

    symbolic=True  : outcomes are symbols s_j (Def. 3.14); each row carries a numeric
                     sign and a symbolic part (-1)**tau, tau a parity of outcome symbols.
                     One run covers every branch (Prop. 3.15).
    symbolic=False : one concrete shot; random outcomes are drawn from `seed`.  Uses
                     O(n^2) memory whatever the number of measurements.
    """

    def __init__(self, num_qubits: int, symbolic: bool = True, seed=None):
        n = int(num_qubits)
        self.n = n
        self.Wh = (((n + 63) >> 6) + 3) & ~3              # words per half column (multiple of 4)
        self.W = 2 * self.Wh
        self.symbolic = bool(symbolic)
        self._seed, self._rng = seed, None                # the generator is made on first use
        self._m = 0                                       # number of outcomes so far
        self._cap = 0
        self.Wm = 1 if symbolic else 0
        self._outcomes = None
        self._fwd = None                                  # cached scalars of the rows
        if _EXT is not None:                              # the buffers live in C; views on demand
            s = seed if seed is not None else int.from_bytes(os.urandom(8), "little")
            self._cfg = _EXT.alloc(n, self.symbolic, int(s) & ((1 << 64) - 1))
            return                                        # views and addresses: see __getattr__
        # Few buffers, many views: a run then costs one address per buffer, not per array.
        self._buf = np.zeros(2 * n * self.W, np.uint64)   # X (n x W) then Z (n x W)
        self._sb = np.zeros(4 * n, np.uint8)              # sgn: -1 of U^dag Z_q U (q), U^dag X_q U (n+q);
        #                                                   then yc: Y-count of each column mod 4 (255: unknown;
        #                                                   0 for the identity, whose columns have no Y wire)
        self._st = np.zeros(2, np.int64)                  # nsym (symbols so far: bit k of the rows = symbol k), err
        self.atau = np.zeros((2 * n, 1), np.uint64) if symbolic else None
        self._rb8 = np.zeros(0, np.uint8)                 # rec_random, rec_value       (cap each)
        self._rb64 = np.zeros(0, np.int64)                # rec_pivot, rec_qubit, rec_sym (cap each; sym -1: M1)
        self._rec_parity = np.zeros((0, self.Wm), np.uint64)
        self._bind()
        self._refresh_ptrs()
        if _LIB is not None:                              # Dx_i = X_i, Dz_i = Z_i
            _LIB.ult_init(self._p[0], self._p[1], n, self.Wh)
        else:
            q = np.arange(n)
            sh = (q & 63).astype(np.uint64)
            self.X[q, self._zw[q >> 6]] = np.uint64(1) << sh
            self.Z[q, self._xw[q >> 6]] = np.uint64(1) << sh

    def __getattr__(self, name):
        """Extension-backed storage: the arrays are views of the C buffers, made on first use
        and dropped whenever a buffer is replaced (`_invalidate`); likewise `_p`, the buffer
        addresses (needed by `expectation` and the kernels called through ctypes only)."""
        d = self.__dict__
        if "_cfg" not in d:
            raise AttributeError(name)
        if name == "_p":
            p = d["_p"] = _EXT.addresses(self._cfg)
            return p
        spec = _EXT_VIEWS.get(name)
        if spec is None:
            raise AttributeError(name)
        idx, dtype, shape = spec
        if name in ("atau", "_rec_parity") and not self.symbolic:
            arr = None
        else:
            arr = np.frombuffer(_EXT.buffer(self._cfg, idx), dtype)   # an empty buffer: an empty array
            if shape is not None:
                arr = arr.reshape(shape(self))
            elif name == "_nsym":
                arr = arr[:1]
            elif name == "_err":
                arr = arr[1:]
        d[name] = arr
        d["_viewed"] = True                               # _invalidate has views to drop
        return arr

    def _invalidate(self) -> None:
        """After the C side replaced a buffer: drop the views and the addresses (remade on demand)."""
        d = self.__dict__
        d.pop("_p", None)
        if d.pop("_viewed", False):
            for k in _EXT_VIEWS:
                d.pop(k, None)

    def _bind(self) -> None:
        """The arrays as views of the buffers (after any buffer is replaced)."""
        n, W, cap = self.n, self.W, self._cap
        self.X = self._buf[:n * W].reshape(n, W)
        self.Z = self._buf[n * W:].reshape(n, W)
        self.sgn, self.yc = self._sb[:2 * n], self._sb[2 * n:]
        self._nsym, self._err = self._st[:1], self._st[1:]
        self._rec_random, self._rec_value = self._rb8[:cap], self._rb8[cap:]
        self._rec_pivot, self._rec_qubit, self._rec_sym = self._rb64[:cap], self._rb64[cap:2 * cap], self._rb64[2 * cap:]

    @property
    def _zw(self) -> np.ndarray:
        """Column word holding destabilizer rows 64w.. (computed on first use)."""
        zw = self.__dict__.get("_zw_")
        if zw is None:
            w = np.arange(self.Wh)
            zw = self.__dict__["_zw_"] = 2 * (w & ~3) + (w & 3)
            self.__dict__["_xw_"] = zw + 4
        return zw

    @property
    def _xw(self) -> np.ndarray:
        """Column word holding stabilizer rows 64w.."""
        self._zw
        return self.__dict__["_xw_"]

    def _refresh_ptrs(self) -> None:
        """Addresses of the buffers for the C kernels (recomputed whenever a buffer is replaced):
        X, Z, sgn, atau, yc, rec_random, rec_value, rec_pivot, rec_qubit, rec_parity, err, rec_sym, nsym."""
        if _EXT is not None:
            self.__dict__.pop("_p", None)                 # remade on demand (__getattr__)
            return
        n, cap, sym = self.n, self._cap, self.symbolic
        b, s, st = self._buf.ctypes.data, self._sb.ctypes.data, self._st.ctypes.data
        r8 = self._rb8.ctypes.data if cap else 0
        r64 = self._rb64.ctypes.data if cap else 0
        self._p = (b, b + 8 * n * self.W, s, self.atau.ctypes.data if sym else 0, s + 2 * n,
                   r8, r8 + cap, r64, r64 + 8 * cap, self._rec_parity.ctypes.data if sym else 0, st + 8,
                   r64 + 16 * cap, st)
        pv = self.__dict__.get("_pv")                     # the argument block of ult_run_adj_p
        if pv is None:
            pv = self._pv = np.zeros(24, np.int64)
            pv[13:16] = (n, self.Wh, self.Wm)
            self._pvp = pv.ctypes.data
        pv[:13] = self._p
        pv[15] = self.Wm

    # -- outcome records -----------------------------------------------------------------
    def _reserve(self, m_total: int, s_total: int = 0, keep: int | None = None) -> None:
        """Room for m_total outcomes and, in a symbolic run, s_total symbols; the first
        `keep` record rows (default: the outcomes so far) are carried over.

        The symbolic rows hold one bit per symbol (random outcome), not per measurement:
        a circuit whose outcomes are mostly deterministic keeps them short."""
        if _EXT is not None:
            changed = _EXT.reserve(self._cfg, m_total, s_total, self._m if keep is None else keep)
            _, _, self.Wm, _, self._cap, _ = _EXT.state(self._cfg)
            if changed:
                self._invalidate()
            return
        grow_m = m_total > self._cap
        Wm = self.Wm
        if self.symbolic:
            while 64 * Wm < s_total:                      # doubling: the C and Python paths agree
                Wm *= 2
        if not grow_m and Wm == self.Wm:
            return
        cap = max(64, m_total, 2 * self._cap) if grow_m else self._cap
        m = self._m if keep is None else keep
        if grow_m:
            rb8 = np.zeros(2 * cap, np.uint8)
            rb8[:m], rb8[cap:cap + m] = self._rec_random[:m], self._rec_value[:m]
            rb64 = np.zeros(3 * cap, np.int64)
            rb64[:m], rb64[cap:cap + m], rb64[2 * cap:2 * cap + m] = (self._rec_pivot[:m], self._rec_qubit[:m],
                                                                       self._rec_sym[:m])
            self._rb8, self._rb64 = rb8, rb64
        if self.symbolic:
            par = np.zeros((cap, Wm), np.uint64)
            par[:m, :self.Wm] = self._rec_parity[:m]
            if Wm != self.Wm:
                atau = np.zeros((2 * self.n, Wm), np.uint64)
                atau[:, :self.Wm] = self.atau
                self.atau = atau
            self._rec_parity, self.Wm = par, Wm
        self._cap = cap
        self._bind()
        self._refresh_ptrs()

    # -- symbols: numbered in order of creation; the paper numbers them by measurement ------
    def _symbol_measurements(self) -> np.ndarray:
        """Measurement index of each symbol: symbol k is the k-th random outcome."""
        return np.flatnonzero(self._rec_random[:self._m])

    def _to_measurement_mask(self, v: int, s2m=None) -> int:
        """Bitmask over symbol numbers -> bitmask over outcome numbers s_j (Def. 3.14)."""
        if not v:
            return 0
        if s2m is None:
            s2m = self._symbol_measurements()
        r = 0
        while v:
            lsb = v & -v
            r |= 1 << int(s2m[lsb.bit_length() - 1])
            v ^= lsb
        return r

    @property
    def outcomes(self) -> list[Outcome]:
        if self._outcomes is None:
            if self._m and self.symbolic:
                s2m, Wa = self._symbol_measurements(), max(1, (int(self._nsym[0]) + 63) >> 6)
                par = [self._to_measurement_mask(v, s2m) for v in _rows_to_ints(self._rec_parity[:self._m, :Wa])]
            else:
                par = [0] * self._m
            self._outcomes = [Outcome(j, int(self._rec_qubit[j]), bool(self._rec_random[j]),
                                      int(self._rec_value[j]), par[j],
                                      int(self._rec_pivot[j]) if self._rec_random[j] else None)
                              for j in range(self._m)]
        return self._outcomes

    def _outcome(self, j: int) -> Outcome:
        par = self._to_measurement_mask(_rows_to_ints(self._rec_parity[j:j + 1])[0]) if self.symbolic else 0
        rnd = bool(self._rec_random[j])
        return Outcome(j, int(self._rec_qubit[j]), rnd, int(self._rec_value[j]), par,
                       int(self._rec_pivot[j]) if rnd else None)

    # -- the adjoint columns and the pure-Python engine ---------------------------------------
    def _engine(self) -> _AdjointEngine:
        low = (1 << self.n) - 1

        def halves(A):
            return ([v & low for v in _rows_to_ints(A[:, self._zw])],
                    [v & low for v in _rows_to_ints(A[:, self._xw])])
        Xz, Xx = halves(self.X)
        Zz, Zx = halves(self.Z)
        return _AdjointEngine(self.n, Xz, Xx, Zz, Zx, self.sgn.astype(int).tolist(),
                              _rows_to_ints(self.atau) if self.symbolic else None)

    def _store(self, eng: _AdjointEngine) -> None:
        for A, z, x in ((self.X, eng.Xz, eng.Xx), (self.Z, eng.Zz, eng.Zx)):
            A[:, self._zw] = _ints_to_rows(z, self.Wh)
            A[:, self._xw] = _ints_to_rows(x, self.Wh)
        self.sgn[:] = eng.sgn
        if self.symbolic:
            self.atau[:] = _ints_to_rows(eng.tau, self.Wm)
        self._refresh_ptrs()

    def _positions(self):
        """Bit positions, within a column, of the destabilizer and stabilizer rows."""
        q = np.arange(self.n)
        return 64 * self._zw[q >> 6] + (q & 63), 64 * self._xw[q >> 6] + (q & 63)

    def adjoint_row(self, q: int, pauli: str = "Z") -> PauliString:
        """U^dag Z_q U (pauli="Z") or U^dag X_q U (pauli="X") with its numeric scalar."""
        col = (self.X if pauli == "Z" else self.Z)[q]
        bits = np.unpackbits(np.ascontiguousarray(col, dtype="<u8").view(np.uint8), bitorder="little")
        zpos, xpos = self._positions()
        codes = (bits[xpos] | (bits[zpos] << 1)).astype(np.uint8)
        return PauliString.from_codes(codes.tobytes(), 2 * int(self.sgn[q if pauli == "Z" else self.n + q]))

    def adjoint_symbols(self, q: int, pauli: str = "Z") -> list[int]:
        """Outcome symbols in the symbolic scalar of U^dag Z_q U / U^dag X_q U."""
        if not self.symbolic:
            return []
        idx = q if pauli == "Z" else self.n + q
        return _bit_indices(self._to_measurement_mask(_rows_to_ints(self.atau[idx:idx + 1])[0]))

    # -- rows ------------------------------------------------------------------------
    def _forward(self) -> tuple:
        """(sign bits (2n,), symbolic parts (2n ints)) of the rows, from the adjoint scalars."""
        if self._fwd is None:
            n = self.n
            if _use_c():
                sign = np.zeros(2 * n, np.uint8)
                tau = np.zeros((2 * n, max(self.Wm, 1)), np.uint64)
                rc = _LIB.ult_forward_signs(_ptr(self.X), _ptr(self.Z), _ptr(self.sgn), _ptr(self.atau),
                                            n, self.Wh, self.Wm, _ptr(sign), _ptr(tau))
                if rc:
                    raise RuntimeError(_KERNEL_ERRORS.get(rc, rc))
                taus = _rows_to_ints(tau) if self.symbolic else [0] * (2 * n)
            else:
                signs, taus = self._engine().forward()
                sign = np.array(signs, np.uint8)
            self._fwd = (sign, taus)
        return self._fwd

    def _row_bits(self):
        """x bits (2n, n) and z bits (2n, n) of the rows."""
        rows = np.concatenate(self._positions())
        xb = _unpack_rows(self.X, 64 * self.W)[:, rows].T
        zb = _unpack_rows(self.Z, 64 * self.W)[:, rows].T
        return np.ascontiguousarray(xb), np.ascontiguousarray(zb)

    def to_arrays(self):
        """(x bits (2n, n), z bits (2n, n), phase exponents (2n,)) of the rows."""
        xb, zb = self._row_bits()
        return xb, zb, (2 * self._forward()[0]).astype(np.uint8)

    def to_paulis(self) -> list[PauliString]:
        xb, zb, k = self.to_arrays()
        codes = (xb | (zb << 1)).astype(np.uint8)
        return [PauliString.from_codes(codes[r].tobytes(), int(k[r])) for r in range(2 * self.n)]

    def row(self, r: int) -> PauliString:
        i = r if r < self.n else r - self.n
        w, s = int((self._zw if r < self.n else self._xw)[i >> 6]), np.uint64(i & 63)
        one = np.uint64(1)
        codes = ((self.X[:, w] >> s) & one) | (((self.Z[:, w] >> s) & one) << one)
        return PauliString.from_codes(codes.astype(np.uint8).tobytes(), 2 * int(self._forward()[0][r]))

    def destabilizer(self, i: int) -> PauliString:
        return self.row(i)

    def stabilizer(self, i: int) -> PauliString:
        return self.row(self.n + i)

    def stabilizers(self) -> list[PauliString]:
        return self.to_paulis()[self.n:]

    def destabilizers(self) -> list[PauliString]:
        return self.to_paulis()[:self.n]

    def tau_mask(self, r: int) -> int:
        """Symbolic part of row r as a bitmask over outcome symbols (0 in concrete mode)."""
        return self._to_measurement_mask(self._forward()[1][r]) if self.symbolic else 0

    def row_symbols(self, r: int) -> list[int]:
        """Outcome symbols in the symbolic scalar of row r."""
        return _bit_indices(self.tau_mask(r))

    def row_with_outcomes(self, r: int, outcomes) -> PauliString:
        """Row r with the outcome symbols replaced by values (outcomes[j] in {0,1})."""
        P = self.row(r)
        flip = sum(outcomes[j] for j in self.row_symbols(r)) & 1
        return PauliString.from_codes(P.codes, P.phase + 2 * flip)

    def is_proper(self) -> bool:
        """Check the symplectic relations of Def. 3.1 (O(n^3), for tests)."""
        xb, zb = self._row_bits()
        x, z = xb.astype(np.int64), zb.astype(np.int64)
        gram = (x @ z.T + z @ x.T) % 2
        n = self.n
        target = np.zeros((2 * n, 2 * n), np.int64)
        target[:n, n:] = np.eye(n, dtype=np.int64)
        target[n:, :n] = np.eye(n, dtype=np.int64)
        return bool(np.array_equal(gram, target))

    def copy(self) -> "StabilizerConfiguration":
        c = StabilizerConfiguration.__new__(StabilizerConfiguration)
        skip = _CONFIG_VIEWS | (_EXT_VIEWS.keys() if _EXT is not None else set()) | {"_cfg", "_p", "_viewed"}
        for k, v in self.__dict__.items():
            if k not in skip:                             # the views are rebuilt on the copied buffers
                c.__dict__[k] = v.copy() if isinstance(v, np.ndarray) else v
        c._rng = None if self._rng is None else np.random.default_rng(self._rng.integers(0, 2**63))
        c._outcomes = None
        c._fwd = None
        if _EXT is not None:
            c._cfg = _EXT.copy(self._cfg)
        else:
            c._bind()
        c._refresh_ptrs()
        return c

    def __str__(self) -> str:
        rows = self.to_paulis()

        def fmt(r):
            sym = "".join(f"(-1)^s{j}" for j in self.row_symbols(r))
            if not sym:
                return str(rows[r])
            sign = {0: "", 1: "i", 2: "-", 3: "-i"}[rows[r].phase]
            return f"{sign}{sym}·{rows[r].letters}"
        n = self.n
        return ("Dx: " + ", ".join(fmt(r) for r in range(n)) + "\nDz: "
                + ", ".join(fmt(r) for r in range(n, 2 * n)))

    # -- expectation values (Heisenberg picture) ---------------------------------------
    def expectation(self, Q, outcomes=None):
        """<0^n| U^dag Q U |0^n>: the expectation of the Pauli observable Q in the state the
        configuration represents, read off the adjoint columns: +1, -1 or 0 (a complex
        number when Q carries a scalar +-i).  In a symbolic run the sign may depend on the
        outcome symbols; then `outcomes` (values indexed by outcome number) must be given.
        Measuring Z_a has probability (1 + expectation(Z_a))/2 of outcome 0."""
        n = self.n
        k0 = _as_pauli(Q, n).phase if isinstance(Q, (PauliString, str)) else 0
        qs, cs = _sparse_pauli(Q, n)
        if _use_c():
            qa = np.array(qs or [0], np.int32)
            ca = np.frombuffer(cs or b"\0", np.uint8)
            out = np.zeros(3, np.int32)
            tau = np.zeros(max(self.Wm, 1), np.uint64)
            rc = _LIB.ult_expectation(self._p[0], self._p[1], self._p[2], self._p[3], n, self.Wh, self.Wm,
                                      _ptr(qa), _ptr(ca), len(qs), _ptr(tau), _ptr(out))
            if rc:
                raise RuntimeError(_KERNEL_ERRORS.get(rc, rc))
            ztype, k, sg = bool(out[0]), int(out[1]), int(out[2])
            t = _rows_to_ints(tau[None, :])[0] if self.symbolic else 0
        else:
            ztype, k, sg, t = self._engine().expectation(qs, cs)
        if not ztype:
            return 0
        if t:
            js = _bit_indices(self._to_measurement_mask(t))
            if outcomes is None:
                raise ValueError(f"the expectation depends on the outcome symbols {js}; pass outcomes=")
            sg ^= sum(int(outcomes[j]) for j in js) & 1
        val = (1, 1j, -1, -1j)[(k0 + k) & 3] * (-1) ** sg
        return int(val.real) if val.imag == 0 else val

    def probability(self, a: int, value: int = 0, outcomes=None) -> float:
        """Probability that measuring qubit a now gives `value`: 0, 1/2 or 1."""
        e = self.expectation(PauliString.single(self.n, a, "Z"), outcomes)
        return (1 + e) / 2 if value == 0 else (1 - e) / 2

    # -- rules G, M1, M2, M3 ---------------------------------------------------------------
    def measure(self, a: int) -> Outcome:
        """Measure qubit a in the computational basis (rules M1 / M2)."""
        self._run_ops(np.array([[OP_MEASURE, a, -1]], np.intc), [], 0)
        return self._outcome(self._m - 1)

    def apply_pauli_correction(self, Q, k: int) -> None:
        """Rule M3: apply Q when outcome k is 1, i.e. D -> (-1)**(s_k eps(Q, D)) D."""
        if not 0 <= k < self._m:
            raise ValueError(f"no outcome number {k}")
        P = [_sparse_pauli(Q, self.n)]
        self._run_ops(np.array([[OP_CPAULI, 0, k]], np.intc), P, 0, _flat_paulis(P))

    def run(self, circuit: Circuit) -> "StabilizerConfiguration":
        """Apply a circuit: rule G for gates, M1/M2 for measurements, M3 for corrections."""
        if circuit.num_qubits != self.n:
            raise ValueError("circuit and configuration act on different numbers of qubits")
        if _EXT is not None and _use_c():                 # the circuit's own buffer, no numpy view of it
            return self._run_ext(circuit._ops, circuit.pauli_arrays(), self._m, circuit.num_measurements)
        return self._run_ops(circuit.ops_array(), circuit._paulis, self._m, circuit.pauli_arrays(),
                             circuit.num_measurements, circuit._pauli_ptrs())

    def _run_ext(self, ops, arrays: tuple, k_offset: int, n_new: int) -> "StabilizerConfiguration":
        """The whole run in C, one call.  ops: a contiguous buffer of (opcode, a, b) int32
        triples (a circuit's array or an (m, 3) intc array); n_new: its measurements (-1: count)."""
        rc, err, self._m, self.Wm, self._cap, _, changed = _EXT.run(
            self._cfg, ops, arrays[0], arrays[1], arrays[2], self._m, k_offset, n_new)
        if changed:
            self._invalidate()
        if rc:
            raise RuntimeError(f"operation {err}: {_KERNEL_ERRORS.get(rc, rc)}")
        self._outcomes = None
        self._fwd = None
        return self

    def _run_ops(self, arr: np.ndarray, paulis: list, k_offset: int, arrays=None,
                 n_new: int | None = None, ptrs=None) -> "StabilizerConfiguration":
        arr = np.ascontiguousarray(arr, dtype=np.intc)
        if _EXT is not None and _use_c():
            return self._run_ext(arr, arrays if arrays is not None else _flat_paulis(paulis), k_offset,
                                 -1 if n_new is None else n_new)
        if n_new is None:
            n_new = int(np.count_nonzero(arr[:, 0] == OP_MEASURE))
        if n_new:
            self._reserve(self._m + n_new)
        bits = None
        if not self.symbolic and n_new:
            if _EXT is not None:                          # the same stream as the C path draws
                bits = np.frombuffer(_EXT.draw_bits(self._cfg, n_new), np.int8)
            else:
                if self._rng is None:
                    self._rng = np.random.default_rng(self._seed)
                bits = self._rng.integers(0, 2, n_new, dtype=np.int8)
        if _use_c():
            if ptrs is None:
                arrays = arrays if arrays is not None else _flat_paulis(paulis)   # kept alive here
                ptrs = tuple(a.ctypes.data for a in arrays)
            base, nops = arr.ctypes.data, len(arr)
            pbits = _EMPTY_BITS_PTR if bits is None else bits.ctypes.data        # ignored in a symbolic run
            pv = self._pv
            pv[16:24] = (base, nops, ptrs[0], ptrs[1], ptrs[2], self._m, k_offset, pbits)
            lo = done = 0
            while True:
                rc = _LIB.ult_run_adj_p(self._pvp)
                if rc == 0:
                    break
                if rc != _NO_SYMBOLS:
                    raise RuntimeError(f"operation {lo + int(self._err[0])}: {_KERNEL_ERRORS.get(rc, rc)}")
                # The symbolic rows have one bit per symbol (random outcome) and are full: the
                # kernel stopped before measurement `i` of the remaining operations, everything
                # earlier applied.  Double their width and resume there.
                i = int(self._err[0])
                k = int(np.count_nonzero(arr[lo:lo + i, 0] == OP_MEASURE))
                self._m += k
                done += k
                lo += i
                self._reserve(self._cap, 64 * self.Wm + 1)
                pv[16], pv[17], pv[21], pv[23] = base + 12 * lo, nops - lo, self._m, pbits + done
            self._m += n_new - done
        else:
            self._run_python(arr, paulis, k_offset, bits)
            self._m += n_new
        self._outcomes = None
        self._fwd = None
        return self

    def _run_python(self, arr: np.ndarray, paulis: list, k_offset: int, bits) -> None:
        eng = self._engine()
        j = j0 = self._m
        special = np.flatnonzero(arr[:, 0] >= OP_MEASURE).tolist()
        start = 0
        for idx in special + [len(arr)]:
            for s in range(start, idx, _CHUNK):
                eng.gates(arr[s:min(idx, s + _CHUNK)].tolist())
            if idx < len(arr):
                op, a, b = arr[idx].tolist()
                if op == OP_MEASURE:
                    outcome = 0 if bits is None else int(bits[j - j0]) & 1
                    s = int(self._nsym[0])
                    random, value, parity, pivot = eng.measure(a, s, outcome)
                    self._rec_random[j], self._rec_value[j] = random, value
                    self._rec_pivot[j], self._rec_qubit[j] = pivot, a
                    self._rec_sym[j] = s if random else -1
                    if random:
                        self._nsym[0] = s + 1
                        if self.symbolic and s >= 64 * self.Wm:
                            self._reserve(self._cap, s + 1, keep=j)   # widen the symbolic rows (as the C path does)
                    if self.symbolic:
                        self._rec_parity[j] = _ints_to_rows([parity], self.Wm)[0]
                    j += 1
                elif op == OP_CPAULI:
                    k = b + k_offset
                    if not self.symbolic:
                        sym, c = 0, int(self._rec_value[k]) & 1
                    elif self._rec_random[k]:
                        sym, c = 1 << int(self._rec_sym[k]), 0
                    else:
                        sym, c = _rows_to_ints(self._rec_parity[k:k + 1])[0], int(self._rec_value[k])
                    eng.correct(paulis[a], sym, c)
                else:
                    raise ValueError(_KERNEL_ERRORS[3])
            start = idx + 1
        self._store(eng)
        self.yc[:] = 255                                  # the bits changed behind the C kernels' back


class MeasurementRecord:
    """The measurement record of a run in packed form, detached from the configuration.

    Symbolic run (Cor. 3.16): outcome j is  value[j] xor (xor of the symbols set in
    parity[j]), the symbols being the random outcomes; symbol k is measurement
    symbol_measurement[k].  `sample` and `evaluate` are sparse: each deterministic
    outcome XORs the few symbols of its row, bit-sliced over the shots.
    """

    def __init__(self, random, value, parity, qubit, pivot):
        self.random = np.asarray(random, bool)             # (m,)  M2 fired
        self.value = np.array(value, np.uint8)             # (m,)  constants c_j (the shot, concretely)
        self.parity = None if parity is None else np.ascontiguousarray(parity, np.uint64)   # (m, Wa), bit k = symbol k
        self.qubit = np.array(qubit, np.int64)             # copies: the record must not hold the configuration
        self.pivot = np.array(pivot, np.int64)
        self.symbol_measurement = np.flatnonzero(self.random)          # symbol k -> measurement
        self._symbol_of = np.full(len(self.value), -1, np.int64)       # measurement -> symbol or -1
        self._symbol_of[self.symbol_measurement] = np.arange(self.num_random)

    @property
    def symbolic(self) -> bool:
        return self.parity is not None

    @property
    def num_measurements(self) -> int:
        return len(self.value)

    @property
    def num_random(self) -> int:
        return len(self.symbol_measurement)

    def _apply(self, rb: np.ndarray, S: int) -> np.ndarray:
        """Outcomes for the symbol values rb ((num_random, Ws) uint64, bit t of word w = shot
        64 w + t): (S, m) uint8, S <= 64 Ws."""
        m, Ws = len(self.value), rb.shape[1]
        if _use_c():
            out = np.empty((S, m), np.uint8)
            rb = np.ascontiguousarray(rb, np.uint64)
            rc = _LIB.ult_sample_bits(_ptr(self.parity), m, self.parity.shape[1], _ptr(rb), Ws,
                                      _ptr(self.value), _ptr(self._symbol_of), S, _ptr(out))
            if rc:
                raise RuntimeError(_KERNEL_ERRORS.get(rc, rc))
            return out
        out = np.empty((64 * Ws, m), np.uint8)
        out[:] = self.value[None, :]
        if self.num_random:
            rbits = np.unpackbits(np.ascontiguousarray(rb, dtype="<u8").view(np.uint8).reshape(len(rb), -1),
                                  axis=1, bitorder="little")                       # (R, 64 Ws)
            out[:, self.symbol_measurement] = rbits.T
        rows, words = np.nonzero(self.parity)                                      # sparse rows
        if rows.size:
            vals = self.parity[rows, words]
            bits = np.unpackbits(np.ascontiguousarray(vals, dtype="<u8").view(np.uint8).reshape(-1, 8),
                                 axis=1, bitorder="little")                        # (nnz words, 64)
            e, pos = np.nonzero(bits)
            sym, row = words[e] * 64 + pos, rows[e]                                # row is sorted
            starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
            acc = np.bitwise_xor.reduceat(rb[sym], starts, axis=0)                 # (rows, Ws)
            abits = np.unpackbits(np.ascontiguousarray(acc, dtype="<u8").view(np.uint8).reshape(len(starts), -1),
                                  axis=1, bitorder="little")
            out[:, row[starts]] ^= abits.T
        return out[:S]

    def evaluate(self, random_bits) -> list[int]:
        """Outcomes of every measurement given values of the random (M2) symbols.

        random_bits: dict {j: bit} or sequence indexed by the measurement number j (only
        the random j are read).
        """
        if not self.symbolic:
            raise ValueError("evaluate needs a symbolic run")
        rb = np.zeros((self.num_random, 1), np.uint64)
        rb[:, 0] = [int(random_bits[int(j)]) & 1 for j in self.symbol_measurement]
        return self._apply(rb, 1)[0].tolist()

    def sample(self, shots: int = 1, seed=None) -> np.ndarray:
        """(shots, m) array of measurement outcomes, sampled from the symbolic record."""
        if not self.symbolic:
            raise ValueError("a concrete run holds one shot (see .values); use symbolic=True to sample")
        rng = np.random.default_rng(seed)
        Ws = (shots + 63) >> 6
        rb = rng.integers(0, np.iinfo(np.uint64).max, size=(self.num_random, Ws), dtype=np.uint64, endpoint=True)
        return self._apply(rb, shots)


class SimulationResult:
    """Outcome of `simulate`: final configuration and the measurement record.

    Symbolic run: one run covers every outcome branch (Prop. 3.15); `sample` draws
    shots from it without re-simulating.  Concrete run: `values` is the one shot.
    """

    def __init__(self, configuration: StabilizerConfiguration):
        self.configuration = configuration
        self._record = None

    @property
    def symbolic(self) -> bool:
        return self.configuration.symbolic

    @property
    def outcomes(self) -> list[Outcome]:
        return self.configuration.outcomes

    @property
    def num_measurements(self) -> int:
        return self.configuration._m

    @property
    def num_random(self) -> int:
        return int(self.configuration._nsym[0])

    @property
    def record(self) -> MeasurementRecord:
        """The record in packed form (a copy; the configuration itself may then be dropped)."""
        if self._record is None:
            cfg = self.configuration
            m, Wa = cfg._m, max(1, (int(cfg._nsym[0]) + 63) >> 6)
            par = None
            if cfg.symbolic:
                rows = np.flatnonzero(cfg._rec_random[:m] == 0)
                if 2 * len(rows) < m:                     # mostly random outcomes (zero rows): gather the others
                    par = np.zeros((m, Wa), np.uint64)
                    if len(rows):
                        par[rows] = cfg._rec_parity[rows, :Wa]
                else:                                     # mostly deterministic: the plain slice copy is faster
                    par = cfg._rec_parity[:m, :Wa].copy()
            self._record = MeasurementRecord(cfg._rec_random[:m], cfg._rec_value[:m], par,
                                             cfg._rec_qubit[:m], cfg._rec_pivot[:m])
        return self._record

    @property
    def values(self) -> np.ndarray:
        """Concrete run: the measured bits.  (Symbolic run: the constants c_j.)"""
        cfg = self.configuration
        return cfg._rec_value[:cfg._m].copy()

    @property
    def detectors(self) -> list[str]:
        """The detectors s_j + tau_j = c_j of Cor. 3.16 (one per M1 measurement)."""
        if not self.symbolic:
            raise ValueError("detectors need a symbolic run (simulate(circuit, symbolic=True))")
        return [o.detector() for o in self.outcomes if not o.random]

    def evaluate(self, random_bits) -> list[int]:
        """Outcomes of every measurement given values of the random (M2) symbols.

        random_bits: dict {j: bit} or sequence indexed by j (only random j are read).
        """
        return self.record.evaluate(random_bits)

    def sample(self, shots: int = 1, seed=None) -> np.ndarray:
        """(shots, m) array of measurement outcomes, sampled from the symbolic record."""
        return self.record.sample(shots, seed)

    def __repr__(self) -> str:
        kind = "symbolic" if self.symbolic else "concrete"
        return (f"SimulationResult({kind}, {self.configuration.n} qubits, {self.num_measurements} measurements, "
                f"{self.num_random} random)")


def simulate(circuit: Circuit, *, symbolic: bool = True, seed=None) -> SimulationResult:
    """Run a Clifford circuit with measurements from |0...0>.

    symbolic=True (default): all outcome branches at once (Prop. 3.15), with detectors
    and `sample()`.  symbolic=False: one concrete shot drawn with `seed`.
    """
    return SimulationResult(StabilizerConfiguration(circuit.num_qubits, symbolic, seed).run(circuit))


# =============================================================================
# 8. Parent Hamiltonians (arXiv:2301.05717)
# =============================================================================

def stabilizer_generators(circuit: Circuit) -> list[PauliString]:
    """Q_j = U Z_j U^dag, j = 0..n-1: generators of the stabilizer group of U|0^n>."""
    n = circuit.num_qubits
    rows = PauliRows(n, n)
    q = np.arange(n)
    rows.Z[q, q >> 6] = np.uint64(1) << (q & 63).astype(np.uint64)
    return rows.apply(circuit).to_paulis()


def parent_hamiltonian(circuit: Circuit) -> list[tuple[float, PauliString]]:
    """H = n/2 . 1 - 1/2 sum_j Q_j  (arXiv:2301.05717): ground state U|0^n>, gap 1, n+1 terms."""
    n = circuit.num_qubits
    return [(n / 2, PauliString.identity(n))] + [(-0.5, Q) for Q in stabilizer_generators(circuit)]


if __name__ == "__main__":
    print(f"ultsim backend: {BACKEND}")
    bell = Circuit(2).h(0).cx(0, 1)
    print("Bell pair, Example 3.7:")
    for label in ("XI", "IX", "ZI", "IZ"):
        print(f"  U {label} U^dag = {conjugate(label, bell)}")
    c = bell.copy()
    c.measure(0)
    c.measure(1)
    res = simulate(c)
    for o in res.outcomes:
        print("  " + o.expression())
    print("  detectors:", res.detectors)
