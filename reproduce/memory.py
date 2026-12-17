"""Making memory free before a large run.

Much of a node's memory holds the system's file cache, and the first allocation that
needs it waits while the cache is given back.  So an nbytes buffer is written page by page and
freed again, untimed, and the timed run finds its memory free, ultsim's or stim's alike.  The
buffer is spread over the memory nodes: a table in huge pages takes each page from the node it is
due on only if that node has one free, and goes to another node otherwise."""
import ctypes
import os
import platform
import sys

import numpy as np

_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}
_MPOL_DEFAULT, _MPOL_INTERLEAVE = 0, 3


def _allowed_nodes():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("Mems_allowed_list:"):
                nodes = []
                for part in line.split()[1].split(","):
                    a, _, b = part.partition("-")
                    nodes.extend(range(int(a), int(b or a) + 1))
                return nodes
    return []


def _set_policy(mode, nodes=()):
    """This thread's memory policy (Linux); False when it cannot be set: nothing depends on it."""
    nr = _SET_MEMPOLICY.get(platform.machine())
    if nr is None or sys.platform != "linux":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    mask = ctypes.c_ulong(sum(1 << k for k in nodes if k < 64))
    return libc.syscall(ctypes.c_long(nr), ctypes.c_long(mode), ctypes.byref(mask) if nodes else None,
                        ctypes.c_ulong(65 if nodes else 0)) == 0


def make_free(nbytes):
    """Write one byte per page of an nbytes buffer, spread over the memory nodes, and free it."""
    try:
        nodes = _allowed_nodes()
    except OSError:
        nodes = []
    spread = len(nodes) > 1 and os.environ.get("ULTSIM_NUMA_INTERLEAVE", "1") != "0" and _set_policy(_MPOL_INTERLEAVE, nodes)
    a = np.empty(int(nbytes), np.uint8)
    a[::4096] = 1
    del a
    if spread:
        _set_policy(_MPOL_DEFAULT)
