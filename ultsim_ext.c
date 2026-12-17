/* ultsim_ext.c -- the Python side of a configuration in C.
 *
 * Built together with ultsim_kernels.c into one extension module when Python's
 * headers are available (ultsim.py falls back to the one-file ctypes build
 * otherwise).  The module owns the buffers of a StabilizerConfiguration and runs
 * circuits on them, so that a run costs one call; the buffers are exposed to
 * Python through the buffer protocol (views that keep the configuration alive).
 *
 *   cfg = alloc(n, symbolic, seed)             a configuration (capsule), identity
 *   state(cfg) -> (n, Wh, Wm, m, cap, nsym)
 *   reserve(cfg, m_total, s_total, keep) -> changed
 *   run(cfg, ops, pq, pc, poff, m_next, k_offset, n_new) -> (rc, err_index, m, Wm, cap, nsym, changed)
 *   draw_bits(cfg, k) -> bytes                 k outcome bits from the configuration's generator
 *   copy(cfg) -> capsule
 *   buffer(cfg, which) -> object exporting buffer `which` (see BUF_* below)
 *   addresses(cfg) -> tuple of the 13 addresses in the order ult_run_adj_p expects
 *
 * Blocks that may be reallocated (records, symbolic rows) are freed on growth
 * only if no view of them was ever taken; otherwise they stay alive with the
 * configuration, so that a view can never dangle.
 */
#define PY_SSIZE_T_CLEAN
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int32_t ult_run_adj(uint64_t *X, uint64_t *Z, uint8_t *sgn, uint64_t *atau, uint8_t *yc,
                    int64_t n, int64_t Wh, int64_t Wm, const int32_t *ops, int64_t nops,
                    const int32_t *pq, const uint8_t *pc, const int64_t *poff,
                    int64_t m_next, int64_t k_offset, const int8_t *outcome_bits,
                    int8_t *rec_random, int8_t *rec_value, int64_t *rec_pivot, int64_t *rec_qubit,
                    uint64_t *rec_parity, int64_t *rec_sym, int64_t *nsym, int64_t *err_index);
void ult_init(uint64_t *X, uint64_t *Z, int64_t n, int64_t Wh);

#define OP_MEASURE 9
#define ULT_NO_SYMBOLS 5
#define NBUF 12
enum { BUF_X, BUF_Z, BUF_SGN, BUF_YC, BUF_ATAU, BUF_RR, BUF_RV, BUF_RP, BUF_RQ, BUF_RS, BUF_PAR, BUF_ST };

typedef struct {
    int64_t n, Wh, W, Wm, m, cap;
    int symbolic;
    uint64_t *X, *Z;               /* n x W each */
    uint8_t *sgn, *yc;             /* 2n each */
    int64_t *st;                   /* [0] nsym, [1] err */
    uint64_t *atau;                /* 2n x Wm (symbolic) */
    int8_t *rr, *rv;               /* cap each: rec_random, rec_value */
    int64_t *rp, *rq, *rs;         /* cap each: rec_pivot, rec_qubit, rec_sym */
    uint64_t *par;                 /* cap x Wm: rec_parity (symbolic) */
    uint64_t rng;                  /* splitmix64 state for concrete outcomes */
    unsigned exported;             /* bit i: a view of buffer i was taken */
    void **grave;                  /* replaced blocks still possibly viewed */
    int ngrave, cgrave;
} cfg_t;

static const char *CAPSULE_NAME = "ultsim.configuration";
static const int8_t EMPTY_BITS[1] = {0};

static uint64_t splitmix(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void *zalloc(size_t bytes)
{
    return calloc(bytes ? bytes : 1, 1);
}

/* -- the tables ------------------------------------------------------------------------
 * On Linux: aligned to the cache line, so that a word group of a column is one line of 64
 * bytes (glibc's large blocks start 16 bytes into a page).  A big table is a mapping of its
 * own, zero without being touched and spread over the memory nodes this process may use (the
 * threads sit on all of them and each reads every column), and from TABLE_HUGE_BYTES on it asks
 * for huge pages: a gate reaches into columns far apart, and 4 KB pages cost the gates 1.6x at
 * n = 10^5, 1.9x at n = 3 * 10^5.  Elsewhere plain malloc: on macOS its large blocks are aligned
 * to the page already, and it keeps them for the next run, which a mapping of our own would
 * have to fault in again (0.9x on a tableau of 2 * 10^4 qubits). */
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#define TABLE_MAP_BYTES ((size_t)32 << 20)
#define TABLE_HUGE_BYTES ((size_t)1 << 30)
#define TABLE_ALIGN ((size_t)2 << 20)
#define TABLE_ROUND(b) (((b) + TABLE_ALIGN - 1) & ~(TABLE_ALIGN - 1))

static void table_policy(char *p, size_t len)
{
    unsigned long mask[17] = {0};
    int nodes = 0;
    const char *il = getenv("ULTSIM_NUMA_INTERLEAVE");
    if (len >= TABLE_HUGE_BYTES)
        madvise(p, len, MADV_HUGEPAGE);
    if (il && il[0] == '0')            /* threads on one socket: the pages stay on the node that first touches them */
        return;
    if (syscall(SYS_get_mempolicy, NULL, mask, 1025UL, NULL, 4UL /* MPOL_F_MEMS_ALLOWED */) == 0) {
        for (int i = 0; i < 17; i++)
            nodes += __builtin_popcountl(mask[i]);
        if (nodes > 1)
            syscall(SYS_mbind, p, len, 3UL /* MPOL_INTERLEAVE */, mask, 1025UL, 0UL);
    }
}
#endif

static void *table_alloc(size_t bytes, int zero)
{
#ifdef __linux__
    if (bytes >= TABLE_MAP_BYTES) {
        const size_t len = TABLE_ROUND(bytes);
        char *m = (char *)mmap(NULL, len + TABLE_ALIGN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == (char *)MAP_FAILED)
            return NULL;
        char *p = (char *)TABLE_ROUND((uintptr_t)m);
        if (p > m)
            munmap(m, (size_t)(p - m));
        if (p + len < m + len + TABLE_ALIGN)
            munmap(p + len, (size_t)(m + TABLE_ALIGN - p));
        table_policy(p, len);
        return p;
    }
    void *p = NULL;
    if (posix_memalign(&p, 128, bytes ? bytes : 1) != 0)
        return NULL;
    if (zero)
        memset(p, 0, bytes);
    return p;
#else
    return zero ? calloc(bytes ? bytes : 1, 1) : malloc(bytes ? bytes : 1);
#endif
}

static void table_free(void *p, size_t bytes)
{
    (void)bytes;
    if (!p)
        return;
#ifdef __linux__
    if (bytes >= TABLE_MAP_BYTES) {
        munmap(p, TABLE_ROUND(bytes));
        return;
    }
#endif
    free(p);
}

/* -- the tables of the last freed configuration, kept for the next one of that size ----
 * X and Z are n x W words each (2.3 MB each at n = 3000, where their calloc and free,
 * page faults included, cost an eighth of a run).  A freed pair replaces the pooled
 * one (so one size is pooled, the one freed last; a change of size releases the old
 * pair) and pairs beyond POOL_MAX_BYTES together are not kept.  A pair taken for a
 * new configuration is zeroed here (no page faults: the pages were in use); a pair
 * taken for a copy is overwritten whole.  The pool is used under the GIL only (this
 * module never releases it), so it needs no lock. */
#define POOL_MAX_BYTES ((size_t)64 << 20)
static struct { uint64_t *X, *Z; size_t bytes; } pool;      /* bytes: of each block */

static void pool_put(uint64_t *X, uint64_t *Z, size_t bytes)
{
    if (!X || !Z || 2 * bytes > POOL_MAX_BYTES) {
        table_free(X, bytes);
        table_free(Z, bytes);
        return;
    }
    table_free(pool.X, pool.bytes);
    table_free(pool.Z, pool.bytes);
    pool.X = X;
    pool.Z = Z;
    pool.bytes = bytes;
}

/* A pair of blocks of `bytes` each (zeroed when `zero`), from the pool when it holds
 * that size.  Returns 0 when out of memory (both pointers NULL then). */
static int pool_get(uint64_t **X, uint64_t **Z, size_t bytes, int zero)
{
    if (pool.X && pool.bytes == bytes) {
        *X = pool.X;
        *Z = pool.Z;
        pool.X = pool.Z = NULL;
        if (zero) {
            memset(*X, 0, bytes);
            memset(*Z, 0, bytes);
        }
        return 1;
    }
    *X = (uint64_t *)table_alloc(bytes, zero);
    *Z = (uint64_t *)table_alloc(bytes, zero);
    if (!*X || !*Z) {
        table_free(*X, bytes);
        table_free(*Z, bytes);
        *X = *Z = NULL;
        return 0;
    }
    return 1;
}

static void bury(cfg_t *c, void *block, int which)
{
    if (!block)
        return;
    if (!(c->exported & (1u << which))) {
        free(block);
        return;
    }
    if (c->ngrave == c->cgrave) {
        int cap = c->cgrave ? 2 * c->cgrave : 8;
        void **g = (void **)realloc(c->grave, (size_t)cap * sizeof(void *));
        if (!g) {                  /* keep the block alive by leaking it: never a dangling view */
            return;
        }
        c->grave = g;
        c->cgrave = cap;
    }
    c->grave[c->ngrave++] = block;
}

static void cfg_free(cfg_t *c)
{
    if (!c)
        return;
    pool_put(c->X, c->Z, (size_t)(c->n * c->W) * 8);
    free(c->sgn); free(c->yc); free(c->st); free(c->atau);
    free(c->rr); free(c->rv); free(c->rp); free(c->rq); free(c->rs); free(c->par);
    for (int i = 0; i < c->ngrave; i++)
        free(c->grave[i]);
    free(c->grave);
    free(c);
}

static void capsule_destructor(PyObject *cap)
{
    cfg_free((cfg_t *)PyCapsule_GetPointer(cap, CAPSULE_NAME));
}

static cfg_t *get_cfg(PyObject *cap)
{
    return (cfg_t *)PyCapsule_GetPointer(cap, CAPSULE_NAME);
}

/* Room for m_total outcomes and s_total symbols; the first `keep` record rows
 * (keep < 0: all m) are carried over.  Returns 1 when a block was replaced. */
static int cfg_reserve(cfg_t *c, int64_t m_total, int64_t s_total, int64_t keep)
{
    const int grow_m = m_total > c->cap;
    int64_t Wm = c->Wm;
    if (c->symbolic)
        while (64 * Wm < s_total)
            Wm *= 2;
    if (!grow_m && Wm == c->Wm)
        return 0;
    const int64_t cap = grow_m ? (m_total > 2 * c->cap ? (m_total > 64 ? m_total : 64) : (2 * c->cap > 64 ? 2 * c->cap : 64)) : c->cap;
    const int64_t m = keep < 0 ? c->m : keep;
    if (grow_m) {
        int8_t *rr = (int8_t *)zalloc((size_t)cap), *rv = (int8_t *)zalloc((size_t)cap);
        int64_t *rp = (int64_t *)zalloc((size_t)cap * 8), *rq = (int64_t *)zalloc((size_t)cap * 8), *rs = (int64_t *)zalloc((size_t)cap * 8);
        if (!rr || !rv || !rp || !rq || !rs) {
            free(rr); free(rv); free(rp); free(rq); free(rs);
            return -1;
        }
        memcpy(rr, c->rr, (size_t)m); memcpy(rv, c->rv, (size_t)m);
        memcpy(rp, c->rp, (size_t)m * 8); memcpy(rq, c->rq, (size_t)m * 8); memcpy(rs, c->rs, (size_t)m * 8);
        bury(c, c->rr, BUF_RR); bury(c, c->rv, BUF_RV); bury(c, c->rp, BUF_RP); bury(c, c->rq, BUF_RQ); bury(c, c->rs, BUF_RS);
        c->rr = rr; c->rv = rv; c->rp = rp; c->rq = rq; c->rs = rs;
    }
    if (c->symbolic) {
        uint64_t *par = (uint64_t *)zalloc((size_t)(cap * Wm) * 8);
        if (!par)
            return -1;
        for (int64_t r = 0; r < m; r++)      /* rows of random outcomes are zero */
            if (!c->rr[r])
                memcpy(par + r * Wm, c->par + r * c->Wm, (size_t)c->Wm * 8);
        bury(c, c->par, BUF_PAR);
        c->par = par;
        if (Wm != c->Wm) {
            uint64_t *atau = (uint64_t *)zalloc((size_t)(2 * c->n * Wm) * 8);
            if (!atau)
                return -1;
            for (int64_t r = 0; r < 2 * c->n; r++)
                memcpy(atau + r * Wm, c->atau + r * c->Wm, (size_t)c->Wm * 8);
            bury(c, c->atau, BUF_ATAU);
            c->atau = atau;
        }
        c->Wm = Wm;
    }
    c->cap = cap;
    return 1;
}

static PyObject *py_alloc(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int symbolic;
    unsigned long long seed;
    (void)self;
    if (!PyArg_ParseTuple(args, "npK", &n, &symbolic, &seed))
        return NULL;
    if (n < 1)
        return PyErr_Format(PyExc_ValueError, "need at least one qubit");
    cfg_t *c = (cfg_t *)zalloc(sizeof(cfg_t));
    if (!c)
        return PyErr_NoMemory();
    c->n = n;
    c->Wh = (((n + 63) >> 6) + 3) & ~(int64_t)3;
    c->W = 2 * c->Wh;
    c->symbolic = symbolic != 0;
    c->Wm = symbolic ? 1 : 0;
    c->rng = seed;
    pool_get(&c->X, &c->Z, (size_t)(n * c->W) * 8, 1);
    c->sgn = (uint8_t *)zalloc((size_t)(2 * n));
    c->yc = (uint8_t *)zalloc((size_t)(2 * n));   /* identity columns: no Y wire, Y-count 0 */
    c->st = (int64_t *)zalloc(16);
    c->atau = symbolic ? (uint64_t *)zalloc((size_t)(2 * n) * 8) : NULL;
    c->rr = (int8_t *)zalloc(0); c->rv = (int8_t *)zalloc(0);
    c->rp = (int64_t *)zalloc(0); c->rq = (int64_t *)zalloc(0); c->rs = (int64_t *)zalloc(0);
    c->par = symbolic ? (uint64_t *)zalloc(0) : NULL;
    if (!c->X || !c->Z || !c->sgn || !c->yc || !c->st || (symbolic && (!c->atau || !c->par))
        || !c->rr || !c->rv || !c->rp || !c->rq || !c->rs) {
        cfg_free(c);
        return PyErr_NoMemory();
    }
    ult_init(c->X, c->Z, n, c->Wh);
    PyObject *cap = PyCapsule_New(c, CAPSULE_NAME, capsule_destructor);
    if (!cap)
        cfg_free(c);
    return cap;
}

static PyObject *py_state(PyObject *self, PyObject *args)
{
    PyObject *cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    cfg_t *c = get_cfg(cap);
    if (!c)
        return NULL;
    return Py_BuildValue("(LLLLLL)", (long long)c->n, (long long)c->Wh, (long long)c->Wm, (long long)c->m,
                         (long long)c->cap, (long long)c->st[0]);
}

static PyObject *py_reserve(PyObject *self, PyObject *args)
{
    PyObject *cap;
    long long m_total, s_total, keep;
    (void)self;
    if (!PyArg_ParseTuple(args, "OLLL", &cap, &m_total, &s_total, &keep))
        return NULL;
    cfg_t *c = get_cfg(cap);
    if (!c)
        return NULL;
    const int r = cfg_reserve(c, m_total, s_total, keep);
    if (r < 0)
        return PyErr_NoMemory();
    return PyBool_FromLong(r);
}

static PyObject *py_draw_bits(PyObject *self, PyObject *args)
{
    PyObject *cap;
    Py_ssize_t k;
    (void)self;
    if (!PyArg_ParseTuple(args, "On", &cap, &k))
        return NULL;
    cfg_t *c = get_cfg(cap);
    if (!c)
        return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, k);
    if (!out)
        return NULL;
    char *b = PyBytes_AS_STRING(out);
    for (Py_ssize_t i = 0; i < k; i++)
        b[i] = (char)(splitmix(&c->rng) & 1);
    return out;
}

static PyObject *py_run(PyObject *self, PyObject *args)
{
    PyObject *cap;
    Py_buffer ops, pq, pc, poff;
    long long m_next, k_offset, n_new;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oy*y*y*y*LLL", &cap, &ops, &pq, &pc, &poff, &m_next, &k_offset, &n_new))
        return NULL;
    cfg_t *c = get_cfg(cap);
    PyObject *out = NULL;
    if (!c)
        goto done;
    c->m = m_next;                 /* the Python side is the authority on the outcome count */
    const int64_t nops = (int64_t)(ops.len / 12);
    const int32_t *o = (const int32_t *)ops.buf;
    if (n_new < 0) {
        n_new = 0;
        for (int64_t i = 0; i < nops; i++)
            n_new += o[3 * i] == OP_MEASURE;
    }
    int changed = 0;
    if (n_new) {
        const int r = cfg_reserve(c, c->m + n_new, 0, -1);
        if (r < 0) { PyErr_NoMemory(); goto done; }
        changed |= r;
    }
    int8_t *bits = NULL;
    if (!c->symbolic && n_new) {
        bits = (int8_t *)malloc((size_t)n_new);
        if (!bits) { PyErr_NoMemory(); goto done; }
        for (int64_t i = 0; i < n_new; i++)
            bits[i] = (int8_t)(splitmix(&c->rng) & 1);
    }
    int32_t rc;
    int64_t lo = 0, done_m = 0;
    for (;;) {
        rc = ult_run_adj(c->X, c->Z, c->sgn, c->symbolic ? c->atau : NULL, c->yc, c->n, c->Wh, c->Wm,
                         o + 3 * lo, nops - lo, (const int32_t *)pq.buf, (const uint8_t *)pc.buf, (const int64_t *)poff.buf,
                         c->m, k_offset, c->symbolic ? NULL : (bits ? bits + done_m : EMPTY_BITS),
                         c->rr, c->rv, c->rp, c->rq, c->symbolic ? c->par : NULL, c->rs, &c->st[0], &c->st[1]);
        if (rc != ULT_NO_SYMBOLS)
            break;
        /* the symbolic rows are full: everything before operation st[1] is applied;
         * double the width and resume there */
        const int64_t i = c->st[1];
        int64_t k = 0;
        for (int64_t j = lo; j < lo + i; j++)
            k += o[3 * j] == OP_MEASURE;
        c->m += k;
        done_m += k;
        lo += i;
        const int r = cfg_reserve(c, c->cap, 64 * c->Wm + 1, -1);
        if (r < 0) { free(bits); PyErr_NoMemory(); goto done; }
        changed = 1;
    }
    free(bits);
    if (rc == 0)
        c->m += n_new - done_m;
    out = Py_BuildValue("(iLLLLLi)", (int)rc, (long long)(lo + c->st[1]), (long long)c->m, (long long)c->Wm,
                        (long long)c->cap, (long long)c->st[0], changed);
done:
    PyBuffer_Release(&ops); PyBuffer_Release(&pq); PyBuffer_Release(&pc); PyBuffer_Release(&poff);
    return out;
}

static PyObject *py_copy(PyObject *self, PyObject *args)
{
    PyObject *cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    cfg_t *c = get_cfg(cap);
    if (!c)
        return NULL;
    cfg_t *d = (cfg_t *)zalloc(sizeof(cfg_t));
    if (!d)
        return PyErr_NoMemory();
    d->n = c->n; d->Wh = c->Wh; d->W = c->W; d->Wm = c->Wm; d->m = c->m; d->cap = c->cap;
    d->symbolic = c->symbolic; d->rng = c->rng;
#define DUP(field, bytes) do { size_t nb = (size_t)(bytes); d->field = zalloc(nb); if (!d->field) { cfg_free(d); return PyErr_NoMemory(); } memcpy(d->field, c->field, nb); } while (0)
    if (!pool_get(&d->X, &d->Z, (size_t)(c->n * c->W) * 8, 0)) { cfg_free(d); return PyErr_NoMemory(); }
    memcpy(d->X, c->X, (size_t)(c->n * c->W) * 8); memcpy(d->Z, c->Z, (size_t)(c->n * c->W) * 8);
    DUP(sgn, 2 * c->n); DUP(yc, 2 * c->n); DUP(st, 16);
    DUP(rr, c->cap); DUP(rv, c->cap); DUP(rp, c->cap * 8); DUP(rq, c->cap * 8); DUP(rs, c->cap * 8);
    if (c->symbolic) {
        DUP(atau, 2 * c->n * c->Wm * 8);
        DUP(par, c->cap * c->Wm * 8);
    }
#undef DUP
    PyObject *out = PyCapsule_New(d, CAPSULE_NAME, capsule_destructor);
    if (!out)
        cfg_free(d);
    return out;
}

static PyObject *py_addresses(PyObject *self, PyObject *args)
{
    PyObject *cap;
    (void)self;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    cfg_t *c = get_cfg(cap);
    if (!c)
        return NULL;
    return Py_BuildValue("(KKKKKKKKKKKKK)", (unsigned long long)(uintptr_t)c->X, (unsigned long long)(uintptr_t)c->Z,
                         (unsigned long long)(uintptr_t)c->sgn, (unsigned long long)(uintptr_t)c->atau,
                         (unsigned long long)(uintptr_t)c->yc, (unsigned long long)(uintptr_t)c->rr,
                         (unsigned long long)(uintptr_t)c->rv, (unsigned long long)(uintptr_t)c->rp,
                         (unsigned long long)(uintptr_t)c->rq, (unsigned long long)(uintptr_t)c->par,
                         (unsigned long long)(uintptr_t)(c->st + 1), (unsigned long long)(uintptr_t)c->rs,
                         (unsigned long long)(uintptr_t)c->st);
}

/* -- buffer objects: a view of one block, keeping the configuration alive ---- */
typedef struct {
    PyObject_HEAD
    PyObject *cap;
    int which;
} BufObj;

static int buf_getbuffer(PyObject *obj, Py_buffer *view, int flags)
{
    BufObj *b = (BufObj *)obj;
    cfg_t *c = get_cfg(b->cap);
    if (!c)
        return -1;
    void *ptr = NULL;
    Py_ssize_t len = 0;
    switch (b->which) {
    case BUF_X:    ptr = c->X;    len = c->n * c->W * 8; break;
    case BUF_Z:    ptr = c->Z;    len = c->n * c->W * 8; break;
    case BUF_SGN:  ptr = c->sgn;  len = 2 * c->n; break;
    case BUF_YC:   ptr = c->yc;   len = 2 * c->n; break;
    case BUF_ATAU: ptr = c->atau; len = c->symbolic ? 2 * c->n * c->Wm * 8 : 0; break;
    case BUF_RR:   ptr = c->rr;   len = c->cap; break;
    case BUF_RV:   ptr = c->rv;   len = c->cap; break;
    case BUF_RP:   ptr = c->rp;   len = c->cap * 8; break;
    case BUF_RQ:   ptr = c->rq;   len = c->cap * 8; break;
    case BUF_RS:   ptr = c->rs;   len = c->cap * 8; break;
    case BUF_PAR:  ptr = c->par;  len = c->symbolic ? c->cap * c->Wm * 8 : 0; break;
    case BUF_ST:   ptr = c->st;   len = 16; break;
    default:
        PyErr_SetString(PyExc_ValueError, "no such buffer");
        return -1;
    }
    c->exported |= 1u << b->which;
    return PyBuffer_FillInfo(view, obj, ptr ? ptr : (void *)EMPTY_BITS, len, 0, flags);
}

static void buf_dealloc(PyObject *obj)
{
    Py_XDECREF(((BufObj *)obj)->cap);
    Py_TYPE(obj)->tp_free(obj);
}

static PyBufferProcs buf_as_buffer = {buf_getbuffer, NULL};

static PyTypeObject BufType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_ultsim_ext.Buffer",
    .tp_basicsize = sizeof(BufObj),
    .tp_dealloc = buf_dealloc,
    .tp_as_buffer = &buf_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "a view of one block of a configuration",
};

static PyObject *py_buffer(PyObject *self, PyObject *args)
{
    PyObject *cap;
    int which;
    (void)self;
    if (!PyArg_ParseTuple(args, "Oi", &cap, &which))
        return NULL;
    if (!get_cfg(cap))
        return NULL;
    if (which < 0 || which >= NBUF)
        return PyErr_Format(PyExc_ValueError, "buffer index out of range");
    BufObj *b = PyObject_New(BufObj, &BufType);
    if (!b)
        return NULL;
    Py_INCREF(cap);
    b->cap = cap;
    b->which = which;
    return (PyObject *)b;
}

static PyMethodDef methods[] = {
    {"alloc", py_alloc, METH_VARARGS, "alloc(n, symbolic, seed) -> configuration"},
    {"state", py_state, METH_VARARGS, "state(cfg) -> (n, Wh, Wm, m, cap, nsym)"},
    {"reserve", py_reserve, METH_VARARGS, "reserve(cfg, m_total, s_total, keep) -> changed"},
    {"run", py_run, METH_VARARGS, "run(cfg, ops, pq, pc, poff, m_next, k_offset, n_new) -> (rc, err, m, Wm, cap, nsym, changed)"},
    {"draw_bits", py_draw_bits, METH_VARARGS, "draw_bits(cfg, k) -> bytes"},
    {"copy", py_copy, METH_VARARGS, "copy(cfg) -> configuration"},
    {"buffer", py_buffer, METH_VARARGS, "buffer(cfg, which) -> buffer-protocol object"},
    {"addresses", py_addresses, METH_VARARGS, "addresses(cfg) -> 13 addresses"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef moduledef = {PyModuleDef_HEAD_INIT, "_ultsim_ext", "ultsim configurations in C", -1, methods,
                                       NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__ultsim_ext(void)
{
    if (PyType_Ready(&BufType) < 0)
        return NULL;
    return PyModule_Create(&moduledef);
}
