/*
 * ultsim_kernels.c -- C kernels for ultsim: the sequential rewriting loops.
 *
 * ultsim.py compiles this file on first import (cc -O3 -shared -fPIC -pthread)
 * and calls it through ctypes on numpy buffers owned by Python.  The rule tables
 * of a single Pauli string are passed in from ultsim.RULES, so Table 1 of the
 * paper is defined in one place only.
 *
 * Pauli rows (R rows on n qubits, W = ceil(R/64) 64-bit words per qubit):
 *   X[q*W + w], Z[q*W + w] : bit r%64 of word r/64 is the x / z bit of row r on qubit q
 *   sign[w]                : bit r is set when row r carries the scalar -1
 * Stabilizer configurations use a column layout with the two halves (rows
 * Dx_1..Dx_n, rows Dz_1..Dz_n) interleaved in groups of four words, and keep the
 * scalars of the adjoint diagrams U^dag Z_q U, U^dag X_q U instead (see
 * "Stabilizer configurations" below).
 * Pauli box codes: I = 0, X = 1, Z = 2, Y = 3 (code = x | z << 1).
 *
 * Parallelism.  Under rule G every row evolves on its own, so a run of gates
 * between two measurements is cut into blocks of rows (one 128-byte cache line
 * per qubit or more) and each block runs the whole run of gates.  Rule M2 is
 * cut over qubits instead: each thread rewrites its own columns, and the
 * pending collapses of consecutive measurements are applied to a column in one
 * pass over it.  Work units
 * are handed out dynamically to a pool of threads (ult_set_threads; default the
 * performance cores) that spin briefly between tasks, so short parallel regions
 * stay cheap, and that back off to fewer threads when other programs keep the
 * cores busy.  Results do not depend on the number of threads.
 */
#if !defined(_WIN32)
#define _GNU_SOURCE 1                          /* pthread, sched_yield, sysconf with -std=c99 */
#define _DARWIN_C_SOURCE 1                     /* sysctlbyname */
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#include <intrin.h>
#define ULT_EXPORT __declspec(dllexport)
#define ULT_RESTRICT __restrict
static __inline int popcount64(uint64_t v) { return (int)__popcnt64(v); }
static __inline int ctz64(uint64_t v) { unsigned long i; _BitScanForward64(&i, v); return (int)i; }
#define ULT_NO_THREADS 1
#else
#define ULT_EXPORT __attribute__((visibility("default")))
#define ULT_RESTRICT __restrict__
static inline int popcount64(uint64_t v) { return __builtin_popcountll(v); }
static inline int ctz64(uint64_t v) { return __builtin_ctzll(v); }
#endif

/* Vectors of ULT_VL 64-bit words for the configuration kernels (GCC/clang vector
 * extension; 256 bits, or two NEON registers).  The lane-wise counters need no
 * horizontal operation inside a loop; the reductions below run once per gate or
 * collapse and are written without lane shuffles, so they hold for any ULT_VL. */
#if defined(__GNUC__) || defined(__clang__)
#define ULT_VL 4
typedef uint64_t ult_vec __attribute__((vector_size(8 * ULT_VL), aligned(8)));
#define ULT_LOAD(p) (*(const ult_vec *)(p))
#define ULT_STORE(p, v) (*(ult_vec *)(p) = (v))

/* Number of set bits of a vector. */
#if defined(__ARM_NEON)
#include <arm_neon.h>
#if ULT_VL & 1
#error "the NEON vec_popcount counts 16-byte halves: ULT_VL must be even"
#endif
/* NEON: cnt counts the bits of every byte of a 16-byte half (<= 8), the halves
 * are added byte by byte (<= 4 ULT_VL per byte, no overflow) and summed once
 * (uaddlv).  A scalar popcount per lane would move every lane to a general
 * register and back instead. */
static inline int vec_popcount(ult_vec v)
{
    uint8x16_t acc = vdupq_n_u8(0);
    for (int i = 0; i < ULT_VL / 2; i++) {
        uint8x16_t h;
        memcpy(&h, (const char *)&v + 16 * i, 16);
        acc = vaddq_u8(acc, vcntq_u8(h));
    }
    return (int)vaddlvq_u8(acc);
}
#elif defined(__AVX512VPOPCNTDQ__) && defined(__AVX512VL__) && ULT_VL == 4
#include <immintrin.h>
/* AVX-512 VPOPCNTDQ (Zen 4/5, Ice Lake and later): one vpopcntq on the ymm
 * register, then the lane counts are added. */
static inline int vec_popcount(ult_vec v)
{
    const ult_vec c = (ult_vec)_mm256_popcnt_epi64((__m256i)v);
    int s = 0;
    for (int i = 0; i < ULT_VL; i++)
        s += (int)c[i];
    return s;
}
#else
/* Portable: one scalar popcount per lane (popcnt on x86-64).  Moving ULT_VL
 * lanes to general registers costs more than folding the lanes first, so the
 * two reductions below fold on this path. */
#define ULT_FOLD_LANES 1
static inline int vec_popcount(ult_vec v)
{
    int s = 0;
    for (int i = 0; i < ULT_VL; i++)
        s += popcount64(v[i]);
    return s;
}
#endif

/* lane-wise (A0, A1) += (B0, B1) modulo 4 */
#define ULT_ADD2(A0, A1, B0, B1) do { (A1) ^= (B1) ^ ((A0) & (B0)); (A0) ^= (B0); } while (0)

/* vec_count_mod4: sum over all bit positions of the two-plane counters
 * (c0 + 2 c1), modulo 4.  vec_parity: parity of all bits of v.
 * With a vector popcount, bit position b of the planes holds c0_b + 2 c1_b, so
 * the sum is popcount(c0) + 2 popcount(c1) (any ULT_VL).  Without one, the two
 * halves of a vector are combined with the carry rule (XOR for the parity),
 * halving the width down to one word before the scalar popcount; the halves are
 * taken with memcpy, which becomes a half-register move, so no lane shuffle is
 * written.  The fold has two steps, for ULT_VL = 4. */
#if !defined(ULT_FOLD_LANES)
static inline int vec_count_mod4(ult_vec c0, ult_vec c1)
{
    return (vec_popcount(c0) + 2 * vec_popcount(c1)) & 3;
}

static inline int vec_parity(ult_vec v)
{
    return vec_popcount(v) & 1;
}
#else
#if ULT_VL != 4
#error "the portable lane fold is written for ULT_VL = 4: add one halving step"
#endif
typedef uint64_t ult_hvec __attribute__((vector_size(8 * ULT_VL / 2), aligned(8)));
#define ULT_HALVES(lo, hi, v) do { memcpy(&(lo), &(v), sizeof(lo)); \
                                   memcpy(&(hi), (const char *)&(v) + sizeof(lo), sizeof(hi)); } while (0)

static inline int vec_count_mod4(ult_vec c0, ult_vec c1)
{
    ult_hvec a0, b0, a1, b1;
    uint64_t s0, t0, s1, t1;
    ULT_HALVES(a0, b0, c0);
    ULT_HALVES(a1, b1, c1);
    ULT_ADD2(a0, a1, b0, b1);
    ULT_HALVES(s0, t0, a0);
    ULT_HALVES(s1, t1, a1);
    ULT_ADD2(s0, s1, t0, t1);
    return (popcount64(s0) + 2 * popcount64(s1)) & 3;
}

static inline int vec_parity(ult_vec v)
{
    ult_hvec a, b;
    uint64_t s, t;
    ULT_HALVES(a, b, v);
    a ^= b;
    ULT_HALVES(s, t, a);
    return popcount64(s ^ t) & 1;
}
#endif
#else
#error "ultsim_kernels.c needs the vector extension of GCC or clang (set CC=clang)"
#endif

#ifndef ULT_NO_THREADS
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

/* must match the opcodes of ultsim.py */
enum { OP_H, OP_S, OP_SDG, OP_X, OP_Y, OP_Z, OP_CX, OP_CZ, OP_SWAP, OP_MEASURE, OP_CPAULI };

enum { ULT_OK = 0, ULT_NOT_PROPER = 1, ULT_NOT_UNITARY = 2, ULT_BAD_OPCODE = 3, ULT_NO_MEMORY = 4,
       ULT_NO_SYMBOLS = 5 };

#ifndef ULT_MAX_THREADS
#define ULT_MAX_THREADS 256
#endif
#define ULT_LINE_WORDS 16                       /* 128-byte cache line (Apple M; 2 lines on x86) */
#define ULT_PARALLEL_WORK ((int64_t)1 << 14)    /* word operations below which we stay serial */

static inline int bit_get(const uint64_t *v, int64_t r)
{
    return (int)((v[r >> 6] >> (r & 63)) & 1u);
}

static inline void bit_put(uint64_t *v, int64_t r, int on)
{
    const uint64_t m = (uint64_t)1 << (r & 63);
    if (on)
        v[r >> 6] |= m;
    else
        v[r >> 6] &= ~m;
}

static inline int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }

/* ===========================================================================
 * Thread pool: run fn(ctx, unit, tid) for unit = 0..nunits-1.  Units are handed
 * out through an atomic counter, so fast and slow cores share the work; tid is
 * 0 for the caller and 1..T-1 for the workers.
 * ========================================================================= */
typedef void (*ult_unit_fn)(void *ctx, int64_t unit, int tid);

static int ult_threads = 1;                     /* threads to use, the caller included */
static int ult_active = 1;                      /* adaptive share of ult_threads actually used */

#ifndef ULT_NO_THREADS
#define ULT_SPIN_FAST 2000                      /* busy polls before a waiting thread yields its core */
#define ULT_SPIN_YIELD 2000                     /* further polls, each after sched_yield(), before sleeping */

static pthread_mutex_t pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t pool_call_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_cv = PTHREAD_COND_INITIALIZER;
static int pool_workers = 0;                   /* worker threads alive */
static int pool_sleepers = 0;                  /* guarded by pool_mu */
static uint64_t pool_go[ULT_MAX_THREADS];       /* per worker: number of the task it must join */
static uint64_t pool_task = 0;                 /* number of the current task */
static ult_unit_fn pool_fn = 0;
static void *pool_ctx = 0;
static int64_t pool_nunits = 0;
static struct {                                /* alone on their lines: every unit takes next */
    int64_t next;                              /* atomic */
    char pad1[120];
    int busy;                                  /* atomic: workers still on the current task */
    char pad2[124];
} pool_sync __attribute__((aligned(128)));
static int pool_atfork_done = 0;

typedef struct { int id; uint64_t seen; } worker_arg;
static worker_arg pool_args[ULT_MAX_THREADS];

static inline void cpu_relax(void)
{
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

/* Busy-wait a little, then hand the core back to the OS between polls, so that
 * a waiting thread never starves the threads doing the work. */
static inline void backoff(long *spins)
{
    if (++*spins < ULT_SPIN_FAST)
        cpu_relax();
    else
        sched_yield();
}

static void pool_drain(int tid)
{
    for (;;) {
        const int64_t u = __atomic_fetch_add(&pool_sync.next, 1, __ATOMIC_RELAXED);
        if (u >= pool_nunits)
            return;
        pool_fn(pool_ctx, u, tid);
    }
}

static void *pool_worker(void *varg)
{
    const worker_arg *arg = (const worker_arg *)varg;
    const int id = arg->id;
    uint64_t seen = arg->seen;
    for (;;) {
        uint64_t go;
        long spins = 0;
        while ((go = __atomic_load_n(&pool_go[id], __ATOMIC_ACQUIRE)) == seen) {
            if (spins < ULT_SPIN_FAST + ULT_SPIN_YIELD) {
                backoff(&spins);
                continue;
            }
            pthread_mutex_lock(&pool_mu);
            pool_sleepers++;
            while (__atomic_load_n(&pool_go[id], __ATOMIC_ACQUIRE) == seen)
                pthread_cond_wait(&pool_cv, &pool_mu);
            pool_sleepers--;
            pthread_mutex_unlock(&pool_mu);
            spins = 0;
        }
        seen = go;
        pool_drain(id + 1);
        __atomic_fetch_sub(&pool_sync.busy, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void pool_after_fork_child(void)
{
    /* the workers do not exist in a forked child: start again from scratch */
    pthread_mutex_init(&pool_mu, NULL);
    pthread_mutex_init(&pool_call_mu, NULL);
    pthread_cond_init(&pool_cv, NULL);
    pool_workers = 0;
    pool_sleepers = 0;
}

static void pool_ensure_workers(int wanted)
{
    if (!pool_atfork_done) {
        pthread_atfork(NULL, NULL, pool_after_fork_child);
        pool_atfork_done = 1;
    }
    while (pool_workers < wanted && pool_workers < ULT_MAX_THREADS) {
        pthread_t th;
        pthread_attr_t attr;
        worker_arg *arg = &pool_args[pool_workers];
        arg->id = pool_workers;
        arg->seen = __atomic_load_n(&pool_go[pool_workers], __ATOMIC_ACQUIRE);
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        const int bad = pthread_create(&th, &attr, pool_worker, arg);
        pthread_attr_destroy(&attr);
        if (bad)
            break;
        pool_workers++;
    }
}
#endif

#ifndef ULT_NO_THREADS
static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Contention guard.  When other programs keep the cores busy, a worker can be
 * preempted in the middle of its unit and the caller then waits for it.  The
 * caller times that wait; if it keeps exceeding the caller's own work, fewer
 * threads are used, and every half second one more is tried again. */
static int straggle_bad = 0;
static double last_change = 0.0;

static void adapt_threads(double work, double wait, double t)
{
    if (wait > work + 20e-6) {
        if (++straggle_bad >= 3 && ult_active > 1) {
            ult_active = ult_active / 2 > 1 ? ult_active / 2 : 1;
            straggle_bad = 0;
            last_change = t;
        }
    } else {
        straggle_bad = 0;
    }
}
#endif

static void parallel_units_capped(ult_unit_fn fn, void *ctx, int64_t nunits, int parallel, int cap)
{
#ifndef ULT_NO_THREADS
    if (parallel && ult_threads > 1 && nunits > 1 && ult_active < ult_threads) {
        const double t = now_seconds();
        if (t - last_change > 0.5) {        /* probe: try one more thread */
            ult_active++;
            last_change = t;
        }
    }
    if (parallel && ult_active > 1 && nunits > 1) {
        pthread_mutex_lock(&pool_call_mu);
        pool_ensure_workers(ult_active - 1);
        const int part = (int)min64(min64(min64(ult_active, cap) - 1, nunits - 1), pool_workers);
        if (part > 0) {
            const double t0 = now_seconds();
            pool_fn = fn;
            pool_ctx = ctx;
            pool_nunits = nunits;
            __atomic_store_n(&pool_sync.next, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&pool_sync.busy, part, __ATOMIC_RELAXED);
            const uint64_t task = ++pool_task;
            for (int i = 0; i < part; i++)
                __atomic_store_n(&pool_go[i], task, __ATOMIC_RELEASE);
            pthread_mutex_lock(&pool_mu);
            if (pool_sleepers)
                pthread_cond_broadcast(&pool_cv);
            pthread_mutex_unlock(&pool_mu);
            pool_drain(0);                     /* the caller works too */
            const double t1 = now_seconds();
            long spins = 0;
            while (__atomic_load_n(&pool_sync.busy, __ATOMIC_ACQUIRE) > 0)
                backoff(&spins);
            const double t2 = now_seconds();
            adapt_threads(t1 - t0, t2 - t1, t2);
            pthread_mutex_unlock(&pool_call_mu);
            return;
        }
        pthread_mutex_unlock(&pool_call_mu);
    }
#else
    (void)parallel;
    (void)cap;
#endif
    for (int64_t u = 0; u < nunits; u++)
        fn(ctx, u, 0);
}

static void parallel_units(ult_unit_fn fn, void *ctx, int64_t nunits, int parallel)
{
    parallel_units_capped(fn, ctx, nunits, parallel, ULT_MAX_THREADS);
}

/* Threads for a region of `words` word operations: each thread gets at least
 * ULT_WORDS_PER_THREAD of them (a few hundred microseconds), so that a small
 * region wakes a few threads and a run of milliseconds is not spent on the
 * fixed cost of starting and collecting 64 of them. */
#define ULT_WORDS_PER_THREAD ((int64_t)1 << 16)
static inline int threads_for(int64_t words)
{
    const int64_t t = words / ULT_WORDS_PER_THREAD;
    return t < 1 ? 1 : (t > ULT_MAX_THREADS ? ULT_MAX_THREADS : (int)t);
}

ULT_EXPORT int32_t ult_set_threads(int32_t n)
{
#ifdef ULT_NO_THREADS
    (void)n;
    ult_threads = 1;
#else
    ult_threads = n < 1 ? 1 : (n > ULT_MAX_THREADS ? ULT_MAX_THREADS : n);
#endif
    ult_active = ult_threads;
    return ult_threads;
}

ULT_EXPORT int32_t ult_get_threads(void) { return ult_threads; }

/* Default thread count: the performance cores on Apple silicon (the efficiency
 * cores add little to memory-bound work and leave room for the rest of the
 * system), otherwise the online processors. */
ULT_EXPORT int32_t ult_default_threads(void)
{
#ifdef ULT_NO_THREADS
    return 1;
#else
#if defined(__APPLE__)
    int v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &len, NULL, 0) == 0 && v > 0)
        return v;
    len = sizeof(v);
    if (sysctlbyname("hw.physicalcpu", &v, &len, NULL, 0) == 0 && v > 0)
        return v;
#endif
    const long c = sysconf(_SC_NPROCESSORS_ONLN);
    return c > 0 ? (int32_t)min64(c, ULT_MAX_THREADS) : 1;
#endif
}

/* Prefetch for a write with the "keep" hint (locality 3): on the single-string
 * ring/lookahead prefetches it measured 5-9% better than the streaming hint. */
#if defined(__GNUC__) || defined(__clang__)
#define ULT_PREFETCH(p) __builtin_prefetch((p), 1, 3)
#else
#define ULT_PREFETCH(p) ((void)0)
#endif

/* ===========================================================================
 * One Pauli string (Section 2): fire the scheme rule of every conjugate pair,
 * innermost pair first, in O(1) per pair.
 *
 * codes  : Pauli box on each wire (modified in place)
 * ops    : flat (opcode, a, b) triples in time order
 * reverse: 0 -> U Q U^dag ; 1 -> walk the pairs backwards (with dagger tables: U^dag Q U)
 * tables : 192 bytes = sq_code[24] sq_ph[24] tq_a[48] tq_b[48] tq_ph[48] (ultsim._FAST)
 * returns the phase exponent k (lambda = i^k, 0..3), or -1 - index of a non-unitary op
 * ========================================================================= */
#define ULT_AHEAD 64                        /* gates generated or read ahead for prefetching: with the
                                               string in memory, 64 keeps the core's miss buffers full
                                               (32 costs 10-20%, 128 gains nothing, 256 spills the ring) */
#define ULT_PREFETCH_MIN_N ((int64_t)1 << 24) /* strings wider than this live in memory: prefetch pays */
#define ULT_UNIFIED ((OP_SWAP + 1) << 4)    /* entries of the unified gate table: 9 opcodes x 16 box pairs */

/* The loops over a stored circuit and over a stream that sits in cache come in two
 * forms.  Branch-free: the unified table below, a single-qubit gate fired as a two-qubit
 * gate on the wires (a, a).  With the arity branch: the scheme tables as they are, one
 * load and one store for a single-qubit gate.  Which is faster is a property of the core.
 * On an Apple M2 (clang 14) the mispredicted arity branch costs more than the whole gate
 * and the branch-free form takes 1.0 ns per gate against 2.0 (n = 10^5); on a Zen 5
 * (EPYC 9555, gcc 15) the branch is cheap and the unified form's second load and store
 * cost 20-40 % (2.15 against 1.68 ns per gate at n = 10^5, 1.75 against 1.25 at
 * n = 1000), in each case with identical results.  Each build takes the form measured
 * faster on it; -DULT_STRING_BRANCHFREE=0/1 overrides.  The ring loop of a wide stream
 * (n >= 2^24, the string in memory) is branch-free on both: there the loop body hides
 * behind the misses and prefetching both wires of every gate is what counts. */
#ifndef ULT_STRING_BRANCHFREE
#if defined(__APPLE__) && defined(__aarch64__)
#define ULT_STRING_BRANCHFREE 1
#else
#define ULT_STRING_BRANCHFREE 0
#endif
#endif

/* The unified gate table of the branch-free loops (and of the ring loop).  Entry
 * (op << 4) | (ca << 2) | cb holds (new box on a, new box on b, phase) of the unitary
 * op on the boxes (ca, cb).  A single-qubit gate is fired as a two-qubit gate on the
 * wires (a, a): its entry ignores cb and puts the new box in both outputs, so that the
 * two stores of a gate write the same value to the same byte in either order (a
 * two-qubit gate with a == b never reaches the kernels: Circuit rejects it and the
 * stream draws b != a).  With the paper's gate set the arity branch is unpredictable
 * (p(cx) = 1/7) and its mispredictions cost more than the whole gate, while the second
 * load and store of a single-qubit gate hit the byte just loaded.  Built per call from
 * the 192-byte buffer (~100 ns). */
static void ult_unified_tables(const uint8_t *tables, uint8_t *ua, uint8_t *ub, uint8_t *up)
{
    const uint8_t *sq_code = tables, *sq_ph = tables + 24;
    const uint8_t *tq_a = tables + 48, *tq_b = tables + 96, *tq_ph = tables + 144;
    for (unsigned u = 0; u < ULT_UNIFIED; u++) {
        const unsigned op = u >> 4;
        if (op < OP_CX) {
            const unsigned j = (op << 2) | ((u >> 2) & 3u);
            ua[u] = ub[u] = sq_code[j];
            up[u] = sq_ph[j];
        } else {
            const unsigned j = ((op - OP_CX) << 4) | (u & 15u);
            ua[u] = tq_a[j]; ub[u] = tq_b[j]; up[u] = tq_ph[j];
        }
    }
}

/* One gate of the unified table on the wires (a, b) of the string; returns its phase.
 * The stored loop is bound by its loads and takes the fused u16 entry
 * new_a | new_b << 2 | phase << 4 (one table load per gate); the stream loop is bound
 * by the RNG multiplies and takes the three byte tables (there the shifts of the fused
 * form cost more than the loads they save).  Both load before they store. */
#if ULT_STRING_BRANCHFREE
static inline uint64_t ult_fire(uint8_t *codes, const uint16_t *uf, unsigned op, int64_t a, int64_t b)
{
    const unsigned e = uf[(op << 4) | ((unsigned)codes[a] << 2) | codes[b]];
    codes[a] = (uint8_t)(e & 3u);
    codes[b] = (uint8_t)((e >> 2) & 3u);
    return e >> 4;
}
#endif

static inline uint64_t ult_fire3(uint8_t *codes, const uint8_t *ua, const uint8_t *ub, const uint8_t *up,
                                 unsigned op, int64_t a, int64_t b)
{
    const unsigned j = (op << 4) | ((unsigned)codes[a] << 2) | codes[b];
    const uint8_t na = ua[j], nb = ub[j], ph = up[j];
    codes[a] = na;
    codes[b] = nb;
    return ph;
}

#if ULT_STRING_BRANCHFREE
ULT_EXPORT int64_t ult_propagate(uint8_t *codes, int64_t phase, const int32_t *ops, int64_t nops,
                                int32_t reverse, const uint8_t *tables)
{
    uint8_t ua[ULT_UNIFIED], ub[ULT_UNIFIED], up[ULT_UNIFIED];
    uint16_t uf[ULT_UNIFIED];
    uint64_t k = (uint64_t)phase;
    int wide = 0;                  /* the string's width is not passed: look at the first gates' wires */
    if (nops < 1)
        return (int64_t)(k & 3u);
    ult_unified_tables(tables, ua, ub, up);
    for (unsigned u = 0; u < ULT_UNIFIED; u++)
        uf[u] = (uint16_t)(ua[u] | (ub[u] << 2) | (up[u] << 4));
    for (int64_t i = 0; i < nops && i < 4096; i++)
        if (ops[3 * i + 1] >= ULT_PREFETCH_MIN_N || ops[3 * i + 2] >= ULT_PREFETCH_MIN_N)
            wide = 1;
    /* The triples are walked with a stepped pointer: computing reverse ? nops - 1 - i : i
     * per gate costs a quarter of the loop; the index is only needed for the error. */
    const int64_t step = reverse ? -3 : 3;
    const int32_t *o = reverse ? ops + 3 * (nops - 1) : ops;
    if (!wide) {
        for (int64_t i = 0; i < nops; i++, o += step) {
            const int32_t op = o[0], a = o[1], b2 = o[2], b = op < OP_CX ? a : b2;   /* the load before the select: a csel, not a branch */
            if ((unsigned)op > OP_SWAP)
                return -1 - (reverse ? nops - 1 - i : i);
            k += ult_fire(codes, uf, (unsigned)op, a, b);
        }
        return (int64_t)(k & 3u);
    }
    for (int64_t i = 0; i < nops; i++, o += step) {
        const int32_t op = o[0], a = o[1], b2 = o[2], b = op < OP_CX ? a : b2;   /* the load before the select: a csel, not a branch */
        if ((unsigned)op > OP_SWAP)
            return -1 - (reverse ? nops - 1 - i : i);
        if (i + ULT_AHEAD < nops) {   /* a wide string lives in memory: fetch ahead of the loop */
            const int32_t *o2 = o + step * ULT_AHEAD;
            ULT_PREFETCH(codes + o2[1]);
            ULT_PREFETCH(codes + (o2[0] < OP_CX ? o2[1] : o2[2]));
        }
        k += ult_fire(codes, uf, (unsigned)op, a, b);
    }
    return (int64_t)(k & 3u);
}
#else
ULT_EXPORT int64_t ult_propagate(uint8_t *codes, int64_t phase, const int32_t *ops, int64_t nops,
                                int32_t reverse, const uint8_t *tables)
{
    const uint8_t *sq_code = tables, *sq_ph = tables + 24;
    const uint8_t *tq_a = tables + 48, *tq_b = tables + 96, *tq_ph = tables + 144;
    uint64_t k = (uint64_t)phase;
    int wide = 0;                  /* the string's width is not passed: look at the first gates' wires */
    if (nops < 1)
        return (int64_t)(k & 3u);
    for (int64_t i = 0; i < nops && i < 4096; i++)
        if (ops[3 * i + 1] >= ULT_PREFETCH_MIN_N || ops[3 * i + 2] >= ULT_PREFETCH_MIN_N)
            wide = 1;
    /* The triples are walked with a stepped pointer: computing reverse ? nops - 1 - i : i
     * per gate costs a quarter of the loop; the index is only needed for the error. */
    const int64_t step = reverse ? -3 : 3;
    const int32_t *o = reverse ? ops + 3 * (nops - 1) : ops;
#define ULT_STRING_GATE()                                                                   \
    do {                                                                                    \
        const int32_t op = o[0], a = o[1];                                                  \
        if ((unsigned)op < OP_CX) {                                                         \
            const unsigned j = ((unsigned)op << 2) | codes[a];                              \
            codes[a] = sq_code[j];                                                          \
            k += sq_ph[j];                                                                  \
        } else if ((unsigned)op <= OP_SWAP) {                                               \
            const int32_t b = o[2];                                                         \
            const unsigned j = ((unsigned)(op - OP_CX) << 4) | ((unsigned)codes[a] << 2) | codes[b]; \
            codes[a] = tq_a[j];                                                             \
            codes[b] = tq_b[j];                                                             \
            k += tq_ph[j];                                                                  \
        } else {                                                                            \
            return -1 - (reverse ? nops - 1 - i : i);                                       \
        }                                                                                   \
    } while (0)
    if (!wide) {
        for (int64_t i = 0; i < nops; i++, o += step)
            ULT_STRING_GATE();
        return (int64_t)(k & 3u);
    }
    for (int64_t i = 0; i < nops; i++, o += step) {
        if (i + ULT_AHEAD < nops) {   /* a wide string lives in memory: fetch ahead of the loop */
            const int32_t *o2 = o + step * ULT_AHEAD;
            ULT_PREFETCH(codes + o2[1]);
            if (o2[0] >= OP_CX)
                ULT_PREFETCH(codes + o2[2]);
        }
        ULT_STRING_GATE();
    }
#undef ULT_STRING_GATE
    return (int64_t)(k & 3u);
}
#endif

/* The same loop on a random circuit generated on the fly, so that a 10^9-qubit,
 * 10^12-gate circuit needs no storage.  Gate i is (gates[g], a, b) with g, a, b
 * three successive splitmix64 outputs of *state reduced to [0, ngates), [0, n)
 * and [0, n - 1) (b skips a), by the multiply-high reduction; Circuit.random_stream
 * builds the same circuit explicitly.  *state is advanced, so that successive
 * calls continue one circuit.  Returns the phase exponent, or -1 on a bad input. */
static inline uint64_t ult_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t ult_range(uint64_t r, uint64_t n)
{
    return (uint64_t)(((unsigned __int128)r * n) >> 64);
}

ULT_EXPORT int64_t ult_propagate_stream(uint8_t *codes, int64_t phase, int64_t n, int64_t num_gates,
                                       const int32_t *gates, int64_t ngates, uint64_t *state, const uint8_t *tables)
{
    uint8_t ua[ULT_UNIFIED], ub[ULT_UNIFIED], up[ULT_UNIFIED];
    uint64_t k = (uint64_t)phase, s = *state;
    if (n < 1 || ngates < 1)
        return -1;
    for (int64_t g = 0; g < ngates; g++)
        if (gates[g] < 0 || gates[g] > OP_SWAP || (gates[g] >= OP_CX && n < 2))
            return -1;
    ult_unified_tables(tables, ua, ub, up);
    /* The three draws of a gate are always made (the state advances by three per gate)
     * and reduced; the wire b of a single-qubit gate is then replaced by a (see
     * ult_unified_tables), so that no gate takes a data-dependent branch. */
    if (n < ULT_PREFETCH_MIN_N) {   /* the string sits in cache: no ring, no prefetch */
#if ULT_STRING_BRANCHFREE
        for (int64_t i = 0; i < num_gates; i++) {
            const uint64_t r0 = ult_splitmix64(&s), r1 = ult_splitmix64(&s), r2 = ult_splitmix64(&s);
            const int32_t op = gates[ult_range(r0, (uint64_t)ngates)];
            const int64_t a = (int64_t)ult_range(r1, (uint64_t)n);
            int64_t b = (int64_t)ult_range(r2, (uint64_t)(n - 1));
            b += b >= a;
            k += ult_fire3(codes, ua, ub, up, (unsigned)op, a, op < OP_CX ? a : b);
        }
#else
        const uint8_t *sq_code = tables, *sq_ph = tables + 24;
        const uint8_t *tq_a = tables + 48, *tq_b = tables + 96, *tq_ph = tables + 144;
        for (int64_t i = 0; i < num_gates; i++) {
            const uint64_t r0 = ult_splitmix64(&s), r1 = ult_splitmix64(&s), r2 = ult_splitmix64(&s);
            const int32_t op = gates[ult_range(r0, (uint64_t)ngates)];
            const int64_t a = (int64_t)ult_range(r1, (uint64_t)n);
            if (op < OP_CX) {
                const unsigned j = ((unsigned)op << 2) | codes[a];
                codes[a] = sq_code[j];
                k += sq_ph[j];
            } else {
                int64_t b = (int64_t)ult_range(r2, (uint64_t)(n - 1));
                b += b >= a;
                const unsigned j = ((unsigned)(op - OP_CX) << 4) | ((unsigned)codes[a] << 2) | codes[b];
                codes[a] = tq_a[j];
                codes[b] = tq_b[j];
                k += tq_ph[j];
            }
        }
#endif
        *state = s;
        return (int64_t)(k & 3u);
    }
    int32_t ring_op[ULT_AHEAD];
    int64_t ring_a[ULT_AHEAD], ring_b[ULT_AHEAD];
    int64_t made = 0;
#define ULT_GEN_GATE() do {                                                               \
        const uint64_t r0 = ult_splitmix64(&s), r1 = ult_splitmix64(&s), r2 = ult_splitmix64(&s); \
        const int slot = (int)(made % ULT_AHEAD);                                           \
        const int32_t op_ = gates[ult_range(r0, (uint64_t)ngates)];                         \
        const int64_t a_ = (int64_t)ult_range(r1, (uint64_t)n);                             \
        int64_t b_ = (int64_t)ult_range(r2, (uint64_t)(n - 1));                             \
        b_ += b_ >= a_;                                                                     \
        b_ = op_ < OP_CX ? a_ : b_;                                                         \
        ring_op[slot] = op_; ring_a[slot] = a_; ring_b[slot] = b_;                          \
        ULT_PREFETCH(codes + a_);                                                           \
        ULT_PREFETCH(codes + b_);                                                           \
        made++;                                                                             \
    } while (0)
    for (; made < ULT_AHEAD && made < num_gates;)
        ULT_GEN_GATE();
    for (int64_t i = 0; i < num_gates; i++) {
        const int slot = (int)(i % ULT_AHEAD);
        k += ult_fire3(codes, ua, ub, up, (unsigned)ring_op[slot], ring_a[slot], ring_b[slot]);
        if (made < num_gates)            /* the slot just used receives gate i + ULT_AHEAD */
            ULT_GEN_GATE();
    }
#undef ULT_GEN_GATE
    *state = s;
    return (int64_t)(k & 3u);
}

/* ===========================================================================
 * Rule G on a block of rows, followed by the row-wise rewrite (Table 1 in
 * bit-parallel form; checked rule by rule in test_ultsim.py).
 * ========================================================================= */
static void g_h(uint64_t *ULT_RESTRICT x, uint64_t *ULT_RESTRICT z, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++) {           /* H1-H3 */
        const uint64_t xv = x[w], zv = z[w];
        s[w] ^= xv & zv;
        x[w] = zv;
        z[w] = xv;
    }
}

static void g_s(const uint64_t *ULT_RESTRICT x, uint64_t *ULT_RESTRICT z, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++) {           /* PH1-PH3 */
        const uint64_t xv = x[w], zv = z[w];
        s[w] ^= xv & zv;
        z[w] = zv ^ xv;
    }
}

static void g_sdg(const uint64_t *ULT_RESTRICT x, uint64_t *ULT_RESTRICT z, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++) {
        const uint64_t xv = x[w], zv = z[w];
        s[w] ^= xv & ~zv;
        z[w] = zv ^ xv;
    }
}

static void g_flip(const uint64_t *ULT_RESTRICT v, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++)
        s[w] ^= v[w];
}

static void g_y(const uint64_t *ULT_RESTRICT x, const uint64_t *ULT_RESTRICT z, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++)
        s[w] ^= x[w] ^ z[w];
}

static void g_cx(const uint64_t *ULT_RESTRICT xc, uint64_t *ULT_RESTRICT zc, uint64_t *ULT_RESTRICT xt,
                 const uint64_t *ULT_RESTRICT zt, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++) {           /* R1-R15 */
        const uint64_t a = xc[w], b = zc[w], c = xt[w], d = zt[w];
        s[w] ^= a & d & ~(c ^ b);
        xt[w] = c ^ a;
        zc[w] = b ^ d;
    }
}

static void g_cz(const uint64_t *ULT_RESTRICT x1, uint64_t *ULT_RESTRICT z1, const uint64_t *ULT_RESTRICT x2,
                 uint64_t *ULT_RESTRICT z2, uint64_t *ULT_RESTRICT s, int64_t len)
{
    for (int64_t w = 0; w < len; w++) {
        const uint64_t a = x1[w], b = z1[w], c = x2[w], d = z2[w];
        s[w] ^= a & c & (b ^ d);
        z1[w] = b ^ c;
        z2[w] = d ^ a;
    }
}

static void g_swap(uint64_t *ULT_RESTRICT u, uint64_t *ULT_RESTRICT v, int64_t len)
{
    for (int64_t w = 0; w < len; w++) {
        const uint64_t t = u[w];
        u[w] = v[w];
        v[w] = t;
    }
}

static void apply_gate_block(uint64_t *X, uint64_t *Z, uint64_t *sign, int64_t W, int32_t op,
                             int64_t a, int64_t b, int64_t w0, int64_t len)
{
    uint64_t *xa = X + a * W + w0, *za = Z + a * W + w0, *s = sign + w0;
    switch (op) {
    case OP_H:   g_h(xa, za, s, len); return;
    case OP_S:   g_s(xa, za, s, len); return;
    case OP_SDG: g_sdg(xa, za, s, len); return;
    case OP_X:   g_flip(za, s, len); return;
    case OP_Z:   g_flip(xa, s, len); return;
    case OP_Y:   g_y(xa, za, s, len); return;
    case OP_CX:  g_cx(xa, za, X + b * W + w0, Z + b * W + w0, s, len); return;
    case OP_CZ:  g_cz(xa, za, X + b * W + w0, Z + b * W + w0, s, len); return;
    case OP_SWAP:
        g_swap(xa, X + b * W + w0, len);
        g_swap(za, Z + b * W + w0, len);
        return;
    default:
        return;
    }
}

typedef struct {
    uint64_t *X, *Z, *sign;
    int64_t W, BW;
    const int32_t *ops;
    int64_t i0, i1;
} segment_ctx;

static void segment_unit(void *vctx, int64_t u, int tid)
{
    const segment_ctx *c = (const segment_ctx *)vctx;
    const int64_t w0 = u * c->BW, len = min64(c->W, w0 + c->BW) - w0;
    (void)tid;
    for (int64_t i = c->i0; i < c->i1; i++) {
        const int32_t *o = c->ops + 3 * i;
        apply_gate_block(c->X, c->Z, c->sign, c->W, o[0], o[1], o[2], w0, len);
    }
}

/* Words per block of rows: whole cache lines, several blocks per thread, and a
 * block's columns (2n of them) small enough to stay in cache. */
static int64_t block_words(int64_t W, int64_t n)
{
    int64_t bw = W;
    if (ult_active > 1) {
        const int64_t per = (W + 4 * ult_active - 1) / (4 * ult_active);
        if (per < bw)
            bw = per;
    }
    const int64_t cache_bw = ((int64_t)2 << 20) / (16 * (n > 0 ? n : 1));
    if (cache_bw < bw)
        bw = cache_bw;
    bw = (bw + ULT_LINE_WORDS - 1) / ULT_LINE_WORDS * ULT_LINE_WORDS;
    if (bw < ULT_LINE_WORDS)           /* very wide tables: never a zero block */
        bw = ULT_LINE_WORDS;
    if (bw > W)
        bw = W;
    return bw > 0 ? bw : 1;
}

static void run_segment(uint64_t *X, uint64_t *Z, uint64_t *sign, int64_t n, int64_t W,
                        const int32_t *ops, int64_t i0, int64_t i1)
{
    if (i1 <= i0)
        return;
    segment_ctx c = { X, Z, sign, W, block_words(W, n), ops, i0, i1 };
    const int64_t nunits = (W + c.BW - 1) / c.BW;
    parallel_units_capped(segment_unit, &c, nunits, (i1 - i0) * W >= ULT_PARALLEL_WORK, threads_for((i1 - i0) * W));
}


/* ===========================================================================
 * Run a list of gates on a set of Pauli rows (PauliRows): rule G on every row.
 * Measurements need a stabilizer configuration: see ult_run_adj below.
 * ========================================================================= */
ULT_EXPORT int32_t ult_run(uint64_t *X, uint64_t *Z, uint64_t *sign, int64_t n, int64_t W,
                         const int32_t *ops, int64_t nops, int64_t *err_index)
{
    for (int64_t i = 0; i < nops; i++) {
        if (ops[3 * i] > OP_SWAP) {
            *err_index = i;
            return ULT_NOT_UNITARY;
        }
    }
    run_segment(X, Z, sign, n, W, ops, 0, nops);
    return ULT_OK;
}

/* ===========================================================================
 * Stabilizer configurations (Section 3).
 *
 * Column q of X holds the x bits of qubit q in every row of the configuration,
 * column q of Z the z bits: the rows Dx_1..Dx_n in Wh "z words" (bit i of word
 * i/64 = row Dx_i) and the rows Dz_1..Dz_n in Wh "x words" (row Dz_i), Wh a
 * multiple of 4.  The words come in groups of four positions: group g holds the
 * z words 4g..4g+3 at col[8g..8g+4) and the x words 4g..4g+3 at col[8g+4..8g+8),
 * so a block of positions is one contiguous stretch of a column (one cache line
 * per four position words).
 *
 * Read column by column, the same bits are the ADJOINT diagrams: the symplectic
 * inverse of a tableau is its transpose, so column q of X is the Pauli string
 * U^dag Z_q U (z bits = its destabilizer half, x bits = its stabilizer half) and
 * column q of Z is U^dag X_q U.  The scalars kept are those of the adjoint
 * diagrams:
 *     sgn[q]   : U^dag Z_q U carries -1        atau[q*Wm ..]   : its symbolic part
 *     sgn[n+q] : U^dag X_q U carries -1        atau[(n+q)*Wm ..]
 * (bit j of a symbolic part stands for (-1)^{s_j}), plus yc[c], the number of Y
 * wires of column c modulo 4 (see mul_block).  The scalars of the rows Dx_i,
 * Dz_i themselves are recovered by ult_forward_signs.
 *
 * Rule G: a gate C after U turns U^dag P U into U^dag (C^dag P C) U, a product of
 * two adjoint columns (XOR of the bits, rule N1 for the phase).
 * Rule M1: Z_a = (-1)^s prod_{i in B} Dz_i  <=>  U^dag Z_a U = (-1)^s prod Z_i,
 * so the outcome is sgn[a] / atau[a], read in O(1).
 * Rule M2: the rewritten configuration is U C |0..0> for one Clifford C built
 * from the pivot p and the rows A, B anticommuting with Z_a (see collapse_col),
 * so every column is updated on its own; the pending collapses of consecutive
 * measurements are applied to a column in one pass over it ("batch").
 * Rule M3: a Pauli Q applied after U flips the scalars of the columns q with
 * Q_q anticommuting with Z_q (sgn[q]) or with X_q (sgn[n+q]).
 * ========================================================================= */
#define ULT_G 4                             /* position words per group (= ULT_VL) */

static inline int64_t zword(int64_t w) { return 2 * (w & ~(int64_t)3) + (w & 3); }
static inline int64_t xword(int64_t w) { return zword(w) + ULT_G; }

/* Rule N1 on every wire of the product P.Q of two adjoint columns, on the
 * position words [w0, w0+len) (multiples of 4); the bits of the product replace
 * P.  The N1 phases are counted modulo 4 lane by lane in two bit planes (wire
 * value: odd = +-i, minus = -i): c1 ^= (c0 & odd) ^ minus, c0 ^= odd.  Returns
 * k with phase i^k.  Used where no Y-count is at hand (ult_forward_signs). */
static int mul_full_into_p(uint64_t *ULT_RESTRICT P, const uint64_t *ULT_RESTRICT Q, int64_t w0, int64_t len)
{
    ult_vec c0 = {0}, c1 = {0};
    for (int64_t g = w0 >> 2, ge = (w0 + len) >> 2; g < ge; g++) {
        uint64_t *pz = P + 8 * g, *px = pz + ULT_G;
        const uint64_t *qz = Q + 8 * g, *qx = qz + ULT_G;
        const ult_vec a = ULT_LOAD(px), b = ULT_LOAD(pz), c = ULT_LOAD(qx), d = ULT_LOAD(qz);
        const ult_vec odd = (a & d) ^ (b & c);                  /* anticommuting wires */
        const ult_vec minus = odd & (d ^ (a & ~(b ^ c ^ d)));    /* ... with phase -i */
        c1 ^= (c0 & odd) ^ minus;
        c0 ^= odd;
        ULT_STORE(px, a ^ c);
        ULT_STORE(pz, b ^ d);
    }
    return vec_count_mod4(c0, c1);
}

/* The same product written with the number of Y wires, Y(.):
 *     P.Q = i^k R,   k = Y(P) + Y(Q) - Y(R) + 2 z_P.x_Q   (mod 4).
 * Y(P), Y(Q) are kept per column (yc[], modulo 4; ULT_YC_UNKNOWN after a collapse
 * touched the column, then recounted on first use), so a gate only counts Y(R)
 * and the parity of z_P.x_Q: 8 vector operations per step instead of 12.
 * The bits of R go to P (into_p) or to Q.  Partial results for this block:
 * out[0] += Y(R), out[1] ^= parity(z_P.x_Q), and on request (need bit 0 / bit 1)
 * out[2] += Y(P), out[3] += Y(Q), all modulo 4. */
#define ULT_YC_UNKNOWN 0xFF

typedef struct { ult_vec r0, r1, pp; } prod_acc;      /* Y(R) planes (mod 4) and z_P.x_Q parity plane */
typedef struct { ult_vec p0, p1, q0, q1; } rec_acc;   /* recount planes of P and Q */

/* One specialised loop per (destination, recount) case.  The block's partial
 * counts are added lane by lane into the per-thread accumulators of the gate
 * (no horizontal operation here; the popcounts come once per gate, in
 * reduce_unit). */
#if defined(__GNUC__) || defined(__clang__)
#define ULT_INLINE static inline __attribute__((always_inline))
#else
#define ULT_INLINE static inline
#endif

#define ULT_MUL_BLOCK(NAME, INTO_P, NEED)                                                   \
    ULT_INLINE void NAME(uint64_t *ULT_RESTRICT P, uint64_t *ULT_RESTRICT Q, int64_t w0, int64_t len, \
                         prod_acc *acc, rec_acc *racc)                                      \
    {                                                                                       \
        ult_vec r0 = {0}, r1 = {0}, pp = {0}, p0 = {0}, p1 = {0}, q0 = {0}, q1 = {0};       \
        for (int64_t g = w0 >> 2, ge = (w0 + len) >> 2; g < ge; g++) {                      \
            uint64_t *pz = P + 8 * g, *px = pz + ULT_G, *qz = Q + 8 * g, *qx = qz + ULT_G;  \
            const ult_vec a = ULT_LOAD(px), b = ULT_LOAD(pz), c = ULT_LOAD(qx), d = ULT_LOAD(qz); \
            const ult_vec x = a ^ c, z = b ^ d, t = x & z;                                  \
            r1 ^= r0 & t;              /* Y(R) modulo 4, lane by lane */                    \
            r0 ^= t;                                                                        \
            pp ^= b & c;               /* z_P . x_Q */                                      \
            if ((NEED) & 1) {                                                               \
                const ult_vec u = a & b;                                                    \
                p1 ^= p0 & u;                                                               \
                p0 ^= u;                                                                    \
            }                                                                               \
            if ((NEED) & 2) {                                                               \
                const ult_vec u = c & d;                                                    \
                q1 ^= q0 & u;                                                               \
                q0 ^= u;                                                                    \
            }                                                                               \
            if (INTO_P) {                                                                   \
                ULT_STORE(px, x);                                                           \
                ULT_STORE(pz, z);                                                           \
            } else {                                                                        \
                ULT_STORE(qx, x);                                                           \
                ULT_STORE(qz, z);                                                           \
            }                                                                               \
        }                                                                                   \
        ULT_ADD2(acc->r0, acc->r1, r0, r1);                                                 \
        acc->pp ^= pp;                                                                      \
        if ((NEED) & 1)                                                                     \
            ULT_ADD2(racc->p0, racc->p1, p0, p1);                                           \
        if ((NEED) & 2)                                                                     \
            ULT_ADD2(racc->q0, racc->q1, q0, q1);                                           \
    }
ULT_MUL_BLOCK(mul_p0, 1, 0) ULT_MUL_BLOCK(mul_p1, 1, 1) ULT_MUL_BLOCK(mul_p2, 1, 2) ULT_MUL_BLOCK(mul_p3, 1, 3)
ULT_MUL_BLOCK(mul_q0, 0, 0) ULT_MUL_BLOCK(mul_q1, 0, 1) ULT_MUL_BLOCK(mul_q2, 0, 2) ULT_MUL_BLOCK(mul_q3, 0, 3)

/* Fast paths when no recount is needed.  The counters of a product form a
 * dependency chain across the groups, so two independent chains are kept in
 * flight: the two products of a CX / CZ in one loop, or two accumulator sets
 * alternating over the groups of a single product. */
#define ULT_MUL_STEP(a, b, c, d, R0, R1, PP)                                                \
    const ult_vec x_##a = (a) ^ (c), z_##a = (b) ^ (d), t_##a = x_##a & z_##a;              \
    (R1) ^= (R0) & t_##a;                                                                   \
    (R0) ^= t_##a;                                                                          \
    (PP) ^= (b) & (c);

#define ULT_MUL2_BLOCK(NAME, INTO_P1, INTO_P2)                                              \
    ULT_INLINE void NAME(uint64_t *ULT_RESTRICT P1, uint64_t *ULT_RESTRICT Q1,              \
                         uint64_t *ULT_RESTRICT P2, uint64_t *ULT_RESTRICT Q2,              \
                         int64_t len, prod_acc *acc)                                        \
    {                                                                                       \
        ult_vec r0a = {0}, r1a = {0}, ppa = {0}, r0b = {0}, r1b = {0}, ppb = {0};           \
        for (int64_t g = 0, ge = len >> 2; g < ge; g++) {                                   \
            uint64_t *p1z = P1 + 8 * g, *p1x = p1z + ULT_G, *q1z = Q1 + 8 * g, *q1x = q1z + ULT_G; \
            uint64_t *p2z = P2 + 8 * g, *p2x = p2z + ULT_G, *q2z = Q2 + 8 * g, *q2x = q2z + ULT_G; \
            const ult_vec a1 = ULT_LOAD(p1x), b1 = ULT_LOAD(p1z), c1 = ULT_LOAD(q1x), d1 = ULT_LOAD(q1z); \
            const ult_vec a2 = ULT_LOAD(p2x), b2 = ULT_LOAD(p2z), c2 = ULT_LOAD(q2x), d2 = ULT_LOAD(q2z); \
            ULT_MUL_STEP(a1, b1, c1, d1, r0a, r1a, ppa)                                     \
            ULT_MUL_STEP(a2, b2, c2, d2, r0b, r1b, ppb)                                     \
            if (INTO_P1) { ULT_STORE(p1x, x_a1); ULT_STORE(p1z, z_a1); }                    \
            else { ULT_STORE(q1x, x_a1); ULT_STORE(q1z, z_a1); }                            \
            if (INTO_P2) { ULT_STORE(p2x, x_a2); ULT_STORE(p2z, z_a2); }                    \
            else { ULT_STORE(q2x, x_a2); ULT_STORE(q2z, z_a2); }                            \
        }                                                                                   \
        ULT_ADD2(acc[0].r0, acc[0].r1, r0a, r1a);                                           \
        acc[0].pp ^= ppa;                                                                   \
        ULT_ADD2(acc[1].r0, acc[1].r1, r0b, r1b);                                           \
        acc[1].pp ^= ppb;                                                                   \
    }
ULT_MUL2_BLOCK(cx_block, 0, 1)       /* X_t := X_c.X_t (into Q) ; Z_c := Z_c.Z_t (into P) */
ULT_MUL2_BLOCK(cz_block, 1, 1)       /* Z_a := Z_a.X_b ; Z_b := Z_b.X_a */

/* one product, two accumulator sets over alternating groups */
#define ULT_MUL1_BLOCK(NAME, INTO_P)                                                        \
    ULT_INLINE void NAME(uint64_t *ULT_RESTRICT P, uint64_t *ULT_RESTRICT Q, int64_t len, prod_acc *acc) \
    {                                                                                       \
        ult_vec r0a = {0}, r1a = {0}, ppa = {0}, r0b = {0}, r1b = {0}, ppb = {0};           \
        const int64_t ge = len >> 2;                                                        \
        int64_t g = 0;                                                                      \
        for (; g + 2 <= ge; g += 2) {                                                       \
            uint64_t *p1z = P + 8 * g, *p1x = p1z + ULT_G, *q1z = Q + 8 * g, *q1x = q1z + ULT_G; \
            uint64_t *p2z = p1z + 8, *p2x = p2z + ULT_G, *q2z = q1z + 8, *q2x = q2z + ULT_G; \
            const ult_vec a1 = ULT_LOAD(p1x), b1 = ULT_LOAD(p1z), c1 = ULT_LOAD(q1x), d1 = ULT_LOAD(q1z); \
            const ult_vec a2 = ULT_LOAD(p2x), b2 = ULT_LOAD(p2z), c2 = ULT_LOAD(q2x), d2 = ULT_LOAD(q2z); \
            ULT_MUL_STEP(a1, b1, c1, d1, r0a, r1a, ppa)                                     \
            ULT_MUL_STEP(a2, b2, c2, d2, r0b, r1b, ppb)                                     \
            if (INTO_P) { ULT_STORE(p1x, x_a1); ULT_STORE(p1z, z_a1); ULT_STORE(p2x, x_a2); ULT_STORE(p2z, z_a2); } \
            else { ULT_STORE(q1x, x_a1); ULT_STORE(q1z, z_a1); ULT_STORE(q2x, x_a2); ULT_STORE(q2z, z_a2); } \
        }                                                                                   \
        if (g < ge) {                                                                       \
            uint64_t *p1z = P + 8 * g, *p1x = p1z + ULT_G, *q1z = Q + 8 * g, *q1x = q1z + ULT_G; \
            const ult_vec a1 = ULT_LOAD(p1x), b1 = ULT_LOAD(p1z), c1 = ULT_LOAD(q1x), d1 = ULT_LOAD(q1z); \
            ULT_MUL_STEP(a1, b1, c1, d1, r0a, r1a, ppa)                                     \
            if (INTO_P) { ULT_STORE(p1x, x_a1); ULT_STORE(p1z, z_a1); }                     \
            else { ULT_STORE(q1x, x_a1); ULT_STORE(q1z, z_a1); }                            \
        }                                                                                   \
        ULT_ADD2(r0a, r1a, r0b, r1b);                                                       \
        ULT_ADD2(acc->r0, acc->r1, r0a, r1a);                                               \
        acc->pp ^= ppa ^ ppb;                                                               \
    }
ULT_MUL1_BLOCK(mul1_p, 1)
ULT_MUL1_BLOCK(mul1_q, 0)

ULT_INLINE void mul_block(uint64_t *P, uint64_t *Q, int into_p, int need, int64_t w0, int64_t len,
                          prod_acc *acc, rec_acc *racc)
{
    switch ((into_p ? 4 : 0) | (need & 3)) {
    case 4: mul_p0(P, Q, w0, len, acc, racc); return;
    case 5: mul_p1(P, Q, w0, len, acc, racc); return;
    case 6: mul_p2(P, Q, w0, len, acc, racc); return;
    case 7: mul_p3(P, Q, w0, len, acc, racc); return;
    case 0: mul_q0(P, Q, w0, len, acc, racc); return;
    case 1: mul_q1(P, Q, w0, len, acc, racc); return;
    case 2: mul_q2(P, Q, w0, len, acc, racc); return;
    default: mul_q3(P, Q, w0, len, acc, racc); return;
    }
}

#define ULT_GCHUNK ((int64_t)1 << 13)       /* most gates per parallel region (see aseg_chunk) */
#define ULT_GBLOCK_MIN 8                    /* position words per block: 128 bytes per column and array */
#define ULT_GATE_THREADS 8                  /* threads of the blocked gate pass (its reduction grows with them) */
#define ULT_PROBE_GATES 512                 /* chunks shorter than this are not timed (run_gates) */
#define ULT_PROBE_CHUNKS 32                 /* chunks of the chosen path before the other one is tried again */

/* Software prefetch of the columns a later gate will touch.  Both gate paths are
 * bound by memory latency once the table leaves the cache: a column is a short
 * stream (2.5 KB at n = 10^4) that the hardware prefetcher does not ramp up on,
 * so every line of the columns of the gate ULT_PF_AHEAD gates ahead is requested
 * explicitly, one request per cache line: 128 bytes on Apple silicon, 64 on x86
 * and most other cores (a smaller stride on a 128-byte line only repeats a
 * request already in flight).  Pauli gates touch no bits and get no requests. */
#if defined(__APPLE__) && defined(__aarch64__)
#define ULT_PF_WORDS 16
#else
#define ULT_PF_WORDS 8
#endif
#define ULT_PF_AHEAD 2

/* The direct path requests whole columns, which only pays once the table has
 * left the cache: above ULT_DIRECT_PF_BYTES (the 16 MB L2 of an M2 performance
 * cluster; on x86 the table leaves the 1-2 MB L2 much earlier, but inside the
 * 32 MB L3 of a Zen 5 CCD it is still served at cache latency, so the same limit
 * is kept), below it the requests only cost (+4 % at n = 3000, +23 % at n = 1000
 * on an M2).  A column is requested in segments of ULT_DPF_LINES lines, the first
 * segment ULT_DPF_AHEAD gates ahead and each further segment one gate later
 * (a rolling window): columns of 40 lines and more requested whole exceed what
 * the core keeps in flight (n = 20000: 160 requests per CX). */
#define ULT_DIRECT_PF_BYTES ((int64_t)16 << 20)
#define ULT_DPF_LINES 20
#define ULT_DPF_AHEAD 2

/* Request the `words` words at p, one prefetch per cache line. */
static inline void prefetch_words(const uint64_t *p, int64_t words)
{
    for (int64_t v = 0; v < words; v += ULT_PF_WORDS)
        ULT_PREFETCH(p + v);
}

/* Threads of the blocked gate pass on Apple silicon: the performance cores only.
 * Every slice of a chunk must finish before the reduction, so a slice on an
 * efficiency core holds the region back (8 threads lose a third against 4 on an
 * M2); the other regions still use every thread asked for.  0: no such cap. */
static int gate_pass_thread_cap(void)
{
#if defined(__APPLE__) && !defined(ULT_NO_THREADS)
    static int cap = -1;
    if (cap < 0) {
        int v = 0;
        size_t len = sizeof(v);
        cap = sysctlbyname("hw.perflevel0.physicalcpu", &v, &len, NULL, 0) == 0 && v > 0 ? v : 0;
    }
    return cap;
#else
    return 0;
#endif
}
typedef struct {
    uint64_t *X, *Z;
    int64_t Wh, W, BW;
    const int32_t *ops;
    int64_t i0, i1, R;
    const uint8_t *need;           /* [i1-i0]: bits 0,1: recount P, Q of product 1; bits 2,3: of product 2 */
    const int32_t *ridx;           /* [i1-i0]: recount record of the gate, or -1 */
    prod_acc *acc;                 /* [T][i1-i0][2] */
    rec_acc *racc;                 /* [T][R][2] */
    uint8_t *started;              /* [T]: thread has zeroed its accumulators */
    uint8_t *ph;                   /* [i1-i0][8]: reduced counts (reduce_unit) */
} aseg_ctx;

/* Rule G on a block of position words, for a run of gates: bits and partial counts. */
static void aseg_unit(void *vctx, int64_t u, int tid)
{
    const aseg_ctx *c = (const aseg_ctx *)vctx;
    const int64_t W = c->W, G = c->i1 - c->i0;
    const int64_t w0 = u * c->BW, len = min64(c->Wh, w0 + c->BW) - w0;
    prod_acc *acc = c->acc + (int64_t)tid * 2 * G;
    rec_acc *racc = c->racc + (int64_t)tid * 2 * c->R;
    if (!c->started[tid]) {
        memset(acc, 0, (size_t)(2 * G) * sizeof(prod_acc));
        memset(racc, 0, (size_t)(2 * c->R) * sizeof(rec_acc));
        c->started[tid] = 1;
    }
    for (int64_t i = c->i0; i < c->i1; i++) {
        const int32_t *o = c->ops + 3 * i;
        const int64_t a = o[1], b = o[2], g = i - c->i0;
        const int nd = c->need[g];
        const int64_t r = c->ridx[g];
        uint64_t *xa = c->X + a * W + 2 * w0, *za = c->Z + a * W + 2 * w0;
        uint64_t *xb = c->X + b * W + 2 * w0, *zb = c->Z + b * W + 2 * w0;
        prod_acc *ac = acc + 2 * g;
        rec_acc *rc = r >= 0 ? racc + 2 * r : NULL;
        if (i + ULT_PF_AHEAD < c->i1) {        /* this slice of the columns of a later gate */
            const int32_t *o2 = o + 3 * ULT_PF_AHEAD;
            if (o2[0] < OP_X || o2[0] > OP_Z) {
                prefetch_words(c->X + o2[1] * W + 2 * w0, 2 * len);
                prefetch_words(c->Z + o2[1] * W + 2 * w0, 2 * len);
                if (o2[2] >= 0) {
                    prefetch_words(c->X + o2[2] * W + 2 * w0, 2 * len);
                    prefetch_words(c->Z + o2[2] * W + 2 * w0, 2 * len);
                }
            }
        }
        switch (o[0]) {
        case OP_H:                             /* Z_a <-> X_a */
            g_swap(xa, za, 2 * len);
            break;
        case OP_S:                             /* X_a -> -Y_a = -i X_a Z_a ; S^dag: X_a -> i X_a Z_a */
        case OP_SDG:
            if (nd)
                mul_block(za, xa, 1, nd & 3, 0, len, ac, rc);
            else
                mul1_p(za, xa, len, ac);
            break;
        case OP_CX:                            /* Z_t -> Z_c Z_t ; X_c -> X_c X_t */
            if (nd) {
                mul_block(xa, xb, 0, nd & 3, 0, len, ac, rc);
                mul_block(za, zb, 1, (nd >> 2) & 3, 0, len, ac + 1, rc ? rc + 1 : NULL);
            } else {
                cx_block(xa, xb, za, zb, len, ac);
            }
            break;
        case OP_CZ:                            /* X_a -> X_a Z_b ; X_b -> X_b Z_a */
            if (nd) {
                mul_block(za, xb, 1, nd & 3, 0, len, ac, rc);
                mul_block(zb, xa, 1, (nd >> 2) & 3, 0, len, ac + 1, rc ? rc + 1 : NULL);
            } else {
                cz_block(za, xb, zb, xa, len, ac);
            }
            break;
        case OP_SWAP:
            g_swap(xa, xb, 2 * len);
            g_swap(za, zb, 2 * len);
            break;
        default:                               /* Paulis: scalars only */
            break;
        }
    }
}

/* Per gate: add up the threads' accumulators lane by lane, then count:
 * ph[8g + 4j + 0..3] = Y(R), parity(z_P.x_Q), Y(P), Y(Q) of product j (mod 4 / mod 2). */
static void reduce_unit(void *vctx, int64_t u, int tid)
{
    const aseg_ctx *c = (const aseg_ctx *)vctx;
    const int64_t G = c->i1 - c->i0, g0 = u * 64, g1 = min64(G, g0 + 64);
    int nt = 0, ts[ULT_MAX_THREADS];
    (void)tid;
    for (int t = 0; t < ult_threads; t++)       /* threads that took part */
        if (c->started[t])
            ts[nt++] = t;
    for (int64_t g = g0; g < g1; g++) {
        const int64_t r = c->ridx[g];
        const int np = (c->ops[3 * (c->i0 + g)] == OP_CX || c->ops[3 * (c->i0 + g)] == OP_CZ) ? 2
                     : (c->ops[3 * (c->i0 + g)] == OP_S || c->ops[3 * (c->i0 + g)] == OP_SDG) ? 1 : 0;
        for (int j = 0; j < np; j++) {
            const prod_acc *a = c->acc + ((int64_t)ts[0] * 2 * G) + 2 * g + j;
            prod_acc A = *a;
            for (int k = 1; k < nt; k++) {
                a = c->acc + ((int64_t)ts[k] * 2 * G) + 2 * g + j;
                ULT_ADD2(A.r0, A.r1, a->r0, a->r1);
                A.pp ^= a->pp;
            }
            uint8_t *out = c->ph + 8 * g + 4 * j;
            out[0] = (uint8_t)vec_count_mod4(A.r0, A.r1);
            out[1] = (uint8_t)vec_parity(A.pp);
            if (r >= 0) {
                const rec_acc *b = c->racc + ((int64_t)ts[0] * 2 * c->R) + 2 * r + j;
                rec_acc B = *b;
                for (int k = 1; k < nt; k++) {
                    b = c->racc + ((int64_t)ts[k] * 2 * c->R) + 2 * r + j;
                    ULT_ADD2(B.p0, B.p1, b->p0, b->p1);
                    ULT_ADD2(B.q0, B.q1, b->q0, b->q1);
                }
                out[2] = (uint8_t)vec_count_mod4(B.p0, B.p1);
                out[3] = (uint8_t)vec_count_mod4(B.q0, B.q1);
            }
        }
    }
}

typedef struct {
    uint64_t *atau;
    int64_t n, Wm, Wa, VB;         /* Wm: words per symbolic row; Wa: words in use (symbols so far) */
    const int32_t *ops;
    int64_t i0, i1;
} atau_ctx;

static inline void xor_words(uint64_t *ULT_RESTRICT d, const uint64_t *ULT_RESTRICT s, int64_t v0, int64_t v1)
{
    for (int64_t v = v0; v < v1; v++)
        d[v] ^= s[v];
}

static inline void swap_words(uint64_t *ULT_RESTRICT d, uint64_t *ULT_RESTRICT s, int64_t v0, int64_t v1)
{
    for (int64_t v = v0; v < v1; v++) {
        const uint64_t t = d[v];
        d[v] = s[v];
        s[v] = t;
    }
}

/* Symbolic scalars of a run of gates (a slice of the symbol words per unit). */
static void atau_unit(void *vctx, int64_t u, int tid)
{
    const atau_ctx *c = (const atau_ctx *)vctx;
    const int64_t n = c->n, Wm = c->Wm, v0 = u * c->VB, v1 = min64(c->Wa, v0 + c->VB);
    uint64_t *T = c->atau;
    (void)tid;
    for (int64_t i = c->i0; i < c->i1; i++) {
        const int32_t *o = c->ops + 3 * i;
        const int64_t a = o[1], b = o[2];
        switch (o[0]) {
        case OP_H:    swap_words(T + a * Wm, T + (n + a) * Wm, v0, v1); break;
        case OP_S:
        case OP_SDG:  xor_words(T + (n + a) * Wm, T + a * Wm, v0, v1); break;
        case OP_CX:   xor_words(T + b * Wm, T + a * Wm, v0, v1);
                      xor_words(T + (n + a) * Wm, T + (n + b) * Wm, v0, v1); break;
        case OP_CZ:   xor_words(T + (n + a) * Wm, T + b * Wm, v0, v1);
                      xor_words(T + (n + b) * Wm, T + a * Wm, v0, v1); break;
        case OP_SWAP: swap_words(T + a * Wm, T + b * Wm, v0, v1);
                      swap_words(T + (n + a) * Wm, T + (n + b) * Wm, v0, v1); break;
        default: break;
        }
    }
}

/* Which operands of each product have an unknown Y-count and must be recounted
 * during the pass, given the gates in order (known[] holds the 2n flags and is
 * updated along the way: after a product both operands are known).  Gates with
 * a recount get a record number in ridx; returns the number of records. */
static int64_t plan_recounts(uint8_t *known, int64_t n, const int32_t *ops, int64_t i0, int64_t i1,
                             uint8_t *need, int32_t *ridx)
{
    int64_t R = 0;
#define ULT_PLAN(P, Q, SHIFT) do {                                                         \
        nd |= ((known[P] ? 0 : 1) | (known[Q] ? 0 : 2)) << (SHIFT);                       \
        known[P] = known[Q] = 1;                                                           \
    } while (0)
    for (int64_t i = i0; i < i1; i++) {
        const int32_t *o = ops + 3 * i;
        const int64_t a = o[1], b = o[2];
        int nd = 0;
        uint8_t t;
        switch (o[0]) {
        case OP_H:    t = known[a]; known[a] = known[n + a]; known[n + a] = t; break;
        case OP_S:
        case OP_SDG:  ULT_PLAN(n + a, a, 0); break;
        case OP_CX:   ULT_PLAN(a, b, 0); ULT_PLAN(n + a, n + b, 2); break;
        case OP_CZ:   ULT_PLAN(n + a, b, 0); ULT_PLAN(n + b, a, 2); break;
        case OP_SWAP: t = known[a]; known[a] = known[b]; known[b] = t;
                      t = known[n + a]; known[n + a] = known[n + b]; known[n + b] = t; break;
        default: break;
        }
        need[i - i0] = (uint8_t)nd;
        ridx[i - i0] = nd ? (int32_t)R++ : -1;
    }
#undef ULT_PLAN
    return R;
}

/* Numeric scalars and Y-counts of a run of gates from the reduced counts.
 * A product of commuting Paulis has phase +-1 (k even), of anticommuting ones
 * +-i (k odd): anything else means the configuration was not proper. */
static int aseg_scalars(uint8_t *sgn, uint8_t *yc, int64_t n, const int32_t *ops, int64_t i0, int64_t i1,
                        const uint8_t *ph, const uint8_t *need, int64_t *bad)
{
    for (int64_t i = i0; i < i1; i++) {
        const int32_t *o = ops + 3 * i;
        const int64_t a = o[1], b = o[2];
        const uint8_t *s = ph + 8 * (i - i0);
        const int nd = need[i - i0];
        int k1, k2;
        /* product: P, Q with the bits of R in D; S = offset of its counts; NEEDS = recount bits */
#define ULT_PHASE(P, Q, D, S, NEEDS, K) do {                                               \
        if ((NEEDS) & 1) yc[P] = s[(S) + 2];                                               \
        if ((NEEDS) & 2) yc[Q] = s[(S) + 3];                                               \
        (K) = (yc[P] + yc[Q] + 4 - s[S] + 2 * s[(S) + 1]) & 3;                             \
        yc[D] = s[S];                                                                      \
    } while (0)
        switch (o[0]) {
        case OP_H: {
            uint8_t t = sgn[a]; sgn[a] = sgn[n + a]; sgn[n + a] = t;
            t = yc[a]; yc[a] = yc[n + a]; yc[n + a] = t;
            break;
        }
        case OP_S:                             /* -i . i^k1 = -1  <=>  k1 = 3 */
        case OP_SDG:                           /*  i . i^k1 = -1  <=>  k1 = 1 */
            ULT_PHASE(n + a, a, n + a, 0, nd, k1);
            if (!(k1 & 1)) { *bad = i; return ULT_NOT_PROPER; }
            sgn[n + a] ^= sgn[a] ^ (uint8_t)(k1 == (o[0] == OP_S ? 3 : 1));
            break;
        case OP_X: sgn[a] ^= 1; break;
        case OP_Y: sgn[a] ^= 1; sgn[n + a] ^= 1; break;
        case OP_Z: sgn[n + a] ^= 1; break;
        case OP_CX:
            ULT_PHASE(a, b, b, 0, nd, k1);
            ULT_PHASE(n + a, n + b, n + a, 4, nd >> 2, k2);
            if ((k1 | k2) & 1) { *bad = i; return ULT_NOT_PROPER; }
            sgn[b] ^= sgn[a] ^ (uint8_t)(k1 == 2);
            sgn[n + a] ^= sgn[n + b] ^ (uint8_t)(k2 == 2);
            break;
        case OP_CZ:
            ULT_PHASE(n + a, b, n + a, 0, nd, k1);
            ULT_PHASE(n + b, a, n + b, 4, nd >> 2, k2);
            if ((k1 | k2) & 1) { *bad = i; return ULT_NOT_PROPER; }
            sgn[n + a] ^= sgn[b] ^ (uint8_t)(k1 == 2);
            sgn[n + b] ^= sgn[a] ^ (uint8_t)(k2 == 2);
            break;
        case OP_SWAP: {
            uint8_t t = sgn[a]; sgn[a] = sgn[b]; sgn[b] = t;
            t = sgn[n + a]; sgn[n + a] = sgn[n + b]; sgn[n + b] = t;
            t = yc[a]; yc[a] = yc[b]; yc[b] = t;
            t = yc[n + a]; yc[n + a] = yc[n + b]; yc[n + b] = t;
            break;
        }
        default:
            *bad = i;
            return ULT_BAD_OPCODE;
        }
#undef ULT_PHASE
    }
    return ULT_OK;
}

/* Position words per block of the gate pass.  One thread streams whole columns
 * (no blocks: the per-block work per gate costs more than it saves); several
 * threads take one block each when the table is small, otherwise blocks whose
 * column data (32 bytes per position word and qubit) stay within a cache
 * budget.  Multiples of ULT_GBLOCK_MIN. */
/* Gates per parallel region: the per-thread accumulators (192 bytes per gate)
 * must not push the blocks out of the cache when the table is large. */
static int64_t aseg_chunk(int64_t Wh, int64_t n)
{
    return 32 * Wh * n <= ((int64_t)4 << 20) ? ULT_GCHUNK : ((int64_t)1 << 10);
}

/* Position words per block of the threaded gate pass.  A block is a slice of
 * every column; a chunk of gates is applied block by block.  Cache-sized blocks
 * pay only while a chunk revisits its columns (2 G touches over n columns);
 * beyond that a gate's data is touched once per chunk anyway and small blocks
 * only multiply the per-block cost of a gate, so a wide table gets one slice
 * per thread: the pass waits on memory latency, and one long stream per thread
 * with its lines requested ahead (aseg_unit) beats the finer dynamic balance of
 * two (measured 12-15 % on tableau_10000).  Two slices per thread remain when
 * there are only two threads (a preempted thread would stall the region) and
 * when rounding the slice to whole lines would leave a thread without one. */
static int64_t aseg_block_words(int64_t Wh, int64_t n, int threads)
{
    const char *env = getenv("ULTSIM_GBLOCK");          /* tuning knob for experiments */
    int64_t bw = Wh;
    if (threads > 1) {
        bw = (Wh + threads - 1) / threads;
        bw = (bw + ULT_GBLOCK_MIN - 1) / ULT_GBLOCK_MIN * ULT_GBLOCK_MIN;
        if (threads <= 2 || (Wh + bw - 1) / bw < threads)
            bw = (Wh + 2 * threads - 1) / (2 * threads);
        if (2 * aseg_chunk(Wh, n) >= n) {
            const int64_t cache_bw = ((int64_t)4 << 20) / (32 * (n > 0 ? n : 1));
            if (cache_bw < bw)
                bw = cache_bw;
        }
    }
    if (env && atoi(env) > 0)
        bw = atoi(env);
    bw = (bw + ULT_GBLOCK_MIN - 1) / ULT_GBLOCK_MIN * ULT_GBLOCK_MIN;
    if (bw < ULT_GBLOCK_MIN)           /* very wide tables: never a zero block */
        bw = ULT_GBLOCK_MIN;
    if (bw > Wh)
        bw = Wh;
    return bw > 0 ? bw : 1;
}

/* ---------------------------------------------------------------------------
 * Rule M2 as one Clifford C on the input side: U' = U C with
 *     C = [prod_{k in A'} CX(p -> k)] [prod_{j in B'} CZ(p, j)] h_p X_p^f,
 * A = {i : Dz_i anticommutes with Z_a} (x bits of U^dag Z_a U), p = min A,
 * A' = A \ {p}, B = {j : Dx_j anticommutes with Z_a} (its z bits), B' = B \ {p},
 * h_p = H (or S H when the wire p must end as Y), f fixed so that
 * Dz_p = (-1)^{s_j} Z_a.  Then
 *     Dz_k -> Dz_p Dz_k (k in A'),  Dx_j -> Dz_p Dx_j (j in B'),  Dx_p -> Dz_p,
 * exactly the rows of Def. 3.6, and every adjoint column R becomes C^dag R C.
 *
 * On a column with no x bit on the wire p nothing happens except on that wire,
 * and there the new bits are known from the new rows: Dx_p = Dz_p gives the z bit
 * (= the old x bit), Dz_p = +-Z_a gives the x bit (0 in X, [q = a] in Z).
 * On a column with x_p = 1 the CX's share the control p, so their sign rule
 *     x_p z_k (1 + x_k + z_p)   with z_p accumulating the z_k already passed
 * sums to  parity(z_k (1 + x_k + z_p)) + C(m, 2),  m = |{k in A' : z_k = 1}|,
 * and likewise for the CZ's: one pass over the column, no sequential part.
 * ------------------------------------------------------------------------- */
#define ULT_BATCH 64                        /* pending collapses per column pass */
#define ULT_FLUSH_MIN_COLUMNS 64            /* columns per unit of a flush: the sign bytes of 64 share a cache line */
#define ULT_SPARSE_MIN_GROUPS 4             /* word groups per column below which the rows count as dense */

typedef struct {
    uint64_t *X, *Z;
    uint8_t *sgn, *yc;             /* yc: Y-count of each column mod 4, or ULT_YC_UNKNOWN */
    uint64_t *atau;
    int64_t n, Wh, W, Wm;
    int64_t nsym;                  /* symbols created so far: symbol k is bit k of the Wm words;
                                      only the first (nsym + 63) >> 6 words of a row can be non-zero */
    int gate_mode;                 /* mid-sized tables: 0 undecided, 1 blocked pass, 2 direct path */
    double t_blocked, t_direct;    /* seconds per gate measured on the probe chunks */
    int probe_step, probe_warm;    /* probe and re-probe state of the gate path (run_gates) */
    int64_t probe_count, probe_next;
    double t_best;
    int64_t L;                     /* pending collapses */
    int64_t *p, *a;                /* [ULT_BATCH] pivot wire, measured qubit */
    uint8_t *yflag, *fnum;         /* [ULT_BATCH] h_p = S H ; numeric part of f */
    uint64_t *Am, *Bm, *fvec;      /* [ULT_BATCH][Wh], [ULT_BATCH][Wh], [ULT_BATCH][Wm] */
    int32_t *ver;                  /* [n] collapses already applied to column q */
    int64_t QB;
    /* The pending pivots by word group (one cache line of a column), built per flush:
     * group lg[i], ascending, holds the pivot bits lm[4 i ..] of its x-plane words.
     * fast: the list is current (inside a flush). */
    int fast, nl;
    int32_t *lg;                   /* [ULT_BATCH] */
    uint64_t *lm;                  /* [ULT_BATCH][4] */
    /* The word groups where the rows A, B of a pending collapse have a bit: nzg[l * Wh/4 ..],
     * nzc[l] of them, or nzc[l] = -1 when the rows are dense (collapse_col). */
    int32_t *nzg, *nzc;            /* [ULT_BATCH][Wh / 4], [ULT_BATCH] */
} batch_t;

/* One word group of C^dag R C (collapse_col).  A group with A = B = 0 changes nothing. */
#define ULT_COLLAPSE_GROUP(gi)                                                       \
    do {                                                                             \
        uint64_t *z = col + 8 * (gi), *x = z + ULT_G;                                \
        const ult_vec zw = ULT_LOAD(z), xw = ULT_LOAD(x);                            \
        const ult_vec A = ULT_LOAD(Am + 4 * (gi)), B = ULT_LOAD(Bm + 4 * (gi));      \
        const ult_vec t1 = zw & A, x2 = xw ^ A, t2 = x2 & B;                         \
        gc ^= (t1 & (m0 ^ xw)) ^ (t2 & (n0 ^ zw));                                   \
        m0 ^= t1;                                                                    \
        n0 ^= t2;                                                                    \
        ULT_STORE(x, x2);          /* CX(p->k): x_k ^= 1 */                          \
        ULT_STORE(z, zw ^ B);      /* CZ(p,j):  z_j ^= 1 */                          \
    } while (0)

/* The group loop of collapse_col when the rows are sparse, as in error-correction circuits:
 * only the groups g[0 .. nz) where A or B has a bit, and the lines of the column in between
 * stay out of the cache.  Out of line: the dense loop stays as it is. */
__attribute__((noinline))
static void collapse_sparse(uint64_t *ULT_RESTRICT col, const uint64_t *ULT_RESTRICT Am, const uint64_t *ULT_RESTRICT Bm,
                            const int32_t *g, int64_t nz, ult_vec *m0p, ult_vec *n0p, ult_vec *gcp)
{
    ult_vec m0 = {0}, n0 = {0}, gc = {0};
    for (int64_t i = 0; i < nz; i++)
        ULT_COLLAPSE_GROUP((int64_t)g[i]);
    *m0p = m0;
    *n0p = n0;
    *gcp = gc;
}

/* C^dag R C for one adjoint column R and pending collapse l; xnew is the new x
 * bit on the wire p (0 for a column of X, [q = a] for a column of Z).  With
 * apply_xf = 0 the last factor X_p^f is left out.  Returns the new z bit on the
 * wire p, or -1 when the bits found do not match the rows of Def. 3.6. */
static int collapse_col(uint64_t *ULT_RESTRICT col, uint8_t *s, uint64_t *tau,
                        const batch_t *b, int64_t l, int xnew, int apply_xf)
{
    const int64_t Wh = b->Wh, p = b->p[l], wp = p >> 6, zi = zword(wp), xi = xword(wp);
    const uint64_t bp = (uint64_t)1 << (p & 63);
    const int xp = (col[xi] & bp) != 0, zp = (col[zi] & bp) != 0;
    if (xp) {
        const uint64_t *ULT_RESTRICT Am = b->Am + l * Wh, *ULT_RESTRICT Bm = b->Bm + l * Wh;
        /* m0, n0: parities per lane of m = |{k in A' : z_k}| and mx = |{j in B' : x_j}|
         * (x after the CX's); gc: the carry planes of both counts (only the XOR of
         * the pair terms C(m,2) + C(mx,2) is needed) XOR the planes of z_k x_k (CX)
         * and x_j z_j (CZ), kept in one plane because only the parity of their sum
         * enters the sign: (m0 & t1) ^ (t1 & xw) = t1 & (m0 ^ xw). */
        ult_vec m0 = {0}, n0 = {0}, gc = {0};
        const int64_t ge = Wh >> 2, nz = b->nzc[l];
        if (nz >= 0) {
            collapse_sparse(col, Am, Bm, b->nzg + l * ge, nz, &m0, &n0, &gc);
        } else {
            for (int64_t gi = 0; gi < ge; gi++)
                ULT_COLLAPSE_GROUP(gi);
        }
        const int pm = vec_popcount(m0), pmx = vec_popcount(n0);
        const int m1 = pm & 1, mx1 = pmx & 1, zp2 = zp ^ m1, zp3 = zp2 ^ mx1;
        /* CX's: parity(z_k (1 + x_k + z_p)) + C(m,2);  CZ's: parity(x_j (z_p' + z_j)) + C(mx,2);
         * C(m,2) + C(mx,2) = bit 1 of (pm + 2 carries) + bit 1 of (pmx + 2 carries) */
        int flips = vec_parity(gc) ^ (zp ? 0 : m1) ^ (zp2 ? mx1 : 0)
                  ^ ((pm >> 1) & 1) ^ ((pmx >> 1) & 1);
        if (b->yflag[l]) {             /* (S H)^dag: X -> Y, Y -> Z, Z -> X, no sign */
            if ((1 ^ zp3) != xnew)
                return -1;
        } else {                       /* H: X <-> Z, Y -> -Y */
            if (zp3 != xnew)
                return -1;
            flips ^= zp3;
        }
        if (apply_xf) {                /* X_p^f flips rows with a z bit on wire p (here 1) */
            flips ^= b->fnum[l];
            if (tau)
                xor_words(tau, b->fvec + l * b->Wm, 0, (b->nsym + 63) >> 6);
        }
        *s ^= (uint8_t)flips;
    }
    col[zi] = (col[zi] & ~bp) | (xp ? bp : 0);      /* Dx_p := Dz_p */
    col[xi] = (col[xi] & ~bp) | (xnew ? bp : 0);    /* Dz_p := +-Z_a */
    return xp;
}

/* The pending collapses l = ver[q] .. L-1 applied to column q (both halves).
 *
 * Inactive case inline: when the column half has no x bit on the pivot wire p_l, the
 * collapse only moves bits on that wire (Dx_p := Dz_p, which has no x there; Dz_p := Z_a,
 * an x bit only in the Z half of the measured qubit), so two bit writes replace the
 * column walk of collapse_col; collapse_col runs only for the halves with x_p = 1. */
static int catch_up(batch_t *b, int64_t q)
{
    const int64_t n = b->n, W = b->W, Wm = b->Wm, L = b->L, l0 = b->ver[q];
    uint64_t *ULT_RESTRICT xc = b->X + q * W, *ULT_RESTRICT zc = b->Z + q * W;
    uint64_t *tx = b->atau ? b->atau + q * Wm : NULL, *tz = b->atau ? b->atau + (n + q) * Wm : NULL;
    const int64_t *ULT_RESTRICT P = b->p, *ULT_RESTRICT A = b->a;
    int ok = 1;
    for (int64_t l = l0; l < L; l++) {  /* a column with x_p = 1 changes: Y-count unknown */
        const int64_t p = P[l], wp = p >> 6, zi = zword(wp), xi = xword(wp);
        const uint64_t bp = (uint64_t)1 << (p & 63);
        if (xc[xi] & bp) {
            const int r = collapse_col(xc, b->sgn + q, tx, b, l, 0, 1);
            ok &= r >= 0;
            if (r > 0)
                b->yc[q] = ULT_YC_UNKNOWN;
        } else {                       /* Dx_p := Dz_p (no x here), Dz_p := Z_a (no x) */
            xc[zi] &= ~bp;
        }
        const int xnew = q == A[l];
        if (zc[xi] & bp) {
            const int r = collapse_col(zc, b->sgn + n + q, tz, b, l, xnew, 1);
            ok &= r >= 0;
            if (r > 0)
                b->yc[n + q] = ULT_YC_UNKNOWN;
        } else {
            zc[zi] &= ~bp;
            if (xnew)
                zc[xi] |= bp;
        }
    }
    b->ver[q] = (int32_t)L;
    return ok;
}

/* Whole-batch inactive test (inside a flush): a half with no x bit on any pending pivot stays
 * inactive for the steps left (an inactive step never changes the x-plane), and in the
 * processed range xnew = [q = a_l] is 0 (q = a_l implies ver[q] >= l + 1), so the batch reduces
 * to clearing the z bits on the pivot wires of those steps.  The test reads only the word groups
 * holding pivots, the cache lines the steps would read anyway, not the whole column. */
static inline int batch_inactive(const uint64_t *ULT_RESTRICT col, const batch_t *b)
{
    const int32_t *ULT_RESTRICT lg = b->lg;
    const uint64_t *ULT_RESTRICT lm = b->lm;
    ult_vec acc = {0};
    for (int i = 0, nl = b->nl; i < nl; i++)
        acc |= ULT_LOAD(col + 8 * (int64_t)lg[i] + ULT_G) & ULT_LOAD(lm + 4 * i);
    return (acc[0] | acc[1] | acc[2] | acc[3]) == 0;
}

static inline void batch_clear(uint64_t *ULT_RESTRICT col, const batch_t *b)
{
    const int32_t *ULT_RESTRICT lg = b->lg;
    const uint64_t *ULT_RESTRICT lm = b->lm;
    const int always = b->Wh < 256;        /* big tables: lines without such a bit stay clean */
    for (int i = 0, nl = b->nl; i < nl; i++) {
        uint64_t *z = col + 8 * (int64_t)lg[i];
        const ult_vec v = ULT_LOAD(z), m = ULT_LOAD(lm + 4 * i), r = v & m;
        if (always || (r[0] | r[1] | r[2] | r[3]))
            ULT_STORE(z, v & ~m);
    }
}

/* One column in a flush: the steps of catch_up with three differences.  The batch test comes
 * first.  ver[q] is not written (all of ver is reset after the flush).  And the sign changes and
 * the Y-count marks are held back to one write per column half: the bytes of 64 columns share a
 * cache line, the threads work on neighbouring columns, and a write per collapse makes that line
 * travel between them (on the 120-thread node it cost more than the collapses themselves). */
static int flush_column(batch_t *b, int64_t q)
{
    const int64_t n = b->n, W = b->W, Wm = b->Wm, L = b->L, l0 = b->ver[q];
    uint64_t *ULT_RESTRICT xc = b->X + q * W, *ULT_RESTRICT zc = b->Z + q * W;
    uint64_t *tx = b->atau ? b->atau + q * Wm : NULL, *tz = b->atau ? b->atau + (n + q) * Wm : NULL;
    const int64_t *ULT_RESTRICT P = b->p, *ULT_RESTRICT A = b->a;
    int ok = 1, xdone = 0, zdone = 0, ax = 0, az = 0;
    uint8_t dx = 0, dz = 0;
    if (b->fast && L - l0 >= 4) {
        if (batch_inactive(xc, b)) {
            if (l0 == 0)
                batch_clear(xc, b);
            else               /* a step already applied may have set its own bit: only the steps left */
                for (int64_t l = l0; l < L; l++)
                    xc[zword(P[l] >> 6)] &= ~((uint64_t)1 << (P[l] & 63));
            xdone = 1;
        }
        if (batch_inactive(zc, b)) {
            if (l0 == 0)
                batch_clear(zc, b);
            else
                for (int64_t l = l0; l < L; l++)
                    zc[zword(P[l] >> 6)] &= ~((uint64_t)1 << (P[l] & 63));
            zdone = 1;
        }
        if (xdone && zdone)
            return 1;
    }
    for (int64_t l = l0; l < L; l++) {
        const int64_t p = P[l], wp = p >> 6, zi = zword(wp), xi = xword(wp);
        const uint64_t bp = (uint64_t)1 << (p & 63);
        if (!xdone) {
            if (xc[xi] & bp) {
                const int r = collapse_col(xc, &dx, tx, b, l, 0, 1);
                ok &= r >= 0;
                ax |= r > 0;
            } else {
                xc[zi] &= ~bp;
            }
        }
        if (!zdone) {
            const int xnew = q == A[l];
            if (zc[xi] & bp) {
                const int r = collapse_col(zc, &dz, tz, b, l, xnew, 1);
                ok &= r >= 0;
                az |= r > 0;
            } else {
                zc[zi] &= ~bp;
                if (xnew)
                    zc[xi] |= bp;
            }
        }
    }
    if (dx)
        b->sgn[q] ^= dx;
    if (dz)
        b->sgn[n + q] ^= dz;
    if (ax && b->yc[q] != ULT_YC_UNKNOWN)
        b->yc[q] = ULT_YC_UNKNOWN;
    if (az && b->yc[n + q] != ULT_YC_UNKNOWN)
        b->yc[n + q] = ULT_YC_UNKNOWN;
    return ok;
}

/* Before a flush: the pending pivots by word group, ascending. */
static void build_batch_groups(batch_t *b)
{
    int nl = 0;
    for (int64_t l = 0; l < b->L; l++) {
        const int64_t w = b->p[l] >> 6;
        const int32_t g = (int32_t)(w >> 2);
        int i = nl;
        while (i > 0 && b->lg[i - 1] > g)
            i--;
        if (i == 0 || b->lg[i - 1] != g) {
            memmove(b->lg + i + 1, b->lg + i, (size_t)(nl - i) * sizeof(int32_t));
            memmove(b->lm + 4 * (i + 1), b->lm + 4 * i, (size_t)(nl - i) * 4 * sizeof(uint64_t));
            b->lg[i] = g;
            memset(b->lm + 4 * i, 0, 4 * sizeof(uint64_t));
            nl++;
            i++;
        }
        b->lm[4 * (i - 1) + (w & 3)] |= (uint64_t)1 << (b->p[l] & 63);
    }
    b->nl = nl;
}

static void flush_unit(void *vctx, int64_t u, int tid)
{
    batch_t *b = (batch_t *)vctx;
    const int64_t q0 = u * b->QB, q1 = min64(b->n, q0 + b->QB);
    int ok = 1;
    (void)tid;
    for (int64_t q = q0; q < q1; q++)
        if (b->ver[q] < b->L)
            ok &= flush_column(b, q);
    if (!ok)
        b->ver[b->n] = 1;              /* error flag (set only, never cleared by a unit) */
}

/* Apply the pending collapses to every column (threads take whole columns). */
static int flush(batch_t *b)
{
    if (b->L == 0)
        return ULT_OK;
    const int64_t work = b->n * b->L * b->Wh;      /* an upper bound: columns without x_p cost O(1) */
    const int T = (int)min64(ult_threads, threads_for(work));
    const int parallel = work >= ULT_PARALLEL_WORK && T > 1;
    b->QB = parallel ? (b->n + 32 * T - 1) / (32 * T) : b->n;   /* fine units: the active columns cluster */
    if (b->QB < ULT_FLUSH_MIN_COLUMNS)
        b->QB = ULT_FLUSH_MIN_COLUMNS;
    b->ver[b->n] = 0;
    b->fast = b->L >= 4;
    if (b->fast)
        build_batch_groups(b);
    parallel_units_capped(flush_unit, b, (b->n + b->QB - 1) / b->QB, parallel, T);
    b->fast = 0;                   /* the list goes stale with the next pending collapse */
    b->L = 0;
    const int bad = b->ver[b->n];
    memset(b->ver, 0, (size_t)(b->n + 1) * sizeof(int32_t));
    return bad ? ULT_NOT_PROPER : ULT_OK;
}

/* Rules M1 / M2 for qubit a, outcome number j.  A random outcome (M2) is the
 * symbol number b->nsym (rec_sym[j]); symbols are numbered in order of creation,
 * so that the symbolic rows have one bit per random outcome, not per measurement. */
static int do_measure(batch_t *b, int64_t a, int64_t j, int concrete, int outcome,
                      int8_t *rec_random, int8_t *rec_value, int64_t *rec_pivot, int64_t *rec_qubit,
                      uint64_t *rec_parity, int64_t *rec_sym)
{
    const int64_t n = b->n, Wh = b->Wh, W = b->W, Wm = b->Wm;
    int64_t ip = -1, w;
    if (!catch_up(b, a))
        return ULT_NOT_PROPER;
    uint64_t *xc = b->X + a * W;   /* U^dag Z_a U */
    for (int64_t g = 0, ge = Wh >> 2; g < ge && ip < 0; g++) {   /* pivot: lowest stabilizer row with x on a */
        const ult_vec v = ULT_LOAD(xc + 8 * g + ULT_G);
        if (v[0] | v[1] | v[2] | v[3])
            for (int k = 0; k < 4; k++)
                if (v[k]) {
                    ip = (4 * g + k) * 64 + ctz64(v[k]);
                    break;
                }
    }
    rec_qubit[j] = a;
    if (ip < 0) {                  /* M1: U^dag Z_a U = (-1)^{sgn} Z-type, outcome = its scalar */
        rec_random[j] = 0;
        rec_value[j] = (int8_t)(b->sgn[a] & 1);
        rec_pivot[j] = -1;
        rec_sym[j] = -1;
        if (rec_parity)
            memcpy(rec_parity + j * Wm, b->atau + a * Wm, (size_t)((b->nsym + 63) >> 6) * sizeof(uint64_t));
        return ULT_OK;
    }
    if (b->L == ULT_BATCH && flush(b) != ULT_OK)
        return ULT_NOT_PROPER;
    const int64_t l = b->L, wp = ip >> 6;
    const uint64_t bp = (uint64_t)1 << (ip & 63);
    uint64_t *Am = b->Am + l * Wh, *Bm = b->Bm + l * Wh;
    int ma = 0;
    for (w = 0; w < Wh; w++) {     /* A: x bits of U^dag Z_a U ; B: its z bits */
        Am[w] = xc[xword(w)];
        Bm[w] = xc[zword(w)];
    }
    const int inB = (Bm[wp] & bp) != 0;
    Am[wp] &= ~bp;
    Bm[wp] &= ~bp;
    for (w = 0; w < Wh; w++)
        ma += popcount64(Am[w] & Bm[w]);
    b->p[l] = ip;
    b->a[l] = a;
    b->nzc[l] = -1;
    if ((Wh >> 2) >= ULT_SPARSE_MIN_GROUPS) {
        const int64_t ge = Wh >> 2;
        int32_t *g = b->nzg + l * ge;
        int32_t c = 0;
        for (int64_t gi = 0; gi < ge; gi++)
            if (Am[4 * gi] | Am[4 * gi + 1] | Am[4 * gi + 2] | Am[4 * gi + 3] | Bm[4 * gi] | Bm[4 * gi + 1] | Bm[4 * gi + 2] | Bm[4 * gi + 3])
                g[c++] = (int32_t)gi;
        if (2 * (int64_t)c <= ge)
            b->nzc[l] = c;
    }
    b->yflag[l] = (uint8_t)(inB ^ (ma & 1));
    b->fnum[l] = 0;
    uint64_t *ta = NULL;
    const int64_t s = b->nsym;     /* the new symbol */
    if (b->atau) {                 /* f = s_j + scalar of U^dag Z_a U (symbolic part) */
        if (s >= 64 * Wm)
            return ULT_NO_SYMBOLS;
        const int64_t Wa = (s + 64) >> 6;     /* words in use once s exists */
        uint64_t *f = b->fvec + l * Wm;       /* words >= Wa are still zero (widths only grow) */
        ta = b->atau + a * Wm;
        memcpy(f, ta, (size_t)Wa * sizeof(uint64_t));
        f[s >> 6] ^= (uint64_t)1 << (s & 63);
    }
    b->nsym = s + 1;
    b->L = l + 1;
    /* column a first, X_p^f left out: it must come out as Z_p, and f is then chosen
     * so that its scalar becomes s_j, i.e. Dz_p = (-1)^{s_j} Z_a */
    if (collapse_col(xc, b->sgn + a, ta, b, l, 0, 0) != 1)
        return ULT_NOT_PROPER;
    for (w = 0; w < Wh; w++)
        if (xc[xword(w)] != 0 || xc[zword(w)] != (w == wp ? bp : 0))
            return ULT_NOT_PROPER;
    b->fnum[l] = (uint8_t)((concrete ? outcome : 0) ^ (b->sgn[a] & 1));
    b->sgn[a] ^= b->fnum[l];
    b->yc[a] = 0;                  /* the column is Z_p now */
    if (ta)
        xor_words(ta, b->fvec + l * Wm, 0, (b->nsym + 63) >> 6);
    const int r = collapse_col(b->Z + a * W, b->sgn + n + a, b->atau ? b->atau + (n + a) * Wm : NULL, b, l, 1, 1);
    if (r < 0)
        return ULT_NOT_PROPER;
    if (r > 0)
        b->yc[n + a] = ULT_YC_UNKNOWN;
    b->ver[a] = (int32_t)b->L;
    rec_random[j] = 1;
    rec_value[j] = (int8_t)(concrete ? outcome : 0);
    rec_pivot[j] = ip;
    rec_sym[j] = s;
    if (rec_parity)
        memset(rec_parity + j * Wm, 0, (size_t)((b->nsym + 63) >> 6) * sizeof(uint64_t));
    return ULT_OK;
}

/* Rule M3: Pauli Q (qubits qs, codes) applied when outcome k is 1,
 * s_k = cval xor (symbols sym). */
static int do_correct(batch_t *b, const int32_t *qs, const uint8_t *codes, int64_t len,
                      int cval, const uint64_t *sym)
{
    const int64_t n = b->n, Wm = b->Wm, Wa = (b->nsym + 63) >> 6;
    for (int64_t i = 0; i < len; i++) {
        const int64_t q = qs[i];
        if (!catch_up(b, q))
            return ULT_NOT_PROPER;
        if (codes[i] & 1) {        /* X or Y on q: anticommutes with Z_q */
            b->sgn[q] ^= (uint8_t)cval;
            if (sym)
                xor_words(b->atau + q * Wm, sym, 0, Wa);
        }
        if (codes[i] & 2) {        /* Z or Y on q: anticommutes with X_q */
            b->sgn[n + q] ^= (uint8_t)cval;
            if (sym)
                xor_words(b->atau + (n + q) * Wm, sym, 0, Wa);
        }
    }
    return ULT_OK;
}

/* Phase of one product from its accumulators, with the recounts applied:
 * P, Q the operand columns, D the destination (P or Q), need the recount bits. */
static inline int phase_from(const prod_acc *A, const rec_acc *R, int need, uint8_t *yc,
                             int64_t P, int64_t Q, int64_t D)
{
    const int YR = vec_count_mod4(A->r0, A->r1), par = vec_parity(A->pp);
    if (need & 1)
        yc[P] = (uint8_t)vec_count_mod4(R->p0, R->p1);
    if (need & 2)
        yc[Q] = (uint8_t)vec_count_mod4(R->q0, R->q1);
    const int k = (yc[P] + yc[Q] + 4 - YR + 2 * par) & 3;
    yc[D] = (uint8_t)YR;
    return k;
}

/* Direct path: the rolling prefetch window ahead of gate i (see ULT_DPF_LINES);
 * the gates up to lim exist and are the ones run next. */
static inline void prefetch_direct(const batch_t *b, const int32_t *ops, int64_t i, int64_t lim)
{
    const int64_t W = b->W, seg = ULT_DPF_LINES * ULT_PF_WORDS;
    int64_t d = ULT_DPF_AHEAD;
    for (int64_t v0 = 0; v0 < W && d >= 1 && i + d < lim; v0 += seg, d--) {
        const int32_t *o2 = ops + 3 * (i + d);
        const int64_t len = min64(W, v0 + seg) - v0;
        if (o2[0] >= OP_X && o2[0] <= OP_Z)
            continue;
        prefetch_words(b->X + o2[1] * W + v0, len);
        prefetch_words(b->Z + o2[1] * W + v0, len);
        if (o2[2] >= 0) {
            prefetch_words(b->X + o2[2] * W + v0, len);
            prefetch_words(b->Z + o2[2] * W + v0, len);
        }
    }
}

/* Rule G gate by gate, whole columns at a time: for small tables and single
 * threads, where the blocks, accumulators and parallel regions of the general
 * pass cost more than the gates themselves.  Gates up to lim (>= i1) may be
 * prefetched: they are the ones run next, on either path. */
static int run_gates_direct(batch_t *b, const int32_t *ops, int64_t i0, int64_t i1, int64_t lim, int64_t *bad)
{
    const int64_t n = b->n, Wh = b->Wh, W = b->W, Wm = b->Wm;
    const int pf = 32 * Wh * n > ULT_DIRECT_PF_BYTES;   /* the table is beyond the cache */
    uint8_t *sgn = b->sgn, *yc = b->yc;
    /* Before the first symbol exists every symbolic row is zero (only a measurement sets
     * a bit, and the gates xor and swap whole rows), so the row updates can wait. */
    uint64_t *T = b->nsym > 0 ? b->atau : NULL;
    const int64_t Wt = T ? (b->nsym + 63) >> 6 : 0;   /* words of the symbolic rows in use: the rest is zero */
    for (int64_t i = i0; i < i1; i++) {
        const int32_t *o = ops + 3 * i;
        const int64_t a = o[1], c = o[2];
        uint64_t *xa = b->X + a * W, *za = b->Z + a * W;
        uint64_t *xb = b->X + c * W, *zb = b->Z + c * W;
        if (pf)
            prefetch_direct(b, ops, i, lim);
        if (b->L && o[0] != OP_X && o[0] != OP_Y && o[0] != OP_Z) {
            /* pending collapses (a short segment, see run_gates): this gate's columns first;
             * Pauli gates only flip signs, which commutes with the pending collapses */
            if (b->ver[a] < b->L && !catch_up(b, a)) { *bad = i; return ULT_NOT_PROPER; }
            if (c >= 0 && b->ver[c] < b->L && !catch_up(b, c)) { *bad = i; return ULT_NOT_PROPER; }
        }
        prod_acc A[2] = {{{0}, {0}, {0}}, {{0}, {0}, {0}}};
        rec_acc R[2] = {{{0}, {0}, {0}, {0}}, {{0}, {0}, {0}, {0}}};
        int nd1, nd2, k1, k2;
        uint8_t t;
#define ULT_UNK(q) (yc[q] == ULT_YC_UNKNOWN)
        switch (o[0]) {
        case OP_H:
            g_swap(xa, za, W);
            t = sgn[a]; sgn[a] = sgn[n + a]; sgn[n + a] = t;
            t = yc[a]; yc[a] = yc[n + a]; yc[n + a] = t;
            if (T)
                swap_words(T + a * Wm, T + (n + a) * Wm, 0, Wt);
            break;
        case OP_S:
        case OP_SDG:
            nd1 = (ULT_UNK(n + a) ? 1 : 0) | (ULT_UNK(a) ? 2 : 0);
            if (nd1)
                mul_block(za, xa, 1, nd1, 0, Wh, A, R);
            else
                mul1_p(za, xa, Wh, A);
            k1 = phase_from(A, R, nd1, yc, n + a, a, n + a);
            if (!(k1 & 1)) { *bad = i; return ULT_NOT_PROPER; }
            sgn[n + a] ^= sgn[a] ^ (uint8_t)(k1 == (o[0] == OP_S ? 3 : 1));
            if (T)
                xor_words(T + (n + a) * Wm, T + a * Wm, 0, Wt);
            break;
        case OP_X: sgn[a] ^= 1; break;
        case OP_Y: sgn[a] ^= 1; sgn[n + a] ^= 1; break;
        case OP_Z: sgn[n + a] ^= 1; break;
        case OP_CX:
            nd1 = (ULT_UNK(a) ? 1 : 0) | (ULT_UNK(c) ? 2 : 0);
            nd2 = (ULT_UNK(n + a) ? 1 : 0) | (ULT_UNK(n + c) ? 2 : 0);
            if (nd1 | nd2) {
                mul_block(xa, xb, 0, nd1, 0, Wh, A, R);
                mul_block(za, zb, 1, nd2, 0, Wh, A + 1, R + 1);
            } else {
                cx_block(xa, xb, za, zb, Wh, A);
            }
            k1 = phase_from(A, R, nd1, yc, a, c, c);
            k2 = phase_from(A + 1, R + 1, nd2, yc, n + a, n + c, n + a);
            if ((k1 | k2) & 1) { *bad = i; return ULT_NOT_PROPER; }
            sgn[c] ^= sgn[a] ^ (uint8_t)(k1 == 2);
            sgn[n + a] ^= sgn[n + c] ^ (uint8_t)(k2 == 2);
            if (T) {
                xor_words(T + c * Wm, T + a * Wm, 0, Wt);
                xor_words(T + (n + a) * Wm, T + (n + c) * Wm, 0, Wt);
            }
            break;
        case OP_CZ:
            nd1 = (ULT_UNK(n + a) ? 1 : 0) | (ULT_UNK(c) ? 2 : 0);
            nd2 = (ULT_UNK(n + c) ? 1 : 0) | (ULT_UNK(a) ? 2 : 0);
            if (nd1 | nd2) {
                mul_block(za, xb, 1, nd1, 0, Wh, A, R);
                mul_block(zb, xa, 1, nd2, 0, Wh, A + 1, R + 1);
            } else {
                cz_block(za, xb, zb, xa, Wh, A);
            }
            k1 = phase_from(A, R, nd1, yc, n + a, c, n + a);
            k2 = phase_from(A + 1, R + 1, nd2, yc, n + c, a, n + c);
            if ((k1 | k2) & 1) { *bad = i; return ULT_NOT_PROPER; }
            sgn[n + a] ^= sgn[c] ^ (uint8_t)(k1 == 2);
            sgn[n + c] ^= sgn[a] ^ (uint8_t)(k2 == 2);
            if (T) {
                xor_words(T + (n + a) * Wm, T + c * Wm, 0, Wt);
                xor_words(T + (n + c) * Wm, T + a * Wm, 0, Wt);
            }
            break;
        case OP_SWAP:
            g_swap(xa, xb, W);
            g_swap(za, zb, W);
            t = sgn[a]; sgn[a] = sgn[c]; sgn[c] = t;
            t = sgn[n + a]; sgn[n + a] = sgn[n + c]; sgn[n + c] = t;
            t = yc[a]; yc[a] = yc[c]; yc[c] = t;
            t = yc[n + a]; yc[n + a] = yc[n + c]; yc[n + c] = t;
            if (T) {
                swap_words(T + a * Wm, T + c * Wm, 0, Wt);
                swap_words(T + (n + a) * Wm, T + (n + c) * Wm, 0, Wt);
            }
            break;
        default:
            *bad = i;
            return ULT_BAD_OPCODE;
        }
#undef ULT_UNK
    }
    return ULT_OK;
}

/* ---------------------------------------------------------------------------
 * Scratch of ult_run_adj.  One set of blocks is kept across calls (adj_cache):
 * a call that finds it free takes it, grows the blocks it needs and leaves them
 * allocated, so that a call costs no malloc/free (the gate accumulators alone
 * are T x 1.5 MB, mapped and unmapped on every call before).  The blocks carry
 * no information between calls: fvec and ver, which the batch code requires
 * zero, are re-zeroed on entry (their used part); every other block is written
 * before it is read.  The gate-pass blocks (ph, need, ridx, acc, racc) are only
 * taken by the first blocked pass of a call, so that a run on the direct path
 * never allocates them.  The cache grows to the largest sizes seen and is never
 * freed (the OS reclaims it at exit).  A call that finds the cache busy -- the
 * kernels called through ctypes run without the GIL, so two threads may be in
 * ult_run_adj at once -- uses blocks of its own, freed at the end, as before.
 * ------------------------------------------------------------------------- */
enum { SC_P, SC_YFLAG, SC_AM, SC_FVEC, SC_VER, SC_UNIT, SC_LIST,  /* every call */
       SC_PH, SC_NEED, SC_RIDX, SC_ACC, SC_RACC,            /* the blocked gate pass */
       SC_NBLOCKS };

typedef struct {
    void *ptr;
    size_t cap;                    /* bytes allocated */
} scratch_block;

typedef struct { scratch_block b[SC_NBLOCKS]; } adj_scratch;

static adj_scratch adj_cache;                   /* the shared set (all zero: nothing allocated yet) */
static int adj_cache_busy = 0;                  /* atomic: a call owns adj_cache */

/* Block `which` with room for `bytes`: grown (freed and reallocated, the contents
 * never carry over) when too small.  NULL when the allocation failed. */
static void *scratch_take(adj_scratch *s, int which, size_t bytes)
{
    scratch_block *b = s->b + which;
    if (!b->ptr || b->cap < bytes) {
        free(b->ptr);
        b->ptr = malloc(bytes);
        b->cap = b->ptr ? bytes : 0;
    }
    return b->ptr;
}

static void scratch_free(adj_scratch *s)
{
    for (int i = 0; i < SC_NBLOCKS; i++) {
        free(s->b[i].ptr);
        s->b[i].ptr = NULL;
        s->b[i].cap = 0;
    }
}

/* One chunk of the blocked pass: plan the recounts, rule G block by block on TG
 * threads, the reduction of the partial counts, then the scalars (and the
 * symbolic rows once symbols exist).  known[] (column has a Y-count) is read
 * from yc once per run_gates call (*known_valid): a column becomes unknown only
 * in a collapse, i.e. before the flush at the start of the call, and
 * plan_recounts keeps the flags exact from chunk to chunk; a chunk run on the
 * direct path updates yc without the flags, so the caller clears *known_valid
 * after it. */
/* Buffers of the blocked pass, taken once per run_gates call from the persistent scratch. */
typedef struct {
    uint8_t *ph, *need, *known, *started;
    int32_t *ridx;
    prod_acc *acc;
} gate_bufs;

static int run_gates_blocked(batch_t *b, const int32_t *ops, int64_t s, int64_t e, adj_scratch *sc,
                             const gate_bufs *gs, int *known_valid, int64_t *bad)
{
    const int T = ult_threads;
    const int64_t G = e - s;
    if (!*known_valid) {
        for (int64_t q = 0; q < 2 * b->n; q++)
            gs->known[q] = b->yc[q] != ULT_YC_UNKNOWN;
        *known_valid = 1;
    }
    const int64_t R = plan_recounts(gs->known, b->n, ops, s, e, gs->need, gs->ridx);
    rec_acc *racc = (rec_acc *)scratch_take(sc, SC_RACC, (size_t)(T * 2 * R + 1) * sizeof(rec_acc));
    if (!racc) {                           /* recount records: usually few */
        *bad = s;
        return ULT_NO_MEMORY;
    }
    memset(gs->started, 0, (size_t)T);
    /* mid-sized tables: the per-gate reduction grows with the threads, so few of them;
     * tables beyond the last cache level (256 MB) stream from memory and all threads help */
    int TG = 32 * b->Wh * b->n >= ((int64_t)256 << 20) ? ult_active : (int)min64(ult_active, ULT_GATE_THREADS);
    TG = (int)min64(TG, threads_for(2 * G * b->W));
    if (gate_pass_thread_cap() > 0)
        TG = (int)min64(TG, gate_pass_thread_cap());
    aseg_ctx c = { b->X, b->Z, b->Wh, b->W, aseg_block_words(b->Wh, b->n, TG), ops, s, e, R,
                   gs->need, gs->ridx, gs->acc, racc, gs->started, gs->ph };
    parallel_units_capped(aseg_unit, &c, (b->Wh + c.BW - 1) / c.BW, G * b->W >= ULT_PARALLEL_WORK, TG);
    parallel_units_capped(reduce_unit, &c, (G + 63) / 64, G >= 256, TG);
    const int rc = aseg_scalars(b->sgn, b->yc, b->n, ops, s, e, gs->ph, gs->need, bad);
    if (rc != ULT_OK)
        return rc;
    if (b->atau && b->nsym > 0) {    /* symbolic parts: only the words holding symbols so far */
        const int64_t Wa = (b->nsym + 63) >> 6;
        atau_ctx tc = { b->atau, b->n, b->Wm, Wa, Wa, ops, s, e };
        const int TT = (int)min64(T, threads_for(2 * G * Wa));
        const int parallel = G * Wa >= ULT_PARALLEL_WORK && TT > 1;
        if (parallel)
            tc.VB = (Wa + 2 * TT - 1) / (2 * TT);
        if (tc.VB < 1)
            tc.VB = 1;
        parallel_units_capped(atau_unit, &tc, (Wa + tc.VB - 1) / tc.VB, parallel, TT);
    }
    return ULT_OK;
}

/* Rule G for the gates ops[i0..i1) on a configuration (pending collapses first). */
static int run_gates(batch_t *b, const int32_t *ops, int64_t i0, int64_t i1, adj_scratch *sc, int64_t *bad)
{
    const int T = ult_threads;
    const int64_t table_bytes = 32 * b->Wh * b->n;
    if (i1 <= i0)
        return ULT_OK;
    /* Pending collapses.  A short segment (a few gates between measurements, as in random
     * circuits with interspersed measurements) leaves them pending and lets the direct path
     * catch up only the columns its gates touch; a long one touches most columns anyway and
     * is flushed first with every thread (serial catch-ups would cost more than the flush). */
    const int lazy = b->L > 0 && (i1 - i0) <= b->n / 8;
    if (!lazy && flush(b) != ULT_OK) {
        *bad = i0;
        return ULT_NOT_PROPER;
    }
    {
        /* Tables up to 32 MB take the direct path: below that size the blocked pass gains
         * nothing from threads on the machines measured (the memory system, not the cores,
         * sets the pace), and above it the blocks are what keeps the columns in cache.
         * ULTSIM_DIRECT_MB overrides the limit (0: never direct with several threads). */
        const char *env = getenv("ULTSIM_DIRECT_MB");
        const int64_t direct_bytes = (env ? (int64_t)atoi(env) : 32) << 20;
        if (ult_active == 1 || table_bytes <= direct_bytes)
            return run_gates_direct(b, ops, i0, i1, i1, bad);
        if (lazy && flush(b) != ULT_OK) {      /* the blocked pass needs every column up to date */
            *bad = i0;
            return ULT_NOT_PROPER;
        }
        /* Between the direct limit and 256 MB the better path depends on the machine's
         * caches: each is timed on a chunk and the faster one runs (ULTSIM_DIRECT_MB=0
         * keeps the blocked pass, as the tests require). */
        if (b->gate_mode == 0 && (direct_bytes == 0 || table_bytes >= ((int64_t)256 << 20))) {
            b->gate_mode = 1;              /* chosen without a probe: the checks start after a full period */
            b->probe_count = 0;
            b->probe_next = ULT_PROBE_CHUNKS;
            b->t_best = 0.0;
        }
    }
    /* the blocked pass: its scratch (see adj_scratch), taken on the first blocked chunk of the call */
    uint8_t *ph = (uint8_t *)scratch_take(sc, SC_PH, 8 * ULT_GCHUNK);
    uint8_t *need = (uint8_t *)scratch_take(sc, SC_NEED, ULT_GCHUNK + 2 * (size_t)b->n + ULT_MAX_THREADS + 2);
    int32_t *ridx = (int32_t *)scratch_take(sc, SC_RIDX, ULT_GCHUNK * sizeof(int32_t));
    prod_acc *acc = (prod_acc *)scratch_take(sc, SC_ACC, (size_t)(T * 2 * ULT_GCHUNK + 1) * sizeof(prod_acc));
    if (!ph || !need || !ridx || !acc) {
        *bad = i0;
        return ULT_NO_MEMORY;
    }
    uint8_t *known = need + ULT_GCHUNK, *started = known + 2 * b->n;
    const gate_bufs gb = { ph, need, known, started, ridx, acc };
    const int64_t GC = aseg_chunk(b->Wh, b->n);
    int known_valid = 0;
    for (int64_t s = i0; s < i1; s += GC) {
        const int64_t e = min64(i1, s + GC), G = e - s;
        /* The path of this chunk.  Undecided (gate_mode 0): the first blocked chunk only
         * wakes the workers (the first region after a millisecond of idle pays a condvar
         * wake of up to a millisecond, which must not be charged to the pass), the second
         * is timed, then one direct chunk, and the faster per-gate time decides.  Decided:
         * the chunks of the chosen path are timed and after ULT_PROBE_CHUNKS of them (then
         * twice as many, and so on) one chunk of the other path is timed against the best
         * chunk of the chosen path since the last check; the other path takes over when it
         * is faster by more than a tenth.  A blocked check after direct chunks is preceded
         * by an untimed blocked chunk, again to wake the workers.  A decision taken on one
         * chunk can be wrong (a cold pool, noise, a change of load) by far more than these
         * checks cost: at most one chunk of the slower path per period.
         * kind: 0 untimed, 1/2 blocked/direct probe, 3 chosen path, 4 check of the other. */
        int direct = b->gate_mode == 2, kind = 0;
        if (G < ULT_PROBE_GATES) {
            /* a short tail: the chosen path (the blocked pass while undecided), untimed */
        } else if (b->gate_mode == 0) {
            if (b->probe_step == 1)
                kind = 1;
            else if (b->probe_step >= 2)
                kind = 2, direct = 1;
            b->probe_step++;
        } else if (b->probe_count < b->probe_next) {
            kind = 3;
            b->probe_count++;
        } else if (direct && !b->probe_warm) {
            direct = 0;
            b->probe_warm = 1;
        } else {
            direct = !direct;
            kind = 4;
            b->probe_warm = 0;
        }
        const double t0 = kind ? now_seconds() : 0.0;
        int rc;
        if (direct) {
            rc = run_gates_direct(b, ops, s, e, i1, bad);
            known_valid = 0;
        } else {
            rc = run_gates_blocked(b, ops, s, e, sc, &gb, &known_valid, bad);
        }
        if (rc != ULT_OK)
            return rc;
        if (kind) {
            const double t = (now_seconds() - t0) / (double)G;
            if (kind == 1) {
                b->t_blocked = t;
            } else if (kind == 2) {
                b->t_direct = t;
                b->gate_mode = t < b->t_blocked ? 2 : 1;
                b->probe_count = 0;
                b->probe_next = ULT_PROBE_CHUNKS;
                b->t_best = 0.0;
            } else if (kind == 3) {
                if (b->t_best == 0.0 || t < b->t_best)
                    b->t_best = t;
            } else {
                if (10.0 * t < 9.0 * b->t_best) {
                    b->gate_mode = direct ? 2 : 1;
                    b->probe_next = ULT_PROBE_CHUNKS;
                } else if (b->probe_next < ((int64_t)1 << 20)) {
                    b->probe_next = b->probe_next < ULT_PROBE_CHUNKS ? ULT_PROBE_CHUNKS : 2 * b->probe_next;
                }
                b->probe_count = 0;
                b->t_best = 0.0;
            }
        }
    }
    return ULT_OK;
}

/* ---------------------------------------------------------------------------
 * Run a list of operations on a stabilizer configuration (Wh a multiple of 4).
 *   symbolic (atau != NULL): outcomes are symbols s_j (Prop. 3.15),
 *   concrete (atau == NULL, outcome_bits != NULL): M2 outcome j is
 *       outcome_bits[j - m_first], everything else follows.
 * Outcomes are numbered m_next, m_next+1, ...; a correction (OP_CPAULI, i, k)
 * applies Pauli i of (pauli_qubits, pauli_codes, pauli_offsets) conditioned on
 * outcome k + k_offset.  rec_* hold one entry per outcome (earlier outcomes must
 * already be filled in; rec_parity may be NULL in concrete mode).  Symbols are
 * numbered in order of creation: random outcome j is symbol rec_sym[j], bit
 * rec_sym[j] of the Wm-word symbolic rows; *nsym counts them (in and out) and the
 * caller provides Wm words per symbolic row: when a new symbol does not fit, the
 * run stops before that measurement with ULT_NO_SYMBOLS, the configuration
 * consistent and *err_index the measurement's index, so that the caller can widen
 * the rows and resume from there.  On error *err_index is the failing operation.
 * ------------------------------------------------------------------------- */
ULT_EXPORT int32_t ult_run_adj(uint64_t *X, uint64_t *Z, uint8_t *sgn, uint64_t *atau, uint8_t *yc,
                             int64_t n, int64_t Wh, int64_t Wm,
                             const int32_t *ops, int64_t nops,
                             const int32_t *pauli_qubits, const uint8_t *pauli_codes, const int64_t *pauli_offsets,
                             int64_t m_next, int64_t k_offset, const int8_t *outcome_bits,
                             int8_t *rec_random, int8_t *rec_value, int64_t *rec_pivot, int64_t *rec_qubit,
                             uint64_t *rec_parity, int64_t *rec_sym, int64_t *nsym, int64_t *err_index)
{
    const int symbolic = atau != NULL, concrete = !symbolic && outcome_bits != NULL;
    const int64_t m_first = m_next;
    batch_t b;
    adj_scratch own, *sc;
    int32_t rc = ULT_OK;
    int64_t seg = 0, bad = 0;
    if (Wh & 3)
        return ULT_BAD_OPCODE;
    /* the shared scratch when no other call holds it, else blocks of this call's own */
    const int cached = !__atomic_exchange_n(&adj_cache_busy, 1, __ATOMIC_ACQUIRE);
    if (cached) {
        sc = &adj_cache;
    } else {
        memset(&own, 0, sizeof own);
        sc = &own;
    }
    memset(&b, 0, sizeof b);
    b.X = X; b.Z = Z; b.sgn = sgn; b.yc = yc; b.atau = atau;
    b.n = n; b.Wh = Wh; b.W = 2 * Wh; b.Wm = Wm;
    b.nsym = *nsym;
    b.p = (int64_t *)scratch_take(sc, SC_P, 2 * ULT_BATCH * sizeof(int64_t));
    b.a = b.p ? b.p + ULT_BATCH : NULL;
    b.yflag = (uint8_t *)scratch_take(sc, SC_YFLAG, 2 * ULT_BATCH);
    b.fnum = b.yflag ? b.yflag + ULT_BATCH : NULL;
    b.Am = (uint64_t *)scratch_take(sc, SC_AM, (size_t)(2 * ULT_BATCH * Wh + 1) * sizeof(uint64_t));
    b.Bm = b.Am ? b.Am + ULT_BATCH * Wh : NULL;
    b.fvec = (uint64_t *)scratch_take(sc, SC_FVEC, (size_t)(ULT_BATCH * Wm + 1) * sizeof(uint64_t));
    b.ver = (int32_t *)scratch_take(sc, SC_VER, ((size_t)n + 1) * sizeof(int32_t));
    b.lm = (uint64_t *)scratch_take(sc, SC_LIST, ULT_BATCH * (4 * sizeof(uint64_t) + (2 + (size_t)(Wh >> 2)) * sizeof(int32_t)) + 64);
    b.lg = b.lm ? (int32_t *)(b.lm + 4 * ULT_BATCH) : NULL;
    b.nzc = b.lg ? b.lg + ULT_BATCH : NULL;
    b.nzg = b.nzc ? b.nzc + ULT_BATCH : NULL;
    /* unit: the symbolic part of a correction; every word read is written first (OP_CPAULI below) */
    uint64_t *unit = (uint64_t *)scratch_take(sc, SC_UNIT, ((size_t)Wm + 1) * sizeof(uint64_t));
    if (!b.p || !b.yflag || !b.Am || !b.fvec || !b.ver || !b.lm || !unit) {
        rc = ULT_NO_MEMORY;
        goto done;
    }
    /* fvec: zero beyond the words in use (do_measure); ver: no collapse applied yet (catch_up) */
    memset(b.fvec, 0, (size_t)(ULT_BATCH * Wm + 1) * sizeof(uint64_t));
    memset(b.ver, 0, ((size_t)n + 1) * sizeof(int32_t));
    for (int64_t i = 0; i < nops; i++) {
        const int32_t *o = ops + 3 * i;
        const int32_t op = o[0];
        if (op <= OP_SWAP)
            continue;
        rc = run_gates(&b, ops, seg, i, sc, &bad);
        seg = i + 1;
        if (rc != ULT_OK) {
            *err_index = bad;
            goto done;
        }
        if (!symbolic && !concrete) {
            rc = ULT_NOT_UNITARY;
        } else if (op == OP_MEASURE) {
            const int64_t j = m_next++;
            const int outcome = concrete ? (outcome_bits[j - m_first] & 1) : 0;
            rc = do_measure(&b, o[1], j, concrete, outcome, rec_random, rec_value, rec_pivot, rec_qubit,
                            symbolic ? rec_parity : NULL, rec_sym);
            if (rc == ULT_NO_SYMBOLS) {   /* no room for a new symbol: stop before this measurement, */
                rc = flush(&b);           /* everything earlier applied; the caller widens the rows */
                *err_index = i;
                if (rc == ULT_OK)
                    rc = ULT_NO_SYMBOLS;
                goto done;
            }
        } else if (op == OP_CPAULI) {
            const int64_t pi = o[1], k = o[2] + k_offset;
            const uint64_t *sym = NULL;
            int cval;
            if (concrete) {        /* outcome k is a number */
                cval = rec_value[k] & 1;
            } else if (rec_random[k]) {   /* s_k is a free symbol: number rec_sym[k] */
                const int64_t sk = rec_sym[k];
                memset(unit, 0, (size_t)((b.nsym + 63) >> 6) * sizeof(uint64_t));
                unit[sk >> 6] |= (uint64_t)1 << (sk & 63);
                sym = unit;
                cval = 0;
            } else {               /* s_k = value_k xor tau_k */
                sym = rec_parity + k * Wm;
                cval = rec_value[k] & 1;
            }
            rc = do_correct(&b, pauli_qubits + pauli_offsets[pi], pauli_codes + pauli_offsets[pi],
                            pauli_offsets[pi + 1] - pauli_offsets[pi], cval, sym);
        } else {
            rc = ULT_BAD_OPCODE;
        }
        if (rc != ULT_OK) {
            *err_index = i;
            goto done;
        }
    }
    rc = run_gates(&b, ops, seg, nops, sc, &bad);
    if (rc != ULT_OK) {
        *err_index = bad;
        goto done;
    }
    rc = flush(&b);
    if (rc != ULT_OK)
        *err_index = nops;
done:
    *nsym = b.nsym;
    if (cached)
        __atomic_store_n(&adj_cache_busy, 0, __ATOMIC_RELEASE);
    else
        scratch_free(sc);
    return rc;
}

/* The identity configuration: Dx_i = X_i (destabilizer half of column i of X),
 * Dz_i = Z_i (stabilizer half of column i of Z). */
typedef struct { uint64_t *X, *Z; int64_t n, W, QB; } init_ctx;

static void init_unit(void *vctx, int64_t u, int tid)
{
    const init_ctx *c = (const init_ctx *)vctx;
    (void)tid;
    for (int64_t q = u * c->QB, e = min64(c->n, q + c->QB); q < e; q++) {
        const int64_t w = q >> 6;
        c->X[q * c->W + zword(w)] = (uint64_t)1 << (q & 63);
        c->Z[q * c->W + xword(w)] = (uint64_t)1 << (q & 63);
    }
}

/* In huge pages these writes touch all of a big table, so all threads make them. */
ULT_EXPORT void ult_init(uint64_t *X, uint64_t *Z, int64_t n, int64_t Wh)
{
    init_ctx c = { X, Z, n, 2 * Wh, 1024 };
    parallel_units(init_unit, &c, (n + c.QB - 1) / c.QB, 8 * n * c.W >= ((int64_t)1 << 30));
}

/* ult_run_adj with every argument in one array, so that a call converts one
 * argument instead of 23 (the Python side keeps the array and rewrites the few
 * per-call entries):  p[0..12] = X, Z, sgn, atau, yc, rec_random, rec_value,
 * rec_pivot, rec_qubit, rec_parity, err_index, rec_sym, nsym (addresses);
 * p[13..15] = n, Wh, Wm; p[16..17] = ops, nops; p[18..20] = pauli qubits, codes,
 * offsets; p[21..22] = m_next, k_offset; p[23] = outcome_bits. */
ULT_EXPORT int32_t ult_run_adj_p(const int64_t *p)
{
#define ULT_P(i, T) ((T *)(intptr_t)p[i])
    return ult_run_adj(ULT_P(0, uint64_t), ULT_P(1, uint64_t), ULT_P(2, uint8_t), ULT_P(3, uint64_t), ULT_P(4, uint8_t),
                       p[13], p[14], p[15], ULT_P(16, const int32_t), p[17],
                       ULT_P(18, const int32_t), ULT_P(19, const uint8_t), ULT_P(20, const int64_t), p[21], p[22],
                       ULT_P(23, const int8_t),
                       ULT_P(5, int8_t), ULT_P(6, int8_t), ULT_P(7, int64_t), ULT_P(8, int64_t), ULT_P(9, uint64_t),
                       ULT_P(11, int64_t), ULT_P(12, int64_t), ULT_P(10, int64_t));
#undef ULT_P
}

/* ---------------------------------------------------------------------------
 * Shots from a symbolic record (Cor. 3.16).  parity: m rows of Wa words, bit k =
 * symbol k; sym[j] is the symbol of a random outcome j, -1 for a deterministic one;
 * value[j] its constant; rb: one row of Ws words per symbol, bit t of word w = the
 * symbol's value in shot 64 w + t.  out[s * m + j] = outcome j in shot s, s < S.
 * Each outcome XORs the few symbol rows of its parity row (sparse), bit-sliced
 * over the shots.  A unit is a block of ULT_SAMPLE_JB = 64 adjacent outcomes
 * (columns of out): per shot word, their 64 bit-sliced words form a 64 x 64 bit
 * matrix whose transpose is the 64 rows of out to write.  The transpose goes
 * through bytes: byte q of the 64 words holds shots 8q..8q+7 of every outcome
 * of the block, so shot 8q + r of the block is (byte >> r) & 1 over those 64
 * bytes, written as one contiguous 64-byte row of out (the baseline wrote one
 * byte per shot at stride m).  The bit-sliced rows are built ULT_SAMPLE_WB
 * words at a time so that a block stays in L1; a parity row is then re-scanned
 * once per word block, which costs no more than the XORs it drives because a
 * word block is at least Wa words (or all of them).
 * Units run in the order 0, 3, 6, .., then 1, 4, 7, .., then 2, 5, 8, ..: blocks
 * in work at the same time on different threads are three blocks (192 bytes)
 * apart in every row of out, so their rows never share a 128-byte cache line.
 * ------------------------------------------------------------------------- */
#define ULT_SAMPLE_JB 64                        /* outcomes per unit: one transposed block */
#define ULT_SAMPLE_WB 64                        /* least shot words per bit-sliced block (4096 shots) */

typedef struct {
    const uint64_t *parity, *rb;
    const uint8_t *value;
    const int64_t *sym;
    int64_t m, Wa, Ws, S, WB, nb, stride;      /* WB words per block, nb blocks, stride words per thread */
    uint8_t *out;
    uint64_t *scratch;             /* [T][stride]: 64 rows of WB words per thread, whole cache lines */
} sample_ctx;

/* The block of unit u (see the order above). */
static inline int64_t sample_block(int64_t u, int64_t nb)
{
    for (int r = 0; r < 3; r++) {
        const int64_t count = (nb - r + 2) / 3;   /* blocks r, r + 3, r + 6, .. below nb */
        if (u < count)
            return 3 * u + r;
        u -= count;
    }
    return 0;                                     /* not reached: u < nb */
}

/* Bit-sliced rows of outcomes j0 .. j0+nj-1 over the shot words w0 .. w0+nw-1:
 * acc[i * WB + w] = value[j0+i] xor the symbol rows of row j0+i, in word w0 + w. */
static void sample_rows(const sample_ctx *c, int64_t j0, int nj, int64_t w0, int64_t nw, uint64_t *acc)
{
    const int64_t Wa = c->Wa, Ws = c->Ws, WB = c->WB;
    for (int i = 0; i < nj; i++) {
        const int64_t j = j0 + i;
        uint64_t *a = acc + (int64_t)i * WB;
        const uint64_t fill = c->value[j] ? ~(uint64_t)0 : 0;
        for (int64_t w = 0; w < nw; w++)
            a[w] = fill;
        if (c->sym[j] >= 0) {
            const uint64_t *r = c->rb + c->sym[j] * Ws + w0;
            for (int64_t w = 0; w < nw; w++)
                a[w] ^= r[w];
        } else {
            const uint64_t *row = c->parity + j * Wa;
            for (int64_t v = 0; v < Wa; v++) {
                uint64_t word = row[v];
                while (word) {
                    const uint64_t *r = c->rb + (64 * v + ctz64(word)) * Ws + w0;
                    for (int64_t w = 0; w < nw; w++)
                        a[w] ^= r[w];
                    word &= word - 1;
                }
            }
        }
    }
}

/* Shots 64 w + t, t < nt, of the block's outcomes j0 .. j0+nj-1 from their
 * bit-sliced words M[i] = acc[i * WB] (acc points at word w of row 0). */
static void sample_write(const sample_ctx *c, int64_t j0, int nj, int64_t w, int nt, const uint64_t *acc)
{
    const int64_t WB = c->WB, m = c->m;
    uint8_t bq[8][ULT_SAMPLE_JB];              /* bq[q][i] = byte q of M[i]: shots 8q..8q+7 of outcome j0+i */
    for (int i = 0; i < nj; i++) {
        const uint64_t x = acc[(int64_t)i * WB];
        for (int q = 0; q < 8; q++)
            bq[q][i] = (uint8_t)(x >> (8 * q));
    }
    for (int t = 0; t < nt; t++) {
        const uint8_t *b = bq[t >> 3];
        const int r = t & 7;
        uint8_t *o = c->out + (64 * w + t) * m + j0;
        for (int i = 0; i < nj; i++)
            o[i] = (uint8_t)((b[i] >> r) & 1);
    }
}

static void sample_unit(void *vctx, int64_t u, int tid)
{
    const sample_ctx *c = (const sample_ctx *)vctx;
    const int64_t j0 = sample_block(u, c->nb) * ULT_SAMPLE_JB, WB = c->WB;
    const int nj = (int)min64(ULT_SAMPLE_JB, c->m - j0);
    uint64_t *acc = c->scratch + (int64_t)tid * c->stride;
    for (int64_t w0 = 0; w0 < c->Ws; w0 += WB) {
        const int64_t nw = min64(WB, c->Ws - w0);
        sample_rows(c, j0, nj, w0, nw, acc);
        for (int64_t w = 0; w < nw; w++)
            sample_write(c, j0, nj, w0 + w, (int)min64(64, c->S - 64 * (w0 + w)), acc + w);
    }
}

ULT_EXPORT int32_t ult_sample_bits(const uint64_t *parity, int64_t m, int64_t Wa, const uint64_t *rb, int64_t Ws,
                                 const uint8_t *value, const int64_t *sym, int64_t S, uint8_t *out)
{
    const int T = ult_threads;
    const int64_t WB = min64(Ws, Wa > ULT_SAMPLE_WB ? Wa : ULT_SAMPLE_WB);
    const int64_t stride = (ULT_SAMPLE_JB * WB + ULT_LINE_WORDS - 1) / ULT_LINE_WORDS * ULT_LINE_WORDS;
    uint64_t *raw = (uint64_t *)malloc((size_t)(T * stride + ULT_LINE_WORDS) * sizeof(uint64_t));
    if (!raw)
        return ULT_NO_MEMORY;
    /* line-aligned base, line-sized strides: no two threads share a line of the scratch */
    uint64_t *scratch = (uint64_t *)(((uintptr_t)raw + 8 * ULT_LINE_WORDS - 1) & ~(uintptr_t)(8 * ULT_LINE_WORDS - 1));
    sample_ctx c = { parity, rb, value, sym, m, Wa, Ws, S, WB, (m + ULT_SAMPLE_JB - 1) / ULT_SAMPLE_JB, stride,
                     out, scratch };
    parallel_units_capped(sample_unit, &c, c.nb, m * S >= 32 * ULT_PARALLEL_WORK, threads_for(m * S / 32));
    free(raw);
    return ULT_OK;
}

/* ---------------------------------------------------------------------------
 * Scalars of the rows Dx_i, Dz_i from the adjoint scalars.  Row r has bits
 * (x_q, z_q); writing its Pauli as prod_q sigma_q and applying U^dag . U wire by
 * wire gives  prod_q (U^dag X_q U)^{x_q} (U^dag Z_q U)^{z_q} i^{x_q z_q},  which
 * must equal +-X_i or +-Z_i (U^dag Dx_i U = X_i): the sign of that product is
 * the scalar of the row.  O(n^2 Wh) in all; meant for inspection and tests.
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint64_t *X, *Z;
    const uint8_t *sgn;
    const uint64_t *atau;
    int64_t n, Wh, W, Wm, RB;
    uint8_t *out_sign;
    uint64_t *out_tau;
    uint64_t *scratch;             /* [T][2 Wh] */
    int *bad;
} fwd_ctx;

static void fwd_unit(void *vctx, int64_t u, int tid)
{
    const fwd_ctx *c = (const fwd_ctx *)vctx;
    const int64_t n = c->n, Wh = c->Wh, W = c->W, Wm = c->Wm;
    const int64_t r0 = u * c->RB, r1 = min64(2 * n, r0 + c->RB);
    uint64_t *P = c->scratch + (int64_t)tid * 2 * Wh;
    for (int64_t r = r0; r < r1; r++) {
        const int64_t i = r < n ? r : r - n, wi = i >> 6;
        const int64_t idx = r < n ? zword(wi) : xword(wi);   /* word holding row r */
        const int bit = (int)(i & 63);
        uint64_t *tau = c->out_tau ? c->out_tau + r * Wm : NULL;
        int k = 0, s = 0;
        memset(P, 0, (size_t)2 * Wh * sizeof(uint64_t));
        if (tau)
            memset(tau, 0, (size_t)Wm * sizeof(uint64_t));
        for (int64_t q = 0; q < n; q++) {
            const int xq = (int)((c->X[q * W + idx] >> bit) & 1), zq = (int)((c->Z[q * W + idx] >> bit) & 1);
            if (xq) {              /* . U^dag X_q U */
                k += mul_full_into_p(P, c->Z + q * W, 0, Wh);
                s ^= c->sgn[n + q];
                if (tau)
                    xor_words(tau, c->atau + (n + q) * Wm, 0, Wm);
            }
            if (zq) {              /* . U^dag Z_q U */
                k += mul_full_into_p(P, c->X + q * W, 0, Wh);
                s ^= c->sgn[q];
                if (tau)
                    xor_words(tau, c->atau + q * Wm, 0, Wm);
            }
            k += xq & zq;          /* Y_q = i X_q Z_q */
        }
        k &= 3;
        int ok = !(k & 1);         /* the product must be +-X_i or +-Z_i */
        for (int64_t w = 0; w < Wh && ok; w++) {
            const uint64_t want = w == wi ? (uint64_t)1 << bit : 0;
            ok = r < n ? (P[xword(w)] == want && P[zword(w)] == 0) : (P[zword(w)] == want && P[xword(w)] == 0);
        }
        if (!ok)
            *c->bad = 1;
        c->out_sign[r] = (uint8_t)(s ^ (k == 2));
    }
}

ULT_EXPORT int32_t ult_forward_signs(const uint64_t *X, const uint64_t *Z, const uint8_t *sgn, const uint64_t *atau,
                                   int64_t n, int64_t Wh, int64_t Wm, uint8_t *out_sign, uint64_t *out_tau)
{
    const int T = ult_threads;
    int bad = 0;
    if (Wh & 3)
        return ULT_BAD_OPCODE;
    uint64_t *scratch = (uint64_t *)malloc((size_t)(T * 2 * Wh + 1) * sizeof(uint64_t));
    if (!scratch)
        return ULT_NO_MEMORY;
    fwd_ctx c = { X, Z, sgn, atau, n, Wh, 2 * Wh, atau ? Wm : 0, 0, out_sign, atau ? out_tau : NULL, scratch, &bad };
    const int parallel = (int64_t)n * n * Wh >= ULT_PARALLEL_WORK;
    const int TF = (int)min64(T, threads_for((int64_t)n * n * Wh / 32));
    c.RB = parallel ? (2 * n + 8 * TF - 1) / (8 * TF) : 2 * n;
    if (c.RB < 1)
        c.RB = 1;
    parallel_units_capped(fwd_unit, &c, (2 * n + c.RB - 1) / c.RB, parallel, TF);
    free(scratch);
    return bad ? ULT_NOT_PROPER : ULT_OK;
}

/* ---------------------------------------------------------------------------
 * Expectation value of a Pauli observable in the Heisenberg picture:
 *     <0^n| U^dag Q U |0^n>,   U^dag Q U = prod_q (U^dag X_q U)^{x_q} (U^dag Z_q U)^{z_q} i^{x_q z_q},
 * a product of adjoint columns (rule N1 for the phase).  It is 0 as soon as the
 * product has an X or Y box, otherwise the scalar of the product.
 * Q is given sparsely (qubits, codes); its own scalar is left to the caller.
 * out[0] = 1 if the product is Z-type (else 0), out[1] = phase exponent k of the
 * N1 phases (i^k), out[2] = parity of the signs; out_tau (Wm words, when atau is
 * given) = XOR of the symbolic parts.
 * ------------------------------------------------------------------------- */
ULT_EXPORT int32_t ult_expectation(const uint64_t *X, const uint64_t *Z, const uint8_t *sgn, const uint64_t *atau,
                                 int64_t n, int64_t Wh, int64_t Wm, const int32_t *qs, const uint8_t *codes,
                                 int64_t len, uint64_t *out_tau, int32_t *out)
{
    const int64_t W = 2 * Wh;
    uint64_t *P = (uint64_t *)calloc((size_t)W + 1, sizeof(uint64_t));
    int k = 0, sg = 0;
    if (!P)
        return ULT_NO_MEMORY;
    if (atau)
        memset(out_tau, 0, (size_t)Wm * sizeof(uint64_t));
    for (int64_t i = 0; i < len; i++) {
        const int64_t q = qs[i];
        const int c = codes[i];
        if (c & 1) {               /* X or Y: . U^dag X_q U */
            k += mul_full_into_p(P, Z + q * W, 0, Wh);
            sg ^= sgn[n + q];
            if (atau)
                xor_words(out_tau, atau + (n + q) * Wm, 0, Wm);
        }
        if (c & 2) {               /* Z or Y: . U^dag Z_q U */
            k += mul_full_into_p(P, X + q * W, 0, Wh);
            sg ^= sgn[q];
            if (atau)
                xor_words(out_tau, atau + q * Wm, 0, Wm);
        }
        if (c == 3)
            k += 1;                /* Y = i X Z */
    }
    int ztype = 1;
    for (int64_t w = 0; w < Wh && ztype; w++)
        ztype = P[xword(w)] == 0;
    out[0] = ztype;
    out[1] = k & 3;
    out[2] = sg & 1;
    free(P);
    return ULT_OK;
}
