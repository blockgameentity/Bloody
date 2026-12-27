// Shared kernel for the C rivals: the mixing step, clocks, percentile, a bounded MPMC
// channel (mutex + two condvars) and a work-stealing fork-join pool (per-worker deques).
#ifndef SCHED_EVAL_COMMON_H
#define SCHED_EVAL_COMMON_H

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// splitmix64 finalizer: every workload's unit of CPU work and of checksum folding.
static inline uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// `steps` sequentially dependent mixing steps: no closed form, no vector form.
static inline uint64_t spin(uint64_t seed, uint64_t steps) {
    uint64_t x = seed;
    for (uint64_t i = 0; i < steps; i++) x = mix(x ^ i);
    return x;
}

static inline uint64_t fold(uint64_t acc, uint64_t v) { return mix(acc ^ v); }

// Prints `what` with the current errno and exits 4.
_Noreturn void die(const char *what);

static inline uint64_t clock_ns(clockid_t clock) {
    struct timespec ts;
    if (clock_gettime(clock, &ts) != 0) die("clock_gettime");
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint64_t now_ns(void) { return clock_ns(CLOCK_MONOTONIC); }

// CPU time every thread of this process has used so far, user and system.
static inline uint64_t cpu_ns(void) { return clock_ns(CLOCK_PROCESS_CPUTIME_ID); }

// A measured region: where it began, then how long it took, in monotonic and process CPU time.
typedef struct { uint64_t wall, cpu; } span_t;

static inline span_t region_begin(void) {
    span_t at;
    at.cpu = cpu_ns();
    at.wall = now_ns();
    return at;
}

static inline span_t region_end(span_t begin) {
    span_t took;
    took.wall = now_ns() - begin.wall;
    took.cpu = cpu_ns() - begin.cpu;
    return took;
}

// Sleeps the whole interval: an interrupted nanosleep resumes with the time that was left.
static inline void sleep_ns(uint64_t ns) {
    struct timespec ts = {(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)};
    while (nanosleep(&ts, &ts) != 0) {
        if (errno != EINTR) die("nanosleep");
    }
}

// pthread_create that exits with a message instead of running on with a missing thread.
void spawn(pthread_t *thread, void *(*fn)(void *), void *arg);

void sort_u64(uint64_t *v, size_t n);
// Nearest-rank percentile of an ascending array.
static inline uint64_t pct(const uint64_t *sorted, size_t n, uint64_t p) { return sorted[(n * p + 99) / 100 - 1]; }

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t not_empty, not_full;
    char *buf;
    size_t item, cap, head, len, recv_waiting, send_waiting;
    int closed;
} chan_t;

// A bounded channel of `cap` items, each `item` bytes.
void chan_init(chan_t *c, size_t cap, size_t item);
void chan_send(chan_t *c, const void *m);
// 1 with an item in `*out`, 0 once the channel is closed and drained.
int chan_recv(chan_t *c, void *out);
void chan_close(chan_t *c);

// Intrusive task: embed it first in a struct that carries the arguments and the result.
typedef struct task {
    void (*fn)(struct task *);
    _Atomic int done;
} task_t;

// The caller becomes worker 0 and `threads - 1` workers are spawned.
void pool_start(int threads);
void pool_stop(void);
void pool_fork(task_t *t, void (*fn)(task_t *));
// Runs queued and stolen tasks until `t` is done.
void pool_join(task_t *t);

int w1_compute_scaling(int threads, const char *shape);
int w2_fork_join_micro(int threads);
int w3_mixed_blocking(int threads);
int w4_channel_pingpong_mpmc(int threads, const char *mode);
int w5_server_shards(int threads, int shards);
int w6_mutex_storm(int threads);
int w7_preemption_hog(int threads);
int w8_fork_flood(int threads);
int w9_dead_conn_pool(int threads, uint64_t n);
int w10_pids_cliff(int threads, uint64_t waves);
int w11_cancelled_agents(int threads, uint64_t rounds);
int w12_fork_caller_runs(int threads, uint64_t n, uint64_t waves);
int w13_locked_shards(int threads, int use_lock, uint64_t rounds);
int w14_wakequake(int threads, uint64_t waves);
int w15_join_order(int threads, const char *order, uint64_t waves);
int w16_drain_poison(int threads, int do_drain);

#endif