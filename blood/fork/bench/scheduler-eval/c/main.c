// scheduler-eval WORKLOAD THREADS [ARG]: runs one workload once and prints one RESULT line.
#include "common.h"

int main(int argc, char **argv) {
    const char *workload = argc > 1 ? argv[1] : "";
    int threads = argc > 2 ? atoi(argv[2]) : 0;
    const char *arg = argc > 3 ? argv[3] : "";
    if (threads <= 0) {
        fprintf(stderr, "usage: scheduler-eval w1..w16 THREADS [ARG]\n");
        return 2;
    }
    if (!strcmp(workload, "w1")) return w1_compute_scaling(threads, arg);
    if (!strcmp(workload, "w2")) return w2_fork_join_micro(threads);
    if (!strcmp(workload, "w3")) return w3_mixed_blocking(threads);
    if (!strcmp(workload, "w4")) return w4_channel_pingpong_mpmc(threads, arg);
    if (!strcmp(workload, "w5")) {
        int shards = *arg ? atoi(arg) : threads;
        if (shards <= 0) { fprintf(stderr, "scheduler-eval: w5 shards must be > 0\n"); return 2; }
        return w5_server_shards(threads, shards);
    }
    if (!strcmp(workload, "w6")) return w6_mutex_storm(threads);
    if (!strcmp(workload, "w7")) return w7_preemption_hog(threads);
    if (!strcmp(workload, "w8")) return w8_fork_flood(threads);
    if (!strcmp(workload, "w9")) { uint64_t n = *arg ? strtoull(arg, NULL, 10) : 64; return w9_dead_conn_pool(threads, n ? n : 64); }
    if (!strcmp(workload, "w10")) { uint64_t w = *arg ? strtoull(arg, NULL, 10) : 64; return w10_pids_cliff(threads, w ? w : 64); }
    if (!strcmp(workload, "w11")) { uint64_t r = *arg ? strtoull(arg, NULL, 10) : 16; return w11_cancelled_agents(threads, r ? r : 16); }
    if (!strcmp(workload, "w12")) { uint64_t n = *arg ? strtoull(arg, NULL, 10) : 8192; return w12_fork_caller_runs(threads, n ? n : 8192, 8); }
    if (!strcmp(workload, "w13")) return w13_locked_shards(threads, strcmp(arg, "nolock") != 0, 8);
    if (!strcmp(workload, "w14")) return w14_wakequake(threads, 16);
    if (!strcmp(workload, "w15")) return w15_join_order(threads, arg, 32);
    if (!strcmp(workload, "w16")) return w16_drain_poison(threads, strcmp(arg, "control") != 0);
    return 2;
}
