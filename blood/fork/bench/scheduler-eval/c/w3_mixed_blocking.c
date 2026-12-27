// w3: compute mixed with a real blocking system call. One thread per task; every task
// alternates a short compute burst with a 200 us blocking sleep.
#include "common.h"

#define TASKS 256
#define ROUNDS 8
#define STEPS 8192
#define SLEEP_NS 200000

typedef struct {
    pthread_t thread;
    uint64_t id, out;
} job_t;

static void *job_main(void *arg) {
    job_t *j = arg;
    uint64_t x = j->id + 1;
    for (int r = 0; r < ROUNDS; r++) {
        x = spin(x, STEPS);
        sleep_ns(SLEEP_NS);
    }
    j->out = x;
    return NULL;
}

int w3_mixed_blocking(int threads) {
    span_t region = region_begin();
    job_t *jobs = calloc(TASKS, sizeof *jobs);
    for (uint64_t t = 0; t < TASKS; t++) {
        jobs[t].id = t;
        spawn(&jobs[t].thread, job_main, &jobs[t]);
    }
    uint64_t acc = 0;
    for (uint64_t t = 0; t < TASKS; t++) {
        pthread_join(jobs[t].thread, NULL);
        acc = fold(acc, jobs[t].out);
    }
    span_t took = region_end(region);
    printf("RESULT workload=w3 runtime=pthreads threads=%d tasks=%d blocked_ns=%" PRIu64 " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64
           " checksum=%" PRIu64 "\n",
           threads, TASKS, (uint64_t)TASKS * ROUNDS * SLEEP_NS, took.wall, took.cpu, acc);
    return 0;
}