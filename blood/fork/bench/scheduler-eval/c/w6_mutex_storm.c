// w6: 64 threads contend on one mutex around a tiny critical section. The guarded counter
// makes the digest independent of which thread wins each acquisition.
#include "common.h"

#define TASKS 64
#define ITERS 20000

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t n, acc;

static void *storm(void *arg) {
    (void)arg;
    for (int i = 0; i < ITERS; i++) {
        pthread_mutex_lock(&mu);
        n += 1;
        acc ^= mix(n);
        pthread_mutex_unlock(&mu);
    }
    return NULL;
}

int w6_mutex_storm(int threads) {
    pthread_t workers[TASKS];
    span_t region = region_begin();
    for (int t = 0; t < TASKS; t++) spawn(&workers[t], storm, NULL);
    for (int t = 0; t < TASKS; t++) pthread_join(workers[t], NULL);
    span_t took = region_end(region);
    printf("RESULT workload=w6 runtime=pthreads threads=%d tasks=%d ops=%" PRIu64 " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64
           " checksum=%" PRIu64 "\n",
           threads, TASKS, n, took.wall, took.cpu, mix(acc ^ n));
    return 0;
}