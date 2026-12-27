// w8: fork flood. Two bursts of 50,000 tiny pool tasks, forked and joined in index order,
// with 200 ms of idle between them so the second burst meets a parked pool.
#include "common.h"

#define TASKS 50000
#define STEPS 32
#define IDLE_NS 200000000ull

typedef struct {
    task_t task;
    uint64_t seed, out;
} item_t;

static void item_run(task_t *t) {
    item_t *it = (item_t *)t;
    it->out = spin(it->seed, STEPS);
}

static uint64_t burst(uint64_t base) {
    item_t *items = calloc(TASKS, sizeof *items);
    for (uint64_t i = 0; i < TASKS; i++) {
        items[i].seed = base + i + 1;
        pool_fork(&items[i].task, item_run);
    }
    uint64_t acc = 0;
    for (uint64_t i = 0; i < TASKS; i++) {
        pool_join(&items[i].task);
        acc = fold(acc, items[i].out);
    }
    free(items);
    return acc;
}

int w8_fork_flood(int threads) {
    span_t region = region_begin();
    pool_start(threads);
    uint64_t setup = now_ns() - region.wall;
    uint64_t first = burst(0);
    span_t burst1 = region_end(region);
    sleep_ns(IDLE_NS);
    span_t resumed = region_begin();
    uint64_t second = burst(TASKS);
    span_t burst2 = region_end(resumed);
    pool_stop();
    printf("RESULT workload=w8 runtime=pthreads threads=%d setup_ns=%" PRIu64 " tasks=%d elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64
           " idle_cpu_ns=%" PRIu64 " burst1_ns=%" PRIu64 " burst2_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, setup, TASKS * 2, burst1.wall + burst2.wall, burst1.cpu + burst2.cpu, resumed.cpu - region.cpu - burst1.cpu,
           burst1.wall, burst2.wall, fold(fold(0, first), second));
    return 0;
}