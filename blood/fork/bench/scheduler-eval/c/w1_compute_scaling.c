// w1: parallel compute scaling. One pool task per item, forked and joined in index order.
#include "common.h"

#define ITEMS 1024
#define SKEW_STEPS 48
// The triangle's mean item, so both shapes total ITEMS * BALANCED_STEPS steps.
#define BALANCED_STEPS 24552

typedef struct {
    task_t task;
    uint64_t seed, steps, out;
} item_t;

static void item_run(task_t *t) {
    item_t *it = (item_t *)t;
    it->out = spin(it->seed, it->steps);
}

int w1_compute_scaling(int threads, const char *shape) {
    int skewed = strcmp(shape, "skewed") == 0;
    span_t region = region_begin();
    pool_start(threads);
    uint64_t setup = now_ns() - region.wall;
    item_t *items = calloc(ITEMS, sizeof *items);
    for (uint64_t i = 0; i < ITEMS; i++) {
        items[i].seed = i + 1;
        items[i].steps = skewed ? i * SKEW_STEPS : BALANCED_STEPS;
        pool_fork(&items[i].task, item_run);
    }
    uint64_t acc = 0;
    for (uint64_t i = 0; i < ITEMS; i++) {
        pool_join(&items[i].task);
        acc = fold(acc, items[i].out);
    }
    span_t took = region_end(region);
    pool_stop();
    printf("RESULT workload=w1 runtime=pthreads threads=%d setup_ns=%" PRIu64 " tasks=%d steps=%" PRIu64 " elapsed_ns=%" PRIu64
           " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, setup, ITEMS, (uint64_t)ITEMS * BALANCED_STEPS, took.wall, took.cpu, acc);
    return 0;
}