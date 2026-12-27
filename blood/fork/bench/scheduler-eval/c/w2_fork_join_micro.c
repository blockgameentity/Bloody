// w2: recursive fork-join. A Fibonacci-shaped tree whose every internal node forks its deeper
// child, runs the shallower one inline and joins: fib(27) - 1 forks around tiny leaves.
#include "common.h"

#define DEPTH 26
#define LEAF_STEPS 8
#define FORKS 196417

typedef struct {
    task_t task;
    uint64_t depth, seed, out;
} node_t;

static uint64_t tree(uint64_t depth, uint64_t seed);

static void node_run(task_t *t) {
    node_t *n = (node_t *)t;
    n->out = tree(n->depth, n->seed);
}

static uint64_t tree(uint64_t depth, uint64_t seed) {
    if (depth < 2) return spin(seed, LEAF_STEPS);
    node_t left = {.depth = depth - 1, .seed = mix(seed)};
    pool_fork(&left.task, node_run);
    uint64_t right = tree(depth - 2, mix(seed ^ 1));
    pool_join(&left.task);
    return mix(left.out ^ mix(right ^ depth));
}

int w2_fork_join_micro(int threads) {
    span_t region = region_begin();
    pool_start(threads);
    uint64_t setup = now_ns() - region.wall;
    uint64_t checksum = tree(DEPTH, 1);
    span_t took = region_end(region);
    pool_stop();
    printf("RESULT workload=w2 runtime=pthreads threads=%d setup_ns=%" PRIu64 " tasks=%d elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64
           " checksum=%" PRIu64 "\n",
           threads, setup, FORKS, took.wall, took.cpu, checksum);
    return 0;
}