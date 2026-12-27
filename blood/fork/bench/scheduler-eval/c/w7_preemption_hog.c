// w7: wake lag under CPU hogs. Sixteen probe threads each follow an absolute 1 ms schedule
// (sleep until the next deadline, record how late the wake was, compute for about 50 us) while
// `hogs` threads each run one unbroken compute loop of about 50 ms.
#include "common.h"

#define PROBES 16
#define PROBE_ITERS 50
#define PERIOD_NS 1000000ull
#define PROBE_STEPS 15000
#define HOG_STEPS 15000000

typedef struct {
    pthread_t thread;
    uint64_t id, value, ns;
    uint64_t lags[PROBE_ITERS];
} peer_t;

static uint64_t epoch;

static void *hog(void *arg) {
    peer_t *p = arg;
    uint64_t begin = now_ns();
    p->value = spin(1000 + p->id, HOG_STEPS);
    p->ns = now_ns() - begin;
    return NULL;
}

static void *probe(void *arg) {
    peer_t *p = arg;
    uint64_t x = p->id + 1;
    for (uint64_t k = 0; k < PROBE_ITERS; k++) {
        uint64_t due = epoch + (k + 1) * PERIOD_NS;
        uint64_t now = now_ns();
        if (now < due) sleep_ns(due - now);
        uint64_t woke = now_ns();
        p->lags[k] = woke > due ? woke - due : 0;
        x = spin(x, PROBE_STEPS);
    }
    p->value = x;
    return NULL;
}

int w7_preemption_hog(int threads) {
    int hogs = threads;
    peer_t *hog_peers = calloc((size_t)hogs, sizeof *hog_peers);
    peer_t *probe_peers = calloc(PROBES, sizeof *probe_peers);
    static uint64_t lags[PROBES * PROBE_ITERS];
    span_t region = region_begin();
    epoch = region.wall;
    for (int h = 0; h < hogs; h++) {
        hog_peers[h].id = (uint64_t)h;
        spawn(&hog_peers[h].thread, hog, &hog_peers[h]);
    }
    for (int p = 0; p < PROBES; p++) {
        probe_peers[p].id = (uint64_t)p;
        spawn(&probe_peers[p].thread, probe, &probe_peers[p]);
    }
    uint64_t acc = 0, hog_ns = 0;
    for (int h = 0; h < hogs; h++) {
        pthread_join(hog_peers[h].thread, NULL);
        acc = fold(acc, hog_peers[h].value);
        hog_ns += hog_peers[h].ns;
    }
    size_t n = 0;
    for (int p = 0; p < PROBES; p++) {
        pthread_join(probe_peers[p].thread, NULL);
        acc = fold(acc, probe_peers[p].value);
        for (int k = 0; k < PROBE_ITERS; k++) lags[n++] = probe_peers[p].lags[k];
    }
    span_t took = region_end(region);
    sort_u64(lags, n);
    printf("RESULT workload=w7 runtime=pthreads threads=%d hogs=%d probes=%d samples=%zu elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64
           " hog_ns=%" PRIu64 " lag_p50_ns=%" PRIu64 " lag_p99_ns=%" PRIu64 " lag_max_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, hogs, PROBES, n, took.wall, took.cpu, hog_ns / (uint64_t)hogs, pct(lags, n, 50), pct(lags, n, 99), lags[n - 1],
           acc);
    return 0;
}