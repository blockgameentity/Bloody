// w4: bounded channels. pingpong times each 1:1 round trip over two capacity-1 channels;
// mpmc pushes four producers' streams through one capacity-64 channel to four consumers.
#include "common.h"

#define ROUNDS 5000
#define PAIRS 4
#define PER_PRODUCER 25000
#define CAP 64

static chan_t req, resp, shared;
static uint64_t *rtt;
static uint64_t ping_checksum;
static _Atomic uint64_t live;

static void *ponger(void *arg) {
    (void)arg;
    uint64_t v;
    while (chan_recv(&req, &v)) {
        uint64_t reply = mix(v);
        chan_send(&resp, &reply);
    }
    return NULL;
}

static void *pinger(void *arg) {
    (void)arg;
    rtt = malloc(ROUNDS * sizeof *rtt);
    uint64_t acc = 0;
    for (uint64_t i = 0; i < ROUNDS; i++) {
        uint64_t sent = now_ns();
        chan_send(&req, &i);
        uint64_t v = 0;
        chan_recv(&resp, &v);
        rtt[i] = now_ns() - sent;
        acc = fold(acc, v);
    }
    chan_close(&req);
    ping_checksum = acc;
    return NULL;
}

static int pingpong(int threads) {
    chan_init(&req, 1, sizeof(uint64_t));
    chan_init(&resp, 1, sizeof(uint64_t));
    pthread_t a, b;
    span_t region = region_begin();
    spawn(&b, ponger, NULL);
    spawn(&a, pinger, NULL);
    pthread_join(b, NULL);
    pthread_join(a, NULL);
    span_t took = region_end(region);
    sort_u64(rtt, ROUNDS);
    printf("RESULT workload=w4 runtime=pthreads threads=%d msgs=%d elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " p50_ns=%" PRIu64
           " p99_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, ROUNDS * 2, took.wall, took.cpu, pct(rtt, ROUNDS, 50), pct(rtt, ROUNDS, 99), ping_checksum);
    return 0;
}

typedef struct {
    pthread_t thread;
    uint64_t id, sum, xor, count;
} peer_t;

// The last producer to finish closes the channel.
static void *produce(void *arg) {
    peer_t *p = arg;
    for (uint64_t i = 0; i < PER_PRODUCER; i++) {
        uint64_t v = mix(p->id * PER_PRODUCER + i);
        chan_send(&shared, &v);
    }
    if (atomic_fetch_sub(&live, 1) == 1) chan_close(&shared);
    return NULL;
}

static void *consume(void *arg) {
    peer_t *p = arg;
    uint64_t v;
    while (chan_recv(&shared, &v)) {
        p->sum += v;
        p->xor ^= mix(v);
        p->count++;
    }
    return NULL;
}

static int mpmc(int threads) {
    chan_init(&shared, CAP, sizeof(uint64_t));
    atomic_store(&live, PAIRS);
    peer_t producers[PAIRS] = {0}, consumers[PAIRS] = {0};
    span_t region = region_begin();
    // Producer and consumer alternate, so two running tasks are enough to move messages.
    for (uint64_t k = 0; k < PAIRS; k++) {
        producers[k].id = k;
        spawn(&producers[k].thread, produce, &producers[k]);
        spawn(&consumers[k].thread, consume, &consumers[k]);
    }
    for (int k = 0; k < PAIRS; k++) pthread_join(producers[k].thread, NULL);
    uint64_t sum = 0, xor = 0, count = 0;
    for (int k = 0; k < PAIRS; k++) {
        pthread_join(consumers[k].thread, NULL);
        sum += consumers[k].sum;
        xor ^= consumers[k].xor;
        count += consumers[k].count;
    }
    span_t took = region_end(region);
    printf("RESULT workload=w4 runtime=pthreads threads=%d msgs=%" PRIu64 " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64
           "\n",
           threads, count, took.wall, took.cpu, mix(sum ^ mix(xor ^ count)));
    return 0;
}

int w4_channel_pingpong_mpmc(int threads, const char *mode) {
    return strcmp(mode, "pingpong") == 0 ? pingpong(threads) : mpmc(threads);
}