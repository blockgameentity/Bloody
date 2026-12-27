// w5: the shape of a sharded server. Each shard thread blocks on its own request channel, one
// client thread sends bursts and collects replies, and the main thread parks as the supervisor
// until the last burst or the watchdog.
#include "common.h"

#define BURSTS 40
#define BURST 64
#define IDLE_NS 1000000
#define STEPS 1024
#define CAP 64
#define WATCHDOG_NS 2000000000ull

// A request is { id, send time }; its reply is { result, send time }.
typedef struct { uint64_t a, b; } msg_t;

static int shard_count;
static chan_t *reqs;
static chan_t resp;
static _Atomic uint64_t served;
static pthread_mutex_t done_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
static int done;
static uint64_t *lat;
static uint64_t busy_ns, sum, xor;

static void *shard(void *arg) {
    chan_t *req = arg;
    msg_t m;
    while (chan_recv(req, &m)) {
        msg_t reply = {spin(m.a + 1, STEPS), m.b};
        chan_send(&resp, &reply);
    }
    return NULL;
}

static void *client(void *arg) {
    (void)arg;
    lat = malloc(BURSTS * BURST * sizeof *lat);
    uint64_t n = 0;
    for (uint64_t burst = 0; burst < BURSTS; burst++) {
        uint64_t begin = now_ns();
        for (uint64_t k = 0; k < BURST; k++) {
            msg_t m = {burst * BURST + k, now_ns()};
            chan_send(&reqs[m.a % (uint64_t)shard_count], &m);
        }
        for (int k = 0; k < BURST; k++) {
            msg_t m = {0, 0};
            chan_recv(&resp, &m);
            lat[n++] = now_ns() - m.b;
            sum += m.a;
            xor ^= mix(m.a);
            atomic_fetch_add_explicit(&served, 1, memory_order_relaxed);
        }
        busy_ns += now_ns() - begin;
        sleep_ns(IDLE_NS);
    }
    for (int i = 0; i < shard_count; i++) chan_close(&reqs[i]);
    pthread_mutex_lock(&done_mu);
    done = 1;
    pthread_cond_signal(&done_cv);
    pthread_mutex_unlock(&done_mu);
    return NULL;
}

int w5_server_shards(int threads, int shards) {
    shard_count = shards;
    reqs = calloc((size_t)shards, sizeof *reqs);
    for (int i = 0; i < shards; i++) chan_init(&reqs[i], CAP, sizeof(msg_t));
    chan_init(&resp, CAP, sizeof(msg_t));
#if !defined(__APPLE__) && defined(CLOCK_MONOTONIC)
    clockid_t clk = CLOCK_REALTIME;
    {
        pthread_condattr_t cattr;
        if (pthread_condattr_init(&cattr) == 0) {
            if (pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC) == 0 &&
                pthread_cond_destroy(&done_cv) == 0) {
                if (pthread_cond_init(&done_cv, &cattr) != 0) die("pthread_cond_init");
                clk = CLOCK_MONOTONIC;
            }
            pthread_condattr_destroy(&cattr);
        }
    }
#elif !defined(__APPLE__)
    clockid_t clk = CLOCK_REALTIME;
#endif
    pthread_t *workers = calloc((size_t)shards, sizeof *workers), client_thread;
    span_t region = region_begin();
    for (int i = 0; i < shards; i++) spawn(&workers[i], shard, &reqs[i]);
    spawn(&client_thread, client, NULL);
    pthread_mutex_lock(&done_mu);
    int wait_rc = 0;
#ifdef __APPLE__
    uint64_t end_ns = now_ns() + WATCHDOG_NS;
    while (!done && wait_rc == 0) {
        uint64_t cur_ns = now_ns();
        if (cur_ns >= end_ns) { wait_rc = ETIMEDOUT; break; }
        uint64_t rem = end_ns - cur_ns;
        struct timespec rel = { (time_t)(rem / 1000000000ull), (long)(rem % 1000000000ull) };
        wait_rc = pthread_cond_timedwait_relative_np(&done_cv, &done_mu, &rel);
    }
#else
    struct timespec deadline;
    clock_gettime(clk, &deadline);
    deadline.tv_sec += (time_t)(WATCHDOG_NS / 1000000000ull);
    deadline.tv_nsec += (long)(WATCHDOG_NS % 1000000000ull);
    if (deadline.tv_nsec >= 1000000000l) { deadline.tv_sec++; deadline.tv_nsec -= 1000000000l; }
    while (!done && wait_rc == 0) wait_rc = pthread_cond_timedwait(&done_cv, &done_mu, &deadline);
#endif
    int finished = done;
    pthread_mutex_unlock(&done_mu);
    if (!finished && wait_rc != 0 && wait_rc != ETIMEDOUT) { errno = wait_rc; die("pthread_cond_timedwait"); }
    int timed_out = !finished;
    span_t took = region_end(region);
    if (timed_out) {
        printf("RESULT workload=w5 runtime=pthreads threads=%d shards=%d status=TIMEOUT served=%" PRIu64 " elapsed_ns=%" PRIu64
               " checksum=0\n",
               threads, shards, atomic_load(&served), took.wall);
        fflush(stdout);
        _Exit(3);
    }
    for (int i = 0; i < shards; i++) pthread_join(workers[i], NULL);
    pthread_join(client_thread, NULL);
    uint64_t count = atomic_load(&served);
    sort_u64(lat, count);
    printf("RESULT workload=w5 runtime=pthreads threads=%d shards=%d status=OK served=%" PRIu64 " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64
           " busy_ns=%" PRIu64 " p50_ns=%" PRIu64 " p99_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, shards, count, took.wall, took.cpu, busy_ns, pct(lat, count, 50), pct(lat, count, 99),
           mix(sum ^ mix(xor ^ count)));
    return 0;
}