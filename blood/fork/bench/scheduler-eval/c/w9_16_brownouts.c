// Brownout benchmarks w9..w16: identical work, metrics and checksums to the Blood, Go and Rust copies.
#include "common.h"

typedef struct { uint64_t sum, xorv, count; } tally_t;
static inline void tally_add(tally_t *t, uint64_t v) { t->sum += v; t->xorv ^= mix(v); t->count++; }
static inline void tally_merge(tally_t *t, tally_t o) { t->sum += o.sum; t->xorv ^= o.xorv; t->count += o.count; }
static inline uint64_t tally_ck(tally_t t) { return mix(t.sum ^ mix(t.xorv ^ t.count)); }

static inline uint64_t bitrev12(uint64_t x) {
    uint64_t v = x & 0xFFFull, r = 0;
    for (int i = 0; i < 12; i++) { r = (r << 1) | (v & 1); v >>= 1; }
    return r;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t not_empty, not_full;
    uint64_t *buf;
    size_t cap, head, len;
    int closed;
} bchan_t;

static void bchan_init(bchan_t *c, size_t cap) {
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->not_empty, NULL);
    pthread_cond_init(&c->not_full, NULL);
    c->buf = malloc(cap * sizeof(uint64_t));
    if (!c->buf) die("malloc");
    c->cap = cap; c->head = c->len = 0; c->closed = 0;
}
static void bchan_destroy(bchan_t *c) {
    free(c->buf);
    pthread_cond_destroy(&c->not_empty);
    pthread_cond_destroy(&c->not_full);
    pthread_mutex_destroy(&c->mu);
}
static int bchan_send(bchan_t *c, uint64_t v) {
    pthread_mutex_lock(&c->mu);
    while (!c->closed && c->len == c->cap) pthread_cond_wait(&c->not_full, &c->mu);
    if (c->closed) { pthread_mutex_unlock(&c->mu); return 0; }
    c->buf[(c->head + c->len) % c->cap] = v;
    c->len++;
    pthread_cond_signal(&c->not_empty);
    pthread_mutex_unlock(&c->mu);
    return 1;
}
static int bchan_recv(bchan_t *c, uint64_t *out) {
    pthread_mutex_lock(&c->mu);
    while (c->len == 0 && !c->closed) pthread_cond_wait(&c->not_empty, &c->mu);
    if (c->len == 0) { pthread_mutex_unlock(&c->mu); return 0; }
    *out = c->buf[c->head];
    c->head = (c->head + 1) % c->cap;
    c->len--;
    pthread_cond_signal(&c->not_full);
    pthread_mutex_unlock(&c->mu);
    return 1;
}
static size_t bchan_drain(bchan_t *c, uint64_t *out, size_t max_n) {
    pthread_mutex_lock(&c->mu);
    size_t k = 0;
    while (c->len > 0 && k < max_n) {
        out[k++] = c->buf[c->head];
        c->head = (c->head + 1) % c->cap;
        c->len--;
    }
    pthread_cond_broadcast(&c->not_full);
    pthread_mutex_unlock(&c->mu);
    return k;
}
static void bchan_close(bchan_t *c) {
    pthread_mutex_lock(&c->mu);
    c->closed = 1;
    pthread_cond_broadcast(&c->not_empty);
    pthread_cond_broadcast(&c->not_full);
    pthread_mutex_unlock(&c->mu);
}

// --- w9 ---
typedef struct {
    bchan_t credits;
    pthread_mutex_t mu, dmu;
    pthread_cond_t dcv;
    tally_t t;
    uint64_t n;
    _Atomic uint64_t completed, t_end;
    int done;
} w9_ctx_t;
typedef struct { w9_ctx_t *ctx; uint64_t i; } w9_arg_t;
static void *w9_rpc(void *a) {
    w9_arg_t *arg = a; w9_ctx_t *ctx = arg->ctx;
    uint64_t c = 0;
    if (!bchan_recv(&ctx->credits, &c)) c = 0;
    uint64_t v = c ? spin(arg->i + 1, 4096) : 0;
    pthread_mutex_lock(&ctx->mu); tally_add(&ctx->t, v); pthread_mutex_unlock(&ctx->mu);
    if (atomic_fetch_add(&ctx->completed, 1) + 1 == ctx->n) {
        atomic_store(&ctx->t_end, now_ns());
        pthread_mutex_lock(&ctx->dmu); ctx->done = 1; pthread_cond_broadcast(&ctx->dcv); pthread_mutex_unlock(&ctx->dmu);
    }
    return NULL;
}
static void *w9_rec(void *a) {
    w9_ctx_t *ctx = a;
    for (uint64_t i = 0; i < ctx->n; i++) bchan_send(&ctx->credits, i + 1);
    return NULL;
}
int w9_dead_conn_pool(int threads, uint64_t n) {
    w9_ctx_t ctx; memset(&ctx, 0, sizeof ctx); ctx.n = n;
    bchan_init(&ctx.credits, 128);
    pthread_mutex_init(&ctx.mu, NULL); pthread_mutex_init(&ctx.dmu, NULL); pthread_cond_init(&ctx.dcv, NULL);
    pthread_t *ts = malloc((n + 1) * sizeof *ts);
    w9_arg_t *args = malloc(n * sizeof *args);
    span_t reg = region_begin();
    for (uint64_t i = 0; i < n; i++) { args[i].ctx = &ctx; args[i].i = i; spawn(&ts[i], w9_rpc, &args[i]); }
    sleep_ns(100000000ull);
    uint64_t t_start = now_ns();
    spawn(&ts[n], w9_rec, &ctx);
    struct timespec abs; clock_gettime(CLOCK_REALTIME, &abs); abs.tv_sec += 2;
    pthread_mutex_lock(&ctx.dmu);
    while (!ctx.done) {
        if (pthread_cond_timedwait(&ctx.dcv, &ctx.dmu, &abs) == ETIMEDOUT) {
            pthread_mutex_unlock(&ctx.dmu);
            span_t took = region_end(reg);
            printf("RESULT workload=w9 runtime=pthreads threads=%d status=TIMEOUT rpcs=%" PRIu64 " completed=%" PRIu64
                   " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=0\n",
                   threads, n, atomic_load(&ctx.completed), took.wall, took.cpu);
            exit(3);
        }
    }
    pthread_mutex_unlock(&ctx.dmu);
    for (uint64_t i = 0; i <= n; i++) pthread_join(ts[i], NULL);
    span_t took = region_end(reg);
    uint64_t te = atomic_load(&ctx.t_end);
    uint64_t rec_ns = te > t_start ? te - t_start : 0;
    printf("RESULT workload=w9 runtime=pthreads threads=%d status=OK rpcs=%" PRIu64 " completed=%" PRIu64
           " recover_ns=%" PRIu64 " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, n, n, rec_ns, took.wall, took.cpu, tally_ck(ctx.t));
    free(ts); free(args); bchan_destroy(&ctx.credits);
    pthread_mutex_destroy(&ctx.mu); pthread_mutex_destroy(&ctx.dmu); pthread_cond_destroy(&ctx.dcv);
    return 0;
}

// --- shared pool task ---
typedef struct {
    task_t task;
    uint64_t seed, steps, out;
    _Atomic int *submitting;
    _Atomic uint64_t *inline_runs;
    pthread_t prod_tid;
} spin_task_t;
static void spin_task_fn(task_t *t) {
    spin_task_t *st = (spin_task_t *)t;
    if (st->submitting && atomic_load_explicit(st->submitting, memory_order_acquire) && pthread_equal(pthread_self(), st->prod_tid)) {
        atomic_fetch_add_explicit(st->inline_runs, 1, memory_order_relaxed);
    }
    st->out = spin(st->seed, st->steps);
}

// --- w10 ---
int w10_pids_cliff(int threads, uint64_t waves) {
    const uint64_t pw = 512;
    pool_start(threads);
    spin_task_t *items = calloc(pw, sizeof *items);
    for (uint64_t i = 0; i < pw; i++) { items[i].seed = i + 1; items[i].steps = 8192; pool_fork(&items[i].task, spin_task_fn); }
    uint64_t acc = 0;
    for (uint64_t i = 0; i < pw; i++) { pool_join(&items[i].task); acc = fold(acc, items[i].out); }
    uint64_t *lats = malloc(waves * sizeof *lats);
    span_t reg = region_begin();
    for (uint64_t w = 0; w < waves; w++) {
        uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < pw; i++) {
            items[i].task.done = 0; items[i].seed = (w + 1) * pw + i + 1; items[i].steps = 8192;
            pool_fork(&items[i].task, spin_task_fn);
        }
        uint64_t wa = 0;
        for (uint64_t i = 0; i < pw; i++) { pool_join(&items[i].task); wa = fold(wa, items[i].out); }
        lats[w] = now_ns() - t0;
        acc = fold(acc, wa);
    }
    span_t took = region_end(reg);
    pool_stop();
    sort_u64(lats, waves);
    printf("RESULT workload=w10 runtime=pthreads threads=%d waves=%" PRIu64 " jobs=%" PRIu64
           " wave_p50_ns=%" PRIu64 " wave_p99_ns=%" PRIu64 " wave_max_ns=%" PRIu64
           " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, waves, waves * pw, pct(lats, waves, 50), pct(lats, waves, 99), lats[waves - 1],
           took.wall, took.cpu, acc);
    free(lats); free(items);
    return 0;
}

// --- w11 ---
typedef struct { bchan_t ch; pthread_mutex_t mu; tally_t t; uint64_t r; } w11_ctx_t;
typedef struct { w11_ctx_t *ctx; uint64_t i; } w11_arg_t;
static void *w11_reaper(void *a) { sleep_ns(250000000ull); bchan_close(a); return NULL; }
static void *w11_worker(void *a) {
    w11_arg_t *arg = a; w11_ctx_t *ctx = arg->ctx;
    uint64_t v = spin(ctx->r * 100 + arg->i + 1, 16384);
    if (!bchan_send(&ctx->ch, v)) { pthread_mutex_lock(&ctx->mu); tally_add(&ctx->t, v); pthread_mutex_unlock(&ctx->mu); }
    return NULL;
}
int w11_cancelled_agents(int threads, uint64_t rounds) {
    uint64_t *lats = malloc(rounds * sizeof *lats);
    uint64_t acc = 0;
    span_t reg = region_begin();
    for (uint64_t r = 0; r < rounds; r++) {
        w11_ctx_t ctx; memset(&ctx, 0, sizeof ctx); ctx.r = r;
        bchan_init(&ctx.ch, 8); pthread_mutex_init(&ctx.mu, NULL);
        for (uint64_t k = 0; k < 8; k++) bchan_send(&ctx.ch, r * 1000 + k + 1);
        pthread_t rp, ws[24]; w11_arg_t args[24];
        spawn(&rp, w11_reaper, &ctx.ch);
        for (uint64_t i = 0; i < 24; i++) { args[i].ctx = &ctx; args[i].i = i; spawn(&ws[i], w11_worker, &args[i]); }
        sleep_ns(10000000ull);
        uint64_t tc = now_ns();
        for (int i = 0; i < 24; i++) pthread_join(ws[i], NULL);
        uint64_t te = now_ns();
        pthread_join(rp, NULL);
        uint64_t buf[8]; size_t m = bchan_drain(&ctx.ch, buf, 8);
        for (size_t k = 0; k < m; k++) tally_add(&ctx.t, buf[k]);
        lats[r] = te > tc ? te - tc : 0;
        acc = fold(acc, tally_ck(ctx.t));
        bchan_destroy(&ctx.ch); pthread_mutex_destroy(&ctx.mu);
    }
    span_t took = region_end(reg);
    sort_u64(lats, rounds);
    printf("RESULT workload=w11 runtime=pthreads threads=%d rounds=%" PRIu64
           " cancel_p50_ns=%" PRIu64 " cancel_p99_ns=%" PRIu64 " cancel_max_ns=%" PRIu64
           " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, rounds, pct(lats, rounds, 50), pct(lats, rounds, 99), lats[rounds - 1],
           took.wall, took.cpu, acc);
    free(lats);
    return 0;
}

// --- w12 ---
int w12_fork_caller_runs(int threads, uint64_t n, uint64_t waves) {
    pool_start(threads);
    pthread_t prod = pthread_self();
    _Atomic int submitting = 0;
    _Atomic uint64_t inline_runs = 0;
    spin_task_t *items = calloc(n, sizeof *items);
    uint64_t *sub = malloc(waves * n * sizeof *sub);
    uint64_t *gaps = malloc(waves * (n / 32 + 1) * sizeof *gaps);
    size_t sn = 0, gn = 0;
    uint64_t acc = 0;
    span_t reg = region_begin();
    for (uint64_t w = 0; w < waves; w++) {
        atomic_store_explicit(&submitting, 1, memory_order_release);
        uint64_t last_ctl = now_ns();
        for (uint64_t i = 0; i < n; i++) {
            items[i].task.done = 0;
            items[i].seed = w * 100000 + i + 1;
            items[i].steps = (i & 31) == 0 ? 300000 : 8192;
            items[i].submitting = &submitting;
            items[i].inline_runs = &inline_runs;
            items[i].prod_tid = prod;
            uint64_t ts = now_ns();
            pool_fork(&items[i].task, spin_task_fn);
            sub[sn++] = now_ns() - ts;
            if ((i & 31) == 31) { uint64_t now = now_ns(); gaps[gn++] = now - last_ctl; last_ctl = now; }
        }
        atomic_store_explicit(&submitting, 0, memory_order_release);
        uint64_t wa = 0;
        for (uint64_t i = 0; i < n; i++) { pool_join(&items[i].task); wa = fold(wa, items[i].out); }
        acc = fold(acc, wa);
    }
    span_t took = region_end(reg);
    pool_stop();
    sort_u64(sub, sn); sort_u64(gaps, gn);
    printf("RESULT workload=w12 runtime=pthreads threads=%d n=%" PRIu64 " waves=%" PRIu64
           " inline_runs=%" PRIu64 " sub_p99_ns=%" PRIu64 " sub_max_ns=%" PRIu64
           " gap_p99_ns=%" PRIu64 " gap_max_ns=%" PRIu64 " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, n, waves, atomic_load(&inline_runs),
           pct(sub, sn, 99), sub[sn - 1], pct(gaps, gn, 99), gaps[gn - 1], took.wall, took.cpu, acc);
    free(sub); free(gaps); free(items);
    return 0;
}

// --- w13 ---
typedef struct { pthread_mutex_t *mu; uint64_t *cell; uint64_t seed, due, val, lat; int use_lock; } w13_arg_t;
static void *w13_shard(void *a) {
    w13_arg_t *x = a;
    if (x->use_lock) { pthread_mutex_lock(x->mu); *x->cell = spin(x->seed, 24000000); x->val = *x->cell; pthread_mutex_unlock(x->mu); }
    else { x->val = spin(x->seed, 24000000); }
    return NULL;
}
static void *w13_probe(void *a) {
    w13_arg_t *x = a;
    x->val = spin(x->seed, 1024);
    uint64_t d = now_ns();
    x->lat = d > x->due ? d - x->due : 0;
    return NULL;
}
int w13_locked_shards(int threads, int use_lock, uint64_t rounds) {
    pthread_mutex_t mus[4]; uint64_t cells[4] = {0};
    for (int i = 0; i < 4; i++) pthread_mutex_init(&mus[i], NULL);
    uint64_t *lats = malloc(rounds * 64 * sizeof *lats); size_t ln = 0;
    uint64_t acc = 0;
    span_t reg = region_begin();
    for (uint64_t r = 0; r < rounds; r++) {
        uint64_t base = r * 100;
        pthread_t st[4], pt[64]; w13_arg_t sa[4], pa[64];
        for (int s = 0; s < 4; s++) {
            sa[s] = (w13_arg_t){ &mus[s], &cells[s], base + (uint64_t)s + 1, 0, 0, 0, use_lock };
            spawn(&st[s], w13_shard, &sa[s]);
        }
        uint64_t ep = now_ns() + 5000000ull;
        for (uint64_t k = 0; k < 64; k++) {
            uint64_t due = ep + k * 1000000ull;
            uint64_t now = now_ns();
            if (now < due) sleep_ns(due - now);
            pa[k] = (w13_arg_t){ NULL, NULL, base + 10 + k, due, 0, 0, 0 };
            spawn(&pt[k], w13_probe, &pa[k]);
        }
        for (int s = 0; s < 4; s++) pthread_join(st[s], NULL);
        uint64_t a = fold(fold(fold(sa[0].val, sa[1].val), sa[2].val), sa[3].val);
        for (int k = 0; k < 64; k++) { pthread_join(pt[k], NULL); lats[ln++] = pa[k].lat; a = fold(a, pa[k].val); }
        acc = fold(acc, a);
    }
    span_t took = region_end(reg);
    sort_u64(lats, ln);
    printf("RESULT workload=w13 runtime=pthreads threads=%d mode=%s rounds=%" PRIu64
           " health_p50_ns=%" PRIu64 " health_p99_ns=%" PRIu64 " blackout_max_ns=%" PRIu64
           " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, use_lock ? "lock" : "nolock", rounds,
           pct(lats, ln, 50), pct(lats, ln, 99), lats[ln - 1], took.wall, took.cpu, acc);
    for (int i = 0; i < 4; i++) pthread_mutex_destroy(&mus[i]);
    free(lats);
    return 0;
}

// --- w14 ---
typedef struct { pthread_mutex_t mu; pthread_cond_t cv; int go; _Atomic uint64_t cnt, t4; uint64_t w; } w14_ctx_t;
typedef struct { w14_ctx_t *ctx; uint64_t i, val; } w14_arg_t;
static void *w14_sub(void *a) {
    w14_arg_t *x = a; w14_ctx_t *c = x->ctx;
    pthread_mutex_lock(&c->mu); while (!c->go) pthread_cond_wait(&c->cv, &c->mu); pthread_mutex_unlock(&c->mu);
    x->val = spin(c->w * 100 + x->i + 1, 2000000);
    if (atomic_fetch_add(&c->cnt, 1) + 1 == 4) atomic_store(&c->t4, now_ns());
    return NULL;
}
int w14_wakequake(int threads, uint64_t waves) {
    uint64_t *f4 = malloc(waves * sizeof *f4), *wl = malloc(waves * sizeof *wl);
    uint64_t acc = 0;
    span_t reg = region_begin();
    for (uint64_t w = 0; w < waves; w++) {
        w14_ctx_t ctx; memset(&ctx, 0, sizeof ctx); ctx.w = w;
        pthread_mutex_init(&ctx.mu, NULL); pthread_cond_init(&ctx.cv, NULL);
        pthread_t ts[48]; w14_arg_t args[48];
        for (uint64_t i = 0; i < 48; i++) { args[i] = (w14_arg_t){ &ctx, i, 0 }; spawn(&ts[i], w14_sub, &args[i]); }
        sleep_ns(15000000ull);
        uint64_t tgo = now_ns();
        pthread_mutex_lock(&ctx.mu); ctx.go = 1; pthread_cond_broadcast(&ctx.cv); pthread_mutex_unlock(&ctx.mu);
        uint64_t wa = 0;
        for (int i = 0; i < 48; i++) { pthread_join(ts[i], NULL); wa = fold(wa, args[i].val); }
        uint64_t dn = now_ns(), t4 = atomic_load(&ctx.t4);
        f4[w] = t4 > tgo ? t4 - tgo : 0; wl[w] = dn > tgo ? dn - tgo : 0;
        acc = fold(acc, wa);
        pthread_mutex_destroy(&ctx.mu); pthread_cond_destroy(&ctx.cv);
    }
    span_t took = region_end(reg);
    sort_u64(f4, waves); sort_u64(wl, waves);
    printf("RESULT workload=w14 runtime=pthreads threads=%d waves=%" PRIu64 " subs=48"
           " first4_p50_ns=%" PRIu64 " first4_p99_ns=%" PRIu64 " wave_p99_ns=%" PRIu64
           " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, waves, pct(f4, waves, 50), pct(f4, waves, 99), pct(wl, waves, 99), took.wall, took.cpu, acc);
    free(f4); free(wl);
    return 0;
}

// --- w15 ---
int w15_join_order(int threads, const char *order, uint64_t waves) {
    const uint64_t n = 4096;
    const char *ord = (order && *order) ? order : "bitrev";
    pool_start(threads);
    spin_task_t *items = calloc(n, sizeof *items);
    uint64_t *wl = malloc(waves * sizeof *wl), *jl = malloc(waves * n * sizeof *jl);
    size_t jn = 0; uint64_t acc = 0;
    span_t reg = region_begin();
    for (uint64_t w = 0; w < waves; w++) {
        uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < n; i++) { items[i].task.done = 0; items[i].seed = w * n + i + 1; items[i].steps = 256; pool_fork(&items[i].task, spin_task_fn); }
        uint64_t wa = 0;
        for (uint64_t k = 0; k < n; k++) {
            uint64_t idx = !strcmp(ord, "fifo") ? k : (!strcmp(ord, "rev") ? n - 1 - k : bitrev12(k));
            uint64_t tj = now_ns(); pool_join(&items[idx].task); jl[jn++] = now_ns() - tj;
            wa = fold(wa, items[idx].out);
        }
        wl[w] = now_ns() - t0; acc = fold(acc, wa);
    }
    span_t took = region_end(reg);
    pool_stop();
    sort_u64(wl, waves); sort_u64(jl, jn);
    printf("RESULT workload=w15 runtime=pthreads threads=%d order=%s waves=%" PRIu64 " n=%" PRIu64
           " wave_p50_ns=%" PRIu64 " wave_p99_ns=%" PRIu64 " join_p99_ns=%" PRIu64
           " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, ord, waves, n, pct(wl, waves, 50), pct(wl, waves, 99), pct(jl, jn, 99), took.wall, took.cpu, acc);
    free(wl); free(jl); free(items);
    return 0;
}

// --- w16 ---
typedef struct { bchan_t *ch; uint64_t base; } w16_arg_t;
static void *w16_prod(void *a) {
    w16_arg_t *x = a;
    for (uint64_t i = 0; i < 65536ull; i++) bchan_send(x->ch, mix(x->base + i));
    return NULL;
}
int w16_drain_poison(int threads, int do_drain) {
    const uint64_t pp = 65536ull, epochs = 10;
    bchan_t ch; bchan_init(&ch, 1024);
    uint64_t pre[3], post[6]; size_t pn = 0, qn = 0;
    tally_t t = {0, 0, 0};
    span_t reg = region_begin();
    for (uint64_t ep = 0; ep < epochs; ep++) {
        if (ep == 4) {
            for (uint64_t k = 0; k < 1024; k++) bchan_send(&ch, mix(0xBEEF0000ull + k));
            if (do_drain) {
                uint64_t buf[1024]; size_t m = bchan_drain(&ch, buf, 1024);
                for (size_t k = 0; k < m; k++) tally_add(&t, buf[k]);
            } else {
                for (int k = 0; k < 1024; k++) { uint64_t v; bchan_recv(&ch, &v); tally_add(&t, v); }
            }
        }
        uint64_t t0 = now_ns();
        pthread_t ps[3]; w16_arg_t args[3];
        for (uint64_t p = 0; p < 3; p++) { args[p] = (w16_arg_t){ &ch, ep * 1000000ull + p * pp + 1 }; spawn(&ps[p], w16_prod, &args[p]); }
        tally_t ct = {0, 0, 0};
        for (uint64_t i = 0; i < pp * 3; i++) { uint64_t v; bchan_recv(&ch, &v); tally_add(&ct, v); }
        for (int p = 0; p < 3; p++) pthread_join(ps[p], NULL);
        uint64_t dt = now_ns() - t0;
        if (ep >= 1 && ep <= 3) pre[pn++] = dt;
        if (ep >= 4) post[qn++] = dt;
        tally_merge(&t, ct);
    }
    span_t took = region_end(reg);
    bchan_destroy(&ch);
    sort_u64(pre, pn); sort_u64(post, qn);
    uint64_t pm = pre[pn / 2], qm = post[qn / 2];
    uint64_t ratio = pm ? (qm * 1000) / pm : 0;
    printf("RESULT workload=w16 runtime=pthreads threads=%d mode=%s epochs=%" PRIu64
           " pre_ns=%" PRIu64 " post_ns=%" PRIu64 " ratio_x1000=%" PRIu64
           " elapsed_ns=%" PRIu64 " cpu_ns=%" PRIu64 " checksum=%" PRIu64 "\n",
           threads, do_drain ? "drain" : "control", epochs, pm, qm, ratio, took.wall, took.cpu, tally_ck(t));
    return 0;
}