#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#undef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "blood_sqlite.h"
#include "bsqlite_ext.h"
#include <sqlite3.h>

#define N_ROWS   1024
#define N_WARMUP 100000
#define N_ITERS  1000000
#define N_ROUNDS 5

static volatile int64_t g_sink = 0;

static clockid_t g_clock = CLOCK_THREAD_CPUTIME_ID;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(g_clock, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void die(const char *msg, int rc) {
    fprintf(stderr, "bench_shim: %s (rc=%d)\n", msg, rc);
    exit(1);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static double median(const double *vals, int n) {
    double tmp[N_ROUNDS];
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_dbl);
    return tmp[n / 2];
}

static double run_step_done_native(uint64_t st, int iters, int64_t *sum) {
    int64_t acc = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        acc += bsqlite_step(st);
    }
    uint64_t t1 = now_ns();
    *sum = acc;
    return (double)(t1 - t0) / (double)iters;
}

static double run_step_done_sqlite(sqlite3_stmt *st, int iters, int64_t *sum) {
    int64_t acc = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        acc += sqlite3_step(st);
    }
    uint64_t t1 = now_ns();
    *sum = acc;
    return (double)(t1 - t0) / (double)iters;
}

static double run_full_native(uint64_t st, int iters, int64_t *sum) {
    int64_t acc = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        int64_t k = (int64_t)((i & (N_ROWS - 1)) + 1);
        int64_t v = 0;
        if (bsqlite_bind_int64(st, 1, k) != BSQLITE_OK) die("bs bind", 0);
        if (bsqlite_step(st) != BSQLITE_ROW) die("bs step", 0);
        if (bsqlite_column_int64(st, 0, &v) != BSQLITE_OK) die("bs col", 0);
        if (bsqlite_reset(st) != BSQLITE_OK) die("bs reset", 0);
        acc += v;
    }
    uint64_t t1 = now_ns();
    *sum = acc;
    return (double)(t1 - t0) / (double)iters;
}

static double run_full_sqlite(sqlite3_stmt *st, int iters, int64_t *sum) {
    int64_t acc = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        sqlite3_int64 k = (sqlite3_int64)((i & (N_ROWS - 1)) + 1);
        if (sqlite3_bind_int64(st, 1, k) != SQLITE_OK) die("sq bind", 0);
        if (sqlite3_step(st) != SQLITE_ROW) die("sq step", 0);
        acc += (int64_t)sqlite3_column_int64(st, 0);
        if (sqlite3_reset(st) != SQLITE_OK) die("sq reset", 0);
    }
    uint64_t t1 = now_ns();
    *sum = acc;
    return (double)(t1 - t0) / (double)iters;
}

static double run_scan_native(uint64_t st, int batches, int64_t *sum) {
    int64_t acc = 0;
    uint64_t total_ns = 0;
    for (int b = 0; b < batches; b++) {
        uint64_t t0 = now_ns();
        int32_t rc;
        while ((rc = bsqlite_step(st)) == BSQLITE_ROW) {
            acc++;
        }
        uint64_t t1 = now_ns();
        if (rc != BSQLITE_DONE) die("bs scan step", rc);
        total_ns += (t1 - t0);
        if (bsqlite_reset(st) != BSQLITE_OK) die("bs scan reset", 0);
    }
    *sum = acc;
    return (double)total_ns / (double)(batches * (N_ROWS + 1));
}

static double run_scan_sqlite(sqlite3_stmt *st, int batches, int64_t *sum) {
    int64_t acc = 0;
    uint64_t total_ns = 0;
    for (int b = 0; b < batches; b++) {
        uint64_t t0 = now_ns();
        int rc;
        while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
            acc++;
        }
        uint64_t t1 = now_ns();
        if (rc != SQLITE_DONE) die("sq scan step", rc);
        total_ns += (t1 - t0);
        if (sqlite3_reset(st) != SQLITE_OK) die("sq scan reset", 0);
    }
    *sum = acc;
    return (double)total_ns / (double)(batches * (N_ROWS + 1));
}

static void populate_native(uint64_t db) {
    const char *ddl = "CREATE TABLE kv(id INTEGER PRIMARY KEY, v INTEGER); BEGIN;";
    int32_t rc = bsqlite_exec(db, (const uint8_t *)ddl, strlen(ddl));
    if (rc != BSQLITE_OK) die("bs ddl", rc);
    const char *ins = "INSERT INTO kv VALUES(?1, ?2)";
    uint64_t st = 0;
    rc = bsqlite_prepare(db, (const uint8_t *)ins, strlen(ins), &st);
    if (rc != BSQLITE_OK) die("bs prep ins", rc);
    for (int i = 1; i <= N_ROWS; i++) {
        bsqlite_bind_int64(st, 1, i);
        bsqlite_bind_int64(st, 2, i * 17 + 3);
        if (bsqlite_step(st) != BSQLITE_DONE) die("bs ins step", 0);
        bsqlite_reset(st);
    }
    bsqlite_finalize(st);
    const char *com = "COMMIT;";
    if (bsqlite_exec(db, (const uint8_t *)com, strlen(com)) != BSQLITE_OK) die("bs commit", 0);
}

static void populate_sqlite(sqlite3 *db) {
    int rc = sqlite3_exec(db, "CREATE TABLE kv(id INTEGER PRIMARY KEY, v INTEGER); BEGIN;", NULL, NULL, NULL);
    if (rc != SQLITE_OK) die("sq ddl", rc);
    sqlite3_stmt *st = NULL;
    rc = sqlite3_prepare_v2(db, "INSERT INTO kv VALUES(?1, ?2)", -1, &st, NULL);
    if (rc != SQLITE_OK) die("sq prep ins", rc);
    for (int i = 1; i <= N_ROWS; i++) {
        sqlite3_bind_int64(st, 1, i);
        sqlite3_bind_int64(st, 2, i * 17 + 3);
        if (sqlite3_step(st) != SQLITE_DONE) die("sq ins step", 0);
        sqlite3_reset(st);
    }
    sqlite3_finalize(st);
    if (sqlite3_exec(db, "COMMIT;", NULL, NULL, NULL) != SQLITE_OK) die("sq commit", 0);
}

static double min_val(const double *vals, int n) {
    double m = vals[0];
    for (int i = 1; i < n; i++) {
        if (vals[i] < m) m = vals[i];
    }
    return m;
}

static void report(const char *name, const double nat[N_ROUNDS], const double nm[N_ROUNDS], const double fm[N_ROUNDS]) {
    double d_nm[N_ROUNDS], d_fm[N_ROUNDS];
    for (int r = 0; r < N_ROUNDS; r++) {
        d_nm[r] = nm[r] - nat[r];
        d_fm[r] = fm[r] - nat[r];
    }
    double m_nat = median(nat, N_ROUNDS);
    double m_nm = median(nm, N_ROUNDS);
    double m_fm = median(fm, N_ROUNDS);
    printf("%-16s med: nat=%6.2f nm=%6.2f (d=%+6.2f) fm=%6.2f (d=%+6.2f) | min: nat=%6.2f nm=%6.2f (d=%+6.2f) fm=%6.2f (d=%+6.2f)\n",
           name, m_nat, m_nm, median(d_nm, N_ROUNDS), m_fm, median(d_fm, N_ROUNDS),
           min_val(nat, N_ROUNDS), min_val(nm, N_ROUNDS), min_val(nm, N_ROUNDS) - min_val(nat, N_ROUNDS),
           min_val(fm, N_ROUNDS), min_val(fm, N_ROUNDS) - min_val(nat, N_ROUNDS));
}

int main(int argc, char **argv) {
    const char *clk_name = "thread_cpu";
    if (argc > 1 && strcmp(argv[1], "--wall") == 0) {
        g_clock = CLOCK_MONOTONIC;
        clk_name = "monotonic";
    }
    uint64_t bs_db = 0;
    const char *mem = ":memory:";
    int32_t rc = bsqlite_open((const uint8_t *)mem, strlen(mem), BSQLITE_OPEN_WRITER, &bs_db);
    if (rc != BSQLITE_OK) die("bs open", rc);
    populate_native(bs_db);

    sqlite3 *nm_db = NULL, *fm_db = NULL;
    if (sqlite3_open_v2(":memory:", &nm_db,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL) != SQLITE_OK) {
        die("nm open", 1);
    }
    if (sqlite3_open_v2(":memory:", &fm_db,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL) != SQLITE_OK) {
        die("fm open", 1);
    }
    populate_sqlite(nm_db);
    populate_sqlite(fm_db);

    const char *pk_sql = "SELECT v FROM kv WHERE id = ?1";
    const char *scan_sql = "SELECT v FROM kv";

    uint64_t bs_pk = 0, bs_scan = 0;
    sqlite3_stmt *nm_pk = NULL, *fm_pk = NULL, *nm_scan = NULL, *fm_scan = NULL;
    if (bsqlite_prepare(bs_db, (const uint8_t *)pk_sql, strlen(pk_sql), &bs_pk) != BSQLITE_OK) die("bs prep pk", 0);
    if (bsqlite_prepare(bs_db, (const uint8_t *)scan_sql, strlen(scan_sql), &bs_scan) != BSQLITE_OK) die("bs prep scan", 0);
    if (sqlite3_prepare_v2(nm_db, pk_sql, -1, &nm_pk, NULL) != SQLITE_OK) die("nm prep pk", 0);
    if (sqlite3_prepare_v2(fm_db, pk_sql, -1, &fm_pk, NULL) != SQLITE_OK) die("fm prep pk", 0);
    if (sqlite3_prepare_v2(nm_db, scan_sql, -1, &nm_scan, NULL) != SQLITE_OK) die("nm prep scan", 0);
    if (sqlite3_prepare_v2(fm_db, scan_sql, -1, &fm_scan, NULL) != SQLITE_OK) die("fm prep scan", 0);

    int64_t s0 = 0, s1 = 0, s2 = 0;

    /* 1. step_done (isolated step returning DONE) */
    bsqlite_bind_int64(bs_pk, 1, 1);
    bsqlite_step(bs_pk);
    bsqlite_step(bs_pk);
    sqlite3_bind_int64(nm_pk, 1, 1);
    sqlite3_step(nm_pk);
    sqlite3_step(nm_pk);
    sqlite3_bind_int64(fm_pk, 1, 1);
    sqlite3_step(fm_pk);
    sqlite3_step(fm_pk);

    (void)run_step_done_native(bs_pk, N_WARMUP, &s0);
    (void)run_step_done_sqlite(nm_pk, N_WARMUP, &s1);
    (void)run_step_done_sqlite(fm_pk, N_WARMUP, &s2);

    double sd_nat[N_ROUNDS], sd_nm[N_ROUNDS], sd_fm[N_ROUNDS];
    for (int r = 0; r < N_ROUNDS; r++) {
        for (int p = 0; p < 3; p++) {
            int who = (r + p) % 3;
            if (who == 0) sd_nat[r] = run_step_done_native(bs_pk, N_ITERS, &s0);
            else if (who == 1) sd_nm[r] = run_step_done_sqlite(nm_pk, N_ITERS, &s1);
            else sd_fm[r] = run_step_done_sqlite(fm_pk, N_ITERS, &s2);
        }
        if (s0 != s1 || s1 != s2) die("step_done sum mismatch", r);
    }
    g_sink ^= s0;

    bsqlite_reset(bs_pk);
    sqlite3_reset(nm_pk);
    sqlite3_reset(fm_pk);

    /* 2. step_scan (isolated step returning ROW across 1024-row scan, ~1M steps) */
    int scan_batches = N_ITERS / N_ROWS;
    (void)run_scan_native(bs_scan, 50, &s0);
    (void)run_scan_sqlite(nm_scan, 50, &s1);
    (void)run_scan_sqlite(fm_scan, 50, &s2);

    double sc_nat[N_ROUNDS], sc_nm[N_ROUNDS], sc_fm[N_ROUNDS];
    for (int r = 0; r < N_ROUNDS; r++) {
        for (int p = 0; p < 3; p++) {
            int who = (r + p) % 3;
            if (who == 0) sc_nat[r] = run_scan_native(bs_scan, scan_batches, &s0);
            else if (who == 1) sc_nm[r] = run_scan_sqlite(nm_scan, scan_batches, &s1);
            else sc_fm[r] = run_scan_sqlite(fm_scan, scan_batches, &s2);
        }
        if (s0 != s1 || s1 != s2) die("step_scan sum mismatch", r);
    }
    g_sink ^= s0;

    /* 3. full_pk (bind_int64 + step + column_int64 + reset, 1M iters) */
    (void)run_full_native(bs_pk, N_WARMUP, &s0);
    (void)run_full_sqlite(nm_pk, N_WARMUP, &s1);
    (void)run_full_sqlite(fm_pk, N_WARMUP, &s2);

    double fp_nat[N_ROUNDS], fp_nm[N_ROUNDS], fp_fm[N_ROUNDS];
    for (int r = 0; r < N_ROUNDS; r++) {
        for (int p = 0; p < 3; p++) {
            int who = (r + p) % 3;
            if (who == 0) fp_nat[r] = run_full_native(bs_pk, N_ITERS, &s0);
            else if (who == 1) fp_nm[r] = run_full_sqlite(nm_pk, N_ITERS, &s1);
            else fp_fm[r] = run_full_sqlite(fm_pk, N_ITERS, &s2);
        }
        if (s0 != s1 || s1 != s2) die("full_pk sum mismatch", r);
    }
    g_sink ^= s0;

    printf("bench_shim: clock=%s iters=%d rounds=%d rows=%d\n", clk_name, N_ITERS, N_ROUNDS, N_ROWS);
    report("step_done", sd_nat, sd_nm, sd_fm);
    report("step_scan", sc_nat, sc_nm, sc_fm);
    report("full_pk_lookup", fp_nat, fp_nm, fp_fm);

    bsqlite_finalize(bs_scan);
    bsqlite_finalize(bs_pk);
    bsqlite_close(bs_db);
    sqlite3_finalize(nm_scan);
    sqlite3_finalize(nm_pk);
    sqlite3_close(nm_db);
    sqlite3_finalize(fm_scan);
    sqlite3_finalize(fm_pk);
    sqlite3_close(fm_db);
    return 0;
}
