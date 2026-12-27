#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * bench_v2.c: 23-family bsqlite vs SQLite benchmark harness.
 *
 * One source, three builds:
 *   -DMODE_BSQLITE -DHAS_B6     worker linked against libbsqlite.so
 *   -DMODE_SQLITE -DHAS_B6      worker linked against libsqlite3 (cfg: stock | tuned | mmap)
 *   -DMODE_DRIVER               builds fixtures, runs every worker each round, verifies, reports
 *
 * Environment:
 *   BENCH_BSQLITE_DIR           work directory for fixtures and preserved databases (default: ./out/work)
 *   BENCH_BSQLITE_BIN_DIR       directory containing worker binaries (default: driver executable directory)
 *   BENCH_BSQLITE_TSV           output path for TSV summary (default: <BENCH_BSQLITE_DIR>/bench_v2_results.tsv)
 *   BENCH_V2_CPU                CPU spec for taskset pinning, or "none" to disable (default: 2 if >2 CPUs, else 0)
 *   BENCH_V2_SQ_MUTEX           SQLite open mutex mode: fullmutex (default) or nomutex
 *   BENCH_V2_PERTURB            negative control: <cksum|drop|neg|wrong|empty>:<cell>
 *   BENCH_V2_PERTURB_TAG        engine tag targeted by BENCH_V2_PERTURB (e.g. bsqlite)
 *
 * Worker argv: <cfg> <tag>. Worker stdout protocol:
 *   CONFIG <text> | RESULT <cell> <ns> <digest> | SKIP <cell> <reason> | END <lines>
 * Driver argv: [rounds [work_dir]].
 *
 * Verification layers (a wrong, empty or missing result cannot pass):
 *   1. Every timed loop digests its rows with a chained, non-cancelling mix that includes the
 *      column count, the row count and DONE; repeated loops require each iteration's digest to
 *      equal iteration 0's.
 *   2. Every cell's digest is compared in-worker against an oracle computed in C from the
 *      fixture generators (exit 4 on mismatch).
 *   3. The driver requires exactly one RESULT, or an allowed SKIP, per (engine, cell, round), a
 *      positive finite timing, and identical digests across engines and rounds (reference:
 *      sq_stock round 1).
 *   4. Write cells keep their database. The driver re-digests it with SQLite, runs
 *      PRAGMA integrity_check, checks CREATE INDEX through sqlite_master, EXPLAIN QUERY PLAN and
 *      INDEXED BY vs NOT INDEXED, and checks that VACUUM shrank the file with no free pages.
 * Elapsed time is always stored in its own statement before any verification query runs.
 */

#define BP_MAX 4096
#define MAYBE_UNUSED __attribute__((unused)) /* shared by worker and driver builds */

static char g_work_dir[BP_MAX / 2];
static char g_out_root[BP_MAX / 2 + 32];

static void path_join2(char *dst, size_t cap, const char *a, const char *b) {
    int n = snprintf(dst, cap, "%s/%s", a, b);
    if (n < 0 || (size_t)n >= cap) {
        fprintf(stderr, "path too long: %s/%s\n", a, b);
        exit(2);
    }
}

static void path_sfx(char *dst, size_t cap, const char *a, const char *sfx) {
    int n = snprintf(dst, cap, "%s%s", a, sfx);
    if (n < 0 || (size_t)n >= cap) {
        fprintf(stderr, "path too long: %s%s\n", a, sfx);
        exit(2);
    }
}

MAYBE_UNUSED static void work_path(char *dst, size_t cap, const char *name) {
    path_join2(dst, cap, g_work_dir, name);
}

static void mkdir_p(const char *path) {
    char tmp[BP_MAX];
    if (!path || !path[0]) {
        fprintf(stderr, "empty directory path\n");
        exit(2);
    }
    int n = snprintf(tmp, sizeof(tmp), "%s", path);
    if (n < 0 || (size_t)n >= sizeof(tmp)) {
        fprintf(stderr, "directory path too long: %s\n", path);
        exit(2);
    }
    while (n > 1 && tmp[n - 1] == '/') tmp[--n] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { perror(tmp); exit(2); }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { perror(tmp); exit(2); }
}

static void init_work_dir(const char *arg_dir) {
    const char *env = getenv("BENCH_BSQLITE_DIR");
    const char *src = (env && env[0]) ? env : ((arg_dir && arg_dir[0]) ? arg_dir : "./out/work");
    size_t len = strlen(src);
    while (len > 1 && src[len - 1] == '/') len--;
    if (len == 0 || len >= sizeof(g_work_dir)) {
        fprintf(stderr, "BENCH_BSQLITE_DIR is empty or too long\n");
        exit(2);
    }
    memcpy(g_work_dir, src, len);
    g_work_dir[len] = '\0';
    path_join2(g_out_root, sizeof(g_out_root), g_work_dir, "preserved");
    mkdir_p(g_work_dir);
    mkdir_p(g_out_root);
}

MAYBE_UNUSED static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

MAYBE_UNUSED static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

MAYBE_UNUSED static void copy_file(const char *src, const char *dst) {
    int in = open(src, O_RDONLY);
    if (in < 0) { perror(src); exit(2); }
    int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out < 0) { perror(dst); exit(2); }
    char buf[65536];
    ssize_t n;
    while ((n = read(in, buf, sizeof(buf))) > 0) {
        ssize_t off = 0;
        while (off < n) {
            ssize_t w = write(out, buf + off, (size_t)(n - off));
            if (w < 0) { perror(dst); exit(2); }
            off += w;
        }
    }
    if (n < 0) { perror(src); exit(2); }
    close(in);
    close(out);
}

static void rm_db(const char *p) {
    char buf[BP_MAX];
    unlink(p);
    path_sfx(buf, sizeof(buf), p, "-wal"); unlink(buf);
    path_sfx(buf, sizeof(buf), p, "-shm"); unlink(buf);
    path_sfx(buf, sizeof(buf), p, "-journal"); unlink(buf);
}

MAYBE_UNUSED static void mkdir_one(const char *p) {
    if (mkdir(p, 0755) != 0 && errno != EEXIST) { perror(p); exit(2); }
}

/* ---------------- fixture generators (single source of truth for fixtures and oracles) ---------------- */

static inline int64_t item_kind(int64_t id) { return (id - 1) % 100; }
static inline int64_t item_score(int64_t id) { return ((id * 48271LL) % 100003LL) - 50000; }
static inline int64_t item_val(int64_t id) { return (id * 1103515245LL + 12345LL) & 0x7fffffffLL; }
/* WAL fixtures bump id 42 by 7 before measuring (one committed, uncheckpointed frame). */
MAYBE_UNUSED static inline int64_t item_val_b(int64_t id, bool bump42) { return item_val(id) + ((bump42 && id == 42) ? 7 : 0); }

/* IN / NOT IN: keys hold 30 of the 100 kinds, so IN = 30,000 rows and NOT IN = 70,000 rows. */
#define N_KEYS 30
MAYBE_UNUSED static inline int64_t key_at(int i) { return (int64_t)i * 3; }
MAYBE_UNUSED static inline bool kind_in_keys(int64_t kind) { return kind % 3 == 0 && kind < 3 * N_KEYS; }

/* JOIN: a = 10,000 rows over 1,000 kinds (10 per kind). b = 1,000 rows whose keys repeat
   (kinds 0..299 twice), appear once (300..599), never appear (600..999 stay unmatched on the left)
   or match nothing (100 rows with keys >= 5,000). Dropping the JOIN changes COUNT(*) and SUM. */
#define A_ROWS 10000
#define B_ROWS 1000
static inline int64_t a_kind(int64_t i) { return (i - 1) % 1000; }
static inline int64_t a_val(int64_t i) { return (i * 17) % 10000; }
static inline int64_t b_k(int64_t i) { return i <= 900 ? (i - 1) % 600 : 5000 + i; }

/* GROUP BY cardinality probe: gb(id, g100, g512, g513, val), 100,000 rows, gN = (id - 1) % N. */
#define GB_ROWS 100000

/* WINDOW family slice over items(1..WIN_ROWS): 1,000 rows, 100 kinds (10 rows per kind). */
#define WIN_ROWS 1000

/* ---------------- digests ---------------- */

#define DG_BASIS 0xcbf29ce484222325ULL
#define DG_PRIME 0x100000001b3ULL
#define DG_DONE 0x444f4e45ULL
static inline uint64_t dg_mix(uint64_t h, uint64_t v) { return (h ^ v) * DG_PRIME; }
static inline uint64_t dg_fmix(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}
static inline uint64_t dg_final(uint64_t h, uint64_t rows) { return dg_fmix(dg_mix(dg_mix(h, rows), DG_DONE)); }
/* Typed row (verification digests): column count, then (type, value) per column. */
MAYBE_UNUSED static inline void dg_typed_row(uint64_t *h, int nc, const int64_t *v) {
    *h = dg_mix(*h, (uint64_t)nc);
    for (int c = 0; c < nc; c++) *h = dg_mix(dg_mix(*h, 1), (uint64_t)v[c]);
}

/* Verification queries per write cell (run untimed after the measurement). */
#define Q_W "SELECT id, kind, score, val FROM w ORDER BY id"
#define Q_ITEMS "SELECT id, kind, score, val FROM items ORDER BY id"
#define Q_V "SELECT id, kind, score, val, length(pad) FROM v ORDER BY id"
#define Q_IDX_MASTER "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_score' AND tbl_name = 'items'"
#define Q_IDX_RANGE "SELECT id, score FROM items WHERE score BETWEEN -2000 AND 2000 ORDER BY score"
#define Q_ITEMS_AGG "SELECT COUNT(*), SUM(val), SUM(score) FROM items"
#define IDX_LO (-2000)
#define IDX_HI 2000

typedef struct { const char *cell; const char *q[3]; } VSpec;
static const VSpec VSPECS[] = {
    {"mem_ins10k_app", {Q_W, NULL, NULL}},
    {"mem_ins10k_rnd", {Q_W, NULL, NULL}},
    {"mem_upd10k_plain", {Q_ITEMS, NULL, NULL}},
    {"mem_upd10k_add", {Q_ITEMS, NULL, NULL}},
    {"mem_del10k", {Q_ITEMS, NULL, NULL}},
    {"wal_ins10k_app", {Q_W, NULL, NULL}},
    {"wal_ins10k_rnd", {Q_W, NULL, NULL}},
    {"wal_upd10k_plain", {Q_W, NULL, NULL}},
    {"wal_upd10k_add", {Q_W, NULL, NULL}},
    {"wal_del10k", {Q_W, NULL, NULL}},
    {"wal_ac_ins1k", {Q_W, NULL, NULL}},
    {"wal_ac_ins1k_sync_off", {Q_W, NULL, NULL}},
    {"wal_ac_ins1k_excl", {Q_W, NULL, NULL}},
    {"vacuum_delete_40k", {Q_V, NULL, NULL}},
    {"create_index_50k", {Q_IDX_MASTER, Q_IDX_RANGE, Q_ITEMS_AGG}},
    {"upd_20k_spilled", {Q_W, NULL, NULL}},
};

static const VSpec *vspec_find(const char *cell) {
    for (size_t i = 0; i < sizeof(VSPECS) / sizeof(VSPECS[0]); i++)
        if (strcmp(VSPECS[i].cell, cell) == 0) return &VSPECS[i];
    fprintf(stderr, "no verification spec for %s\n", cell);
    exit(2);
}

/* ---------------- engines ---------------- */

#if defined(MODE_BSQLITE)
#include "blood_sqlite.h"

typedef uint64_t Db;
typedef uint64_t Stmt;

static void bdie(const char *w, int32_t rc, uint64_t h) {
    char msg[512] = {0};
    if (rc == BSQLITE_TRAP) {
        fprintf(stderr, "BSQLITE TRAP at %s: code=%d msg=%s\n", w, blood_last_trap_code(),
                blood_last_trap_msg() ? blood_last_trap_msg() : "");
    } else {
        if (h) {
            uint64_t need = 0;
            if (bsqlite_errmsg(h, (uint8_t *)msg, sizeof(msg) - 1, &need) == BSQLITE_OK) {
                if (need >= sizeof(msg)) need = sizeof(msg) - 1;
                msg[need] = 0;
            }
        }
        fprintf(stderr, "BSQLITE ERR at %s: rc=%d msg=%s\n", w, rc, msg);
    }
    exit(2);
}
static inline void eng_init(const char *cfg) {
    (void)cfg;
    if (blood_thread_enter() != 0) exit(2);
    if (bsqlite_abi_version() != 1) exit(2);
}
static inline void eng_fini(void) { blood_thread_leave(); }
static inline uint64_t eng_abi_ver(void) { return bsqlite_abi_version(); }
static inline uint64_t eng_abi_expect(void) { return 1; }
static void eng_print_config(const char *cfg, const char *tag) {
    printf("CONFIG %s: bsqlite abi=%u cfg=%s (one active execution per connection; open flags READONLY=1 / WRITER=6)\n",
           tag, bsqlite_abi_version(), cfg);
}
static inline void eng_open(const char *path, bool ro, bool wal, Db *db) {
    (void)wal;
    int32_t rc = bsqlite_open((const uint8_t *)path, strlen(path),
                              ro ? BSQLITE_OPEN_READONLY : BSQLITE_OPEN_WRITER, db);
    if (rc != BSQLITE_OK) bdie(path, rc, 0);
}
static inline void eng_open_image_ro(const uint8_t *img, size_t len, Db *db) {
    int32_t rc = bsqlite_open_image(img, len, BSQLITE_OPEN_READONLY, db);
    if (rc != BSQLITE_OK) bdie("open_image", rc, 0);
}
static inline void eng_close(Db db) {
    int32_t rc = bsqlite_close(db);
    if (rc != BSQLITE_OK) bdie("close", rc, db);
}
static inline void eng_exec(Db db, const char *sql) {
    int32_t rc = bsqlite_exec(db, (const uint8_t *)sql, strlen(sql));
    if (rc != BSQLITE_OK) bdie(sql, rc, db);
}
static inline void eng_prep(Db db, const char *sql, Stmt *st) {
    int32_t rc = bsqlite_prepare(db, (const uint8_t *)sql, strlen(sql), st);
    if (rc != BSQLITE_OK) bdie(sql, rc, db);
}
static inline void eng_fin(Stmt st) {
    int32_t rc = bsqlite_finalize(st);
    if (rc != BSQLITE_OK) bdie("finalize", rc, 0);
}
static inline void eng_bind_i64(Stmt st, int idx, int64_t v) {
    int32_t rc = bsqlite_bind_int64(st, (uint32_t)idx, v);
    if (rc != BSQLITE_OK) bdie("bind_i64", rc, 0);
}
static inline int eng_step(Stmt st) {
    int32_t rc = bsqlite_step(st);
    if (rc == BSQLITE_ROW) return 1;
    if (rc == BSQLITE_DONE) return 0;
    bdie("step", rc, 0);
    return -1;
}
static inline void eng_reset(Stmt st) {
    int32_t rc = bsqlite_reset(st);
    if (rc != BSQLITE_OK) bdie("reset", rc, 0);
}
static inline int64_t eng_col_i64(Stmt st, int col) {
    int64_t v = 0;
    int32_t rc = bsqlite_column_int64(st, (uint32_t)col, &v);
    if (rc != BSQLITE_OK) bdie("col_i64", rc, 0);
    return v;
}
static inline int eng_col_count(Stmt st) {
    uint32_t n = 0;
    int32_t rc = bsqlite_column_count(st, &n);
    if (rc != BSQLITE_OK) bdie("column_count", rc, 0);
    return (int)n;
}
static inline int eng_col_type(Stmt st, int col) {
    uint32_t t = 0;
    int32_t rc = bsqlite_column_type(st, (uint32_t)col, &t);
    if (rc != BSQLITE_OK) bdie("column_type", rc, 0);
    return (int)t; /* BSQLITE_INTEGER..BSQLITE_NULL share SQLite's 1..5 numbering */
}
#elif defined(MODE_SQLITE) || defined(MODE_DRIVER)
#include <sqlite3.h>

typedef sqlite3 *Db;
typedef sqlite3_stmt *Stmt;
static int g_sq_cfg = 0; /* 0=stock, 1=tuned (mmap_size=0), 2=mmap (mmap_size=268435456) */
static int g_sq_mutex = SQLITE_OPEN_FULLMUTEX;

static void sdie(const char *w, int rc, sqlite3 *db) {
    fprintf(stderr, "SQLITE ERR at %s: rc=%d msg=%s\n", w, rc, db ? sqlite3_errmsg(db) : sqlite3_errstr(rc));
    exit(2);
}
MAYBE_UNUSED static inline void eng_init(const char *cfg) {
    if (strcmp(cfg, "tuned") == 0) g_sq_cfg = 1;
    else if (strcmp(cfg, "mmap") == 0) g_sq_cfg = 2;
    else if (strcmp(cfg, "stock") == 0 || strcmp(cfg, "default") == 0) g_sq_cfg = 0;
    else { fprintf(stderr, "unknown sqlite cfg %s\n", cfg); exit(2); }
    const char *m = getenv("BENCH_V2_SQ_MUTEX");
    if (m && strcmp(m, "nomutex") == 0) g_sq_mutex = SQLITE_OPEN_NOMUTEX;
}
MAYBE_UNUSED static inline void eng_fini(void) {}
MAYBE_UNUSED static inline uint64_t eng_abi_ver(void) { return (uint64_t)sqlite3_libversion_number(); }
MAYBE_UNUSED static inline uint64_t eng_abi_expect(void) { return (uint64_t)SQLITE_VERSION_NUMBER; }
static void sq_exec_ok(sqlite3 *db, const char *sql) {
    int rc = sqlite3_exec(db, sql, NULL, NULL, NULL);
    if (rc != SQLITE_OK) sdie(sql, rc, db);
}
static void apply_sq_pragmas(sqlite3 *db, bool ro) {
    if (g_sq_cfg >= 1) {
        sq_exec_ok(db, "PRAGMA cache_size=-65536;");
        sq_exec_ok(db, "PRAGMA temp_store=MEMORY;");
        if (!ro) sq_exec_ok(db, "PRAGMA synchronous=NORMAL;");
        sq_exec_ok(db, g_sq_cfg == 2 ? "PRAGMA mmap_size=268435456;" : "PRAGMA mmap_size=0;");
    }
}
static inline void eng_open(const char *path, bool ro, bool wal, Db *db) {
    (void)wal;
    int flags = (ro ? SQLITE_OPEN_READONLY : (SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)) | g_sq_mutex;
    int rc = sqlite3_open_v2(path, db, flags, NULL);
    if (rc != SQLITE_OK) sdie(path, rc, *db);
    apply_sq_pragmas(*db, ro);
}
MAYBE_UNUSED static inline void eng_open_image_ro(const uint8_t *img, size_t len, Db *db) {
    int rc = sqlite3_open_v2(":memory:", db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | g_sq_mutex, NULL);
    if (rc != SQLITE_OK) sdie("open_mem_deser", rc, *db);
    unsigned char *copy = sqlite3_malloc64((sqlite3_uint64)len);
    if (!copy) abort();
    memcpy(copy, img, len);
    rc = sqlite3_deserialize(*db, "main", copy, (sqlite3_int64)len, (sqlite3_int64)len,
                             SQLITE_DESERIALIZE_FREEONCLOSE | SQLITE_DESERIALIZE_READONLY);
    if (rc != SQLITE_OK) sdie("deserialize", rc, *db);
    apply_sq_pragmas(*db, true);
}
static inline void eng_close(Db db) {
    int rc = sqlite3_close(db);
    if (rc != SQLITE_OK) sdie("close", rc, db);
}
static inline void eng_exec(Db db, const char *sql) { sq_exec_ok(db, sql); }
static inline void eng_prep(Db db, const char *sql, Stmt *st) {
    int rc = sqlite3_prepare_v2(db, sql, -1, st, NULL);
    if (rc != SQLITE_OK) sdie(sql, rc, db);
}
static inline void eng_fin(Stmt st) {
    int rc = sqlite3_finalize(st);
    if (rc != SQLITE_OK) sdie("finalize", rc, NULL);
}
static inline void eng_bind_i64(Stmt st, int idx, int64_t v) {
    int rc = sqlite3_bind_int64(st, idx, v);
    if (rc != SQLITE_OK) sdie("bind_i64", rc, NULL);
}
static inline int eng_step(Stmt st) {
    int rc = sqlite3_step(st);
    if (rc == SQLITE_ROW) return 1;
    if (rc == SQLITE_DONE) return 0;
    sdie("step", rc, sqlite3_db_handle(st));
    return -1;
}
static inline void eng_reset(Stmt st) {
    int rc = sqlite3_reset(st);
    if (rc != SQLITE_OK) sdie("reset", rc, NULL);
}
static inline int64_t eng_col_i64(Stmt st, int col) { return sqlite3_column_int64(st, col); }
static inline int eng_col_count(Stmt st) { return sqlite3_column_count(st); }
static inline int eng_col_type(Stmt st, int col) { return sqlite3_column_type(st, col); }
static int64_t sq_pragma_i64(sqlite3 *db, const char *sql) {
    Stmt st;
    eng_prep(db, sql, &st);
    if (eng_step(st) != 1) sdie(sql, SQLITE_ERROR, db);
    int64_t v = sqlite3_column_int64(st, 0);
    eng_fin(st);
    return v;
}
MAYBE_UNUSED static void eng_print_config(const char *cfg, const char *tag) {
    char p[BP_MAX];
    work_path(p, sizeof(p), "v2_cfg_probe.db");
    rm_db(p);
    Db db;
    eng_open(p, false, false, &db);
    printf("CONFIG %s: sqlite %s threadsafe=%d cfg=%s open_flags=%s|%s cache_size=%" PRId64
           " temp_store=%" PRId64 " synchronous(rw)=%" PRId64 " mmap_size=%" PRId64 "\n",
           tag, sqlite3_libversion(), sqlite3_threadsafe(), cfg, "READWRITE|CREATE (READONLY for RO)",
           g_sq_mutex == SQLITE_OPEN_NOMUTEX ? "NOMUTEX" : "FULLMUTEX",
           sq_pragma_i64(db, "PRAGMA cache_size"), sq_pragma_i64(db, "PRAGMA temp_store"),
           sq_pragma_i64(db, "PRAGMA synchronous"), sq_pragma_i64(db, "PRAGMA mmap_size"));
    eng_close(db);
    rm_db(p);
}
#endif

/* Typed digest of a whole result: used for untimed verification by workers and the driver alike. */
static uint64_t digest_sql(Db db, const char *sql) {
    Stmt st;
    eng_prep(db, sql, &st);
    int nc = eng_col_count(st);
    uint64_t h = DG_BASIS, nr = 0;
    while (eng_step(st) == 1) {
        nr++;
        h = dg_mix(h, (uint64_t)nc);
        for (int c = 0; c < nc; c++) {
            int t = eng_col_type(st, c);
            h = dg_mix(h, (uint64_t)t);
            if (t == 1) h = dg_mix(h, (uint64_t)eng_col_i64(st, c));
            else if (t != 5) { fprintf(stderr, "verification query returned type %d: %s\n", t, sql); exit(2); }
        }
    }
    eng_fin(st);
    return dg_final(h, nr);
}

static uint64_t cell_digest(Db db, const char *cell) {
    const VSpec *v = vspec_find(cell);
    uint64_t h = DG_BASIS;
    for (int i = 0; i < 3 && v->q[i]; i++) h = dg_mix(h, digest_sql(db, v->q[i]));
    return h;
}
#if defined(MODE_BSQLITE) || defined(MODE_SQLITE)
/* ======================================= worker ======================================= */

static const char *g_tag = "untagged";
static char g_outdir[BP_MAX - 256];
static int g_lines = 0;

static bool perturb(const char *kind, const char *cell) {
    const char *p = getenv("BENCH_V2_PERTURB");
    const char *t = getenv("BENCH_V2_PERTURB_TAG");
    if (!p || !t || strcmp(t, g_tag) != 0) return false;
    size_t kl = strlen(kind);
    return strncmp(p, kind, kl) == 0 && p[kl] == ':' && strcmp(p + kl + 1, cell) == 0;
}

static void emit(const char *cell, double ns, uint64_t ck) {
    if (perturb("drop", cell)) return;
    if (perturb("neg", cell)) ns = -1.0;
    if (perturb("cksum", cell)) ck ^= 1;
    printf("RESULT %s %.3f %016" PRIx64 "\n", cell, ns, ck);
    fflush(stdout);
    g_lines++;
}

#if !defined(HAS_B6)
static void emit_skip(const char *cell, const char *why) {
    printf("SKIP %s %s\n", cell, why);
    fflush(stdout);
    g_lines++;
}
#endif

static void oracle_check(const char *cell, const char *what, uint64_t got, uint64_t want) {
    if (got == want) return;
    fprintf(stderr, "ORACLE MISMATCH %s (%s) engine=%s got=%016" PRIx64 " want=%016" PRIx64 "\n",
            cell, what, g_tag, got, want);
    exit(4);
}

/* Keep the measured database for the driver's external SQLite verification. */
static void preserve_db(const char *src, const char *cell) {
    char dst[BP_MAX], a[BP_MAX], b[BP_MAX];
    int n = snprintf(dst, sizeof(dst), "%s/%s.db", g_outdir, cell);
    if (n < 0 || (size_t)n >= sizeof(dst)) { fprintf(stderr, "preserve path too long\n"); exit(2); }
    rm_db(dst);
    if (rename(src, dst) != 0) { perror("preserve rename"); exit(2); }
    const char *sfx[2] = {"-wal", "-journal"};
    for (int i = 0; i < 2; i++) {
        path_sfx(a, sizeof(a), src, sfx[i]);
        path_sfx(b, sizeof(b), dst, sfx[i]);
        if (access(a, F_OK) == 0 && rename(a, b) != 0) { perror("preserve rename"); exit(2); }
    }
    path_sfx(a, sizeof(a), src, "-shm");
    unlink(a);
}

/* -------- oracles computed from the generators -------- */

static uint64_t exp_row(int n, const int64_t *v) {
    uint64_t h = dg_mix(DG_BASIS, (uint64_t)n);
    for (int i = 0; i < n; i++) h = dg_mix(h, (uint64_t)v[i]);
    return dg_final(h, 1);
}
static uint64_t exp_row1(int64_t a) { return exp_row(1, &a); }
static uint64_t exp_row2(int64_t a, int64_t b) { int64_t v[2] = {a, b}; return exp_row(2, v); }

/* Unordered result of (group, COUNT(*), SUM(val)) over ids 1..n grouped by (id - 1) % groups. */
static uint64_t exp_groups(int64_t n, int64_t groups, bool bump42) {
    int64_t *gc = calloc((size_t)groups, sizeof(int64_t)), *gs = calloc((size_t)groups, sizeof(int64_t));
    if (!gc || !gs) abort();
    for (int64_t id = 1; id <= n; id++) { gc[(id - 1) % groups]++; gs[(id - 1) % groups] += item_val_b(id, bump42); }
    uint64_t acc = 0;
    for (int64_t g = 0; g < groups; g++) {
        uint64_t rh = dg_mix(DG_BASIS, 3);
        rh = dg_mix(dg_mix(dg_mix(rh, (uint64_t)g), (uint64_t)gc[g]), (uint64_t)gs[g]);
        acc += dg_fmix(rh);
    }
    free(gc); free(gs);
    return dg_final(dg_mix(DG_BASIS, acc), (uint64_t)groups);
}

typedef struct { uint64_t count, sum, filt, group_by, in_cnt, notin_cnt, join; } AggExpect;
static void agg_expect(AggExpect *x, bool bump42) {
    int64_t cnt = 0, sum = 0, fn = 0, fs = 0, in = 0, notin = 0;
    for (int64_t id = 1; id <= 100000; id++) {
        int64_t v = item_val_b(id, bump42), k = item_kind(id);
        cnt++; sum += v;
        if (k == 3 && item_score(id) > 50) { fn++; fs += v; }
        if (kind_in_keys(k)) in++; else notin++;
    }
    int64_t jc = 0, js = 0;
    for (int64_t i = 1; i <= B_ROWS; i++) {
        int64_t k = b_k(i);
        for (int64_t a = 1; a <= A_ROWS; a++) if (a_kind(a) == k) { jc++; js += a_val(a); }
    }
    x->count = exp_row1(cnt);
    x->sum = exp_row1(sum);
    x->filt = exp_row2(fn, fs);
    x->group_by = exp_groups(100000, 100, bump42);
    x->in_cnt = exp_row1(in);
    x->notin_cnt = exp_row1(notin);
    x->join = exp_row2(jc, js);
}

typedef struct { int64_t score, id; } SI;
static int cmp_si(const void *a, const void *b) {
    const SI *x = a, *y = b;
    return (x->score > y->score) - (x->score < y->score);
}
/* Ordered (id, val) rows of items(1..max_id) [WHERE kind = kind_filter] ORDER BY score [DESC] [LIMIT]. */
static uint64_t exp_order(int64_t max_id, int64_t kind_filter, bool desc, int64_t limit) {
    SI *arr = malloc((size_t)max_id * sizeof(SI));
    if (!arr) abort();
    int64_t n = 0;
    for (int64_t id = 1; id <= max_id; id++)
        if (kind_filter < 0 || item_kind(id) == kind_filter) arr[n++] = (SI){item_score(id), id};
    qsort(arr, (size_t)n, sizeof(SI), cmp_si);
    if (limit <= 0 || limit > n) limit = n;
    uint64_t h = DG_BASIS;
    for (int64_t j = 0; j < limit; j++) {
        int64_t id = desc ? arr[n - 1 - j].id : arr[j].id;
        h = dg_mix(dg_mix(dg_mix(h, 2), (uint64_t)id), (uint64_t)item_val(id));
    }
    free(arr);
    return dg_final(h, (uint64_t)limit);
}

typedef struct { int64_t kind, score, id; } KSI;
static int cmp_ksi(const void *a, const void *b) {
    const KSI *x = a, *y = b;
    if (x->kind != y->kind) return (x->kind > y->kind) - (x->kind < y->kind);
    if (x->score != y->score) return (y->score > x->score) - (y->score < x->score);
    return (x->id > y->id) - (x->id < y->id);
}
typedef struct { uint64_t count_page, row_number, prefix_sum, sliding_100; } WinExpect;
static void win_expect(WinExpect *x) {
    uint64_t h = DG_BASIS;
    for (int64_t id = WIN_ROWS - 50; id > WIN_ROWS - 75; id--) {
        h = dg_mix(dg_mix(dg_mix(dg_mix(h, 3), (uint64_t)id), (uint64_t)item_val(id)), (uint64_t)WIN_ROWS);
    }
    x->count_page = dg_final(h, 25);

    KSI *arr = malloc((size_t)WIN_ROWS * sizeof(KSI));
    int64_t *pref = calloc((size_t)WIN_ROWS + 1, sizeof(int64_t));
    if (!arr || !pref) abort();
    for (int64_t id = 1; id <= WIN_ROWS; id++) {
        arr[id - 1] = (KSI){item_kind(id), item_score(id), id};
        pref[id] = pref[id - 1] + item_val(id);
    }
    qsort(arr, (size_t)WIN_ROWS, sizeof(KSI), cmp_ksi);
    uint64_t acc_rn = 0, acc_pref = 0, acc_slide = 0;
    int64_t rn = 0;
    for (int64_t i = 0; i < WIN_ROWS; i++) {
        rn = (i == 0 || arr[i].kind != arr[i - 1].kind) ? 1 : rn + 1;
        acc_rn += dg_fmix(dg_mix(dg_mix(dg_mix(DG_BASIS, 2), (uint64_t)arr[i].id), (uint64_t)rn));
    }
    for (int64_t id = 1; id <= WIN_ROWS; id++) {
        acc_pref += dg_fmix(dg_mix(dg_mix(dg_mix(DG_BASIS, 2), (uint64_t)id), (uint64_t)pref[id]));
        int64_t lo = id > 50 ? id - 50 : 1;
        int64_t hi = id + 50 <= WIN_ROWS ? id + 50 : WIN_ROWS;
        int64_t sw = pref[hi] - pref[lo - 1];
        acc_slide += dg_fmix(dg_mix(dg_mix(dg_mix(DG_BASIS, 2), (uint64_t)id), (uint64_t)sw));
    }
    free(arr);
    free(pref);
    x->row_number = dg_final(dg_mix(DG_BASIS, acc_rn), (uint64_t)WIN_ROWS);
    x->prefix_sum = dg_final(dg_mix(DG_BASIS, acc_pref), (uint64_t)WIN_ROWS);
    x->sliding_100 = dg_final(dg_mix(DG_BASIS, acc_slide), (uint64_t)WIN_ROWS);
}

static uint64_t exp_pk(const int64_t *keys, int n, int ncols, bool bump42) {
    uint64_t h = DG_BASIS;
    for (int i = 0; i < n; i++) {
        int64_t id = keys[i];
        if (ncols == 3) h = dg_mix(dg_mix(h, (uint64_t)item_kind(id)), (uint64_t)item_score(id));
        h = dg_mix(h, (uint64_t)item_val_b(id, bump42));
    }
    return dg_final(h, (uint64_t)n);
}

enum { VAL_ITEM, VAL_SET7X3, VAL_ADD1, VAL_ADD7 };
/* Cell digest of a 4-column (id, kind, score, val) table after a write workload. */
static uint64_t exp_table4(int64_t n, bool kind_mod100, int val_mode, int64_t nupd, const uint8_t *deleted) {
    uint64_t h = DG_BASIS, nr = 0;
    for (int64_t id = 1; id <= n; id++) {
        if (deleted && deleted[id]) continue;
        int64_t v = item_val(id);
        if (val_mode == VAL_SET7X3 && id <= nupd) v = id * 7 + 3;
        else if (val_mode == VAL_ADD1 && id <= nupd) v += 1;
        else if (val_mode == VAL_ADD7) v += 7;
        int64_t r[4] = {id, kind_mod100 ? id % 100 : item_kind(id), item_score(id), v};
        dg_typed_row(&h, 4, r);
        nr++;
    }
    return dg_mix(DG_BASIS, dg_final(h, nr));
}

static uint64_t exp_vacuum(void) {
    uint64_t h = DG_BASIS, nr = 0;
    for (int64_t id = 1; id <= 40000; id += 2) {
        int64_t r[5] = {id, item_kind(id), item_score(id), item_val(id), 64};
        dg_typed_row(&h, 5, r);
        nr++;
    }
    return dg_mix(DG_BASIS, dg_final(h, nr));
}

static uint64_t exp_create_index(void) {
    uint64_t master = DG_BASIS, range = DG_BASIS, agg = DG_BASIS;
    int64_t one = 1;
    dg_typed_row(&master, 1, &one);
    SI *arr = malloc(50000 * sizeof(SI));
    if (!arr) abort();
    int64_t n = 0, sv = 0, ss = 0;
    for (int64_t id = 1; id <= 50000; id++) {
        int64_t s = item_score(id);
        sv += item_val(id); ss += s;
        if (s >= IDX_LO && s <= IDX_HI) arr[n++] = (SI){s, id};
    }
    qsort(arr, (size_t)n, sizeof(SI), cmp_si);
    for (int64_t j = 0; j < n; j++) { int64_t r[2] = {arr[j].id, arr[j].score}; dg_typed_row(&range, 2, r); }
    free(arr);
    int64_t a[3] = {50000, sv, ss};
    dg_typed_row(&agg, 3, a);
    uint64_t h = DG_BASIS;
    h = dg_mix(h, dg_final(master, 1));
    h = dg_mix(h, dg_final(range, (uint64_t)n));
    h = dg_mix(h, dg_final(agg, 1));
    return h;
}

/* -------- timed loops -------- */

static void make_keys_scatter(int64_t *out, int n, int64_t max_id, uint64_t seed) {
    uint64_t s = seed;
    for (int i = 0; i < n; i++) out[i] = (int64_t)(xorshift64(&s) % (uint64_t)max_id) + 1;
}
static void make_keys_adj(int64_t *out, int n, int64_t max_id) {
    for (int i = 0; i < n; i++) out[i] = (i % max_id) + 1;
}

/* Point lookups: warm, then bind/step-first-row/reset. Every key exists, so a missing row fails. */
static void bench_pk1(const char *cell, Db db, const int64_t *keys, int n, int warm, bool bump42) {
    Stmt st;
    eng_prep(db, "SELECT val FROM items WHERE id = ?1", &st);
    for (int i = 0; i < warm; i++) {
        eng_bind_i64(st, 1, keys[i % n]);
        if (eng_step(st) != 1) oracle_check(cell, "warm row", 0, 1);
        eng_reset(st);
    }
    uint64_t h = DG_BASIS, miss = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < n; i++) {
        eng_bind_i64(st, 1, keys[i]);
        if (eng_step(st) == 1) h = dg_mix(h, (uint64_t)eng_col_i64(st, 0));
        else miss++;
        eng_reset(st);
    }
    double dt = (double)(now_ns() - t0);
    eng_fin(st);
    oracle_check(cell, "missing rows", miss, 0);
    uint64_t d = dg_final(h, (uint64_t)n);
    oracle_check(cell, "pk1 values", d, exp_pk(keys, n, 1, bump42));
    emit(cell, dt / (double)n, d);
}

static void bench_pk3(const char *cell, Db db, const int64_t *keys, int n, int warm, bool bump42) {
    Stmt st;
    eng_prep(db, "SELECT kind, score, val FROM items WHERE id = ?1", &st);
    for (int i = 0; i < warm; i++) {
        eng_bind_i64(st, 1, keys[i % n]);
        if (eng_step(st) != 1) oracle_check(cell, "warm row", 0, 1);
        eng_reset(st);
    }
    uint64_t h = DG_BASIS, miss = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < n; i++) {
        eng_bind_i64(st, 1, keys[i]);
        if (eng_step(st) == 1) {
            h = dg_mix(h, (uint64_t)eng_col_i64(st, 0));
            h = dg_mix(h, (uint64_t)eng_col_i64(st, 1));
            h = dg_mix(h, (uint64_t)eng_col_i64(st, 2));
        } else {
            miss++;
        }
        eng_reset(st);
    }
    double dt = (double)(now_ns() - t0);
    eng_fin(st);
    oracle_check(cell, "missing rows", miss, 0);
    uint64_t d = dg_final(h, (uint64_t)n);
    oracle_check(cell, "pk3 values", d, exp_pk(keys, n, 3, bump42));
    emit(cell, dt / (double)n, d);
}

/* Repeated full scans stepped to DONE. Ordered digests chain rows; unordered digests sum mixed
   row hashes (GROUP BY without ORDER BY). Each iteration must reproduce iteration 0's digest. */
static void bench_scan(const char *cell, Db db, const char *sql, int reps, int warm, bool unordered, uint64_t expect) {
    if (perturb("empty", cell)) sql = "SELECT 1 WHERE 0";
    Stmt st;
    eng_prep(db, sql, &st);
    const uint64_t nc = (uint64_t)eng_col_count(st);
    for (int i = 0; i < warm; i++) { while (eng_step(st) == 1) {} eng_reset(st); }
    uint64_t d0 = 0, unstable = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < reps; i++) {
        uint64_t h = DG_BASIS, acc = 0, nr = 0;
        while (eng_step(st) == 1) {
            uint64_t rh = dg_mix(unordered ? DG_BASIS : h, nc);
            for (uint64_t c = 0; c < nc; c++) rh = dg_mix(rh, (uint64_t)eng_col_i64(st, (int)c));
            if (unordered) acc += dg_fmix(rh); else h = rh;
            nr++;
        }
        eng_reset(st);
        uint64_t d = unordered ? dg_final(dg_mix(DG_BASIS, acc), nr) : dg_final(h, nr);
        if (i == 0) d0 = d; else unstable += (d != d0);
    }
    double dt = (double)(now_ns() - t0);
    eng_fin(st);
    if (perturb("wrong", cell)) d0 ^= 1;
    oracle_check(cell, "iterations disagree", unstable, 0);
    oracle_check(cell, "result", d0, expect);
    emit(cell, dt / (double)reps, d0);
}

static void populate_mem_items(Db db, int n) {
    eng_exec(db, "CREATE TABLE items(id INTEGER PRIMARY KEY, kind INT, score INT, val INT)");
    eng_exec(db, "BEGIN");
    Stmt st;
    eng_prep(db, "INSERT INTO items(id, kind, score, val) VALUES(?1, ?2, ?3, ?4)", &st);
    for (int64_t id = 1; id <= n; id++) {
        eng_bind_i64(st, 1, id);
        eng_bind_i64(st, 2, item_kind(id));
        eng_bind_i64(st, 3, item_score(id));
        eng_bind_i64(st, 4, item_val(id));
        if (eng_step(st) != 0) oracle_check("populate", "INSERT returned a row", 1, 0);
        eng_reset(st);
    }
    eng_fin(st);
    eng_exec(db, "COMMIT");
}

static void make_perm(int64_t *out, int n, uint64_t seed) {
    for (int i = 0; i < n; i++) out[i] = i + 1;
    uint64_t s = seed;
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(xorshift64(&s) % (uint64_t)(i + 1));
        int64_t t = out[i]; out[i] = out[j]; out[j] = t;
    }
}

/* Statement must yield DONE with id 42 -> item_val(42) first. */
static uint64_t verify_pk_stmt(Db db, const char *sql) {
    Stmt st;
    eng_prep(db, sql, &st);
    eng_bind_i64(st, 1, 42);
    if (eng_step(st) != 1) oracle_check("prep", "row for id 42", 0, 1);
    int64_t v = eng_col_i64(st, 0);
    if (eng_step(st) != 0) oracle_check("prep", "DONE after one row", 1, 0);
    eng_fin(st);
    oracle_check("prep", "value for id 42", (uint64_t)v, (uint64_t)item_val(42));
    return exp_row1(v);
}

enum { W_INS_APP, W_INS_RND, W_UPD_PLAIN, W_UPD_ADD, W_DEL };
enum { PH_BODY = 1, PH_COMMIT = 2 };

static void write_loop(Stmt st, int op, const int64_t *p10, const int64_t *p20) {
    switch (op) {
    case W_INS_APP:
        for (int i = 1; i <= 10000; i++) {
            eng_bind_i64(st, 1, i); eng_bind_i64(st, 2, i % 100);
            eng_bind_i64(st, 3, item_score(i)); eng_bind_i64(st, 4, item_val(i));
            eng_step(st); eng_reset(st);
        }
        break;
    case W_INS_RND:
        for (int i = 0; i < 10000; i++) {
            int64_t id = p10[i];
            eng_bind_i64(st, 1, id); eng_bind_i64(st, 2, id % 100);
            eng_bind_i64(st, 3, item_score(id)); eng_bind_i64(st, 4, item_val(id));
            eng_step(st); eng_reset(st);
        }
        break;
    case W_UPD_PLAIN:
        for (int i = 0; i < 10000; i++) {
            eng_bind_i64(st, 1, p10[i]); eng_bind_i64(st, 2, p10[i] * 7 + 3);
            eng_step(st); eng_reset(st);
        }
        break;
    case W_UPD_ADD:
        for (int i = 0; i < 10000; i++) { eng_bind_i64(st, 1, p10[i]); eng_step(st); eng_reset(st); }
        break;
    case W_DEL:
        for (int i = 0; i < 10000; i++) { eng_bind_i64(st, 1, p20[i]); eng_step(st); eng_reset(st); }
        break;
    }
}

/* One BEGIN..COMMIT write transaction. The row is the whole transaction; body/commit are sub-phases. */
static void timed_txn(const char *cell, Db db, const char *sql, int op, int phases,
                      const int64_t *p10, const int64_t *p20, uint64_t expect) {
    Stmt st;
    eng_prep(db, sql, &st);
    uint64_t t0 = now_ns();
    eng_exec(db, "BEGIN");
    uint64_t tb = now_ns();
    write_loop(st, op, p10, p20);
    uint64_t t1 = now_ns();
    eng_exec(db, "COMMIT");
    uint64_t t2 = now_ns();
    double total = (double)(t2 - t0), body = (double)(t1 - tb), commit = (double)(t2 - t1);
    eng_fin(st);
    uint64_t ck = cell_digest(db, cell);
    oracle_check(cell, "table", ck, expect);
    char sub[96];
    emit(cell, total, ck);
    if (phases & PH_BODY) { snprintf(sub, sizeof(sub), "%s_body", cell); emit(sub, body, ck); }
    if (phases & PH_COMMIT) { snprintf(sub, sizeof(sub), "%s_commit", cell); emit(sub, commit, ck); }
}

static void wal_pragmas(Db db, bool fresh, const char *sync) {
    char q[64];
    if (fresh) {
        eng_exec(db, "PRAGMA page_size=4096");
        eng_exec(db, "PRAGMA journal_mode=WAL");
    }
    snprintf(q, sizeof(q), "PRAGMA synchronous=%s", sync);
    eng_exec(db, q);
    eng_exec(db, "PRAGMA wal_autocheckpoint=0");
}

static void warm_sum(Db db, const char *tbl) {
    char q[96];
    snprintf(q, sizeof(q), "SELECT SUM(val) FROM %s", tbl);
    Stmt s;
    eng_prep(db, q, &s);
    while (eng_step(s) == 1) {}
    eng_fin(s);
}

/* 1,000 WAL autocommit INSERTs after 20 warm-up INSERTs. */
static void wal_ac_ins(const char *cell, const char *ww, const char *sync, bool excl) {
    rm_db(ww);
    Db db; Stmt st;
    eng_open(ww, false, true, &db);
    wal_pragmas(db, true, sync);
    if (excl) eng_exec(db, "PRAGMA locking_mode=EXCLUSIVE");
    eng_exec(db, "CREATE TABLE w(id INTEGER PRIMARY KEY, kind INT, score INT, val INT)");
    eng_prep(db, "INSERT INTO w VALUES(?1, ?2, ?3, ?4)", &st);
    for (int i = 1; i <= 20; i++) {
        eng_bind_i64(st, 1, i); eng_bind_i64(st, 2, i % 100);
        eng_bind_i64(st, 3, item_score(i)); eng_bind_i64(st, 4, item_val(i));
        eng_step(st); eng_reset(st);
    }
    uint64_t t0 = now_ns();
    for (int i = 21; i <= 1020; i++) {
        eng_bind_i64(st, 1, i); eng_bind_i64(st, 2, i % 100);
        eng_bind_i64(st, 3, item_score(i)); eng_bind_i64(st, 4, item_val(i));
        eng_step(st); eng_reset(st);
    }
    double dt = (double)(now_ns() - t0);
    eng_fin(st);
    uint64_t ck = cell_digest(db, cell);
    oracle_check(cell, "table", ck, exp_table4(1020, true, VAL_ITEM, 0, NULL));
    emit(cell, dt, ck);
    eng_close(db);
    preserve_db(ww, cell);
}

int main(int argc, char **argv) {
    const char *cfg = (argc > 1) ? argv[1] : "default";
    g_tag = (argc > 2) ? argv[2] : "untagged";
    init_work_dir(NULL);
    eng_init(cfg);
    path_join2(g_outdir, sizeof(g_outdir), g_out_root, g_tag);
    mkdir_one(g_outdir);
    eng_print_config(cfg, g_tag);

    AggExpect del_x, wal_x;
    agg_expect(&del_x, false);
    agg_expect(&wal_x, true);
    WinExpect win_x;
    win_expect(&win_x);

    // ABI marker (excluded from every comparison; the engines return different versions by design).
    {
        const int N = 2000000;
        uint64_t acc = 0;
        for (int i = 0; i < 10000; i++) acc += eng_abi_ver();
        uint64_t t0 = now_ns();
        for (int i = 0; i < N; i++) acc += eng_abi_ver();
        double dt = (double)(now_ns() - t0);
        oracle_check("abi_version", "version sum", acc, (uint64_t)(N + 10000) * eng_abi_expect());
        emit("abi_version", dt / (double)N, 1ULL);
    }

    int64_t *k_scat_10k = malloc(200000 * sizeof(int64_t));
    int64_t *k_adj_10k = malloc(200000 * sizeof(int64_t));
    int64_t *k_scat_100k = malloc(200000 * sizeof(int64_t));
    int64_t *k_adj_100k = malloc(200000 * sizeof(int64_t));
    if (!k_scat_10k || !k_adj_10k || !k_scat_100k || !k_adj_100k) abort();
    make_keys_scatter(k_scat_10k, 200000, 10000, 101);
    make_keys_adj(k_adj_10k, 200000, 10000);
    make_keys_scatter(k_scat_100k, 200000, 100000, 202);
    make_keys_adj(k_adj_100k, 200000, 100000);

    // :memory: PK scatter & adj (10k rows, 1-col & 3-col) + prepare/finalize
    {
        Db db;
        eng_open(":memory:", false, false, &db);
        populate_mem_items(db, 10000);
        bench_pk1("mem_pk_scatter_1", db, k_scat_10k, 200000, 10000, false);
        bench_pk1("mem_pk_adj_1", db, k_adj_10k, 200000, 10000, false);
        bench_pk3("mem_pk_scatter_3", db, k_scat_10k, 200000, 10000, false);
        bench_pk3("mem_pk_adj_3", db, k_adj_10k, 200000, 10000, false);

        const char *q1 = "SELECT val FROM items WHERE id = ?1";
        char q2k[2200];
        memcpy(q2k, "/*", 2);
        memset(q2k + 2, 'x', 2044);
        memcpy(q2k + 2046, "*/ ", 3);
        strcpy(q2k + 2049, q1);
        for (int i = 0; i < 1000; i++) { Stmt s; eng_prep(db, q1, &s); eng_fin(s); }
        uint64_t t0 = now_ns();
        for (int i = 0; i < 30000; i++) { Stmt s; eng_prep(db, q1, &s); eng_fin(s); }
        double dt = (double)(now_ns() - t0);
        emit("prep_pk_1", dt / 30000.0, verify_pk_stmt(db, q1));

        for (int i = 0; i < 1000; i++) { Stmt s; eng_prep(db, q2k, &s); eng_fin(s); }
        t0 = now_ns();
        for (int i = 0; i < 30000; i++) { Stmt s; eng_prep(db, q2k, &s); eng_fin(s); }
        dt = (double)(now_ns() - t0);
        emit("prep_pk_1_2k", dt / 30000.0, verify_pk_stmt(db, q2k));
        eng_close(db);
    }

    // open_image RO PK scatter & adj (10k rows, 1-col)
    {
        char fp[BP_MAX];
        work_path(fp, sizeof(fp), "fix_10k.db");
        FILE *f = fopen(fp, "rb");
        if (!f) { perror(fp); exit(2); }
        if (fseek(f, 0, SEEK_END) != 0) { perror(fp); exit(2); }
        long flen = ftell(f);
        if (flen < 0) { perror(fp); exit(2); }
        size_t len = (size_t)flen;
        if (fseek(f, 0, SEEK_SET) != 0) { perror(fp); exit(2); }
        uint8_t *img = malloc(len);
        if (!img || fread(img, 1, len, f) != len) { perror("fix_10k.db"); exit(2); }
        fclose(f);
        Db db;
        eng_open_image_ro(img, len, &db);
        bench_pk1("img_pk_scatter_1", db, k_scat_10k, 200000, 10000, false);
        bench_pk1("img_pk_adj_1", db, k_adj_10k, 200000, 10000, false);
        eng_close(db);
        free(img);
    }

    // DELETE-mode RO (100k rows): PK, aggregates, ordering, IN / NOT IN, JOIN
    {
        char fp[BP_MAX];
        work_path(fp, sizeof(fp), "fix_100k_del.db");
        Db db;
        eng_open(fp, true, false, &db);
        warm_sum(db, "items");
        bench_pk1("del_ro_pk_scatter_1", db, k_scat_100k, 200000, 20000, false);
        bench_pk1("del_ro_pk_adj_1", db, k_adj_100k, 200000, 20000, false);
        bench_pk3("del_ro_pk_scatter_3", db, k_scat_100k, 200000, 20000, false);
        bench_pk3("del_ro_pk_adj_3", db, k_adj_100k, 200000, 20000, false);

        bench_scan("del_ro_count", db, "SELECT COUNT(*) FROM items", 200, 10, false, del_x.count);
        bench_scan("del_ro_sum", db, "SELECT SUM(val) FROM items", 60, 3, false, del_x.sum);
        bench_scan("del_ro_filt_agg", db, "SELECT COUNT(*), SUM(val) FROM items WHERE kind=3 AND score>50", 60, 3, false, del_x.filt);
        bench_scan("del_ro_group_by", db, "SELECT kind, COUNT(*), SUM(val) FROM items GROUP BY kind", 40, 2, true, del_x.group_by);

        bench_scan("top10", db, "SELECT id, val FROM items WHERE kind=3 ORDER BY score DESC LIMIT 10", 25, 2, false,
                   exp_order(100000, 3, true, 10));
        bench_scan("order_by_10k", db, "SELECT id, val FROM items WHERE id <= 10000 ORDER BY score", 25, 2, false,
                   exp_order(10000, -1, false, 0));
        bench_scan("order_by_100k_l100", db, "SELECT id, val FROM items ORDER BY score DESC LIMIT 100", 25, 2, false,
                   exp_order(100000, -1, true, 100));
        bench_scan("in_subq_100k", db, "SELECT COUNT(*) FROM items WHERE kind IN (SELECT k FROM keys)", 25, 2, false, del_x.in_cnt);
        bench_scan("in_subq_100k_notin", db, "SELECT COUNT(*) FROM items WHERE kind NOT IN (SELECT k FROM keys)", 25, 2, false, del_x.notin_cnt);
        bench_scan("join_10k_1k", db, "SELECT COUNT(*), SUM(a.val) FROM a JOIN b ON a.kind = b.k", 25, 2, false, del_x.join);
        bench_scan("win_count_page", db,
                   "SELECT id, val, COUNT(*) OVER () FROM items WHERE id <= 1000 ORDER BY id DESC LIMIT 25 OFFSET 50",
                   25, 2, false, win_x.count_page);
        bench_scan("win_row_number", db,
                   "SELECT id, ROW_NUMBER() OVER (PARTITION BY kind ORDER BY score DESC, id ASC) FROM items WHERE id <= 1000",
                   25, 2, true, win_x.row_number);
        bench_scan("win_prefix_sum", db,
                   "SELECT id, SUM(val) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM items WHERE id <= 1000",
                   25, 2, true, win_x.prefix_sum);
        bench_scan("win_sliding_100", db,
                   "SELECT id, SUM(val) OVER (ORDER BY id ROWS BETWEEN 50 PRECEDING AND 50 FOLLOWING) FROM items WHERE id <= 1000",
                   25, 2, true, win_x.sliding_100);
        eng_close(db);
    }

    // GROUP BY cardinality probe (separate fixture so the main fixture's size is unchanged)
    {
        char fp[BP_MAX];
        work_path(fp, sizeof(fp), "fix_gb.db");
        Db db;
        eng_open(fp, true, false, &db);
        warm_sum(db, "gb");
        bench_scan("gb_100", db, "SELECT g100, COUNT(*), SUM(val) FROM gb GROUP BY g100", 40, 2, true, exp_groups(GB_ROWS, 100, false));
        bench_scan("gb_512", db, "SELECT g512, COUNT(*), SUM(val) FROM gb GROUP BY g512", 40, 2, true, exp_groups(GB_ROWS, 512, false));
        bench_scan("gb_513", db, "SELECT g513, COUNT(*), SUM(val) FROM gb GROUP BY g513", 40, 2, true, exp_groups(GB_ROWS, 513, false));
        eng_close(db);
    }

    // indexed_eq (100 rows per kind, unordered within a key)
    {
        char fp[BP_MAX];
        work_path(fp, sizeof(fp), "fix_100k_idx.db");
        Db db;
        eng_open(fp, true, false, &db);
        warm_sum(db, "items_idx");
        Stmt st;
        eng_prep(db, "SELECT id, val FROM items_idx WHERE kind = ?1", &st);
        for (int i = 0; i < 200; i++) { eng_bind_i64(st, 1, i % 1000); while (eng_step(st) == 1) {} eng_reset(st); }
        const int N = 2000;
        uint64_t h = DG_BASIS;
        uint64_t t0 = now_ns();
        for (int i = 0; i < N; i++) {
            eng_bind_i64(st, 1, (i * 37) % 1000);
            uint64_t acc = 0, nr = 0;
            while (eng_step(st) == 1) {
                acc += dg_fmix(dg_mix(dg_mix(DG_BASIS, (uint64_t)eng_col_i64(st, 0)), (uint64_t)eng_col_i64(st, 1)));
                nr++;
            }
            h = dg_mix(dg_mix(h, acc), nr);
            eng_reset(st);
        }
        double dt = (double)(now_ns() - t0);
        eng_fin(st);
        eng_close(db);
        uint64_t want = DG_BASIS;
        for (int i = 0; i < N; i++) {
            int64_t k = (i * 37) % 1000;
            uint64_t acc = 0;
            for (int64_t j = 0; j < 100; j++) {
                int64_t id = k + 1 + 1000 * j;
                acc += dg_fmix(dg_mix(dg_mix(DG_BASIS, (uint64_t)id), (uint64_t)item_val(id)));
            }
            want = dg_mix(dg_mix(want, acc), 100);
        }
        uint64_t d = dg_final(h, N);
        oracle_check("indexed_eq_100", "rows", d, dg_final(want, N));
        emit("indexed_eq_100", dt / (double)N, d);
    }

    // Active uncheckpointed WAL (100k rows): PK, aggregates, ranges
    {
        char wp[BP_MAX], src[BP_MAX], walp[BP_MAX];
        work_path(wp, sizeof(wp), "work_wal_100k.db");
        work_path(src, sizeof(src), "fix_100k_wal_base.db");
        rm_db(wp);
        copy_file(src, wp);
        Db db;
        eng_open(wp, false, true, &db);
        eng_exec(db, "PRAGMA journal_mode=WAL");
        eng_exec(db, "PRAGMA synchronous=NORMAL");
        eng_exec(db, "PRAGMA wal_autocheckpoint=0");
        eng_exec(db, "UPDATE items SET val = val + 7 WHERE id = 42");
        struct stat stbuf;
        path_sfx(walp, sizeof(walp), wp, "-wal");
        if (stat(walp, &stbuf) != 0 || stbuf.st_size < 4096) {
            fprintf(stderr, "Expected active -wal file with >=1 frame\n");
            exit(2);
        }
        warm_sum(db, "items");

        bench_pk1("wal_ac_pk_scatter_1", db, k_scat_100k, 50000, 5000, true);

        eng_exec(db, "BEGIN");
        bench_pk1("wal_tx_pk_scatter_1", db, k_scat_100k, 200000, 20000, true);
        bench_pk1("wal_tx_pk_adj_1", db, k_adj_100k, 200000, 20000, true);
        bench_pk3("wal_tx_pk_scatter_3", db, k_scat_100k, 200000, 20000, true);
        bench_pk3("wal_tx_pk_adj_3", db, k_adj_100k, 200000, 20000, true);

        bench_scan("wal_tx_count", db, "SELECT COUNT(*) FROM items", 200, 10, false, wal_x.count);
        bench_scan("wal_tx_sum", db, "SELECT SUM(val) FROM items", 60, 3, false, wal_x.sum);
        bench_scan("wal_tx_filt_agg", db, "SELECT COUNT(*), SUM(val) FROM items WHERE kind=3 AND score>50", 60, 3, false, wal_x.filt);
        bench_scan("wal_tx_group_by", db, "SELECT kind, COUNT(*), SUM(val) FROM items GROUP BY kind", 40, 2, true, wal_x.group_by);

        {
            Stmt st;
            eng_prep(db, "SELECT SUM(val) FROM items WHERE id BETWEEN ?1 AND ?2", &st);
            for (int i = 0; i < 1000; i++) {
                int64_t a = (k_scat_100k[i] % 99000) + 1;
                eng_bind_i64(st, 1, a); eng_bind_i64(st, 2, a + 99);
                while (eng_step(st) == 1) {}
                eng_reset(st);
            }
            const int N = 20000;
            uint64_t h = DG_BASIS, rows = 0;
            uint64_t t0 = now_ns();
            for (int i = 0; i < N; i++) {
                int64_t a = (k_scat_100k[i] % 99000) + 1;
                eng_bind_i64(st, 1, a); eng_bind_i64(st, 2, a + 99);
                while (eng_step(st) == 1) { h = dg_mix(h, (uint64_t)eng_col_i64(st, 0)); rows++; }
                eng_reset(st);
            }
            double dt = (double)(now_ns() - t0);
            eng_fin(st);
            uint64_t want = DG_BASIS;
            for (int i = 0; i < N; i++) {
                int64_t a = (k_scat_100k[i] % 99000) + 1, s = 0;
                for (int64_t id = a; id <= a + 99; id++) s += item_val_b(id, true);
                want = dg_mix(want, (uint64_t)s);
            }
            uint64_t d = dg_final(h, rows);
            oracle_check("wal_tx_range100_sum", "sums", d, dg_final(want, N));
            emit("wal_tx_range100_sum", dt / (double)N, d);
        }
        {
            Stmt st;
            eng_prep(db, "SELECT id, val FROM items WHERE id BETWEEN ?1 AND ?2", &st);
            for (int i = 0; i < 200; i++) {
                int64_t a = (k_scat_100k[i] % 99000) + 1;
                eng_bind_i64(st, 1, a); eng_bind_i64(st, 2, a + 99);
                while (eng_step(st) == 1) {}
                eng_reset(st);
            }
            const int N = 5000;
            uint64_t h = DG_BASIS;
            uint64_t t0 = now_ns();
            for (int i = 0; i < N; i++) {
                int64_t a = (k_scat_100k[i] % 99000) + 1;
                eng_bind_i64(st, 1, a); eng_bind_i64(st, 2, a + 99);
                uint64_t acc = 0, nr = 0;
                while (eng_step(st) == 1) {
                    acc += dg_fmix(dg_mix(dg_mix(DG_BASIS, (uint64_t)eng_col_i64(st, 0)), (uint64_t)eng_col_i64(st, 1)));
                    nr++;
                }
                h = dg_mix(dg_mix(h, acc), nr);
                eng_reset(st);
            }
            double dt = (double)(now_ns() - t0);
            eng_fin(st);
            uint64_t want = DG_BASIS;
            for (int i = 0; i < N; i++) {
                int64_t a = (k_scat_100k[i] % 99000) + 1;
                uint64_t acc = 0;
                for (int64_t id = a; id <= a + 99; id++)
                    acc += dg_fmix(dg_mix(dg_mix(DG_BASIS, (uint64_t)id), (uint64_t)item_val_b(id, true)));
                want = dg_mix(dg_mix(want, acc), 100);
            }
            uint64_t d = dg_final(h, N);
            oracle_check("wal_tx_range100_rows", "rows", d, dg_final(want, N));
            emit("wal_tx_range100_rows", dt / (double)N, d);
        }

        eng_exec(db, "COMMIT");
        eng_close(db);
        rm_db(wp);
    }

    int64_t *perm10k = malloc(10000 * sizeof(int64_t));
    int64_t *perm20k = malloc(20000 * sizeof(int64_t));
    uint8_t *del20k = calloc(20001, 1);
    if (!perm10k || !perm20k || !del20k) abort();
    make_perm(perm10k, 10000, 303);
    make_perm(perm20k, 20000, 404);
    for (int i = 0; i < 10000; i++) del20k[perm20k[i]] = 1;

    // :memory: 10k INSERT (append & random), UPDATE (plain & add), DELETE (from 20k)
    {
        static const struct { const char *cell; const char *sql; int op; int phases; int base_rows; } MEM[] = {
            {"mem_ins10k_app", "INSERT INTO w VALUES(?1, ?2, ?3, ?4)", W_INS_APP, PH_COMMIT, 0},
            {"mem_ins10k_rnd", "INSERT INTO w VALUES(?1, ?2, ?3, ?4)", W_INS_RND, 0, 0},
            {"mem_upd10k_plain", "UPDATE items SET val = ?2 WHERE id = ?1", W_UPD_PLAIN, 0, 10000},
            {"mem_upd10k_add", "UPDATE items SET val = val + 1 WHERE id = ?1", W_UPD_ADD, 0, 10000},
            {"mem_del10k", "DELETE FROM items WHERE id = ?1", W_DEL, 0, 20000},
        };
        const uint64_t want[5] = {
            exp_table4(10000, true, VAL_ITEM, 0, NULL),
            exp_table4(10000, true, VAL_ITEM, 0, NULL),
            exp_table4(10000, false, VAL_SET7X3, 10000, NULL),
            exp_table4(10000, false, VAL_ADD1, 10000, NULL),
            exp_table4(20000, false, VAL_ITEM, 0, del20k),
        };
        for (int i = 0; i < 5; i++) {
            Db db;
            eng_open(":memory:", false, false, &db);
            if (MEM[i].base_rows) populate_mem_items(db, MEM[i].base_rows);
            else eng_exec(db, "CREATE TABLE w(id INTEGER PRIMARY KEY, kind INT, score INT, val INT)");
            timed_txn(MEM[i].cell, db, MEM[i].sql, MEM[i].op, MEM[i].phases, perm10k, perm20k, want[i]);
            eng_close(db);
        }
    }

    // WAL 10k INSERT (append & random), UPDATE (plain & add), DELETE (20k base): total + body + commit
    char ww[BP_MAX], fix20k[BP_MAX];
    work_path(ww, sizeof(ww), "work_w.db");
    work_path(fix20k, sizeof(fix20k), "fix_20k_wal_base.db");
    {
        static const struct { const char *cell; const char *sql; int op; bool fresh; } WALW[] = {
            {"wal_ins10k_app", "INSERT INTO w VALUES(?1, ?2, ?3, ?4)", W_INS_APP, true},
            {"wal_ins10k_rnd", "INSERT INTO w VALUES(?1, ?2, ?3, ?4)", W_INS_RND, true},
            {"wal_upd10k_plain", "UPDATE w SET val = ?2 WHERE id = ?1", W_UPD_PLAIN, false},
            {"wal_upd10k_add", "UPDATE w SET val = val + 1 WHERE id = ?1", W_UPD_ADD, false},
            {"wal_del10k", "DELETE FROM w WHERE id = ?1", W_DEL, false},
        };
        const uint64_t want[5] = {
            exp_table4(10000, true, VAL_ITEM, 0, NULL),
            exp_table4(10000, true, VAL_ITEM, 0, NULL),
            exp_table4(20000, false, VAL_SET7X3, 10000, NULL),
            exp_table4(20000, false, VAL_ADD1, 10000, NULL),
            exp_table4(20000, false, VAL_ITEM, 0, del20k),
        };
        for (int i = 0; i < 5; i++) {
            rm_db(ww);
            if (!WALW[i].fresh) copy_file(fix20k, ww);
            Db db;
            eng_open(ww, false, true, &db);
            wal_pragmas(db, WALW[i].fresh, "NORMAL");
            if (WALW[i].fresh) eng_exec(db, "CREATE TABLE w(id INTEGER PRIMARY KEY, kind INT, score INT, val INT)");
            else warm_sum(db, "w");
            timed_txn(WALW[i].cell, db, WALW[i].sql, WALW[i].op, PH_BODY | PH_COMMIT, perm10k, perm20k, want[i]);
            eng_close(db);
            preserve_db(ww, WALW[i].cell);
        }
    }

    // WAL 1,000 autocommit INSERTs (NORMAL, wal_autocheckpoint=0)
    wal_ac_ins("wal_ac_ins1k", ww, "NORMAL", false);

#if defined(HAS_B6)
    // WAL autocommit PK scatter under PRAGMA locking_mode=EXCLUSIVE (100k rows)
    {
        char wp[BP_MAX], src[BP_MAX];
        work_path(wp, sizeof(wp), "work_wal_excl.db");
        work_path(src, sizeof(src), "fix_100k_wal_base.db");
        rm_db(wp);
        copy_file(src, wp);
        Db db;
        eng_open(wp, false, true, &db);
        eng_exec(db, "PRAGMA journal_mode=WAL");
        eng_exec(db, "PRAGMA synchronous=NORMAL");
        eng_exec(db, "PRAGMA wal_autocheckpoint=0");
        eng_exec(db, "PRAGMA locking_mode=EXCLUSIVE");
        eng_exec(db, "UPDATE items SET val = val + 7 WHERE id = 42");
        warm_sum(db, "items");
        bench_pk1("wal_ac_pk_excl_1", db, k_scat_100k, 200000, 20000, true);
        eng_close(db);
        rm_db(wp);
    }
    wal_ac_ins("wal_ac_ins1k_sync_off", ww, "OFF", false);
    wal_ac_ins("wal_ac_ins1k_excl", ww, "NORMAL", true);
#else
    emit_skip("wal_ac_pk_excl_1", "wal-excl-disabled");
    emit_skip("wal_ac_ins1k_sync_off", "wal-excl-disabled");
    emit_skip("wal_ac_ins1k_excl", "wal-excl-disabled");
#endif

    // VACUUM MAIN (40k -> 20k after 50% delete, DELETE mode, synchronous=NORMAL)
    {
        char src[BP_MAX];
        work_path(src, sizeof(src), "fix_40k_del_half.db");
        rm_db(ww);
        copy_file(src, ww);
        Db db;
        eng_open(ww, false, false, &db);
        eng_exec(db, "PRAGMA synchronous=NORMAL");
        uint64_t t0 = now_ns();
        eng_exec(db, "VACUUM MAIN");
        double dt = (double)(now_ns() - t0);
        uint64_t ck = cell_digest(db, "vacuum_delete_40k");
        oracle_check("vacuum_delete_40k", "table", ck, exp_vacuum());
        emit("vacuum_delete_40k", dt, ck);
        eng_close(db);
        preserve_db(ww, "vacuum_delete_40k");
    }

    // CREATE INDEX on 50k rows (DELETE mode, synchronous=NORMAL)
    {
        char src[BP_MAX];
        work_path(src, sizeof(src), "fix_50k_noidx.db");
        rm_db(ww);
        copy_file(src, ww);
        Db db;
        eng_open(ww, false, false, &db);
        eng_exec(db, "PRAGMA synchronous=NORMAL");
        uint64_t t0 = now_ns();
        eng_exec(db, "CREATE INDEX idx_score ON items(score)");
        double dt = (double)(now_ns() - t0);
        uint64_t ck = cell_digest(db, "create_index_50k");
        oracle_check("create_index_50k", "index", ck, exp_create_index());
        emit("create_index_50k", dt, ck);
        eng_close(db);
        preserve_db(ww, "create_index_50k");
    }

    // Single-statement UPDATE across 20k rows (spills past the 64 KiB spool)
    {
        rm_db(ww);
        copy_file(fix20k, ww);
        Db db;
        eng_open(ww, false, true, &db);
        eng_exec(db, "PRAGMA synchronous=NORMAL");
        eng_exec(db, "PRAGMA wal_autocheckpoint=0");
        uint64_t t0 = now_ns();
        eng_exec(db, "UPDATE w SET val = val + 7");
        double dt = (double)(now_ns() - t0);
        uint64_t ck = cell_digest(db, "upd_20k_spilled");
        oracle_check("upd_20k_spilled", "table", ck, exp_table4(20000, false, VAL_ADD7, 0, NULL));
        emit("upd_20k_spilled", dt, ck);
        eng_close(db);
        preserve_db(ww, "upd_20k_spilled");
    }

    free(k_scat_10k); free(k_adj_10k); free(k_scat_100k); free(k_adj_100k);
    free(perm10k); free(perm20k); free(del20k);
    eng_fini();
    printf("END %d\n", g_lines);
    return 0;
}
#elif defined(MODE_DRIVER)
/* ======================================= driver ======================================= */
#include <stdarg.h>
#include <sys/wait.h>

enum { R_ROW, R_SUB, R_MARK, R_EXCL, R_PROBE };
static const char *ROLE_NAME[] = {"row", "sub-phase", "marker", "excluded", "probe"};
typedef struct { const char *name; const char *family; int role; bool write; bool preserve; bool skippable; } Wl;

/* Every cell a worker must report, once per round. Only ROW cells enter win counts and geomeans:
   sub-phases are parts of a ROW transaction, DELETE-mode RO PK cells compare different snapshot-lease
   contracts, the GROUP BY cardinality probe is informational, ABI is a marker. */
static const Wl WL[] = {
    {"abi_version", "ABI", R_MARK, false, false, false},
    {"mem_pk_scatter_1", "PK", R_ROW, false, false, false},
    {"mem_pk_adj_1", "PK", R_ROW, false, false, false},
    {"mem_pk_scatter_3", "PK", R_ROW, false, false, false},
    {"mem_pk_adj_3", "PK", R_ROW, false, false, false},
    {"prep_pk_1", "PREPARE", R_ROW, false, false, false},
    {"prep_pk_1_2k", "PREPARE", R_ROW, false, false, false},
    {"img_pk_scatter_1", "PK", R_ROW, false, false, false},
    {"img_pk_adj_1", "PK", R_ROW, false, false, false},
    {"del_ro_pk_scatter_1", "PK", R_EXCL, false, false, false},
    {"del_ro_pk_adj_1", "PK", R_EXCL, false, false, false},
    {"del_ro_pk_scatter_3", "PK", R_EXCL, false, false, false},
    {"del_ro_pk_adj_3", "PK", R_EXCL, false, false, false},
    {"del_ro_count", "COUNT", R_ROW, false, false, false},
    {"del_ro_sum", "SUM", R_ROW, false, false, false},
    {"del_ro_filt_agg", "FILTERED_AGG", R_ROW, false, false, false},
    {"del_ro_group_by", "GROUP_BY", R_ROW, false, false, false},
    {"top10", "TOP_K", R_ROW, false, false, false},
    {"order_by_10k", "FULL_SORT", R_ROW, false, false, false},
    {"order_by_100k_l100", "TOP_K", R_ROW, false, false, false},
    {"in_subq_100k", "IN_NOT_IN", R_ROW, false, false, false},
    {"in_subq_100k_notin", "IN_NOT_IN", R_ROW, false, false, false},
    {"join_10k_1k", "JOIN", R_ROW, false, false, false},
    {"win_count_page", "WINDOW", R_ROW, false, false, false},
    {"win_row_number", "WINDOW", R_ROW, false, false, false},
    {"win_prefix_sum", "WINDOW", R_ROW, false, false, false},
    {"win_sliding_100", "WINDOW", R_ROW, false, false, false},
    {"gb_100", "GROUP_BY_PROBE", R_PROBE, false, false, false},
    {"gb_512", "GROUP_BY_PROBE", R_PROBE, false, false, false},
    {"gb_513", "GROUP_BY_PROBE", R_PROBE, false, false, false},
    {"indexed_eq_100", "INDEXED_EQ", R_ROW, false, false, false},
    {"wal_ac_pk_scatter_1", "PK", R_ROW, false, false, false},
    {"wal_tx_pk_scatter_1", "PK", R_ROW, false, false, false},
    {"wal_tx_pk_adj_1", "PK", R_ROW, false, false, false},
    {"wal_tx_pk_scatter_3", "PK", R_ROW, false, false, false},
    {"wal_tx_pk_adj_3", "PK", R_ROW, false, false, false},
    {"wal_tx_count", "COUNT", R_ROW, false, false, false},
    {"wal_tx_sum", "SUM", R_ROW, false, false, false},
    {"wal_tx_filt_agg", "FILTERED_AGG", R_ROW, false, false, false},
    {"wal_tx_group_by", "GROUP_BY", R_ROW, false, false, false},
    {"wal_tx_range100_sum", "RANGE_SUM", R_ROW, false, false, false},
    {"wal_tx_range100_rows", "RANGE_ROWS", R_ROW, false, false, false},
    {"mem_ins10k_app", "APPEND_INSERT", R_ROW, true, false, false},
    {"mem_ins10k_app_commit", "APPEND_INSERT", R_SUB, true, false, false},
    {"mem_ins10k_rnd", "RANDOM_INSERT", R_ROW, true, false, false},
    {"mem_upd10k_plain", "PLAIN_UPDATE", R_ROW, true, false, false},
    {"mem_upd10k_add", "ARITH_UPDATE", R_ROW, true, false, false},
    {"mem_del10k", "DELETE", R_ROW, true, false, false},
    {"wal_ins10k_app", "APPEND_INSERT", R_ROW, true, true, false},
    {"wal_ins10k_app_body", "APPEND_INSERT", R_SUB, true, false, false},
    {"wal_ins10k_app_commit", "APPEND_INSERT", R_SUB, true, false, false},
    {"wal_ins10k_rnd", "RANDOM_INSERT", R_ROW, true, true, false},
    {"wal_ins10k_rnd_body", "RANDOM_INSERT", R_SUB, true, false, false},
    {"wal_ins10k_rnd_commit", "RANDOM_INSERT", R_SUB, true, false, false},
    {"wal_upd10k_plain", "PLAIN_UPDATE", R_ROW, true, true, false},
    {"wal_upd10k_plain_body", "PLAIN_UPDATE", R_SUB, true, false, false},
    {"wal_upd10k_plain_commit", "PLAIN_UPDATE", R_SUB, true, false, false},
    {"wal_upd10k_add", "ARITH_UPDATE", R_ROW, true, true, false},
    {"wal_upd10k_add_body", "ARITH_UPDATE", R_SUB, true, false, false},
    {"wal_upd10k_add_commit", "ARITH_UPDATE", R_SUB, true, false, false},
    {"wal_del10k", "DELETE", R_ROW, true, true, false},
    {"wal_del10k_body", "DELETE", R_SUB, true, false, false},
    {"wal_del10k_commit", "DELETE", R_SUB, true, false, false},
    {"wal_ac_ins1k", "WAL_AUTOCOMMIT_INSERT", R_ROW, true, true, false},
    {"wal_ac_pk_excl_1", "PK", R_ROW, false, false, true},
    {"wal_ac_ins1k_sync_off", "WAL_AUTOCOMMIT_INSERT", R_ROW, true, true, true},
    {"wal_ac_ins1k_excl", "WAL_AUTOCOMMIT_INSERT", R_ROW, true, true, true},
    {"vacuum_delete_40k", "VACUUM", R_ROW, true, true, false},
    {"create_index_50k", "CREATE_INDEX", R_ROW, true, true, false},
    {"upd_20k_spilled", "SPILLED_UPDATE", R_ROW, true, true, false},
};
#define NWL ((int)(sizeof(WL) / sizeof(WL[0])))

enum { E_BSQLITE, E_STOCK, E_TUNED, E_MMAP, NENG };
static const char *EN[NENG] = {"bsqlite", "sq_stock", "sq_tuned", "sq_mmap"};
static const char *EBIN[NENG] = {"bench_v2_bsqlite", "bench_v2_sqlite", "bench_v2_sqlite", "bench_v2_sqlite"};
static const char *ECFG[NENG] = {"default", "stock", "tuned", "mmap"};
static const bool ESKIP_OK[NENG] = {false, false, false, false};
static char g_bin_dir[BP_MAX / 2];
#define MAX_R 15

static double g_ns[NWL][NENG][MAX_R];
static uint64_t g_ck[NWL][NENG][MAX_R];
static uint8_t g_st[NWL][NENG][MAX_R]; /* 0 missing, 1 RESULT, 2 SKIP */
static char g_cfg[NENG][1024];
static int g_errors = 0;

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FAIL: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    g_errors++;
}

static int wl_find(const char *name) {
    for (int i = 0; i < NWL; i++) if (strcmp(WL[i].name, name) == 0) return i;
    return -1;
}

/* -------- fixtures (built with SQLite, every call checked) -------- */

static void fx_done(Stmt st) {
    if (eng_step(st) != 0) { fprintf(stderr, "fixture INSERT returned a row\n"); exit(2); }
    eng_reset(st);
}

static void fx_finish(Db db, const char *path, bool wal) {
    if (wal) {
        eng_exec(db, "PRAGMA journal_mode=WAL;");
        eng_exec(db, "PRAGMA wal_checkpoint(TRUNCATE);");
    } else {
        eng_exec(db, "PRAGMA journal_mode=DELETE;");
    }
    eng_close(db);
    char buf[BP_MAX];
    path_sfx(buf, sizeof(buf), path, "-wal"); unlink(buf);
    path_sfx(buf, sizeof(buf), path, "-shm"); unlink(buf);
}

static Db fx_open(const char *path) {
    rm_db(path);
    Db db;
    eng_open(path, false, false, &db);
    eng_exec(db, "PRAGMA page_size=4096;");
    eng_exec(db, "PRAGMA synchronous=OFF;");
    eng_exec(db, "PRAGMA journal_mode=MEMORY;");
    return db;
}

static void build_items_db(const char *path, int n, const char *tbl, bool wal, bool extras, bool idx_1000) {
    Db db = fx_open(path);
    char sql[256];
    snprintf(sql, sizeof(sql), "CREATE TABLE %s(id INTEGER PRIMARY KEY, kind INT, score INT, val INT);", tbl);
    eng_exec(db, sql);
    eng_exec(db, "BEGIN;");
    Stmt st;
    snprintf(sql, sizeof(sql), "INSERT INTO %s VALUES(?1,?2,?3,?4);", tbl);
    eng_prep(db, sql, &st);
    for (int64_t id = 1; id <= n; id++) {
        eng_bind_i64(st, 1, id);
        eng_bind_i64(st, 2, idx_1000 ? ((id - 1) % 1000) : item_kind(id));
        eng_bind_i64(st, 3, item_score(id));
        eng_bind_i64(st, 4, item_val(id));
        fx_done(st);
    }
    eng_fin(st);
    if (idx_1000) eng_exec(db, "CREATE INDEX idx_items_kind ON items_idx(kind);");
    if (extras) {
        eng_exec(db, "CREATE TABLE keys(k INTEGER PRIMARY KEY);");
        eng_prep(db, "INSERT INTO keys VALUES(?1);", &st);
        for (int i = 0; i < N_KEYS; i++) { eng_bind_i64(st, 1, key_at(i)); fx_done(st); }
        eng_fin(st);
        eng_exec(db, "CREATE TABLE a(id INTEGER PRIMARY KEY, kind INT, val INT);");
        eng_prep(db, "INSERT INTO a VALUES(?1,?2,?3);", &st);
        for (int64_t i = 1; i <= A_ROWS; i++) {
            eng_bind_i64(st, 1, i); eng_bind_i64(st, 2, a_kind(i)); eng_bind_i64(st, 3, a_val(i));
            fx_done(st);
        }
        eng_fin(st);
        eng_exec(db, "CREATE TABLE b(id INTEGER PRIMARY KEY, k INT);");
        eng_prep(db, "INSERT INTO b VALUES(?1,?2);", &st);
        for (int64_t i = 1; i <= B_ROWS; i++) { eng_bind_i64(st, 1, i); eng_bind_i64(st, 2, b_k(i)); fx_done(st); }
        eng_fin(st);
    }
    eng_exec(db, "COMMIT;");
    fx_finish(db, path, wal);
}

static void build_gb_db(const char *path) {
    Db db = fx_open(path);
    eng_exec(db, "CREATE TABLE gb(id INTEGER PRIMARY KEY, g100 INT, g512 INT, g513 INT, val INT);");
    eng_exec(db, "BEGIN;");
    Stmt st;
    eng_prep(db, "INSERT INTO gb VALUES(?1,?2,?3,?4,?5);", &st);
    for (int64_t id = 1; id <= GB_ROWS; id++) {
        eng_bind_i64(st, 1, id);
        eng_bind_i64(st, 2, (id - 1) % 100);
        eng_bind_i64(st, 3, (id - 1) % 512);
        eng_bind_i64(st, 4, (id - 1) % 513);
        eng_bind_i64(st, 5, item_val(id));
        fx_done(st);
    }
    eng_fin(st);
    eng_exec(db, "COMMIT;");
    fx_finish(db, path, false);
}

static void build_vacuum_db(const char *path) {
    Db db = fx_open(path);
    eng_exec(db, "CREATE TABLE v(id INTEGER PRIMARY KEY, kind INT, score INT, val INT, pad TEXT);");
    eng_exec(db, "BEGIN;");
    Stmt st;
    eng_prep(db, "INSERT INTO v VALUES(?1,?2,?3,?4,?5);", &st);
    char pad[65];
    memset(pad, 'p', 64);
    pad[64] = 0;
    for (int64_t id = 1; id <= 40000; id++) {
        snprintf(pad, 16, "r%08" PRId64 "-", id);
        pad[10] = 'x';
        eng_bind_i64(st, 1, id);
        eng_bind_i64(st, 2, item_kind(id));
        eng_bind_i64(st, 3, item_score(id));
        eng_bind_i64(st, 4, item_val(id));
        int rc = sqlite3_bind_text(st, 5, pad, 64, SQLITE_TRANSIENT);
        if (rc != SQLITE_OK) sdie("bind_text", rc, db);
        fx_done(st);
    }
    eng_fin(st);
    eng_exec(db, "DELETE FROM v WHERE id % 2 = 0;");
    eng_exec(db, "COMMIT;");
    fx_finish(db, path, false);
}

/* -------- external verification of a preserved database -------- */

static void verify_preserved(int e, int i, uint64_t ck, int64_t vac_pages) {
    char path[BP_MAX];
    int pn = snprintf(path, sizeof(path), "%s/%s/%s.db", g_out_root, EN[e], WL[i].name);
    if (pn < 0 || (size_t)pn >= sizeof(path)) { fail("%s engine=%s: preserved path too long", WL[i].name, EN[e]); return; }
    if (access(path, F_OK) != 0) { fail("%s engine=%s: preserved database %s missing", WL[i].name, EN[e], path); return; }
    sqlite3 *db = NULL;
    int rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE, NULL);
    if (rc != SQLITE_OK) { fail("%s engine=%s: sqlite3 cannot open %s (rc=%d)", WL[i].name, EN[e], path, rc); sqlite3_close(db); return; }
    Stmt st;
    eng_prep(db, "PRAGMA integrity_check", &st);
    int rows = 0;
    bool ok = true;
    while (eng_step(st) == 1) {
        rows++;
        const char *t = (const char *)sqlite3_column_text(st, 0);
        if (!t || strcmp(t, "ok") != 0) { ok = false; fail("%s engine=%s: integrity_check: %s", WL[i].name, EN[e], t ? t : "(null)"); }
    }
    eng_fin(st);
    if (ok && rows != 1) fail("%s engine=%s: integrity_check returned %d rows", WL[i].name, EN[e], rows);
    uint64_t d = cell_digest(db, WL[i].name);
    if (d != ck) fail("%s engine=%s: SQLite re-digest of preserved db %016" PRIx64 " != reported %016" PRIx64, WL[i].name, EN[e], d, ck);
    if (strcmp(WL[i].name, "create_index_50k") == 0) {
        bool uses = false;
        eng_prep(db, "EXPLAIN QUERY PLAN " Q_IDX_RANGE, &st);
        while (eng_step(st) == 1) {
            const char *t = (const char *)sqlite3_column_text(st, 3);
            if (t && strstr(t, "idx_score")) uses = true;
        }
        eng_fin(st);
        if (!uses) fail("create_index_50k engine=%s: EXPLAIN QUERY PLAN does not use idx_score", EN[e]);
        static const char *pairs[2][2] = {
            {"SELECT id, score FROM items INDEXED BY idx_score WHERE score BETWEEN -2000 AND 2000 ORDER BY score",
             "SELECT id, score FROM items NOT INDEXED WHERE score BETWEEN -2000 AND 2000 ORDER BY score"},
            {"SELECT COUNT(*), SUM(score), SUM(id) FROM items INDEXED BY idx_score WHERE score IS NOT NULL",
             "SELECT COUNT(*), SUM(score), SUM(id) FROM items NOT INDEXED WHERE score IS NOT NULL"},
        };
        for (int p = 0; p < 2; p++)
            if (digest_sql(db, pairs[p][0]) != digest_sql(db, pairs[p][1]))
                fail("create_index_50k engine=%s: index scan disagrees with table scan: %s", EN[e], pairs[p][0]);
    }
    if (strcmp(WL[i].name, "vacuum_delete_40k") == 0) {
        int64_t pc = sq_pragma_i64(db, "PRAGMA page_count"), fl = sq_pragma_i64(db, "PRAGMA freelist_count");
        if (pc >= vac_pages || fl != 0)
            fail("vacuum_delete_40k engine=%s: page_count %" PRId64 " (fixture %" PRId64 ") freelist %" PRId64, EN[e], pc, vac_pages, fl);
    }
    eng_close(db);
    rm_db(path);
}

/* -------- one worker run -------- */

static bool has_cmd_in_path(const char *cmd) {
    const char *path = getenv("PATH");
    if (!path || !path[0]) return false;
    char cand[BP_MAX];
    const char *p = path;
    while (*p) {
        const char *sep = strchr(p, ':');
        size_t dlen = sep ? (size_t)(sep - p) : strlen(p);
        const char *dir = dlen ? p : ".";
        size_t ulen = dlen ? dlen : 1;
        if (ulen < sizeof(cand)) {
            int n = snprintf(cand, sizeof(cand), "%.*s/%s", (int)ulen, dir, cmd);
            struct stat sb;
            if (n > 0 && (size_t)n < sizeof(cand) && access(cand, X_OK) == 0 && stat(cand, &sb) == 0 && S_ISREG(sb.st_mode))
                return true;
        }
        if (!sep) break;
        p = sep + 1;
    }
    return false;
}

static void run_worker(int e, int r, const char *cpu, int64_t vac_pages) {
    char bin[BP_MAX];
    path_join2(bin, sizeof(bin), g_bin_dir, EBIN[e]);
    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); exit(2); }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); exit(2); }
    if (pid == 0) {
        close(pfd[0]);
        if (dup2(pfd[1], STDOUT_FILENO) < 0) _exit(126);
        close(pfd[1]);
        if (cpu && cpu[0]) {
            char *av[] = {"taskset", "-c", (char *)cpu, bin, (char *)ECFG[e], (char *)EN[e], NULL};
            execvp("taskset", av);
            perror("execvp taskset");
            _exit(127);
        } else {
            char *av[] = {bin, (char *)ECFG[e], (char *)EN[e], NULL};
            execv(bin, av);
            perror(bin);
            _exit(127);
        }
    }
    close(pfd[1]);
    FILE *fp = fdopen(pfd[0], "r");
    if (!fp) { perror("fdopen"); close(pfd[0]); waitpid(pid, NULL, 0); exit(2); }
    char line[1024];
    int lines = 0, end = -1;
    while (fgets(line, sizeof(line), fp)) {
        char nm[96], why[96];
        double v = 0;
        uint64_t ck = 0;
        if (strncmp(line, "RESULT ", 7) == 0) {
            lines++;
            if (sscanf(line, "RESULT %95s %lf %" SCNx64, nm, &v, &ck) != 3) { fail("engine=%s round=%d: malformed line: %s", EN[e], r + 1, line); continue; }
            int i = wl_find(nm);
            if (i < 0) { fail("engine=%s round=%d: unknown cell %s", EN[e], r + 1, nm); continue; }
            if (g_st[i][e][r]) { fail("%s engine=%s round=%d: reported twice", nm, EN[e], r + 1); continue; }
            g_st[i][e][r] = 1;
            g_ns[i][e][r] = v;
            g_ck[i][e][r] = ck;
            if (!isfinite(v) || v <= 0.0) fail("%s engine=%s round=%d: timing %.3f is not positive", nm, EN[e], r + 1, v);
        } else if (strncmp(line, "SKIP ", 5) == 0) {
            lines++;
            if (sscanf(line, "SKIP %95s %95s", nm, why) != 2) { fail("engine=%s round=%d: malformed line: %s", EN[e], r + 1, line); continue; }
            int i = wl_find(nm);
            if (i < 0) { fail("engine=%s round=%d: unknown cell %s", EN[e], r + 1, nm); continue; }
            if (g_st[i][e][r]) { fail("%s engine=%s round=%d: reported twice", nm, EN[e], r + 1); continue; }
            g_st[i][e][r] = 2;
            if (!ESKIP_OK[e] || !WL[i].skippable) fail("%s engine=%s round=%d: SKIP (%s) is not allowed", nm, EN[e], r + 1, why);
        } else if (strncmp(line, "CONFIG ", 7) == 0) {
            if (r == 0) { snprintf(g_cfg[e], sizeof(g_cfg[e]), "%s", line + 7); g_cfg[e][strcspn(g_cfg[e], "\n")] = 0; }
        } else if (strncmp(line, "END ", 4) == 0) {
            end = atoi(line + 4);
        } else {
            fprintf(stderr, "[%s] unexpected output: %s", EN[e], line);
        }
    }
    fclose(fp);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0) {
        if (errno != EINTR) { perror("waitpid"); exit(2); }
    }
    if (WIFEXITED(st) && WEXITSTATUS(st) != 0)
        fail("engine=%s round=%d: worker exited with code %d", EN[e], r + 1, WEXITSTATUS(st));
    else if (WIFSIGNALED(st))
        fail("engine=%s round=%d: worker killed by signal %d", EN[e], r + 1, WTERMSIG(st));
    else if (!WIFEXITED(st))
        fail("engine=%s round=%d: worker ended abnormally (status %d)", EN[e], r + 1, st);
    if (end != lines) fail("engine=%s round=%d: END %d but %d cell lines", EN[e], r + 1, end, lines);
    for (int i = 0; i < NWL; i++) {
        if (!g_st[i][e][r]) fail("%s engine=%s round=%d: missing", WL[i].name, EN[e], r + 1);
        else if (g_st[i][e][r] == 1 && WL[i].preserve) verify_preserved(e, i, g_ck[i][e][r], vac_pages);
    }
}

/* -------- report -------- */

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Median over rounds, NAN if the engine skipped the cell. */
static double median_of(int i, int e, int rounds, double *mn) {
    double tmp[MAX_R];
    for (int r = 0; r < rounds; r++) {
        if (g_st[i][e][r] != 1) { *mn = NAN; return NAN; }
        tmp[r] = g_ns[i][e][r];
    }
    qsort(tmp, (size_t)rounds, sizeof(double), cmp_dbl);
    *mn = tmp[0];
    return tmp[rounds / 2];
}

static void fmt_ns(double ns, char *buf, size_t cap) {
    if (isnan(ns)) snprintf(buf, cap, "SKIP");
    else if (ns < 1000.0) snprintf(buf, cap, "%.1f ns", ns);
    else if (ns < 1e6) snprintf(buf, cap, "%.2f us", ns / 1e3);
    else snprintf(buf, cap, "%.2f ms", ns / 1e6);
}

static void fmt_ratio(double v, char *buf, size_t cap) {
    if (isnan(v)) snprintf(buf, cap, "-");
    else if (v >= 1.0) snprintf(buf, cap, "**%.2fx**", v);
    else snprintf(buf, cap, "%.2fx", v);
}

static const int OPP[3] = {E_STOCK, E_TUNED, E_MMAP};

static void init_bin_dir(const char *argv0) {
    const char *env = getenv("BENCH_BSQLITE_BIN_DIR");
    const char *src = NULL;
    size_t len = 0;
    if (env && env[0]) {
        src = env;
        len = strlen(src);
    } else if (argv0) {
        const char *slash = strrchr(argv0, '/');
        if (slash) {
            src = argv0;
            len = (slash == argv0) ? 1 : (size_t)(slash - argv0);
        }
    }
    if (!src || len == 0) {
        src = ".";
        len = 1;
    }
    while (len > 1 && src[len - 1] == '/') len--;
    if (len >= sizeof(g_bin_dir)) {
        fprintf(stderr, "BENCH_BSQLITE_BIN_DIR is too long\n");
        exit(2);
    }
    memcpy(g_bin_dir, src, len);
    g_bin_dir[len] = '\0';
}

int main(int argc, char **argv) {
    int rounds = 7;
    if (argc > 1) {
        if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
            printf("usage: bench_v2_driver [rounds [work_dir]]\n");
            return 0;
        }
        char *endp = NULL;
        long rv = strtol(argv[1], &endp, 10);
        if (!argv[1][0] || !endp || *endp != '\0' || rv < 1 || rv > MAX_R) {
            fprintf(stderr, "rounds must be an integer in 1..%d\n", MAX_R);
            return 2;
        }
        rounds = (int)rv;
    }
    init_work_dir(argc > 2 ? argv[2] : NULL);
    if (setenv("BENCH_BSQLITE_DIR", g_work_dir, 1) != 0) { perror("setenv"); return 2; }
    init_bin_dir(argc > 0 ? argv[0] : NULL);

    const char *cpu_env = getenv("BENCH_V2_CPU");
    const char *cpu = NULL;
    if (cpu_env) {
        if (cpu_env[0] && strcmp(cpu_env, "none") != 0 && has_cmd_in_path("taskset")) cpu = cpu_env;
    } else if (has_cmd_in_path("taskset")) {
#ifdef _SC_NPROCESSORS_ONLN
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        cpu = (ncpu > 2) ? "2" : "0";
#else
        cpu = "0";
#endif
    }

    const char *tsv_env = getenv("BENCH_BSQLITE_TSV");
    char tsv_default[BP_MAX];
    const char *tsv_path = NULL;
    if (tsv_env && tsv_env[0]) {
        tsv_path = tsv_env;
    } else {
        work_path(tsv_default, sizeof(tsv_default), "bench_v2_results.tsv");
        tsv_path = tsv_default;
    }
    if (unlink(tsv_path) != 0 && errno != ENOENT) { perror(tsv_path); return 2; }

    char fp[BP_MAX];
    printf("Building fixtures...\n");
    fflush(stdout);
    work_path(fp, sizeof(fp), "fix_10k.db"); build_items_db(fp, 10000, "items", false, false, false);
    work_path(fp, sizeof(fp), "fix_100k_del.db"); build_items_db(fp, 100000, "items", false, true, false);
    work_path(fp, sizeof(fp), "fix_100k_idx.db"); build_items_db(fp, 100000, "items_idx", false, false, true);
    work_path(fp, sizeof(fp), "fix_100k_wal_base.db"); build_items_db(fp, 100000, "items", true, false, false);
    work_path(fp, sizeof(fp), "fix_20k_wal_base.db"); build_items_db(fp, 20000, "w", true, false, false);
    work_path(fp, sizeof(fp), "fix_50k_noidx.db"); build_items_db(fp, 50000, "items", false, false, false);
    work_path(fp, sizeof(fp), "fix_gb.db"); build_gb_db(fp);
    work_path(fp, sizeof(fp), "fix_40k_del_half.db"); build_vacuum_db(fp);
    int64_t vac_pages;
    {
        Db db;
        eng_open(fp, true, false, &db);
        vac_pages = sq_pragma_i64(db, "PRAGMA page_count");
        eng_close(db);
    }

    for (int r = 0; r < rounds; r++) {
        printf("Round %d/%d:", r + 1, rounds);
        fflush(stdout);
        for (int k = 0; k < NENG; k++) {
            int e = (r % 2 == 0) ? k : (NENG - 1 - k);
            printf(" %s", EN[e]);
            fflush(stdout);
            run_worker(e, r, cpu, vac_pages);
        }
        printf("\n");
    }

    /* Every RESULT must equal the reference digest (sq_stock, round 1). */
    int compared = 0, skipped = 0;
    for (int i = 0; i < NWL; i++) {
        if (g_st[i][E_STOCK][0] != 1) continue; /* already reported as missing */
        uint64_t ref = g_ck[i][E_STOCK][0];
        if (ref == 0) fail("%s: reference digest is zero", WL[i].name);
        for (int e = 0; e < NENG; e++)
            for (int r = 0; r < rounds; r++) {
                if (g_st[i][e][r] == 2) { skipped++; continue; }
                if (g_st[i][e][r] != 1) continue;
                compared++;
                if (g_ck[i][e][r] != ref)
                    fail("CHECKSUM MISMATCH %s engine=%s round=%d: got %016" PRIx64 " want %016" PRIx64,
                         WL[i].name, EN[e], r + 1, g_ck[i][e][r], ref);
            }
    }
    if (g_errors) {
        fprintf(stderr, "\nHARNESS FAILED: %d error(s). No scorecard printed.\n", g_errors);
        return 3;
    }

    printf("\nVERIFIED: %d cells x %d engines x %d rounds: %d digests matched the sq_stock reference and their C oracles, "
           "%d explicit SKIPs, 0 missing, 0 non-positive timings; preserved write databases passed SQLite re-digest + "
           "integrity_check.\n", NWL, NENG, rounds, compared, skipped);
    if (cpu) printf("Engines (pinned to CPU %s, alternating order per round):\n", cpu);
    else printf("Engines (unpinned, alternating order per round):\n");
    for (int e = 0; e < NENG; e++) printf("  %-9s %s\n", EN[e], g_cfg[e]);

    printf("\nDigests shared by more than one cell (same result by construction, reported for transparency):\n");
    int shared = 0;
    for (int i = 0; i < NWL; i++) {
        if (WL[i].role == R_MARK || WL[i].role == R_SUB) continue;
        for (int j = i + 1; j < NWL; j++) {
            if (WL[j].role == R_MARK || WL[j].role == R_SUB) continue;
            if (g_ck[i][E_STOCK][0] == g_ck[j][E_STOCK][0]) { printf("  %s == %s\n", WL[i].name, WL[j].name); shared++; }
        }
    }
    if (!shared) printf("  (none)\n");

    FILE *tsv = fopen(tsv_path, "w");
    if (!tsv) { perror(tsv_path); return 2; }
    fprintf(tsv, "workload\tfamily\trole\trw");
    for (int e = 0; e < NENG; e++) fprintf(tsv, "\t%s_med\t%s_min", EN[e], EN[e]);
    fprintf(tsv, "\tdigest\n");

    printf("\n| Workload | Family | Role | bsqlite | sq_stock | sq_tuned | sq_mmap | stock/bsq | tuned/bsq | mmap/bsq |\n");
    printf("|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n");
    double med[NWL][NENG];
    for (int i = 0; i < NWL; i++) {
        char cell[NENG][64];
        fprintf(tsv, "%s\t%s\t%s\t%s", WL[i].name, WL[i].family, ROLE_NAME[WL[i].role], WL[i].write ? "write" : "read");
        for (int e = 0; e < NENG; e++) {
            double mn;
            med[i][e] = median_of(i, e, rounds, &mn);
            char a[24], b[24];
            fmt_ns(med[i][e], a, sizeof(a));
            fmt_ns(mn, b, sizeof(b));
            if (isnan(med[i][e])) snprintf(cell[e], sizeof(cell[e]), "SKIP");
            else snprintf(cell[e], sizeof(cell[e]), "%s (%s)", a, b);
            if (isnan(med[i][e])) fprintf(tsv, "\tSKIP\tSKIP");
            else fprintf(tsv, "\t%.3f\t%.3f", med[i][e], mn);
        }
        fprintf(tsv, "\t%016" PRIx64 "\n", g_ck[i][E_STOCK][0]);
        char rs[3][24];
        for (int k = 0; k < 3; k++)
            fmt_ratio(WL[i].role == R_MARK ? NAN : med[i][OPP[k]] / med[i][E_BSQLITE], rs[k], sizeof(rs[k]));
        printf("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", WL[i].name, WL[i].family,
               ROLE_NAME[WL[i].role], cell[E_BSQLITE], cell[E_STOCK], cell[E_TUNED], cell[E_MMAP],
               rs[0], rs[1], rs[2]);
    }
    int tsv_err = ferror(tsv);
    if (fclose(tsv) != 0 || tsv_err) { perror(tsv_path); return 2; }

    /* Per-row scores: ROW cells only. ratio = opponent median / bsqlite median; > 1 means bsqlite is faster. */
    printf("\nPer-row (role=row only; sub-phases, probes, excluded DELETE-RO PK cells and the ABI marker do not vote):\n");
    printf("| Opponent | bsqlite wins | geomean opp/bsq | read wins | write wins |\n|---|---:|---:|---:|---:|\n");
    int both = 0, all3 = 0, nrow = 0;
    for (int i = 0; i < NWL; i++) {
        if (WL[i].role != R_ROW) continue;
        nrow++;
        double s = med[i][E_STOCK] / med[i][E_BSQLITE], t = med[i][E_TUNED] / med[i][E_BSQLITE], m = med[i][E_MMAP] / med[i][E_BSQLITE];
        if (s > 1 && t > 1) both++;
        if (s > 1 && t > 1 && m > 1) all3++;
    }
    for (int k = 0; k < 3; k++) {
        int o = OPP[k];
        int n = 0, w = 0, nr = 0, wr = 0, nw = 0, ww = 0;
        double ls = 0;
        for (int i = 0; i < NWL; i++) {
            if (WL[i].role != R_ROW || isnan(med[i][o])) continue;
            double v = med[i][o] / med[i][E_BSQLITE];
            n++; ls += log(v);
            if (WL[i].write) { nw++; ww += v > 1; } else { nr++; wr += v > 1; }
            w += v > 1;
        }
        printf("| %s | %d/%d | %.3fx | %d/%d | %d/%d |\n", EN[o], w, n, exp(ls / n), wr, nr, ww, nw);
    }
    printf("\nBeats sq_stock AND sq_tuned: %d/%d rows. Beats all three SQLite configs: %d/%d rows.\n", both, nrow, all3, nrow);

    /* Equal-family scores: one vote per family, the geomean of its ROW cells. */
    const char *fam[NWL];
    int nf = 0;
    for (int i = 0; i < NWL; i++) {
        if (WL[i].role != R_ROW) continue;
        bool seen = false;
        for (int f = 0; f < nf; f++) if (strcmp(fam[f], WL[i].family) == 0) seen = true;
        if (!seen) fam[nf++] = WL[i].family;
    }
    printf("\nEqual-family (one vote per family; family score = geomean of its row cells):\n");
    printf("| Family | R/W | rows | stock/bsq | tuned/bsq | mmap/bsq | beats stock+tuned | beats all 3 |\n");
    printf("|---|---|---:|---:|---:|---:|---|---|\n");
    double fls[3] = {0, 0, 0};
    int fw[3] = {0, 0, 0}, fboth = 0, fall3 = 0, fwr[3] = {0, 0, 0}, fww[3] = {0, 0, 0}, nfr = 0, nfw = 0;
    for (int f = 0; f < nf; f++) {
        double gm[3];
        int rows = 0;
        bool wr = false;
        for (int k = 0; k < 3; k++) {
            double ls = 0;
            int n = 0;
            for (int i = 0; i < NWL; i++) {
                if (WL[i].role != R_ROW || strcmp(WL[i].family, fam[f]) != 0) continue;
                ls += log(med[i][OPP[k]] / med[i][E_BSQLITE]);
                n++;
                wr = WL[i].write;
            }
            gm[k] = exp(ls / n);
            rows = n;
            fls[k] += log(gm[k]);
            if (gm[k] > 1) { fw[k]++; if (wr) fww[k]++; else fwr[k]++; }
        }
        if (wr) nfw++; else nfr++;
        bool b2 = gm[0] > 1 && gm[1] > 1, b3 = b2 && gm[2] > 1;
        fboth += b2; fall3 += b3;
        char r0[24], r1[24], r2[24];
        fmt_ratio(gm[0], r0, sizeof(r0)); fmt_ratio(gm[1], r1, sizeof(r1)); fmt_ratio(gm[2], r2, sizeof(r2));
        printf("| %s | %s | %d | %s | %s | %s | %s | %s |\n", fam[f], wr ? "W" : "R", rows, r0, r1, r2,
               b2 ? "yes" : "no", b3 ? "yes" : "no");
    }
    printf("\n| Opponent | family wins | equal-family geomean | read families | write families |\n|---|---:|---:|---:|---:|\n");
    for (int k = 0; k < 3; k++)
        printf("| %s | %d/%d | %.3fx | %d/%d | %d/%d |\n", EN[OPP[k]], fw[k], nf, exp(fls[k] / nf), fwr[k], nfr, fww[k], nfw);
    printf("\nFamilies beating sq_stock AND sq_tuned: %d/%d. Beating all three SQLite configs: %d/%d.\n", fboth, nf, fall3, nf);
    return 0;
}
#endif
