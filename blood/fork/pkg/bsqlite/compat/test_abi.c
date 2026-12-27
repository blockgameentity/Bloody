#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#undef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(BS_TEST_DLOPEN)
#include <dlfcn.h>
#endif

static int g_checks = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

#define CHECK_EQ_INT(got, want) do { \
    int _g = (int)(got); \
    int _w = (int)(want); \
    g_checks++; \
    if (_g != _w) { \
        fprintf(stderr, "FAIL %s:%d: %s == %d, want %d\n", __FILE__, __LINE__, #got, _g, _w); \
        exit(1); \
    } \
} while (0)

#define CHECK_EQ_I64(got, want) do { \
    long long _g = (long long)(got); \
    long long _w = (long long)(want); \
    g_checks++; \
    if (_g != _w) { \
        fprintf(stderr, "FAIL %s:%d: %s == %lld, want %lld\n", __FILE__, __LINE__, #got, _g, _w); \
        exit(1); \
    } \
} while (0)

/* Complete list of all 194 exported symbols (63 Tier 0/introspection + 62 Tier 1 + 69 Tier 2 stubs). */
#if defined(BS_TEST_DLOPEN)
static const char *const k_all_symbols[194] = {
    "sqlite3_aggregate_context",
    "sqlite3_auto_extension",
    "sqlite3_backup_finish",
    "sqlite3_backup_init",
    "sqlite3_backup_pagecount",
    "sqlite3_backup_remaining",
    "sqlite3_backup_step",
    "sqlite3_bind_blob",
    "sqlite3_bind_blob64",
    "sqlite3_bind_double",
    "sqlite3_bind_int",
    "sqlite3_bind_int64",
    "sqlite3_bind_null",
    "sqlite3_bind_parameter_count",
    "sqlite3_bind_parameter_index",
    "sqlite3_bind_parameter_name",
    "sqlite3_bind_pointer",
    "sqlite3_bind_text",
    "sqlite3_bind_text16",
    "sqlite3_bind_text64",
    "sqlite3_bind_zeroblob",
    "sqlite3_bind_zeroblob64",
    "sqlite3_blob_bytes",
    "sqlite3_blob_close",
    "sqlite3_blob_open",
    "sqlite3_blob_read",
    "sqlite3_blob_reopen",
    "sqlite3_blob_write",
    "sqlite3_busy_handler",
    "sqlite3_busy_timeout",
    "sqlite3_cancel_auto_extension",
    "sqlite3_changes",
    "sqlite3_changes64",
    "sqlite3_clear_bindings",
    "sqlite3_close",
    "sqlite3_close_v2",
    "sqlite3_collation_needed",
    "sqlite3_column_blob",
    "sqlite3_column_bytes",
    "sqlite3_column_count",
    "sqlite3_column_database_name",
    "sqlite3_column_decltype",
    "sqlite3_column_double",
    "sqlite3_column_int",
    "sqlite3_column_int64",
    "sqlite3_column_name",
    "sqlite3_column_origin_name",
    "sqlite3_column_table_name",
    "sqlite3_column_text",
    "sqlite3_column_type",
    "sqlite3_column_value",
    "sqlite3_commit_hook",
    "sqlite3_compileoption_get",
    "sqlite3_compileoption_used",
    "sqlite3_complete",
    "sqlite3_config",
    "sqlite3_context_db_handle",
    "sqlite3_create_collation",
    "sqlite3_create_collation16",
    "sqlite3_create_collation_v2",
    "sqlite3_create_function",
    "sqlite3_create_function16",
    "sqlite3_create_function_v2",
    "sqlite3_create_module",
    "sqlite3_create_module_v2",
    "sqlite3_create_window_function",
    "sqlite3_data_count",
    "sqlite3_db_cacheflush",
    "sqlite3_db_config",
    "sqlite3_db_filename",
    "sqlite3_db_handle",
    "sqlite3_db_mutex",
    "sqlite3_db_name",
    "sqlite3_db_readonly",
    "sqlite3_db_release_memory",
    "sqlite3_declare_vtab",
    "sqlite3_deserialize",
    "sqlite3_enable_load_extension",
    "sqlite3_errcode",
    "sqlite3_errmsg",
    "sqlite3_error_offset",
    "sqlite3_errstr",
    "sqlite3_exec",
    "sqlite3_expanded_sql",
    "sqlite3_extended_errcode",
    "sqlite3_extended_result_codes",
    "sqlite3_file_control",
    "sqlite3_finalize",
    "sqlite3_free",
    "sqlite3_free_table",
    "sqlite3_get_autocommit",
    "sqlite3_get_auxdata",
    "sqlite3_get_clientdata",
    "sqlite3_get_table",
    "sqlite3_initialize",
    "sqlite3_interrupt",
    "sqlite3_is_interrupted",
    "sqlite3_keyword_check",
    "sqlite3_keyword_count",
    "sqlite3_keyword_name",
    "sqlite3_last_insert_rowid",
    "sqlite3_libversion",
    "sqlite3_libversion_number",
    "sqlite3_limit",
    "sqlite3_load_extension",
    "sqlite3_log",
    "sqlite3_malloc",
    "sqlite3_malloc64",
    "sqlite3_memory_highwater",
    "sqlite3_memory_used",
    "sqlite3_msize",
    "sqlite3_mutex_alloc",
    "sqlite3_mutex_enter",
    "sqlite3_mutex_free",
    "sqlite3_mutex_leave",
    "sqlite3_mutex_try",
    "sqlite3_next_stmt",
    "sqlite3_open",
    "sqlite3_open_v2",
    "sqlite3_overload_function",
    "sqlite3_prepare",
    "sqlite3_prepare_v2",
    "sqlite3_prepare_v3",
    "sqlite3_progress_handler",
    "sqlite3_realloc",
    "sqlite3_realloc64",
    "sqlite3_release_memory",
    "sqlite3_reset",
    "sqlite3_reset_auto_extension",
    "sqlite3_result_blob",
    "sqlite3_result_blob64",
    "sqlite3_result_double",
    "sqlite3_result_error",
    "sqlite3_result_error_code",
    "sqlite3_result_error_nomem",
    "sqlite3_result_error_toobig",
    "sqlite3_result_int",
    "sqlite3_result_int64",
    "sqlite3_result_null",
    "sqlite3_result_pointer",
    "sqlite3_result_subtype",
    "sqlite3_result_text",
    "sqlite3_result_text64",
    "sqlite3_result_value",
    "sqlite3_result_zeroblob",
    "sqlite3_result_zeroblob64",
    "sqlite3_rollback_hook",
    "sqlite3_serialize",
    "sqlite3_set_authorizer",
    "sqlite3_set_auxdata",
    "sqlite3_set_clientdata",
    "sqlite3_set_errmsg",
    "sqlite3_shutdown",
    "sqlite3_sleep",
    "sqlite3_sourceid",
    "sqlite3_sql",
    "sqlite3_step",
    "sqlite3_stmt_busy",
    "sqlite3_stmt_isexplain",
    "sqlite3_stmt_readonly",
    "sqlite3_stmt_status",
    "sqlite3_stricmp",
    "sqlite3_strnicmp",
    "sqlite3_system_errno",
    "sqlite3_table_column_metadata",
    "sqlite3_threadsafe",
    "sqlite3_total_changes",
    "sqlite3_total_changes64",
    "sqlite3_trace",
    "sqlite3_trace_v2",
    "sqlite3_txn_state",
    "sqlite3_unlock_notify",
    "sqlite3_update_hook",
    "sqlite3_user_data",
    "sqlite3_value_blob",
    "sqlite3_value_bytes",
    "sqlite3_value_bytes16",
    "sqlite3_value_double",
    "sqlite3_value_frombind",
    "sqlite3_value_int",
    "sqlite3_value_int64",
    "sqlite3_value_nochange",
    "sqlite3_value_numeric_type",
    "sqlite3_value_pointer",
    "sqlite3_value_subtype",
    "sqlite3_value_text",
    "sqlite3_value_type",
    "sqlite3_vfs_find",
    "sqlite3_vfs_register",
    "sqlite3_vfs_unregister",
    "sqlite3_wal_autocheckpoint",
    "sqlite3_wal_checkpoint",
    "sqlite3_wal_checkpoint_v2",
    "sqlite3_wal_hook",
};


/* =========================================================================
 * Mode 1: dlopen(RTLD_NOW) + all 63 symbols + dlclose while worker pthread
 * is alive (proves -z nodelete / RTLD_NODELETE prevents dtor SIGSEGV).
 * ========================================================================= */

typedef struct sqlite3 sqlite3;
typedef int (*fn_open_t)(const char *, sqlite3 **);
typedef int (*fn_close_t)(sqlite3 *);
typedef int (*fn_exec_t)(sqlite3 *, const char *, int (*)(void *, int, char **, char **), void *, char **);

typedef struct dl_worker_ctx {
    fn_open_t open_fn;
    fn_close_t close_fn;
    fn_exec_t exec_fn;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int ready;
    int release;
    int rc;
} dl_worker_ctx;

static void *dl_worker(void *arg) {
    dl_worker_ctx *ctx = (dl_worker_ctx *)arg;
    sqlite3 *db = NULL;
    int rc = ctx->open_fn(":memory:", &db);
    if (rc == 0 && db) {
        rc = ctx->exec_fn(db, "CREATE TABLE w(x INT); INSERT INTO w VALUES(1),(2),(3);", NULL, NULL, NULL);
        if (rc == 0) rc = ctx->close_fn(db);
    }
    ctx->rc = rc;

    pthread_mutex_lock(&ctx->mu);
    ctx->ready = 1;
    pthread_cond_signal(&ctx->cv);
    while (!ctx->release) {
        pthread_cond_wait(&ctx->cv, &ctx->mu);
    }
    pthread_mutex_unlock(&ctx->mu);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s /path/to/libsqlite3.so.0\n", argv[0]);
        return 2;
    }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    for (size_t i = 0; i < sizeof(k_all_symbols) / sizeof(k_all_symbols[0]); i++) {
        dlerror();
        void *sym = dlsym(h, k_all_symbols[i]);
        const char *err = dlerror();
        if (!sym || err) {
            fprintf(stderr, "missing symbol %s: %s\n", k_all_symbols[i], err ? err : "NULL");
            return 1;
        }
        g_checks++;
    }

    dl_worker_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    pthread_mutex_init(&ctx.mu, NULL);
    pthread_cond_init(&ctx.cv, NULL);
    *(void **)(&ctx.open_fn) = dlsym(h, "sqlite3_open");
    *(void **)(&ctx.close_fn) = dlsym(h, "sqlite3_close");
    *(void **)(&ctx.exec_fn) = dlsym(h, "sqlite3_exec");

    pthread_t th;
    CHECK_EQ_INT(pthread_create(&th, NULL, dl_worker, &ctx), 0);

    pthread_mutex_lock(&ctx.mu);
    while (!ctx.ready) {
        pthread_cond_wait(&ctx.cv, &ctx.mu);
    }
    pthread_mutex_unlock(&ctx.mu);

    /* Unload BEFORE worker exits; must survive worker thread exit. */
    CHECK_EQ_INT(dlclose(h), 0);

    pthread_mutex_lock(&ctx.mu);
    ctx.release = 1;
    pthread_cond_signal(&ctx.cv);
    pthread_mutex_unlock(&ctx.mu);

    CHECK_EQ_INT(pthread_join(th, NULL), 0);
    CHECK_EQ_INT(ctx.rc, 0);

    pthread_cond_destroy(&ctx.cv);
    pthread_mutex_destroy(&ctx.mu);
    printf("PASS dlopen (%d checks)\n", g_checks);
    return 0;
}

#elif defined(BS_TEST_TRAP)

/* =========================================================================
 * Mode 2: Mock trap harness proving BSQLITE_TRAP (0) -> SQLITE_INTERNAL (2)
 * (never SQLITE_OK = 0) and latches db->trapped.
 * ========================================================================= */

#include "blood_sqlite.h"
#include "bsqlite_ext.h"

void *bs_test_calloc(size_t nmemb, size_t size);

#include <sqlite3.h>
#if SQLITE_VERSION_NUMBER < 3049000
extern int sqlite3_set_errmsg(sqlite3 *db, int errcode, const char *zErrMsg);
#endif

enum trap_point {
    TRAP_NONE = 0,
    TRAP_OPEN,
    TRAP_PREPARE,
    TRAP_PREPARE_QUIET,
    TRAP_STMT_INFO,
    TRAP_STEP,
    TRAP_DRAIN,
    TRAP_BIND_AND_STEP,
    TRAP_BIND_AND_STEP_BATCH,
    TRAP_REENTER_READER,
    TRAP_RESET,
    TRAP_FINALIZE,
    TRAP_EXEC,
    TRAP_BIND_I64,
    TRAP_BIND_TEXT,
    TRAP_COL_FETCH,
    TRAP_COL_FETCH_IOERR,
    TRAP_COL_NAME,
    TRAP_COL_I64,
    TRAP_DB_STATE,
    TRAP_GET_AUTOCOMMIT,
    TRAP_TRUSTED_SCHEMA,
    TRAP_BUSY_TIMEOUT,
    TRAP_ERRINFO,
};

static enum trap_point g_trap = TRAP_NONE;
static int g_finalize_busy = 0;
static int g_xdel_calls = 0;
static int g_exec_cb_calls = 0;

static int trap_exec_abort_cb(void *arg, int ncol, char **vals, char **cols) {
    (void)arg; (void)ncol; (void)vals; (void)cols;
    g_exec_cb_calls++;
    return 1;
}

static int trap_exec_inside_cb(void *arg, int ncol, char **vals, char **cols) {
    sqlite3 *db = (sqlite3 *)arg;
    (void)ncol; (void)vals; (void)cols;
    g_exec_cb_calls++;
    g_trap = TRAP_BUSY_TIMEOUT;
    (void)sqlite3_busy_timeout(db, 1);
    return 1;
}

typedef struct close_cb_ctx {
    sqlite3 *db;
    int close_v1_rc;
    int close_v2_rc;
    int abort_after;
} close_cb_ctx;

static int trap_exec_close_v2_cb(void *arg, int ncol, char **vals, char **cols) {
    close_cb_ctx *ctx = (close_cb_ctx *)arg;
    (void)ncol; (void)vals; (void)cols;
    g_exec_cb_calls++;
    ctx->close_v1_rc = sqlite3_close(ctx->db);
    ctx->close_v2_rc = sqlite3_close_v2(ctx->db);
    return ctx->abort_after;
}

typedef struct tsan_ctx {
    sqlite3 *db;
    sqlite3_stmt *st;
} tsan_ctx;

static void *tsan_err_writer(void *arg) {
    tsan_ctx *c = (tsan_ctx *)arg;
    for (int i = 0; i < 5000; i++) {
        (void)sqlite3_bind_int64(c->st, 0, i); /* SQLITE_RANGE -> sets errmsg_dirty */
        (void)sqlite3_bind_int64(c->st, 1, i); /* SQLITE_OK -> clears errmsg_dirty */
    }
    return NULL;
}

static void *tsan_hot_reader(void *arg) {
    tsan_ctx *c = (tsan_ctx *)arg;
    for (int i = 0; i < 5000; i++) {
        if (sqlite3_step(c->st) == SQLITE_ROW) {
            (void)sqlite3_value_numeric_type(sqlite3_column_value(c->st, 0));
        }
        (void)sqlite3_column_int64(c->st, 0);
        (void)sqlite3_column_double(c->st, 0);
        (void)sqlite3_reset(c->st);
    }
    return NULL;
}

static int g_file_busy_left = 0;
static int g_prep_busy_left = 0;
static int32_t g_db_state_rc = BSQLITE_OK;
static int32_t g_get_autocommit_rc = BSQLITE_OK;
static uint32_t g_mock_autocommit = 1u;
static uint32_t g_mock_trusted_schema_val = 1u;
static int32_t g_mock_trusted_schema_rc = BSQLITE_OK;
static int g_mock_trusted_schema_fail_at = 0;
static int g_mock_trusted_schema_calls = 0;
static int g_mock_close_rc = BSQLITE_OK;
static int g_mock_close_fail_at = 0;
static const char *g_mock_stmt_sql_text = NULL;
static int g_mock_prep_sets_ts_on = 0;
static int g_finalize_calls = 0;
static int32_t g_mock_quiet_prepare_rc = BSQLITE_OK;
static int g_mock_quiet_prepare_calls = 0;
static int g_mock_quiet_expire_calls = 0;
static uint32_t g_mock_last_quiet_expire = 99u;
static int32_t g_mock_stmt_info_rc = BSQLITE_OK;
static int g_mock_stmt_info_calls = 0;
static uint32_t g_mock_ro = 1u;
static uint32_t g_mock_ncol = 1u;
static const char *g_mock_col_name = NULL;
static const char *g_mock_col_decl = NULL;
static int32_t g_mock_col_decl_rc = BSQLITE_OK;
static int g_mock_bas_rebound = 0;
static int g_mock_calloc_fail_next = 0;

void *bs_test_calloc(size_t nmemb, size_t size) {
    if (g_mock_calloc_fail_next > 0 && --g_mock_calloc_fail_next == 0) {
        errno = ENOMEM;
        return NULL;
    }
    return calloc(nmemb, size);
}
static int32_t g_mock_real_clock_rc = BSQLITE_OK;
static int32_t g_mock_stmt_sql_rc = BSQLITE_OK;
static int g_mock_stmt_sql_fail_at = 0;
static int g_mock_stmt_sql_calls = 0;
static int g_mock_split_semi = 0;
static int g_mock_busy_on_prep_n = 0;
static int g_close_calls = 0;
static int g_exec_calls = 0;
static int g_prepare_calls = 0;
static int g_step_calls = 0;
static int g_mock_drain_mode = 0;
static int g_mock_drain_status = 1;
static int g_mock_drain_calls = 0;
static uint32_t g_mock_drain_last_adv = 0;
static int g_mock_poisoned = 0;
static int g_mock_stale = 0;
static int g_mock_exec_ioerr = 0;
static int32_t g_mock_exec_rc = BSQLITE_OK;
static int g_mock_exec_poison = 0;
static int g_mock_exec_stale = 0;
static int g_mock_fmt_calls = 0;
static int g_mock_fmt_mode = 0; /* 0=ok empty, 1=grow+fail, 2=trap */
static int g_mock_parse_trap = 0;
static int g_mock_reset_calls = 0;
static int32_t g_mock_reset_rc = BSQLITE_OK;
static int g_mock_bind_i64_calls = 0;
static int g_mock_bind_null_calls = 0;
static int g_mock_bind_dbl_calls = 0;
static int g_mock_bind_text_calls = 0;
static int g_mock_bind_blob_calls = 0;
static uint32_t g_mock_nparam = 1u;
static int g_mock_reset_at_step = -1;
static int g_mock_bas_at_step = -1;
static int g_mock_reset_at_drain = -1;
static int g_mock_reset_at_prep = -1;
static int g_mock_bas_calls = 0;
static int64_t g_last_busy_timeout = -1;
static sqlite3 *g_busy_interrupt_db = NULL;

typedef struct busy_reenter_ctx {
    sqlite3 *db;
    sqlite3_stmt *st;
    int mode; /* 0 = deserialize, 1 = finalize + close_v2, 2 = close_v2 + stop */
    int calls;
    int sub_rc;
    int close_rc;
} busy_reenter_ctx;

static int mock_busy_reenter_cb(void *arg, int count) {
    busy_reenter_ctx *ctx = (busy_reenter_ctx *)arg;
    (void)count;
    ctx->calls++;
    if (ctx->mode == 0) {
        ctx->sub_rc = sqlite3_deserialize(ctx->db, "main", NULL, 0, 0, 0);
        return 1;
    }
    if (ctx->mode == 2) {
        ctx->close_rc = sqlite3_close_v2(ctx->db);
        return 0;
    }
    ctx->sub_rc = sqlite3_finalize(ctx->st);
    ctx->st = NULL;
    ctx->close_rc = sqlite3_close_v2(ctx->db);
    return 1;
}

static int mock_busy_cb(void *arg, int count) {
    int *calls = (int *)arg;
    (void)count;
    (*calls)++;
    if (g_busy_interrupt_db) {
        sqlite3_interrupt(g_busy_interrupt_db);
        return 1;
    }
    return (*calls < 4) ? 1 : 0;
}

static void mock_xdel(void *p) {
    (void)p;
    g_xdel_calls++;
}

int32_t blood_thread_enter(void) { return 0; }
void blood_thread_leave(void) {}
int32_t blood_last_trap_code(void) { return 99; }
const char *blood_last_trap_msg(void) { return "simulated panic: boom"; }
int32_t blood_cdylib_last_trap(void) { return 1; }

uint32_t bsqlite_abi_version(void) { return 1; }
int32_t bsqlite_open(const uint8_t *p, size_t n, uint32_t f, uint64_t *db) { (void)p; (void)n; (void)f; *db = 1; return BSQLITE_OK; }
int32_t bsqlite_open_image(const uint8_t *p, size_t n, uint32_t f, uint64_t *db) { (void)p; (void)n; (void)f; *db = 1; return BSQLITE_OK; }
int32_t bsqlite_export_image(uint64_t db, uint8_t *o, size_t n, uint64_t *need) { (void)db; (void)o; (void)n; *need = 0; return BSQLITE_OK; }
int32_t bsqlite_prepare(uint64_t db, const uint8_t *s, size_t n, uint64_t *st) { (void)db; (void)s; (void)n; *st = 2; return BSQLITE_OK; }
int32_t bsqlite_errmsg(uint64_t h, uint8_t *o, size_t n, uint64_t *need) { (void)h; (void)o; (void)n; *need = 0; return BSQLITE_OK; }
int32_t bsqlite_bind_parameter_count(uint64_t s, uint32_t *c) { (void)s; *c = g_mock_nparam; return BSQLITE_OK; }
int32_t bsqlite_bind_null(uint64_t s, uint32_t i) { (void)s; (void)i; g_mock_bind_null_calls++; return BSQLITE_OK; }
int32_t bsqlite_bind_double(uint64_t s, uint32_t i, double v) { (void)s; (void)i; (void)v; g_mock_bind_dbl_calls++; return BSQLITE_OK; }
int32_t bsqlite_bind_blob(uint64_t s, uint32_t i, const uint8_t *p, size_t n) { (void)s; (void)i; (void)p; (void)n; g_mock_bind_blob_calls++; return BSQLITE_OK; }
int32_t bsqlite_clear_bindings(uint64_t s) { (void)s; return BSQLITE_OK; }
int32_t bsqlite_column_count(uint64_t s, uint32_t *c) { (void)s; *c = 1; return BSQLITE_OK; }
int32_t bsqlite_column_type(uint64_t s, uint32_t c, uint32_t *k) { (void)s; (void)c; *k = BSQLITE_INTEGER; return BSQLITE_OK; }
int32_t bsqlite_column_double(uint64_t s, uint32_t c, double *v) { (void)s; (void)c; *v = 0.0; return BSQLITE_OK; }
int32_t bsqlite_column_text(uint64_t s, uint32_t c, uint8_t *o, size_t n, uint64_t *need) { (void)s; (void)c; (void)o; (void)n; *need = 0; return BSQLITE_OK; }
int32_t bsqlite_column_blob(uint64_t s, uint32_t c, uint8_t *o, size_t n, uint64_t *need) { (void)s; (void)c; (void)o; (void)n; *need = 0; return BSQLITE_OK; }
int32_t bsqlite_column_name(uint64_t s, uint32_t c, uint8_t *o, size_t n, uint64_t *need) {
    (void)s; (void)c;
    if (g_trap == TRAP_COL_NAME) { *need = 0; return BSQLITE_TRAP; }
    const char *src = g_mock_col_name ? g_mock_col_name : "x";
    size_t len = strlen(src);
    if (n > 0 && len > 0) memcpy(o, src, (len < n) ? len : n);
    *need = (uint64_t)len;
    return BSQLITE_OK;
}
int32_t bsqlite_column_decltype(uint64_t s, uint32_t c, uint8_t *o, size_t n, uint64_t *need) {
    (void)s; (void)c;
    if (g_mock_col_decl_rc != BSQLITE_OK) { *need = 0; return g_mock_col_decl_rc; }
    const char *src = g_mock_col_decl ? g_mock_col_decl : "";
    size_t len = strlen(src);
    if (n > 0 && len > 0) memcpy(o, src, (len < n) ? len : n);
    *need = (uint64_t)len;
    return BSQLITE_OK;
}
int32_t bsqlite_stmt_sql(uint64_t s, uint8_t *o, size_t n, uint64_t *need) {
    (void)s;
    *need = 0;
    g_mock_stmt_sql_calls++;
    if (g_mock_stmt_sql_rc != BSQLITE_OK &&
        (g_mock_stmt_sql_fail_at == 0 || g_mock_stmt_sql_calls == g_mock_stmt_sql_fail_at)) {
        return g_mock_stmt_sql_rc;
    }
    if (g_mock_stmt_sql_text) {
        size_t len = strlen(g_mock_stmt_sql_text);
        *need = (uint64_t)len;
        if (o && n > 0) {
            size_t cp = (len < n) ? len : n;
            memcpy(o, g_mock_stmt_sql_text, cp);
        }
    }
    return BSQLITE_OK;
}
int32_t bsqlite_changes(uint64_t d, int64_t *v) { (void)d; *v = 0; return BSQLITE_OK; }
int32_t bsqlite_total_changes(uint64_t d, int64_t *v) { (void)d; *v = 0; return BSQLITE_OK; }
int32_t bsqlite_last_insert_rowid(uint64_t d, int64_t *v) { (void)d; *v = 0; return BSQLITE_OK; }
int32_t bsqlite_set_clock_ns(uint64_t d, int64_t w, int32_t z) { (void)d; (void)w; (void)z; return BSQLITE_OK; }
int32_t bsqlite_set_real_clock(uint64_t d, uint32_t e) { (void)d; (void)e; return g_mock_real_clock_rc; }
int32_t bsqlite_bind_parameter_name(uint64_t s, uint32_t i, uint8_t *o, size_t n, uint64_t *need) { (void)s; (void)i; (void)o; (void)n; *need = 0; return BSQLITE_OK; }
int32_t bsqlite_bind_parameter_index(uint64_t s, const uint8_t *p, size_t n, uint32_t *idx) { (void)s; (void)p; (void)n; *idx = 0; return BSQLITE_OK; }
int32_t bsqlite_export_db(uint64_t d, uint8_t *o, size_t n, uint64_t *need) { (void)d; (void)o; (void)n; *need = 0; return BSQLITE_OK; }

int32_t bsqlite_close(uint64_t db) {
    (void)db;
    g_close_calls++;
    if (g_mock_close_rc != BSQLITE_OK &&
        (g_mock_close_fail_at == 0 || g_close_calls == g_mock_close_fail_at)) {
        return g_mock_close_rc;
    }
    return BSQLITE_OK;
}

int32_t bsqlite_open_v2(const uint8_t *p, size_t n, uint32_t f, uint64_t *db,
                        uint8_t *eo, size_t el, uint64_t *en) {
    (void)p; (void)n; (void)f; (void)eo; (void)el;
    *en = 0;
    if (g_trap == TRAP_OPEN) { *db = 0; return BSQLITE_TRAP; }
    *db = 100;
    return BSQLITE_OK;
}

int32_t bsqlite_prepare_next(uint64_t db, const uint8_t *s, size_t n,
                             uint64_t *st, uint64_t *tail, uint32_t *empty) {
    (void)db;
    *tail = n;
    *empty = 0;
    if (g_trap == TRAP_PREPARE) { *st = 0; return BSQLITE_TRAP; }
    if (g_prep_busy_left > 0) { g_prep_busy_left--; *st = 0; return BSQLITE_FILE_BUSY; }
    g_mock_reset_at_prep = g_mock_reset_calls;
    g_prepare_calls++;
    if (g_mock_split_semi) {
        size_t i = 0;
        while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == ';')) i++;
        if (i == n) { *tail = n; *empty = 1; *st = 0; return BSQLITE_OK; }
        size_t j = i;
        while (j < n && s[j] != ';') j++;
        *tail = (j < n) ? j + 1 : n;
        if (g_mock_busy_on_prep_n > 0 && g_prepare_calls == g_mock_busy_on_prep_n) {
            g_file_busy_left = 1;
        }
    }
    if (g_mock_prep_sets_ts_on && s && n >= 21 && memcmp(s, "PRAGMA trusted_schema", 21) == 0) {
        g_mock_trusted_schema_val = 1u;
    }
    *st = 200;
    return BSQLITE_OK;
}

int32_t bsqlite_prepare_next_quiet(uint64_t db, const uint8_t *s, size_t n,
                                   uint32_t expire, uint64_t *st, uint64_t *tail,
                                   uint32_t *empty) {
    (void)db; (void)s;
    *tail = n;
    *empty = 0;
    *st = 0;
    g_mock_quiet_prepare_calls++;
    g_mock_last_quiet_expire = expire;
    if (expire) g_mock_quiet_expire_calls++;
    if (g_trap == TRAP_PREPARE_QUIET) return BSQLITE_TRAP;
    if (g_mock_quiet_prepare_rc != BSQLITE_OK) return g_mock_quiet_prepare_rc;
    *st = 200;
    return BSQLITE_OK;
}

int32_t bsqlite_stmt_info(uint64_t st, uint32_t *ro, uint32_t *busy,
                          uint32_t *nc, uint32_t *np) {
    (void)st;
    g_mock_stmt_info_calls++;
    if (g_trap == TRAP_STMT_INFO) return BSQLITE_TRAP;
    if (g_mock_stmt_info_rc != BSQLITE_OK) return g_mock_stmt_info_rc;
    *ro = g_mock_ro; *busy = 0; *nc = g_mock_ncol; *np = g_mock_nparam;
    return BSQLITE_OK;
}

int32_t bsqlite_step(uint64_t st) {
    g_step_calls++;
    if (g_trap == TRAP_STEP) return BSQLITE_TRAP;
    if (st == 0) return BSQLITE_MISUSE;
    if (g_mock_poisoned) return BSQLITE_IO;
    if (g_mock_stale) return BSQLITE_BUSY;
    if (g_file_busy_left > 0) { g_file_busy_left--; return BSQLITE_FILE_BUSY; }
    g_mock_reset_at_step = g_mock_reset_calls;
    g_mock_bas_at_step = g_mock_bas_calls;
    return g_mock_split_semi ? BSQLITE_DONE : BSQLITE_ROW;
}

int32_t bsqlite_drain_rows(uint64_t stmt, uint32_t ncol, uint32_t max_rows, uint32_t advance,
                           uint8_t *tags_ptr, size_t tags_len,
                           uint64_t *vals_ptr, size_t vals_len,
                           uint8_t *bytes_ptr, size_t bytes_len,
                           uint32_t *out_rows, uint32_t *out_bytes, int32_t *out_status) {
    (void)stmt; (void)tags_len; (void)vals_len;
    g_mock_reset_at_drain = g_mock_reset_calls;
    g_mock_drain_calls++;
    g_mock_drain_last_adv = advance;
    *out_rows = 0;
    *out_bytes = 0;
    *out_status = 2;
    if (g_trap == TRAP_DRAIN) return BSQLITE_TRAP;
    if (g_mock_poisoned) return BSQLITE_IO;
    if (max_rows == 0) {
        if (ncol == 0 && g_mock_stale) *out_status = 9;
        return BSQLITE_OK;
    }
    switch (g_mock_drain_mode) {
        case 0:
            return BSQLITE_OK;
        case 1: /* valid 4-row integer batch (status from g_mock_drain_status) */
            for (uint32_t i = 0; i < 4 && i < max_rows; i++) {
                tags_ptr[i] = SQLITE_INTEGER;
                vals_ptr[i] = 100u + i;
            }
            *out_rows = 4;
            *out_bytes = 0;
            *out_status = g_mock_drain_status;
            return BSQLITE_OK;
        case 2: /* out_rows > max_rows */
            *out_rows = max_rows + 1u;
            *out_bytes = 0;
            *out_status = 1;
            return BSQLITE_OK;
        case 3: /* out_rows == 0 with DRAIN_ROWS */
            *out_rows = 0;
            *out_bytes = 0;
            *out_status = 1;
            return BSQLITE_OK;
        case 4: /* out_bytes > 0 with empty bytes_len (!b->bytes) */
            tags_ptr[0] = SQLITE_INTEGER;
            vals_ptr[0] = 1;
            *out_rows = 1;
            *out_bytes = 4;
            *out_status = 1;
            return BSQLITE_OK;
        case 5: /* request bytes slab, then report out_bytes > bytes_len */
            if (bytes_len == 0) { *out_status = 4; return BSQLITE_OK; }
            tags_ptr[0] = SQLITE_INTEGER;
            vals_ptr[0] = 1;
            *out_rows = 1;
            *out_bytes = (uint32_t)bytes_len + 1u;
            *out_status = 1;
            return BSQLITE_OK;
        case 6: /* invalid tag = 99 */
            tags_ptr[0] = 99;
            vals_ptr[0] = 0;
            *out_rows = 1;
            *out_bytes = 0;
            *out_status = 1;
            return BSQLITE_OK;
        case 7: /* unterminated TEXT in slab */
            if (bytes_len == 0) { *out_status = 4; return BSQLITE_OK; }
            memcpy(bytes_ptr, "abcd", 4);
            tags_ptr[0] = SQLITE_TEXT;
            vals_ptr[0] = 3u; /* off=0, len=3, bytes[3]=='d' != '\0' */
            *out_rows = 1;
            *out_bytes = 4;
            *out_status = 1;
            return BSQLITE_OK;
        case 8: /* off + len overflow */
            if (bytes_len == 0) { *out_status = 4; return BSQLITE_OK; }
            bytes_ptr[0] = '\0';
            tags_ptr[0] = SQLITE_TEXT;
            vals_ptr[0] = ((uint64_t)0xfffffff0u << 32) | 32u;
            *out_rows = 1;
            *out_bytes = 1;
            *out_status = 1;
            return BSQLITE_OK;
        case 9: /* unknown out_status = 99 */
            *out_rows = 1;
            *out_bytes = 0;
            *out_status = 99;
            return BSQLITE_OK;
        case 10: /* non-zero raw with len == 0 on TEXT */
            if (bytes_len == 0) { *out_status = 4; return BSQLITE_OK; }
            bytes_ptr[0] = '\0';
            tags_ptr[0] = SQLITE_TEXT;
            vals_ptr[0] = ((uint64_t)1u << 32) | 0u;
            *out_rows = 1;
            *out_bytes = 1;
            *out_status = 1;
            return BSQLITE_OK;
        case 11: /* 1-row FLOAT batch for format_real tests */
            tags_ptr[0] = SQLITE_FLOAT;
            vals_ptr[0] = 0x3ff0000000000000ULL;
            *out_rows = 1;
            *out_bytes = 0;
            *out_status = 1;
            return BSQLITE_OK;
        case 12: /* 1-row TEXT batch for parse_real trap test */
            if (bytes_len == 0) { *out_status = 4; return BSQLITE_OK; }
            memcpy(bytes_ptr, "1.5", 4);
            tags_ptr[0] = SQLITE_TEXT;
            vals_ptr[0] = 3u;
            *out_rows = 1;
            *out_bytes = 4;
            *out_status = 1;
            return BSQLITE_OK;
        case 13: /* non-row INELIGIBLE with nonzero out_rows */
            *out_rows = 1;
            *out_status = 2;
            return BSQLITE_OK;
        case 14: /* non-row FALLBACK_KEEP with nonzero out_rows */
            *out_rows = 1;
            *out_status = 0;
            return BSQLITE_OK;
        case 15: /* non-row NEED_BYTES with nonzero out_rows */
            *out_rows = 1;
            *out_status = 4;
            return BSQLITE_OK;
        case 16: /* probe-only STALE returned on max_rows > 0 */
            *out_rows = 0;
            *out_status = 9;
            return BSQLITE_OK;
        case 17: /* unknown out_status with out_rows == 0 */
            *out_rows = 0;
            *out_status = 99;
            return BSQLITE_OK;
        case 18: /* non-row INELIGIBLE with nonzero out_bytes (allocated slab) */
            if (bytes_len == 0) { *out_status = 4; return BSQLITE_OK; }
            *out_rows = 0;
            *out_bytes = 1;
            *out_status = 2;
            return BSQLITE_OK;
        default:
            return BSQLITE_OK;
    }
}

int32_t bsqlite_format_real(uint64_t bits, uint8_t *out_ptr, size_t out_len, uint64_t *needed) {
    (void)bits; (void)out_ptr; (void)out_len;
    g_mock_fmt_calls++;
    if (g_mock_fmt_mode == 2) { *needed = 0; return BSQLITE_TRAP; }
    if (g_mock_fmt_mode == 1) {
        if (g_mock_fmt_calls == 1) { *needed = 128; return BSQLITE_OK; }
        *needed = 0;
        return BSQLITE_SQL;
    }
    *needed = 0;
    return BSQLITE_OK;
}

int32_t bsqlite_parse_real(const uint8_t *bytes_ptr, size_t bytes_len, double *out) {
    (void)bytes_ptr; (void)bytes_len;
    *out = 0.0;
    if (g_mock_parse_trap) return BSQLITE_TRAP;
    return BSQLITE_OK;
}

static uint32_t g_mock_bas_last_flags = 0;
static uint32_t g_mock_bas_last_count = 0;
static uint32_t g_mock_bas_prev_flags = 0;
static uint32_t g_mock_bas_prev_count = 0;
static int g_mock_bas_mode = 0;
/* 0=ok (done+clean_done if step+split_semi else row if step else ok),
 * 1=ABI_BUSY (applied=0), 2=applied=count+1, 3=missing RESET_DONE on ok/done,
 * 4=unexpected RESET_DONE, 5=BSQLITE_OK on STEP, 6=partial apply (1) + ABI_LIMIT,
 * 7=done with applied=0 (when count>0), 8=done without CLEAN_DONE,
 * 9=row with unknown 0x80000000 bit set (must be ignored by shim),
 * 10=failing BSQLITE_LIMIT with applied=1 and missing RESET_DONE,
 * 11=BSQLITE_BUSY with partial applied=1,
 * 12=BSQLITE_BUSY with full applied=count */

typedef struct trap_busy_r2_ctx {
    sqlite3 *db;
    sqlite3_stmt *stmt;
    sqlite3_stmt *stmt2;
    int rebind_stmt;
    int calls;
    int reset_after_cb;
    int bas_after_cb;
    int stmt2_deferred;
    int stmt_buffered;
} trap_busy_r2_ctx;

static int trap_busy_r2_cb(void *arg, int count) {
    trap_busy_r2_ctx *c = (trap_busy_r2_ctx *)arg;
    (void)count;
    c->calls++;
    (void)sqlite3_busy_handler(c->db, NULL, NULL);
    if (c->stmt2) {
        (void)sqlite3_bind_int64(c->stmt2, 1, 77);
        (void)sqlite3_step(c->stmt2);
        int r0 = g_mock_reset_calls;
        (void)sqlite3_reset(c->stmt2);
        c->stmt2_deferred = (g_mock_reset_calls == r0);
    }
    if (c->rebind_stmt && c->stmt) {
        (void)sqlite3_reset(c->stmt);
        int b0 = g_mock_bas_calls;
        (void)sqlite3_bind_int64(c->stmt, 1, 99);
        c->stmt_buffered = (g_mock_bas_calls == b0);
    }
    c->reset_after_cb = g_mock_reset_calls;
    c->bas_after_cb = g_mock_bas_calls;
    return 1;
}

int32_t bsqlite_bind_and_step(uint64_t stmt, uint32_t flags,
                              const uint8_t *binds_ptr, size_t binds_len,
                              uint32_t *out_applied) {
    (void)stmt;
    g_mock_bas_calls++;
    g_mock_bas_prev_flags = g_mock_bas_last_flags;
    g_mock_bas_prev_count = g_mock_bas_last_count;
    g_mock_bas_last_flags = flags;
    g_mock_bas_last_count = 0u;
    *out_applied = 0u;
    if (g_trap == TRAP_BIND_AND_STEP) return BSQLITE_TRAP;
    if (g_mock_poisoned) return BSQLITE_IO;
    uint32_t count = 0u;
    size_t p = 0u;
    while (p < binds_len) {
        if (binds_len - p < 8u) return BSQLITE_MISUSE;
        uint8_t tag = binds_ptr[p + 2];
        if (binds_ptr[p + 3] != 0u) return BSQLITE_MISUSE;
        uint32_t rlen = (uint32_t)binds_ptr[p + 4] |
                        ((uint32_t)binds_ptr[p + 5] << 8) |
                        ((uint32_t)binds_ptr[p + 6] << 16) |
                        ((uint32_t)binds_ptr[p + 7] << 24);
        p += 8u;
        if (tag == 5u) {
            if (rlen != 0u) return BSQLITE_MISUSE;
        } else if (tag == 1u || tag == 2u) {
            if (rlen != 8u || binds_len - p < 8u) return BSQLITE_MISUSE;
            p += 8u;
        } else if (tag == 3u || tag == 4u) {
            if (rlen > binds_len - p) return BSQLITE_MISUSE;
            p += rlen;
        } else {
            return BSQLITE_MISUSE;
        }
        count++;
    }
    g_mock_bas_last_count = count;
    int want_reset = (flags & 1u) != 0u;
    int want_step = (flags & 2u) != 0u;
    uint32_t rflag = want_reset ? 0x10000000u : 0u;
    uint32_t rb = (want_step && g_mock_bas_rebound) ? 0x40000000u : 0u;
    if (g_mock_bas_mode == 1) return BSQLITE_BUSY;
    if (g_mock_bas_mode == 2) {
        *out_applied = rflag | rb | (count + 1u);
        return want_step ? BSQLITE_DONE : BSQLITE_OK;
    }
    if (g_mock_bas_mode == 3) {
        *out_applied = rb | count;
        return want_step ? BSQLITE_DONE : BSQLITE_OK;
    }
    if (g_mock_bas_mode == 4) {
        *out_applied = 0x10000000u | rb | count;
        return want_step ? BSQLITE_DONE : BSQLITE_OK;
    }
    if (g_mock_bas_mode == 5) {
        *out_applied = rflag | rb | count;
        return BSQLITE_OK;
    }
    if (g_mock_bas_mode == 6) {
        *out_applied = rflag | rb | (count > 0u ? 1u : 0u);
        return BSQLITE_LIMIT;
    }
    if (g_mock_bas_mode == 7) {
        *out_applied = rflag | rb;
        return BSQLITE_DONE;
    }
    if (g_mock_bas_mode == 10) {
        *out_applied = (count > 0u ? 1u : 0u);
        return BSQLITE_LIMIT;
    }
    if (g_mock_bas_mode == 11) {
        *out_applied = rflag | (count > 0u ? 1u : 0u);
        return BSQLITE_BUSY;
    }
    if (g_mock_bas_mode == 12) {
        *out_applied = rflag | count;
        return BSQLITE_BUSY;
    }
    if (g_mock_stale && want_step) return BSQLITE_BUSY;
    if (want_step && g_file_busy_left > 0) {
        g_file_busy_left--;
        *out_applied = rflag | rb | count;
        if (rb) g_mock_bas_rebound = 0;
        return BSQLITE_FILE_BUSY;
    }
    if (!want_step) {
        *out_applied = rflag | count;
        return BSQLITE_OK;
    }
    if (count == 0u && !want_reset) {
        g_mock_reset_at_step = g_mock_reset_calls;
        g_mock_bas_at_step = g_mock_bas_calls - 1;
    }
    if (g_mock_bas_mode == 8) {
        *out_applied = rflag | rb | count;
        return BSQLITE_DONE;
    }
    if (g_mock_bas_mode == 9) {
        *out_applied = rflag | 0x80000000u | count;
        return BSQLITE_ROW;
    }
    if (g_mock_split_semi) {
        *out_applied = rflag | rb | 0x20000000u | count;
        return BSQLITE_DONE;
    }
    *out_applied = rflag | rb | count;
    return BSQLITE_ROW;
}

static int g_mock_basb_mode = 0;
static int g_mock_basb_calls = 0;
static uint32_t g_mock_basb_last_flags = 0;
static size_t g_mock_basb_last_bytes_len = 0;
static int32_t g_mock_reenter_rc = BSQLITE_OK;
static int g_mock_reenter_calls = 0;

static uint64_t mock_pack_batch(uint32_t rows, uint32_t status, uint32_t bytes) {
    return ((uint64_t)bytes << 32) | ((uint64_t)(status & 0xffu) << 16) | (uint64_t)(rows & 0xffffu);
}

int32_t bsqlite_bind_and_step_batch(uint64_t stmt, uint32_t flags,
                                    const uint8_t *binds_ptr, size_t binds_len,
                                    uint32_t shape,
                                    uint8_t *tags_ptr, size_t tags_len,
                                    uint64_t *vals_ptr, size_t vals_len,
                                    uint8_t *bytes_ptr, size_t bytes_len,
                                    uint32_t *out_applied, uint64_t *out_batch) {
    uint32_t max_rows = shape >> 16;
    g_mock_basb_calls++;
    g_mock_basb_last_flags = flags;
    g_mock_basb_last_bytes_len = bytes_len;
    if (out_batch) *out_batch = mock_pack_batch(0u, 2u, 0u);
    if (g_trap == TRAP_BIND_AND_STEP_BATCH) {
        if (out_applied) *out_applied = 0u;
        return BSQLITE_TRAP;
    }
    if (g_mock_basb_mode == 0) {
        return bsqlite_bind_and_step(stmt, flags & 3u, binds_ptr, binds_len, out_applied);
    }
    uint32_t applied = 0u;
    int saved_bas = g_mock_bas_mode;
    if (g_mock_basb_mode == 5) g_mock_bas_mode = 8; /* BSQLITE_DONE without CLEAN_DONE */
    int32_t rc = bsqlite_bind_and_step(stmt, flags & 3u, binds_ptr, binds_len, &applied);
    g_mock_bas_mode = saved_bas;
    if (out_applied) *out_applied = applied;
    if (rc != BSQLITE_ROW && g_mock_basb_mode != 5) return rc;
    switch (g_mock_basb_mode) {
        case 1: /* OOB out_rows (> max_rows) */
            *out_batch = mock_pack_batch(max_rows + 1u, 1u, 0u);
            break;
        case 2: /* OOB out_bytes (> bytes_len) */
            if (tags_len > 0 && vals_len > 0) { tags_ptr[0] = SQLITE_INTEGER; vals_ptr[0] = 7u; }
            *out_batch = mock_pack_batch(1u, 1u, (uint32_t)bytes_len + 1u);
            break;
        case 3: /* bad tag */
            if (tags_len > 0 && vals_len > 0) { tags_ptr[0] = 99u; vals_ptr[0] = 0u; }
            *out_batch = mock_pack_batch(1u, 1u, 0u);
            break;
        case 4: /* missing NUL terminator on TEXT (needs bytes slab) */
            if (bytes_len < 4u) {
                *out_batch = mock_pack_batch(0u, 4u, 0u); /* DRAIN_NEED_BYTES */
            } else {
                bytes_ptr[0] = 'a'; bytes_ptr[1] = 'b'; bytes_ptr[2] = 'X';
                tags_ptr[0] = SQLITE_TEXT;
                vals_ptr[0] = 2u; /* off=0, len=2, byte[2] != 0 */
                *out_batch = mock_pack_batch(1u, 1u, 3u);
            }
            break;
        case 5: /* out_rows > 0 with rc != BSQLITE_ROW */
            *out_batch = mock_pack_batch(1u, 1u, 0u);
            break;
        case 6: /* out_rows == 0 with nonzero out_bytes */
            *out_batch = mock_pack_batch(0u, 2u, 1u);
            break;
        case 7: /* unsolicited CLEAN_DONE with out_rows == 0 */
            *out_batch = mock_pack_batch(0u, 10u, 0u);
            break;
        case 8: /* unknown out_status (77) with out_rows == 1 */
            if (tags_len > 0 && vals_len > 0) { tags_ptr[0] = SQLITE_INTEGER; vals_ptr[0] = 1u; }
            *out_batch = mock_pack_batch(1u, 77u, 0u);
            break;
        case 9: /* DRAIN_NEED_BYTES then valid 1-row TEXT */
            if (bytes_len < 4u) {
                *out_batch = mock_pack_batch(0u, 4u, 0u);
            } else {
                memcpy(bytes_ptr, "ok", 3u);
                tags_ptr[0] = SQLITE_TEXT;
                vals_ptr[0] = 2u;
                *out_batch = mock_pack_batch(1u, 1u, 3u);
            }
            break;
        case 10: /* valid 2-row INT batch with DRAIN_ROWS_CLEAN_DONE (10) */
            if (tags_len >= 2 && vals_len >= 2) {
                tags_ptr[0] = SQLITE_INTEGER; vals_ptr[0] = 41u;
                tags_ptr[1] = SQLITE_INTEGER; vals_ptr[1] = 42u;
            }
            *out_batch = mock_pack_batch(2u, 10u, 0u);
            break;
        case 11: /* disallowed RANGE_ROWS (5) with out_rows == 1 */
            if (tags_len >= 1 && vals_len >= 1) {
                tags_ptr[0] = SQLITE_INTEGER; vals_ptr[0] = 99u;
            }
            *out_batch = mock_pack_batch(1u, 5u, 0u);
            break;
        default:
            break;
    }
    return rc;
}
int32_t bsqlite_reenter_reader(uint64_t stmt) {
    (void)stmt;
    g_mock_reenter_calls++;
    if (g_trap == TRAP_REENTER_READER) return BSQLITE_TRAP;
    return g_mock_reenter_rc;
}

int32_t bsqlite_reset(uint64_t st) {
    (void)st;
    g_mock_reset_calls++;
    if (g_trap == TRAP_RESET) return BSQLITE_TRAP;
    if (g_mock_reset_rc != BSQLITE_OK) return g_mock_reset_rc;
    return BSQLITE_OK;
}

int32_t bsqlite_finalize(uint64_t st) {
    (void)st;
    g_finalize_calls++;
    if (g_trap == TRAP_FINALIZE) return BSQLITE_TRAP;
    if (g_finalize_busy) return BSQLITE_BUSY;
    return BSQLITE_OK;
}

int32_t bsqlite_exec(uint64_t db, const uint8_t *s, size_t n) {
    (void)db; (void)s; (void)n;
    g_exec_calls++;
    if (g_trap == TRAP_EXEC) return BSQLITE_TRAP;
    if (g_mock_exec_ioerr) {
        if (g_mock_exec_ioerr == 2) g_mock_poisoned = 1;
        return BSQLITE_IO;
    }
    if (g_mock_exec_rc != BSQLITE_OK) {
        if (g_mock_exec_poison) g_mock_poisoned = 1;
        if (g_mock_exec_stale) g_mock_stale = 1;
        return g_mock_exec_rc;
    }
    if (g_mock_exec_stale) g_mock_stale = 1;
    if (g_trap == TRAP_ERRINFO) return BSQLITE_SQL;
    return BSQLITE_OK;
}

int32_t bsqlite_bind_int64(uint64_t st, uint32_t i, int64_t v) {
    (void)i; (void)v;
    g_mock_bind_i64_calls++;
    if (g_trap == TRAP_BIND_I64) return BSQLITE_TRAP;
    if (st == 0) return BSQLITE_MISUSE;
    return BSQLITE_OK;
}

int32_t bsqlite_bind_text(uint64_t st, uint32_t i, const uint8_t *p, size_t n) {
    (void)st; (void)i; (void)p; (void)n;
    g_mock_bind_text_calls++;
    if (g_trap == TRAP_BIND_TEXT) return BSQLITE_TRAP;
    return BSQLITE_OK;
}

int32_t bsqlite_column_fetch(uint64_t st, uint32_t c, uint32_t at, uint32_t *k,
                             uint8_t *o, size_t n, uint64_t *need) {
    (void)st; (void)c; (void)at; (void)o; (void)n;
    *k = BSQLITE_TEXT; *need = 0;
    if (g_trap == TRAP_COL_FETCH) return BSQLITE_TRAP;
    if (g_trap == TRAP_COL_FETCH_IOERR) return BSQLITE_IO;
    return BSQLITE_OK;
}

int32_t bsqlite_column_int64(uint64_t st, uint32_t c, int64_t *v) {
    (void)st; (void)c; *v = 42;
    if (g_trap == TRAP_COL_I64) return BSQLITE_TRAP;
    return BSQLITE_OK;
}

int32_t bsqlite_db_state(uint64_t db, int64_t *ch, int64_t *tot, int64_t *rid, uint32_t *txn) {
    (void)db; *ch = 0; *tot = 0; *rid = 0; *txn = 0;
    if (g_trap == TRAP_DB_STATE) return BSQLITE_TRAP;
    return g_db_state_rc;
}

int32_t bsqlite_get_autocommit(uint64_t db, uint32_t *autocommit) {
    (void)db; *autocommit = 0u;
    if (g_trap == TRAP_GET_AUTOCOMMIT) return BSQLITE_TRAP;
    if (g_get_autocommit_rc != BSQLITE_OK) return g_get_autocommit_rc;
    *autocommit = g_mock_autocommit;
    return BSQLITE_OK;
}

int32_t bsqlite_trusted_schema(uint64_t db, int32_t val, uint32_t force_expire, uint32_t *out) {
    (void)db; (void)force_expire;
    *out = 0u;
    g_mock_trusted_schema_calls++;
    if (g_trap == TRAP_TRUSTED_SCHEMA &&
        (g_mock_trusted_schema_fail_at == 0 ||
         g_mock_trusted_schema_calls == g_mock_trusted_schema_fail_at)) {
        return BSQLITE_TRAP;
    }
    if (g_mock_trusted_schema_rc != BSQLITE_OK &&
        (g_mock_trusted_schema_fail_at == 0 ||
         g_mock_trusted_schema_calls == g_mock_trusted_schema_fail_at)) {
        return g_mock_trusted_schema_rc;
    }
    if (val >= 0) g_mock_trusted_schema_val = (val != 0) ? 1u : 0u;
    *out = g_mock_trusted_schema_val;
    return BSQLITE_OK;
}

int32_t bsqlite_busy_timeout(uint64_t db, int64_t ms) {
    (void)db;
    if (g_trap == TRAP_BUSY_TIMEOUT) return BSQLITE_TRAP;
    g_last_busy_timeout = ms;
    return BSQLITE_OK;
}

int32_t bsqlite_errinfo(uint64_t h, int32_t *p, int32_t *e, int32_t *off,
                        uint8_t *o, size_t n, uint64_t *need) {
    (void)h; (void)p; (void)e; (void)off; (void)o; (void)n; *need = 0;
    if (g_trap == TRAP_ERRINFO) return BSQLITE_TRAP;
    return BSQLITE_OK;
}

static void check_trapped_latched(sqlite3 *db, sqlite3_stmt *st) {
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_INTERNAL);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_INTERNAL);
    errno = EIO;
    CHECK_EQ_INT(sqlite3_system_errno(db), 0);
    errno = 0;
    CHECK(strstr(sqlite3_errmsg(db), "simulated panic: boom") != NULL);
    CHECK_EQ_INT(sqlite3_set_errmsg(db, SQLITE_ERROR, "overwrite"), SQLITE_INTERNAL);
    CHECK(strstr(sqlite3_errmsg(db), "simulated panic: boom") != NULL);
    if (st) {
        g_trap = TRAP_NONE;
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_INTERNAL);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_INTERNAL);
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 7), SQLITE_INTERNAL);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    }
    g_trap = TRAP_NONE;
    sqlite3_stmt *s2 = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &s2, NULL), SQLITE_INTERNAL);
    CHECK(s2 == NULL);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

int main(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;

    /* open_v2 trap */
    g_trap = TRAP_OPEN;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_INTERNAL);
    CHECK(db != NULL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_INTERNAL);
    CHECK(strstr(sqlite3_errmsg(db), "simulated panic") != NULL);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* prepare_next trap */
    g_trap = TRAP_NONE;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_PREPARE;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_INTERNAL);
    CHECK(st == NULL);
    check_trapped_latched(db, NULL);

    /* stmt_info trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_STMT_INFO;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_INTERNAL);
    CHECK(st == NULL);
    check_trapped_latched(db, NULL);

    /* armed first step trap (routes through bsqlite_bind_and_step) */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    g_trap = TRAP_BIND_AND_STEP;
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_INTERNAL);
    check_trapped_latched(db, st);

    /* resumed step trap (routes through bsqlite_step once BS_META_CLEAN) */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    g_trap = TRAP_STEP;
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_INTERNAL);
    check_trapped_latched(db, st);

    /* reset trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    g_trap = TRAP_RESET;
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_INTERNAL);
    check_trapped_latched(db, st);

    /* finalize trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    g_trap = TRAP_FINALIZE;
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_INTERNAL);
    check_trapped_latched(db, NULL);

    /* exec trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_EXEC;
    char *em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", NULL, NULL, &em), SQLITE_INTERNAL);
    CHECK(em && strstr(em, "simulated panic") != NULL);
    sqlite3_free(em);
    check_trapped_latched(db, NULL);

    /* errinfo trap during error reporting */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_ERRINFO;
    CHECK_EQ_INT(sqlite3_exec(db, "BAD", NULL, NULL, NULL), SQLITE_INTERNAL);
    check_trapped_latched(db, NULL);

    /* bind_int64 trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1", -1, &st, NULL), SQLITE_OK);
    g_trap = TRAP_BIND_I64;
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 1), SQLITE_INTERNAL);
    check_trapped_latched(db, st);

    /* bind_text trap must still invoke custom xDel */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1", -1, &st, NULL), SQLITE_OK);
    g_trap = TRAP_BIND_TEXT;
    g_xdel_calls = 0;
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, "abc", 3, mock_xdel), SQLITE_INTERNAL);
    CHECK_EQ_INT(g_xdel_calls, 1);
    check_trapped_latched(db, st);

    /* column_fetch trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 'x'", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    g_trap = TRAP_COL_FETCH;
    CHECK(sqlite3_column_text(st, 0) == NULL);
    check_trapped_latched(db, st);

    /* column_int64 trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    g_trap = TRAP_COL_I64;
    CHECK_EQ_I64(sqlite3_column_int64(st, 0), 0);
    check_trapped_latched(db, st);

    /* db_state trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_DB_STATE;
    CHECK_EQ_INT(sqlite3_changes(db), 0);
    check_trapped_latched(db, NULL);

    /* get_autocommit mock values, error, and trap (independent of db_state) */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_db_state_rc = BSQLITE_IO;
    g_mock_autocommit = 1u;
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    g_mock_autocommit = 0u;
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    g_mock_autocommit = 1u;
    g_db_state_rc = BSQLITE_OK;
    g_get_autocommit_rc = BSQLITE_IO;
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_IOERR);
    g_get_autocommit_rc = BSQLITE_OK;
    g_trap = TRAP_GET_AUTOCOMMIT;
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    check_trapped_latched(db, NULL);

    /* busy_timeout trap */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_BUSY_TIMEOUT;
    CHECK_EQ_INT(sqlite3_busy_timeout(db, 10), SQLITE_INTERNAL);
    check_trapped_latched(db, NULL);

    /* Post-trap sqlite3_finalize returning BSQLITE_BUSY must NOT clobber SQLITE_INTERNAL */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    g_trap = TRAP_STEP;
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_INTERNAL);
    g_trap = TRAP_NONE;
    g_finalize_busy = 1;
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_INTERNAL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_INTERNAL);
    CHECK(strstr(sqlite3_errmsg(db), "simulated panic: boom") != NULL);
    g_finalize_busy = 0;
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* sqlite3_exec callback path: trap in column_name must not invoke callback or return ABORT */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_COL_NAME;
    g_exec_cb_calls = 0;
    em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", trap_exec_abort_cb, NULL, &em), SQLITE_INTERNAL);
    CHECK_EQ_INT(g_exec_cb_calls, 0);
    CHECK(em && strstr(em, "simulated panic") != NULL);
    sqlite3_free(em);
    check_trapped_latched(db, NULL);

    /* sqlite3_exec callback path: trap in column_fetch must not invoke callback or return ABORT */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_COL_FETCH;
    g_exec_cb_calls = 0;
    em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", trap_exec_abort_cb, NULL, &em), SQLITE_INTERNAL);
    CHECK_EQ_INT(g_exec_cb_calls, 0);
    CHECK(em && strstr(em, "simulated panic") != NULL);
    sqlite3_free(em);
    check_trapped_latched(db, NULL);

    /* sqlite3_exec callback path: non-trap error in column_fetch must not be masked by finalize */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_trap = TRAP_COL_FETCH_IOERR;
    g_exec_cb_calls = 0;
    em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", trap_exec_abort_cb, NULL, &em), SQLITE_IOERR);
    CHECK_EQ_INT(g_exec_cb_calls, 0);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_IOERR);
    CHECK(em && strlen(em) > 0);
    sqlite3_free(em);
    g_trap = TRAP_NONE;
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* sqlite3_exec callback path: trap inside callback returning 1 must not become SQLITE_ABORT */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    g_exec_cb_calls = 0;
    em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", trap_exec_inside_cb, db, &em), SQLITE_INTERNAL);
    CHECK_EQ_INT(g_exec_cb_calls, 1);
    CHECK(em && strstr(em, "simulated panic") != NULL);
    sqlite3_free(em);
    check_trapped_latched(db, NULL);

    /* Re-entrant sqlite3_close (BUSY) & sqlite3_close_v2 (deferred) inside sqlite3_exec callback */
    g_trap = TRAP_NONE;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    close_cb_ctx cctx = { db, -1, -1, 1 };
    g_exec_cb_calls = 0;
    em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", trap_exec_close_v2_cb, &cctx, &em), SQLITE_ABORT);
    CHECK_EQ_INT(g_exec_cb_calls, 1);
    CHECK_EQ_INT(cctx.close_v1_rc, SQLITE_BUSY);
    CHECK_EQ_INT(cctx.close_v2_rc, SQLITE_OK);
    CHECK(em != NULL);
    sqlite3_free(em);

    /* FULLMUTEX concurrent hot-path vs error toggling (verified under TSan) */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1", -1, &st, NULL), SQLITE_OK);
    tsan_ctx tctx = { db, st };
    pthread_t tw, tr;
    CHECK_EQ_INT(pthread_create(&tw, NULL, tsan_err_writer, &tctx), 0);
    CHECK_EQ_INT(pthread_create(&tr, NULL, tsan_hot_reader, &tctx), 0);
    CHECK_EQ_INT(pthread_join(tw, NULL), 0);
    CHECK_EQ_INT(pthread_join(tr, NULL), 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* busy_handler clears busy_timeout, retries BSQLITE_FILE_BUSY, and honors interrupt. */
    {
        sqlite3 *bdb = NULL;
        sqlite3_stmt *bst = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &bdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_busy_timeout(bdb, 250), SQLITE_OK);
        CHECK_EQ_I64(g_last_busy_timeout, 250);
        int calls = 0;
        CHECK_EQ_INT(sqlite3_busy_handler(bdb, mock_busy_cb, &calls), SQLITE_OK);
        CHECK_EQ_I64(g_last_busy_timeout, 0);
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb, "SELECT 1", -1, &bst, NULL), SQLITE_OK);
        g_file_busy_left = 3;
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(calls, 3);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);
        /* Stop retrying when handler returns 0 (calls >= 4). */
        calls = 2;
        g_file_busy_left = 10;
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_BUSY);
        CHECK_EQ_INT(calls, 4);
        /* Interrupt inside busy_handler stops retry with SQLITE_INTERRUPT. */
        g_file_busy_left = 10;
        g_busy_interrupt_db = bdb;
        calls = 0;
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_INTERRUPT);
        CHECK_EQ_INT(calls, 1);
        CHECK_EQ_INT(sqlite3_is_interrupted(bdb), 0);
        g_busy_interrupt_db = NULL;
        g_file_busy_left = 0;
        /* busy_timeout clears busy_handler. */
        CHECK_EQ_INT(sqlite3_busy_timeout(bdb, 100), SQLITE_OK);
        g_file_busy_left = 1;
        calls = 0;
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_BUSY);
        CHECK_EQ_INT(calls, 0);
        g_file_busy_left = 0;
        /* ASan coverage for OOB-read fixes & contract fixes. */
        CHECK_EQ_INT(sqlite3_compileoption_used("VERY_LONG_OPTION_NAME_EXCEEDING_ALL_ENTRIES_123456"), 0);
        CHECK_EQ_INT(sqlite3_compileoption_used("OMIT_UTF16"), 1);
        CHECK_EQ_INT(sqlite3_compileoption_used("THREADSAFE"), 1);
        CHECK_EQ_INT(sqlite3_keyword_check("AS\0", 3), 0);
        CHECK_EQ_INT(sqlite3_keyword_check("AS\0XYZ", 6), 0);
        CHECK_EQ_INT(sqlite3_keyword_check("AS", 2), 1);
        CHECK_EQ_INT(sqlite3_keyword_check("SELECT", 6), 1);
        CHECK_EQ_INT(sqlite3_set_errmsg(bdb, SQLITE_ERROR, "boom"), SQLITE_OK);
        /* Alias-safe set_errmsg(db, ..., sqlite3_errmsg(db)). */
        CHECK_EQ_INT(sqlite3_set_errmsg(bdb, SQLITE_ERROR, sqlite3_errmsg(bdb)), SQLITE_OK);
        CHECK(strcmp(sqlite3_errmsg(bdb), "boom") == 0);

        /* Non-trap db_state error rejects sqlite3_deserialize instead of falling through. */
        g_db_state_rc = BSQLITE_IO;
        CHECK_EQ_INT(sqlite3_deserialize(bdb, "main", NULL, 0, 0, 0), SQLITE_IOERR);
        g_db_state_rc = BSQLITE_OK;

        /* Reentrant busy_handler during step: deserialize returns SQLITE_BUSY (exec_depth > 0). */
        busy_reenter_ctx rctx = { bdb, bst, 0, 0, 0, 0 };
        CHECK_EQ_INT(sqlite3_busy_handler(bdb, mock_busy_reenter_cb, &rctx), SQLITE_OK);
        g_file_busy_left = 1;
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(rctx.calls, 1);
        CHECK_EQ_INT(rctx.sub_rc, SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);

        /* Reentrant busy_handler during step: finalize + close_v2 defers destroy (no UAF). */
        rctx.mode = 1;
        rctx.calls = 0;
        rctx.sub_rc = -1;
        rctx.close_rc = -1;
        g_file_busy_left = 5;
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_MISUSE);
        CHECK_EQ_INT(rctx.calls, 1);
        CHECK_EQ_INT(rctx.sub_rc, SQLITE_OK);
        CHECK_EQ_INT(rctx.close_rc, SQLITE_OK);
        g_file_busy_left = 0;

        /* sqlite3_exec(xCallback==NULL) with busy_handler routes statement-by-statement:
         * retrying stmt 2 on BSQLITE_FILE_BUSY must NOT call bsqlite_exec or re-run stmt 1. */
        sqlite3 *edb = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &edb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
        calls = 0;
        CHECK_EQ_INT(sqlite3_busy_handler(edb, mock_busy_cb, &calls), SQLITE_OK);
        g_exec_calls = 0;
        g_prepare_calls = 0;
        g_step_calls = 0;
        g_mock_bas_calls = 0;
        g_mock_split_semi = 1;
        g_mock_busy_on_prep_n = 2;
        em = NULL;
        CHECK_EQ_INT(sqlite3_exec(edb, "INSERT 1; INSERT 2;", NULL, NULL, &em), SQLITE_OK);
        CHECK(em == NULL);
        CHECK_EQ_INT(g_exec_calls, 0);
        CHECK_EQ_INT(g_prepare_calls, 2);
        CHECK_EQ_INT(g_step_calls, 0);
        CHECK_EQ_INT(g_mock_bas_calls, 3); /* stmt1 once, stmt2 busy + done */
        CHECK_EQ_INT(calls, 1);
        g_mock_split_semi = 0;
        g_mock_busy_on_prep_n = 0;
        g_file_busy_left = 0;
        CHECK_EQ_INT(sqlite3_close(edb), SQLITE_OK);

        /* FULLMUTEX close_v2 from busy_handler inside wal_checkpoint_v2 (step & prepare),
         * db_config(ENABLE_FKEY set & query), and sqlite3_exec(NULL). */
        for (int which = 0; which < 5; which++) {
            sqlite3 *zdb = NULL;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &zdb,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
            busy_reenter_ctx zctx = { zdb, NULL, 2, 0, -1, -1 };
            CHECK_EQ_INT(sqlite3_busy_handler(zdb, mock_busy_reenter_cb, &zctx), SQLITE_OK);
            int before_close = g_close_calls;
            g_exec_calls = 0;
            g_file_busy_left = (which == 1) ? 0 : 1;
            g_prep_busy_left = (which == 1) ? 1 : 0;
            int nlog = 0, nckpt = 0, fk = -1, got = -1;
            if (which == 0 || which == 1) {
                got = sqlite3_wal_checkpoint_v2(zdb, "main", SQLITE_CHECKPOINT_PASSIVE, &nlog, &nckpt);
            } else if (which == 2) {
                got = sqlite3_db_config(zdb, SQLITE_DBCONFIG_ENABLE_FKEY, 1, &fk);
            } else if (which == 3) {
                got = sqlite3_db_config(zdb, SQLITE_DBCONFIG_ENABLE_FKEY, -1, &fk);
            } else {
                em = NULL;
                got = sqlite3_exec(zdb, "SELECT 1;", NULL, NULL, &em);
                CHECK(em != NULL);
                sqlite3_free(em);
                CHECK_EQ_INT(g_exec_calls, 0);
            }
            CHECK_EQ_INT(got, SQLITE_MISUSE);
            CHECK_EQ_INT(zctx.calls, 1);
            CHECK_EQ_INT(zctx.close_rc, SQLITE_OK);
            CHECK_EQ_INT(g_close_calls, before_close + 1);
            g_file_busy_left = 0;
            g_prep_busy_left = 0;
        }

        /* deserialize: trap in set_real_clock closes new_h (no handle leak). */
        sqlite3 *ddb = NULL;
        unsigned char dummy_img[4] = { 1, 2, 3, 4 };
        CHECK_EQ_INT(sqlite3_open(":memory:", &ddb), SQLITE_OK);
        int before_close = g_close_calls;
        g_mock_real_clock_rc = BSQLITE_TRAP;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_INTERNAL);
        g_mock_real_clock_rc = BSQLITE_OK;
        CHECK_EQ_INT(g_close_calls, before_close + 1);
        CHECK_EQ_INT(sqlite3_close(ddb), SQLITE_OK);

        /* deserialize: stmt SQL pre-cache failure aborts before finalizing any idle handle. */
        CHECK_EQ_INT(sqlite3_open(":memory:", &ddb), SQLITE_OK);
        sqlite3_stmt *is1 = NULL, *is2 = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(ddb, "SELECT 1", -1, &is1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(ddb, "SELECT 2", -1, &is2, NULL), SQLITE_OK);
        before_close = g_close_calls;
        g_mock_stmt_sql_rc = BSQLITE_IO;
        g_mock_stmt_sql_fail_at = 2;
        g_mock_stmt_sql_calls = 0;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_IOERR);
        g_mock_stmt_sql_rc = BSQLITE_OK;
        g_mock_stmt_sql_fail_at = 0;
        CHECK_EQ_INT(g_close_calls, before_close + 1);
        /* Neither idle handle was finalized (would return SQLITE_SCHEMA if handle == 0). */
        CHECK_EQ_INT(sqlite3_step(is1), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(is1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(is2), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(is2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(is1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(is2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(ddb), SQLITE_OK);

        /* db_config(TRUSTED_SCHEMA): non-trap error preserves *pRes; trap latches db->trapped. */
        sqlite3 *tsdb = NULL;
        int ts_out = -77;
        CHECK_EQ_INT(sqlite3_open(":memory:", &tsdb), SQLITE_OK);
        g_mock_trusted_schema_rc = BSQLITE_BUSY;
        CHECK_EQ_INT(sqlite3_db_config(tsdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, &ts_out),
                     SQLITE_BUSY);
        CHECK_EQ_INT(ts_out, -77);
        g_mock_trusted_schema_rc = BSQLITE_OK;
        g_trap = TRAP_TRUSTED_SCHEMA;
        CHECK_EQ_INT(sqlite3_db_config(tsdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, &ts_out),
                     SQLITE_INTERNAL);
        CHECK_EQ_INT(ts_out, -77);
        g_trap = TRAP_NONE;
        CHECK_EQ_INT(sqlite3_db_config(tsdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out),
                     SQLITE_INTERNAL);
        check_trapped_latched(tsdb, NULL);

        /* deserialize: trusted_schema save/restore errors propagate without replacing old_h. */
        CHECK_EQ_INT(sqlite3_open(":memory:", &ddb), SQLITE_OK);
        g_mock_trusted_schema_val = 0u;
        g_mock_trusted_schema_calls = 0;
        g_mock_trusted_schema_fail_at = 1;
        g_mock_trusted_schema_rc = BSQLITE_BUSY;
        before_close = g_close_calls;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_BUSY);
        CHECK_EQ_INT(g_close_calls, before_close);
        /* Restore failure closes new_h and leaves old_h intact. */
        g_mock_trusted_schema_calls = 0;
        g_mock_trusted_schema_fail_at = 2;
        g_mock_trusted_schema_rc = BSQLITE_IO;
        before_close = g_close_calls;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_IOERR);
        CHECK_EQ_INT(g_close_calls, before_close + 1);
        g_mock_trusted_schema_rc = BSQLITE_OK;
        g_mock_trusted_schema_fail_at = 0;
        ts_out = -1;
        CHECK_EQ_INT(sqlite3_db_config(ddb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out), SQLITE_OK);
        CHECK_EQ_INT(ts_out, 0);
        /* Restore trap closes new_h and latches db->trapped. */
        g_mock_trusted_schema_calls = 0;
        g_mock_trusted_schema_fail_at = 2;
        g_trap = TRAP_TRUSTED_SCHEMA;
        before_close = g_close_calls;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_INTERNAL);
        CHECK_EQ_INT(g_close_calls, before_close + 1);
        g_trap = TRAP_NONE;
        g_mock_trusted_schema_fail_at = 0;
        g_mock_trusted_schema_val = 1u;
        check_trapped_latched(ddb, NULL);

        /* deserialize: idle reprepare uses bsqlite_prepare_next_quiet, so trusted_schema never
         * flips to ON (even on reprepare errors) and failed close(old_h) passes expire=0 with no
         * extra bsqlite_trusted_schema call or semantics tick. */
        CHECK_EQ_INT(sqlite3_open(":memory:", &ddb), SQLITE_OK);
        sqlite3_stmt *idle_on = NULL, *idle_off = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(ddb, "PRAGMA trusted_schema = ON", -1, &idle_on, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(ddb, "PRAGMA trusted_schema = OFF", -1, &idle_off, NULL), SQLITE_OK);
        g_mock_stmt_sql_text = "PRAGMA trusted_schema = ON";
        g_mock_prep_sets_ts_on = 1;
        g_mock_trusted_schema_val = 0u;
        g_mock_trusted_schema_calls = 0;
        g_mock_quiet_prepare_calls = 0;
        g_mock_quiet_expire_calls = 0;
        g_mock_last_quiet_expire = 99u;
        g_close_calls = 0;
        g_mock_close_fail_at = 1;
        g_mock_close_rc = BSQLITE_BUSY;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_BUSY);
        CHECK_EQ_INT(g_mock_quiet_prepare_calls, 2);
        CHECK_EQ_INT(g_mock_quiet_expire_calls, 0);
        CHECK_EQ_INT((int)g_mock_last_quiet_expire, 0);
        CHECK_EQ_INT(g_mock_trusted_schema_calls, 2); /* 1:save, 2:pre-close new_h */
        ts_out = -1;
        CHECK_EQ_INT(sqlite3_db_config(ddb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out), SQLITE_OK);
        CHECK_EQ_INT(ts_out, 0);
        /* Non-trap stmt_info failure inside bs_reprepare_idle_stmts_locked finalizes nh and keeps trusted_schema=0. */
        CHECK_EQ_INT(sqlite3_finalize(idle_off), SQLITE_OK);
        idle_off = NULL;
        g_mock_stmt_info_rc = BSQLITE_IO;
        g_close_calls = 0;
        int fin_before = g_finalize_calls;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_BUSY);
        CHECK_EQ_INT(g_finalize_calls, fin_before + 4); /* 2: raw_pragma, 1: retire idle_on, 1: finalize nh */
        g_mock_stmt_info_rc = BSQLITE_OK;
        ts_out = -1;
        CHECK_EQ_INT(sqlite3_db_config(ddb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out), SQLITE_OK);
        CHECK_EQ_INT(ts_out, 0);
        /* Non-trap quiet-prepare failure keeps trusted_schema=0 without resetting mock. */
        g_mock_quiet_prepare_rc = BSQLITE_IO;
        g_close_calls = 0;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_BUSY);
        g_mock_quiet_prepare_rc = BSQLITE_OK;
        ts_out = -1;
        CHECK_EQ_INT(sqlite3_db_config(ddb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out), SQLITE_OK);
        CHECK_EQ_INT(ts_out, 0);
        /* Successful close(old_h) reprepares idle statements with expire=1 and keeps trusted_schema=0. */
        g_mock_close_rc = BSQLITE_OK;
        g_mock_close_fail_at = 0;
        g_mock_trusted_schema_calls = 0;
        g_mock_quiet_prepare_calls = 0;
        g_mock_last_quiet_expire = 99u;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_OK);
        CHECK_EQ_INT(g_mock_quiet_prepare_calls, 1);
        CHECK_EQ_INT((int)g_mock_last_quiet_expire, 1);
        CHECK_EQ_INT(g_mock_trusted_schema_calls, 2); /* 1:save, 2:pre-close new_h */
        ts_out = -1;
        CHECK_EQ_INT(sqlite3_db_config(ddb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out), SQLITE_OK);
        CHECK_EQ_INT(ts_out, 0);
        /* Quiet-prepare trap latches db->trapped without flipping trusted_schema. */
        g_trap = TRAP_PREPARE_QUIET;
        g_close_calls = 0;
        g_mock_close_fail_at = 1;
        g_mock_close_rc = BSQLITE_BUSY;
        CHECK_EQ_INT(sqlite3_deserialize(ddb, "main", dummy_img, 4, 4, 0), SQLITE_INTERNAL);
        CHECK_EQ_INT((int)g_mock_trusted_schema_val, 0);
        g_trap = TRAP_NONE;
        g_mock_close_rc = BSQLITE_OK;
        g_mock_close_fail_at = 0;
        g_mock_stmt_sql_text = NULL;
        g_mock_prep_sets_ts_on = 0;
        g_mock_trusted_schema_val = 1u;
        check_trapped_latched(ddb, idle_on);

        /* P1-4: wrapper calloc OOM returns SQLITE_NOMEM before bsqlite_prepare_next runs,
         * leaving trusted_schema=0 unchanged. */
        sqlite3 *odb = NULL;
        sqlite3_stmt *ost = NULL;
        CHECK_EQ_INT(sqlite3_open(":memory:", &odb), SQLITE_OK);
        g_mock_trusted_schema_val = 0u;
        g_mock_prep_sets_ts_on = 1;
        g_prepare_calls = 0;
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_prepare_v2(odb, "PRAGMA trusted_schema = ON", -1, &ost, NULL), SQLITE_NOMEM);
        CHECK(ost == NULL);
        CHECK_EQ_INT(g_prepare_calls, 0);
        CHECK_EQ_INT((int)g_mock_trusted_schema_val, 0);
        ts_out = -1;
        CHECK_EQ_INT(sqlite3_db_config(odb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_out), SQLITE_OK);
        CHECK_EQ_INT(ts_out, 0);
        /* Subsequent prepare succeeds once allocator recovers; empty SQL recycles wrapper cleanly. */
        CHECK_EQ_INT(sqlite3_prepare_v2(odb, "SELECT 1", -1, &ost, NULL), SQLITE_OK);
        CHECK(ost != NULL);
        CHECK_EQ_INT(sqlite3_finalize(ost), SQLITE_OK);
        g_mock_prep_sets_ts_on = 0;
        g_mock_trusted_schema_val = 1u;
        CHECK_EQ_INT(sqlite3_close(odb), SQLITE_OK);
    }

    {
        /* Trap inside bsqlite_drain_rows (3rd step) -> SQLITE_INTERNAL and latches db->trapped. */
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_trap = TRAP_NONE;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        g_trap = TRAP_DRAIN;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        check_trapped_latched(tdb, tst);
    }

    /* C-side bounds/tag validation on malformed bsqlite_drain_rows outputs. */
    static const int bad_drain_modes[] = { 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18 };
    for (size_t bi = 0; bi < sizeof(bad_drain_modes) / sizeof(bad_drain_modes[0]); bi++) {
        int mode = bad_drain_modes[bi];
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_mock_drain_mode = mode;
        g_mock_poisoned = 0;
        g_mock_exec_ioerr = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
        CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_INTERNAL);
        CHECK_EQ_INT(sqlite3_stmt_busy(tst), 0);
        CHECK_EQ_INT(sqlite3_data_count(tst), 0);
        g_mock_drain_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
    }

    /* bsqlite_format_real grow + retry failure must not leak heap buffer (verified under LSan). */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_mock_drain_mode = 11;
        g_mock_fmt_calls = 0;
        g_mock_fmt_mode = 1;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        /* First column fetch on stmt triggers >63B grow then retry failure. */
        CHECK(sqlite3_column_text(tst, 0) == NULL);
        CHECK_EQ_INT(g_mock_fmt_calls, 2);
        CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_ERROR);
        g_mock_drain_mode = 0;
        g_mock_fmt_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
    }

    /* Trap inside bsqlite_format_real and bsqlite_parse_real. */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_mock_drain_mode = 11;
        g_mock_fmt_mode = 2;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK(sqlite3_column_text(tst, 0) == NULL);
        g_mock_drain_mode = 0;
        g_mock_fmt_mode = 0;
        check_trapped_latched(tdb, tst);

        tdb = NULL; tst = NULL;
        g_mock_drain_mode = 12;
        g_mock_parse_trap = 1;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK(sqlite3_column_double(tst, 0) == 0.0);
        g_mock_drain_mode = 0;
        g_mock_parse_trap = 0;
        check_trapped_latched(tdb, tst);
    }

    /* Pager poisoning mid-batch (materialized & FastRange, NOMUTEX & FULLMUTEX)
     * must return SQLITE_IOERR immediately without serving buffered rows or clearing errmsg_dirty. */
    {
        const int mflags[2] = { SQLITE_OPEN_NOMUTEX, SQLITE_OPEN_FULLMUTEX };
        const int bstatuses[3] = { 1 /* MAT */, 5 /* RANGE_B0 */, 7 /* RANGE_B1 */ };
        for (int mi = 0; mi < 2; mi++) {
            for (int si = 0; si < 3; si++) {
                sqlite3 *tdb = NULL;
                sqlite3_stmt *tst = NULL;
                g_mock_drain_mode = 1;
                g_mock_drain_status = bstatuses[si];
                g_mock_poisoned = 0;
                g_mock_exec_ioerr = 0;
                CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                /* Sibling exec triggers poisoning SQLITE_IOERR. */
                g_mock_exec_ioerr = 2;
                CHECK_EQ_INT(sqlite3_exec(tdb, "UPDATE t SET x=1", NULL, NULL, NULL), SQLITE_IOERR);
                CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_IOERR);
                /* Next step on batched stmt MUST return SQLITE_IOERR (not buffered row 101!). */
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_IOERR);
                CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_IOERR);
                CHECK(strcmp(sqlite3_errmsg(tdb), "disk I/O error") == 0);
                g_mock_poisoned = 0;
                g_mock_exec_ioerr = 0;
                g_mock_drain_mode = 0;
                CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
            }
        }
        /* Non-poisoning IOERR must NOT drop already-buffered materialized rows. */
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_mock_drain_mode = 1;
        g_mock_drain_status = 1;
        g_mock_poisoned = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
        g_mock_exec_ioerr = 1;
        CHECK_EQ_INT(sqlite3_exec(tdb, "SELECT 1", NULL, NULL, NULL), SQLITE_IOERR);
        g_mock_exec_ioerr = 0;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 101);
        g_mock_drain_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);

        /* FastRange write_epoch invalidation reports exact consumed advance (1 for B0, 0 for B1 at pos=0). */
        for (int b1 = 0; b1 <= 1; b1++) {
            tdb = NULL; tst = NULL;
            g_mock_drain_mode = 1;
            g_mock_drain_status = b1 ? 7 : 5;
            g_mock_drain_last_adv = 999u;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
            /* Interleaved exec invalidates range batch. */
            CHECK_EQ_INT(sqlite3_exec(tdb, "UPDATE t SET x=2", NULL, NULL, NULL), SQLITE_OK);
            g_mock_drain_calls = 0;
            g_mock_drain_last_adv = 999u;
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
            CHECK_EQ_INT(g_mock_drain_calls, 1);
            CHECK_EQ_INT((int)g_mock_drain_last_adv, b1 ? 0 : 1);
            g_mock_drain_mode = 0;
            CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        }
    }

    /* Probe-pending poison state survives shim-local error clearing for non-IO errors. */
    {
        const int mflags[2] = { SQLITE_OPEN_NOMUTEX, SQLITE_OPEN_FULLMUTEX };
        const int bstatuses[3] = { 1 /* MAT */, 5 /* RANGE_B0 */, 7 /* RANGE_B1 */ };
        const int32_t err_rcs[2] = { BSQLITE_CONSTRAINT, BSQLITE_BUSY };
        const int exp_sql[2] = { SQLITE_CONSTRAINT, SQLITE_BUSY };
        for (int mi = 0; mi < 2; mi++) {
            for (int si = 0; si < 3; si++) {
                for (int ei = 0; ei < 2; ei++) {
                    for (int ci = 0; ci < 3; ci++) {
                        sqlite3 *tdb = NULL;
                        sqlite3_stmt *tst = NULL;
                        g_mock_drain_mode = 1;
                        g_mock_drain_status = bstatuses[si];
                        g_mock_poisoned = 0;
                        g_mock_exec_ioerr = 0;
                        g_mock_exec_rc = BSQLITE_OK;
                        g_mock_exec_poison = 0;
                        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                        CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                        /* Sibling returns CONSTRAINT/BUSY while poisoning the pager. */
                        g_mock_exec_rc = err_rcs[ei];
                        g_mock_exec_poison = 1;
                        CHECK_EQ_INT(sqlite3_exec(tdb, "UPDATE t SET x=1", NULL, NULL, NULL), exp_sql[ei]);
                        CHECK_EQ_INT(sqlite3_errcode(tdb), exp_sql[ei]);
                        g_mock_exec_rc = BSQLITE_OK;
                        g_mock_exec_poison = 0;
                        /* Shim-local API clears errmsg_dirty without entering Blood. */
                        if (ci == 0) {
                            CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                        } else if (ci == 1) {
                            sqlite3_stmt *empty = (sqlite3_stmt *)(uintptr_t)1;
                            CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "", -1, &empty, NULL), SQLITE_OK);
                            CHECK(empty == NULL);
                        } else {
                            CHECK_EQ_INT(sqlite3_set_authorizer(tdb, NULL, NULL), SQLITE_OK);
                        }
                        CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_OK);
                        /* Next step MUST probe and return SQLITE_IOERR, not buffered row 101. */
                        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_IOERR);
                        CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_IOERR);
                        g_mock_poisoned = 0;
                        /* Confirmed poison stays sticky on a new statement even after clear and reset. */
                        if (si == 0 && ci == 0) {
                            sqlite3_stmt *tst2 = NULL;
                            CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                            CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst2, NULL), SQLITE_OK);
                            g_mock_drain_calls = 0;
                            for (int k = 0; k < 5; k++) {
                                CHECK_EQ_INT(sqlite3_step(tst2), SQLITE_ROW);
                            }
                            CHECK_EQ_INT(g_mock_drain_calls, 0);
                            CHECK_EQ_INT(sqlite3_finalize(tst2), SQLITE_OK);
                        }
                        g_mock_drain_mode = 0;
                        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
                    }
                }
            }
            /* Non-poisoned CONSTRAINT/BUSY clears probe-pending on the first successful probe. */
            for (int ei = 0; ei < 2; ei++) {
                sqlite3 *tdb = NULL;
                sqlite3_stmt *tst = NULL;
                g_mock_drain_mode = 1;
                g_mock_drain_status = 1;
                g_mock_poisoned = 0;
                g_mock_exec_ioerr = 0;
                g_mock_exec_rc = BSQLITE_OK;
                g_mock_exec_poison = 0;
                CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                g_mock_exec_rc = err_rcs[ei];
                CHECK_EQ_INT(sqlite3_exec(tdb, "UPDATE t SET x=1", NULL, NULL, NULL), exp_sql[ei]);
                g_mock_exec_rc = BSQLITE_OK;
                CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_errcode(tdb), SQLITE_OK);
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 101);
                CHECK_EQ_INT(g_mock_drain_calls, 1);
                /* Probe-pending is cleared, so the next buffered row skips probing. */
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 102);
                CHECK_EQ_INT(g_mock_drain_calls, 0);
                g_mock_drain_mode = 0;
                CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
            }
            /* Non-poisoned CONSTRAINT before batch arming still clears on first probe. */
            {
                sqlite3 *tdb = NULL;
                sqlite3_stmt *tst = NULL;
                g_mock_drain_mode = 1;
                g_mock_drain_status = 1;
                g_mock_poisoned = 0;
                CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                g_mock_exec_rc = BSQLITE_CONSTRAINT;
                CHECK_EQ_INT(sqlite3_exec(tdb, "INSERT INTO t VALUES(1)", NULL, NULL, NULL), SQLITE_CONSTRAINT);
                g_mock_exec_rc = BSQLITE_OK;
                CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 101);
                CHECK_EQ_INT(g_mock_drain_calls, 0);
                g_mock_drain_mode = 0;
                CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
            }
            /* Confirmed poison stays sticky across error clears, ok probes, and later non-IO errors. */
            {
                sqlite3 *tdb = NULL;
                sqlite3_stmt *tst = NULL;
                sqlite3_stmt *tst2 = NULL;
                g_mock_drain_mode = 1;
                g_mock_drain_status = 1;
                g_mock_poisoned = 0;
                g_mock_exec_ioerr = 0;
                CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                g_mock_exec_ioerr = 2;
                CHECK_EQ_INT(sqlite3_exec(tdb, "SELECT 1", NULL, NULL, NULL), SQLITE_IOERR);
                g_mock_exec_ioerr = 0;
                g_mock_poisoned = 0;
                CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 101);
                CHECK_EQ_INT(g_mock_drain_calls, 1);
                /* Subsequent non-IO error must not downgrade confirmed poison to probe-pending. */
                g_mock_exec_rc = BSQLITE_CONSTRAINT;
                CHECK_EQ_INT(sqlite3_exec(tdb, "UPDATE t SET x=1", NULL, NULL, NULL), SQLITE_CONSTRAINT);
                g_mock_exec_rc = BSQLITE_OK;
                CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 102);
                CHECK_EQ_INT(g_mock_drain_calls, 1);
                /* Re-asserting poison without a new error is still caught on the next step. */
                g_mock_poisoned = 1;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_IOERR);
                g_mock_poisoned = 0;
                CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst2, NULL), SQLITE_OK);
                g_mock_drain_calls = 0;
                for (int k = 0; k < 5; k++) {
                    CHECK_EQ_INT(sqlite3_step(tst2), SQLITE_ROW);
                }
                CHECK_EQ_INT(g_mock_drain_calls, 0);
                g_mock_drain_mode = 0;
                CHECK_EQ_INT(sqlite3_finalize(tst2), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
            }
            /* Materialized batch probes once on write-epoch bump, keeps buffered snapshot if current. */
            {
                sqlite3 *tdb = NULL;
                sqlite3_stmt *tst = NULL;
                g_mock_drain_mode = 1;
                g_mock_drain_status = 1;
                g_mock_poisoned = 0;
                g_mock_stale = 0;
                g_mock_exec_stale = 0;
                CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                CHECK_EQ_INT(sqlite3_exec(tdb, "UPDATE t SET x=2", NULL, NULL, NULL), SQLITE_OK);
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 101);
                CHECK_EQ_INT(g_mock_drain_calls, 1);
                /* Epoch updated on healthy probe: next buffered row skips probing. */
                g_mock_drain_calls = 0;
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 102);
                CHECK_EQ_INT(g_mock_drain_calls, 0);
                g_mock_drain_mode = 0;
                CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
            }
            /* Stale-catalog probe discards materialized batch without latching confirmed poison. */
            for (int use_err = 0; use_err <= 1; use_err++) {
                for (int clear_err = 0; clear_err <= 1; clear_err++) {
                    sqlite3 *tdb = NULL;
                    sqlite3_stmt *tst = NULL;
                    sqlite3_stmt *tst2 = NULL;
                    g_mock_drain_mode = 1;
                    g_mock_drain_status = 1;
                    g_mock_poisoned = 0;
                    g_mock_stale = 0;
                    g_mock_exec_stale = 1;
                    g_mock_exec_rc = use_err ? BSQLITE_CONSTRAINT : BSQLITE_OK;
                    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mflags[mi], NULL), SQLITE_OK);
                    CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst, NULL), SQLITE_OK);
                    CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                    CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                    CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
                    CHECK_EQ_I64(sqlite3_column_int64(tst, 0), 100);
                    CHECK_EQ_INT(sqlite3_exec(tdb, "INSERT OR ROLLBACK INTO g VALUES(1)", NULL, NULL, NULL),
                                 use_err ? SQLITE_CONSTRAINT : SQLITE_OK);
                    g_mock_exec_rc = BSQLITE_OK;
                    g_mock_exec_stale = 0;
                    if (clear_err) {
                        CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                    }
                    CHECK_EQ_INT(sqlite3_step(tst), SQLITE_BUSY);
                    CHECK_EQ_INT(sqlite3_stmt_busy(tst), 0);
                    CHECK_EQ_INT(sqlite3_data_count(tst), 0);
                    /* Second step must also not return a buffered row. */
                    CHECK_EQ_INT(sqlite3_step(tst), SQLITE_BUSY);
                    /* Clearing stale state lets a new statement batch again (not confirmed poisoned). */
                    g_mock_stale = 0;
                    CHECK_EQ_INT(sqlite3_exec(tdb, "", NULL, NULL, NULL), SQLITE_OK);
                    CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst2, NULL), SQLITE_OK);
                    g_mock_drain_calls = 0;
                    CHECK_EQ_INT(sqlite3_step(tst2), SQLITE_ROW);
                    CHECK_EQ_INT(sqlite3_step(tst2), SQLITE_ROW);
                    CHECK_EQ_INT(sqlite3_step(tst2), SQLITE_ROW);
                    CHECK_EQ_I64(sqlite3_column_int64(tst2, 0), 100);
                    CHECK(g_mock_drain_calls >= 1);
                    g_mock_drain_mode = 0;
                    CHECK_EQ_INT(sqlite3_finalize(tst2), SQLITE_OK);
                    CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
                    CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
                }
            }
        }
    }

    /* Pending-bind & deferred-reset trap/malformed-descriptor checks (NOMUTEX). */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_split_semi = 1;
        g_mock_bas_calls = 0;
        g_mock_bas_prev_flags = 0;
        g_mock_bas_prev_count = 0;
        g_mock_bas_last_flags = 0;
        g_mock_bas_last_count = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst, NULL), SQLITE_OK);
        /* Buffered bind does not cross FFI until step. */
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 42), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bas_calls, 0);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(g_mock_bas_calls, 1);
        CHECK_EQ_INT((int)g_mock_bas_last_flags, 2);
        CHECK_EQ_INT((int)g_mock_bas_last_count, 1);
        /* Deferred reset folds into next bind+step. */
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 43), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bas_calls, 1);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(g_mock_bas_calls, 2);
        CHECK_EQ_INT((int)g_mock_bas_last_flags, 3);
        /* ABI_BUSY preserves pending reset and pending binds for retry. */
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 44), SQLITE_OK);
        g_mock_bas_mode = 1;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_BUSY);
        CHECK_EQ_INT(g_mock_bas_calls, 3);
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(g_mock_bas_calls, 5); /* flush reset+bind, then armed step */
        CHECK_EQ_INT((int)g_mock_bas_prev_flags, 1);
        CHECK_EQ_INT((int)g_mock_bas_prev_count, 1);
        CHECK_EQ_INT((int)g_mock_bas_last_flags, 2);
        CHECK_EQ_INT((int)g_mock_bas_last_count, 0);
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        /* Trap inside bsqlite_bind_and_step on fresh NOMUTEX handle latches db->trapped. */
        tdb = NULL; tst = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 45), SQLITE_OK);
        g_trap = TRAP_BIND_AND_STEP;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        check_trapped_latched(tdb, tst);
        g_mock_split_semi = 0;
    }

    {
        /* Trap inside deferred reset flushed by sqlite3_exec. */
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_split_semi = 1;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        g_trap = TRAP_RESET;
        CHECK_EQ_INT(sqlite3_exec(tdb, "COMMIT", NULL, NULL, NULL), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        check_trapped_latched(tdb, tst);
        g_mock_split_semi = 0;
    }

    {
        /* Malformed bsqlite_bind_and_step output descriptors return SQLITE_INTERNAL. */
        static const int bad_bas_modes[] = { 2, 3, 4, 5, 7 };
        for (size_t i = 0; i < sizeof(bad_bas_modes) / sizeof(bad_bas_modes[0]); i++) {
            sqlite3 *tdb = NULL;
            sqlite3_stmt *tst = NULL;
            g_mock_bas_mode = 0;
            g_mock_split_semi = 1;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst, NULL), SQLITE_OK);
            if (bad_bas_modes[i] == 3) {
                CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 1), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
                CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
            }
            CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 2), SQLITE_OK);
            g_mock_bas_mode = bad_bas_modes[i];
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
            g_mock_bas_mode = 0;
            CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        }
        /* Partial bind apply + BSQLITE_LIMIT returns SQLITE_TOOBIG and commits applied prefix. */
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_mock_bas_mode = 0;
        g_mock_split_semi = 1;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 10), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 20), SQLITE_OK);
        g_mock_bas_mode = 6;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_TOOBIG);
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);

        /* R3: (had_reset=1, reset_done=0, applied=1) on failure -> SQLITE_INTERNAL, no shadow write. */
        tdb = NULL; tst = NULL;
        g_mock_nparam = 1u;
        g_mock_stmt_sql_text = "INSERT INTO t VALUES(?1)";
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, g_mock_stmt_sql_text, -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "keep", 4, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "mutated", 7, SQLITE_STATIC), SQLITE_OK);
        g_mock_bas_mode = 10;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
        g_mock_bas_mode = 0;
        {
            int bas_before = g_mock_bas_calls;
            char *exp = sqlite3_expanded_sql(tst);
            CHECK(exp != NULL);
            CHECK_EQ_INT(strcmp(exp, "INSERT INTO t VALUES('keep')"), 0);
            CHECK_EQ_INT(g_mock_bas_calls, bas_before);
            sqlite3_free(exp);
        }
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);

        /* R3: (rc=BSQLITE_BUSY, applied=1, orig_count=2) -> SQLITE_INTERNAL, no shadow write. */
        tdb = NULL; tst = NULL;
        g_mock_nparam = 2u;
        g_mock_stmt_sql_text = "INSERT INTO t VALUES(?1, ?2)";
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, g_mock_stmt_sql_text, -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "a", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 2, "b", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "x", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 2, "y", 1, SQLITE_STATIC), SQLITE_OK);
        g_mock_bas_mode = 11;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
        g_mock_bas_mode = 0;
        {
            int bas_before = g_mock_bas_calls;
            char *exp = sqlite3_expanded_sql(tst);
            CHECK(exp != NULL);
            CHECK_EQ_INT(strcmp(exp, "INSERT INTO t VALUES('a', 'b')"), 0);
            CHECK_EQ_INT(g_mock_bas_calls, bas_before);
            sqlite3_free(exp);
        }
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);

        /* R3: (rc=BSQLITE_BUSY, applied=2, orig_count=2) commits both binds and clears pending. */
        tdb = NULL; tst = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, g_mock_stmt_sql_text, -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "a", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 2, "b", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "x", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 2, "y", 1, SQLITE_STATIC), SQLITE_OK);
        g_mock_bas_mode = 12;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_BUSY);
        g_mock_bas_mode = 0;
        {
            int bas_before = g_mock_bas_calls;
            char *exp = sqlite3_expanded_sql(tst);
            CHECK(exp != NULL);
            CHECK_EQ_INT(strcmp(exp, "INSERT INTO t VALUES('x', 'y')"), 0);
            CHECK_EQ_INT(g_mock_bas_calls, bas_before);
            sqlite3_free(exp);
        }
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);

        /* R3: (rc=BSQLITE_BUSY, applied=0, orig_count=2) retains both binds for retry. */
        tdb = NULL; tst = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, g_mock_stmt_sql_text, -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "p", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(tst, 2, "q", 1, SQLITE_STATIC), SQLITE_OK);
        g_mock_bas_mode = 1;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_BUSY);
        g_mock_bas_mode = 0;
        {
            int bas_before = g_mock_bas_calls;
            char *exp = sqlite3_expanded_sql(tst);
            CHECK(exp != NULL);
            CHECK_EQ_INT(strcmp(exp, "INSERT INTO t VALUES('p', 'q')"), 0);
            CHECK_EQ_INT(g_mock_bas_calls, bas_before + 1);
            sqlite3_free(exp);
        }
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        g_mock_stmt_sql_text = NULL;
        g_mock_nparam = 1u;
        g_mock_split_semi = 0;
    }

    /* R2: ROW never defers reset (even if unknown 0x80000000 bit is set). */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_trap = TRAP_NONE;
        g_mock_split_semi = 0;
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT ?1", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);
        g_mock_bas_mode = 9;
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
    }

    /* R2: reset_epoch invalidates CLEAN_DONE across exec, prepare+step, non-clean BAS, and set_errmsg. */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *ins = NULL;
        sqlite3_stmt *pg = NULL;
        g_trap = TRAP_NONE;
        g_mock_split_semi = 1;
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &ins, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA bsqlite_fast_paths = 0", -1, &pg, NULL), SQLITE_OK);

        /* Baseline: without intervening op, CLEAN_DONE reset IS deferred. */
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 0);

        /* sqlite3_set_errmsg flushes pending_reset_head immediately. */
        CHECK_EQ_INT(sqlite3_set_errmsg(tdb, SQLITE_OK, NULL), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 0);
        CHECK_EQ_INT(sqlite3_set_errmsg(tdb, SQLITE_ERROR, "boom"), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);
        CHECK_EQ_INT(sqlite3_set_errmsg(tdb, SQLITE_OK, NULL), SQLITE_OK);

        /* PRAGMA via sqlite3_exec between step(ins)==DONE and reset(ins) disables defer. */
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 3), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA bsqlite_fast_paths = 0", NULL, NULL, NULL), SQLITE_OK);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);

        /* PRAGMA via already-prepared step (raw bsqlite_step) disables defer. */
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 4), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_step(pg), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(pg), SQLITE_OK);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);

        /* PRAGMA via already-prepared step through BAS without CLEAN_DONE disables defer. */
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 5), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_bind_int64(pg, 1, 0), SQLITE_OK);
        g_mock_bas_mode = 8;
        CHECK_EQ_INT(sqlite3_step(pg), SQLITE_DONE);
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_reset(pg), SQLITE_OK);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);

        /* sqlite3_set_errmsg between step(ins)==DONE and reset(ins) disables defer. */
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 6), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_set_errmsg(tdb, SQLITE_OK, NULL), SQLITE_OK);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 1);

        CHECK_EQ_INT(sqlite3_finalize(pg), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        g_mock_split_semi = 0;
    }

    /* R2: deferred CLEAN_DONE reset flushed before BS_ROW_BATCH cached step AND BS_ROW_ARMED drain_rows. */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *ins = NULL;
        sqlite3_stmt *sel = NULL;
        sqlite3_stmt *sel2 = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_drain_mode = 1;
        g_mock_drain_status = 1;
        g_mock_split_semi = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &ins, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &sel, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &sel2, NULL), SQLITE_OK);
        /* Advance sel into BS_ROW_BATCH (4 buffered rows). */
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(sel, 0), 100);
        /* Park ins with a deferred CLEAN_DONE reset (mock stmt_info reports ro=1, nc=1 so write_epoch stays equal). */
        g_mock_split_semi = 1;
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 0);
        /* Next cached BS_ROW_BATCH step on sel must flush ins before returning row 101. */
        g_mock_drain_calls = 0;
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(sel, 0), 101);
        CHECK_EQ_INT(g_mock_reset_calls, 1);
        CHECK_EQ_INT(g_mock_drain_calls, 0);

        /* Advance sel2 into BS_ROW_ARMED (2 steps), then park ins and trigger drain_rows on 3rd step. */
        g_mock_split_semi = 0;
        CHECK_EQ_INT(sqlite3_step(sel2), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(sel2), SQLITE_ROW);
        g_mock_split_semi = 1;
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 0);
        g_mock_drain_calls = 0;
        g_mock_reset_at_drain = -1;
        CHECK_EQ_INT(sqlite3_step(sel2), SQLITE_ROW);
        CHECK(g_mock_drain_calls >= 1);
        CHECK_EQ_INT(g_mock_reset_at_drain, 1);

        g_mock_drain_mode = 0;
        g_mock_split_semi = 0;
        CHECK_EQ_INT(sqlite3_finalize(sel2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(sel), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
    }

    /* R2: NOMUTEX busy_handler clears itself, resets+rebinds stmt, leaves stmt2 deferred, returns 1. */
    {
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        sqlite3_stmt *tst2 = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_split_semi = 1;
        g_mock_bas_calls = 0;
        g_mock_bas_prev_flags = 0;
        g_mock_bas_prev_count = 0;
        g_mock_bas_last_flags = 0;
        g_mock_bas_last_count = 0;
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "INSERT INTO t VALUES(?1)", -1, &tst2, NULL), SQLITE_OK);
        trap_busy_r2_ctx bctx;
        memset(&bctx, 0, sizeof(bctx));
        bctx.db = tdb;
        bctx.stmt = tst;
        bctx.stmt2 = tst2;
        bctx.rebind_stmt = 1;
        CHECK_EQ_INT(sqlite3_busy_handler(tdb, trap_busy_r2_cb, &bctx), SQLITE_OK);
        g_file_busy_left = 1;
        g_mock_reset_at_step = -1;
        g_mock_bas_at_step = -1;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(bctx.calls, 1);
        CHECK_EQ_INT(bctx.stmt2_deferred, 1);
        CHECK_EQ_INT(bctx.stmt_buffered, 1);
        CHECK_EQ_INT(g_mock_reset_at_step, bctx.reset_after_cb + 2);
        CHECK_EQ_INT(g_mock_bas_at_step, bctx.bas_after_cb + 1);
        CHECK_EQ_INT(g_mock_bas_calls, bctx.bas_after_cb + 2);
        CHECK_EQ_INT((int)g_mock_bas_prev_flags, 0);
        CHECK_EQ_INT((int)g_mock_bas_prev_count, 1);
        CHECK_EQ_INT((int)g_mock_bas_last_flags, 2);
        CHECK_EQ_INT((int)g_mock_bas_last_count, 0);
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);

        /* Same for bs_prepare_impl retry flushing deferred stmt2 before retry prepare. */
        memset(&bctx, 0, sizeof(bctx));
        bctx.db = tdb;
        bctx.stmt2 = tst2;
        CHECK_EQ_INT(sqlite3_busy_handler(tdb, trap_busy_r2_cb, &bctx), SQLITE_OK);
        g_prep_busy_left = 1;
        g_mock_reset_at_prep = -1;
        sqlite3_stmt *tst3 = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1", -1, &tst3, NULL), SQLITE_OK);
        CHECK_EQ_INT(bctx.calls, 1);
        CHECK_EQ_INT(bctx.stmt2_deferred, 1);
        CHECK_EQ_INT(g_mock_reset_at_prep, bctx.reset_after_cb + 1);
        CHECK_EQ_INT(sqlite3_finalize(tst3), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(tst2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        g_mock_split_semi = 0;
    }

    /* R3: aggregate retained_bytes guards buffering against BS_MAX_RETAINED - BS_PBINDS_CAP. */
    {
        const int sz64m = 64 * 1024 * 1024;
        const int sz64m_m2k = sz64m - 2048;
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_split_semi = 1;
        g_mock_nparam = 10u;
        char *big = (char *)malloc((size_t)sz64m);
        CHECK(big != NULL);
        memset(big, 'L', (size_t)sz64m);
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT ?10", -1, &tst, NULL), SQLITE_OK);
        /* Single 64 MiB bind stays direct for itself without disabling buffering. */
        g_mock_bind_text_calls = 0;
        g_mock_bind_blob_calls = 0;
        g_mock_bind_i64_calls = 0;
        g_mock_bind_dbl_calls = 0;
        g_mock_bind_null_calls = 0;
        g_mock_bas_calls = 0;
        CHECK_EQ_INT(sqlite3_bind_text(tst, 1, big, 70000, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_text_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 1), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 0);
        CHECK_EQ_INT(sqlite3_bind_blob(tst, 1, big, sz64m, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_blob_calls, 1);
        CHECK_EQ_INT(g_mock_bas_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 2), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 0);
        /* Exact boundary: retained == 128 MiB - 2048 still permits buffering up to 2040 B. */
        CHECK_EQ_INT(sqlite3_bind_blob(tst, 2, big, sz64m_m2k, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_blob_calls, 2);
        CHECK_EQ_INT(g_mock_bas_calls, 2);
        CHECK_EQ_INT(sqlite3_bind_blob(tst, 3, "a", 1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_blob_calls, 2);
        CHECK_EQ_INT(g_mock_bas_calls, 2);
        /* Overflowing pbinds flushes slot 3 (retained = 128 MiB - 2047 > threshold),
         * activating has_large_bind so post-flush re-check sends slot 4 direct. */
        CHECK_EQ_INT(sqlite3_bind_blob(tst, 4, big, 2040, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bas_calls, 3);
        CHECK_EQ_INT(g_mock_bind_blob_calls, 3);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 3), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 1);
        /* Overwriting heap slot 1 with int64 (slow/heap-array path) drops retained and re-enables buffering. */
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 7), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 2);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 4), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 2);
        /* Zeroblob (is_heap=0, len=64 MiB) charges retained; int64/dbl/null/clear drop it. */
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, (sqlite3_uint64)sz64m), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_blob_calls, 4);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 5), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 3);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 8), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 4);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 6), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 4);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, (sqlite3_uint64)sz64m), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_double(tst, 1, 1.5), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_dbl_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 7), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 4);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, (sqlite3_uint64)sz64m), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_null(tst, 1), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_null_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 8), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 4);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, (sqlite3_uint64)sz64m), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_clear_bindings(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 5, 9), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 4);
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);

        /* Inline-binds (nparam <= 4) bs_bind_record_i64 clears non-heap zeroblob retained bytes. */
        tst = NULL;
        g_mock_nparam = 4u;
        g_mock_bind_i64_calls = 0;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT ?4", -1, &tst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_blob(tst, 1, big, sz64m, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 2, (sqlite3_uint64)sz64m), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 3, 1), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 2, 2), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 2);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 3, 3), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 2);
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);

        /* Shadow-array OOM sets bind_oom=1 and latches has_large_bind=1 until clear_bindings. */
        tst = NULL;
        g_mock_nparam = 8u;
        g_mock_bind_i64_calls = 0;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT ?8", -1, &tst, NULL), SQLITE_OK);
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_bind_blob(tst, 1, big, 3000, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(g_mock_calloc_fail_next, 0);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 2, 10), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 1);
        CHECK_EQ_INT(sqlite3_bind_null(tst, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 2, 11), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 2);
        CHECK_EQ_INT(sqlite3_clear_bindings(tst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 2, 12), SQLITE_OK);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 2);
        CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);

        free(big);
        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
        g_mock_nparam = 1u;
        g_mock_split_semi = 0;
    }

    {
        /* BS_ROW_ONE 2nd-step routing through bsqlite_bind_and_step(BS_BAS_STEP):
         * deferred reset, trap latching, malformed descriptor, BSQLITE_OK, and high-bit ignore. */
        sqlite3 *tdb = NULL;
        sqlite3_stmt *tst = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_split_semi = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &tdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT ?1", -1, &tst, NULL), SQLITE_OK);
        /* Step 1 -> ROW (on becomes BS_ROW_ONE). */
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        /* Step 2 -> DONE with BS_BAS_OUT_CLEAN_DONE -> sqlite3_reset is deferred. */
        g_mock_split_semi = 1;
        g_mock_bas_calls = 0;
        g_mock_reset_calls = 0;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_DONE);
        CHECK_EQ_INT(g_mock_bas_calls, 1);
        CHECK_EQ_INT((int)g_mock_bas_last_flags, 2);
        CHECK_EQ_INT((int)g_mock_bas_last_count, 0);
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        CHECK_EQ_INT(g_mock_reset_calls, 0);
        /* Unknown high bit (0x80000000) on BS_ROW_ONE ROW is ignored; enters BS_ROW_ARMED. */
        CHECK_EQ_INT(sqlite3_bind_int64(tst, 1, 7), SQLITE_OK);
        g_mock_split_semi = 0;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        g_mock_bas_mode = 9;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        g_mock_bas_mode = 0;
        CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        /* Malformed descriptor (applied=1 or RESET_DONE) and BSQLITE_OK on BS_ROW_ONE -> SQLITE_INTERNAL. */
        static const int bad_one[] = { 2, 4, 5 };
        for (size_t i = 0; i < sizeof(bad_one) / sizeof(bad_one[0]); i++) {
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
            g_mock_bas_mode = bad_one[i];
            CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
            g_mock_bas_mode = 0;
            CHECK_EQ_INT(sqlite3_reset(tst), SQLITE_OK);
        }
        /* Trap on BS_ROW_ONE 2nd step latches db->trapped. */
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_ROW);
        g_trap = TRAP_BIND_AND_STEP;
        CHECK_EQ_INT(sqlite3_step(tst), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        check_trapped_latched(tdb, tst);
        g_mock_split_semi = 0;
        g_mock_bas_mode = 0;
    }

    /* W11: bsqlite_bind_and_step_batch & bsqlite_reenter_reader trap / descriptor validation tests. */
    {
        sqlite3 *bdb = NULL;
        sqlite3_stmt *bst = NULL;
        sqlite3_stmt *bst2 = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_basb_mode = 0;
        g_mock_reenter_rc = BSQLITE_OK;
        g_mock_reenter_calls = 0;
        g_mock_split_semi = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &bdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb, "SELECT ?1", -1, &bst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb, "SELECT ?1", -1, &bst2, NULL), SQLITE_OK);
        /* Warm has_seen_row on bst and bst2. */
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst2), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(bst2), SQLITE_OK);

        /* Valid 2-row CLEAN_DONE batch: verify EAGER_DONE fired and trailing DONE makes 0 extra FFI calls. */
        g_mock_basb_mode = 10;
        g_mock_basb_calls = 0;
        int step0 = g_step_calls;
        int bas0 = g_mock_bas_calls;
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(g_mock_basb_calls, 1);
        CHECK((g_mock_basb_last_flags & 4u) != 0u);
        CHECK_EQ_INT((int)sqlite3_column_int64(bst, 0), 41);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT((int)sqlite3_column_int64(bst, 0), 42);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_DONE);
        CHECK_EQ_INT(g_step_calls, step0);
        CHECK_EQ_INT(g_mock_bas_calls, bas0 + 1);
        CHECK_EQ_INT(g_mock_basb_calls, 1);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);

        /* DRAIN_NEED_BYTES allocates byte slab on 1st call, 2nd call receives non-zero bytes_len. */
        g_mock_basb_mode = 9;
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT((int)g_mock_basb_last_bytes_len, 0);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 3), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK(g_mock_basb_last_bytes_len > 0u);
        CHECK(strcmp((const char *)sqlite3_column_text(bst, 0), "ok") == 0);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);

        /* Malformed/disallowed out_batch descriptors: modes 1..8 and 11 all yield SQLITE_INTERNAL. */
        static const int bad_modes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 11 };
        for (size_t i = 0; i < sizeof(bad_modes) / sizeof(bad_modes[0]); i++) {
            g_mock_basb_mode = bad_modes[i];
            CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, (sqlite3_int64)i + 10), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(bst), SQLITE_INTERNAL);
            CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);
        }

        /* Paused bst on CLEAN_DONE + >2048 B bind overflow on bst2 flushes deferred_done_stmt (reenter called). */
        g_mock_basb_mode = 10;
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 20), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        int rc0 = g_mock_reenter_calls;
        char big[300];
        memset(big, 'z', sizeof(big));
        for (int k = 0; k < 8; k++) {
            CHECK_EQ_INT(sqlite3_bind_text(bst2, 1, big, (int)sizeof(big), SQLITE_STATIC), SQLITE_OK);
        }
        CHECK_EQ_INT(g_mock_reenter_calls, rc0 + 1);
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_reset(bst2), SQLITE_OK);

        /* Unsolicited CLEAN_DONE when reenter is forced on bst2 fails if reenter returns error. */
        g_mock_basb_mode = 10;
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 30), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        g_mock_reenter_rc = BSQLITE_MISUSE;
        CHECK_EQ_INT(sqlite3_bind_int64(bst2, 1, 31), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst2), SQLITE_INTERNAL);
        g_mock_reenter_rc = BSQLITE_OK;
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_reset(bst2), SQLITE_OK);

        /* sqlite3_finalize(other) when deferred_done_stmt flush fails (non-trap):
         * still unlinks/finalizes other, returns SQLITE_INTERNAL, preserves db error. */
        sqlite3_stmt *bst_fin = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb, "SELECT ?1", -1, &bst_fin, NULL), SQLITE_OK);
        g_mock_basb_mode = 10;
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 35), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        int fin0 = g_finalize_calls;
        g_mock_reenter_rc = BSQLITE_MISUSE;
        CHECK_EQ_INT(sqlite3_finalize(bst_fin), SQLITE_INTERNAL);
        CHECK_EQ_INT(g_finalize_calls, fin0 + 1);
        CHECK_EQ_INT(sqlite3_errcode(bdb), SQLITE_INTERNAL);
        CHECK(strstr(sqlite3_errmsg(bdb), "reenter") != NULL);
        for (sqlite3_stmt *it = sqlite3_next_stmt(bdb, NULL); it; it = sqlite3_next_stmt(bdb, it)) {
            CHECK(it != bst_fin);
        }
        g_mock_reenter_rc = BSQLITE_OK;
        CHECK_EQ_INT(sqlite3_reset(bst), SQLITE_OK);

        /* sqlite3_finalize(other) when deferred_done_stmt flush traps:
         * still finalizes other, returns SQLITE_INTERNAL, latches db->trapped. */
        sqlite3_stmt *bst_trap = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb, "SELECT ?1", -1, &bst_trap, NULL), SQLITE_OK);
        g_mock_basb_mode = 10;
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 40), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        int fin1 = g_finalize_calls;
        g_trap = TRAP_REENTER_READER;
        CHECK_EQ_INT(sqlite3_finalize(bst_trap), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        CHECK_EQ_INT(g_finalize_calls, fin1 + 1);
        CHECK_EQ_INT(sqlite3_finalize(bst2), SQLITE_OK);
        check_trapped_latched(bdb, bst);

        /* BSQLITE_TRAP from bsqlite_reenter_reader on bind also latches db->trapped. */
        sqlite3 *bdb_rb = NULL;
        sqlite3_stmt *bst_rb = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &bdb_rb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb_rb, "SELECT ?1", -1, &bst_rb, NULL), SQLITE_OK);
        g_mock_basb_mode = 0;
        CHECK_EQ_INT(sqlite3_step(bst_rb), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(bst_rb), SQLITE_OK);
        g_mock_basb_mode = 10;
        CHECK_EQ_INT(sqlite3_bind_int64(bst_rb, 1, 40), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst_rb), SQLITE_ROW);
        g_trap = TRAP_REENTER_READER;
        CHECK_EQ_INT(sqlite3_bind_int64(bst_rb, 1, 41), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        check_trapped_latched(bdb_rb, bst_rb);
        g_mock_basb_mode = 0;

        /* sqlite3_bind_zeroblob64 enforces SQLITE_LIMIT_LENGTH and returns SQLITE_NOMEM on OOM. */
        sqlite3 *zdb = NULL;
        sqlite3_stmt *zst = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &zdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(zdb, "SELECT ?1", -1, &zst, NULL), SQLITE_OK);
        int prev_lim = sqlite3_limit(zdb, SQLITE_LIMIT_LENGTH, 128);
        CHECK(prev_lim > 8192);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(zst, 1, 8192), SQLITE_TOOBIG);
        CHECK_EQ_INT(sqlite3_errcode(zdb), SQLITE_TOOBIG);
        CHECK_EQ_INT(sqlite3_limit(zdb, SQLITE_LIMIT_LENGTH, prev_lim), 128);
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(zst, 1, 8192), SQLITE_NOMEM);
        CHECK_EQ_INT(sqlite3_errcode(zdb), SQLITE_NOMEM);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(zst, 1, 8192), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(zst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(zdb), SQLITE_OK);

        /* BSQLITE_TRAP from bsqlite_bind_and_step_batch latches db->trapped. */
        sqlite3 *bdb2 = NULL;
        sqlite3_stmt *bs3 = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &bdb2,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(bdb2, "SELECT ?1", -1, &bs3, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bs3), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(bs3), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(bs3, 1, 50), SQLITE_OK);
        g_trap = TRAP_BIND_AND_STEP_BATCH;
        CHECK_EQ_INT(sqlite3_step(bs3), SQLITE_INTERNAL);
        g_trap = TRAP_NONE;
        check_trapped_latched(bdb2, bs3);
    }

    {
        /* deserialize: OOM in bs_materialize_last_pbinds (BS_CALLOC for nparam >= 5) must
         * finalize nh and leave handle == 0 instead of installing NULLed bindings. */
        sqlite3 *odb = NULL;
        sqlite3_stmt *ost = NULL;
        g_trap = TRAP_NONE;
        g_mock_bas_mode = 0;
        g_mock_basb_mode = 0;
        g_mock_split_semi = 1;
        g_mock_nparam = 5u;
        g_mock_stmt_sql_text = "SELECT ?1,?2,?3,?4,?5";
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &odb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(odb, g_mock_stmt_sql_text, -1, &ost, NULL), SQLITE_OK);
        g_mock_bind_i64_calls = 0;
        int bas_before = g_mock_bas_calls;
        for (int i = 1; i <= 5; i++) {
            CHECK_EQ_INT(sqlite3_bind_int64(ost, i, (sqlite3_int64)i * 10), SQLITE_OK);
        }
        CHECK_EQ_INT(g_mock_bind_i64_calls, 0);
        CHECK_EQ_INT(sqlite3_step(ost), SQLITE_DONE);
        CHECK_EQ_INT(g_mock_bas_calls, bas_before + 1);
        CHECK_EQ_INT((int)g_mock_bas_last_count, 5);
        CHECK_EQ_INT(sqlite3_reset(ost), SQLITE_OK);

        g_mock_quiet_prepare_calls = 0;
        g_mock_bind_i64_calls = 0;
        int fin_before = g_finalize_calls;
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_deserialize(odb, "main", NULL, 0, 0, 0), SQLITE_OK);
        CHECK_EQ_INT(g_mock_calloc_fail_next, 0);
        CHECK_EQ_INT(g_mock_quiet_prepare_calls, 1);
        CHECK_EQ_INT(g_mock_bind_i64_calls, 0);
        CHECK_EQ_INT(g_finalize_calls, fin_before + 4); /* 2: raw_pragma, 1: retire old, 1: finalize nh */
        CHECK_EQ_INT(sqlite3_step(ost), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_bind_int64(ost, 1, 99), SQLITE_SCHEMA);
        CHECK(sqlite3_expanded_sql(ost) == NULL);
        CHECK_EQ_INT(sqlite3_errcode(odb), SQLITE_NOMEM);
        CHECK_EQ_INT(sqlite3_finalize(ost), SQLITE_OK);
        CHECK_EQ_INT(g_finalize_calls, fin_before + 4);
        CHECK_EQ_INT(sqlite3_close(odb), SQLITE_OK);
        g_mock_nparam = 1u;
        g_mock_split_semi = 0;
        g_mock_stmt_sql_text = NULL;
    }

    {
        /* Metadata refresh OOM (2 -> 10), traps on step, long column names (>128 B), and
         * bsqlite_bind_and_step_batch width-change handling (fallback vs malformed out_rows). */
        sqlite3 *mdb = NULL;
        sqlite3_stmt *mst = NULL;
        g_trap = TRAP_NONE;
        g_mock_stmt_info_rc = BSQLITE_OK;
        g_mock_bas_mode = 0;
        g_mock_basb_mode = 0;
        g_mock_split_semi = 0;
        g_mock_nparam = 1u;
        g_mock_ncol = 2u;
        g_mock_col_name = "alpha";
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &mdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT ?1", -1, &mst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK(strcmp(sqlite3_column_name(mst, 0), "alpha") == 0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* OOM growing inline_cols -> heap_cols (2 -> 10) resets cursor, keeps ncol=2, retries. */
        int rst0 = g_mock_reset_calls;
        g_mock_bas_rebound = 1;
        g_mock_ncol = 10u;
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_NOMEM);
        g_mock_bas_rebound = 0;
        CHECK_EQ_INT(g_mock_calloc_fail_next, 0);
        CHECK_EQ_INT(g_mock_reset_calls, rst0 + 1);
        CHECK_EQ_INT(sqlite3_stmt_busy(mst), 0);
        CHECK_EQ_INT(sqlite3_errcode(mdb), SQLITE_NOMEM);
        CHECK_EQ_INT(sqlite3_column_count(mst), 2);
        CHECK_EQ_INT(sqlite3_data_count(mst), 0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_count(mst), 10);
        CHECK_EQ_INT(sqlite3_data_count(mst), 10);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* Overflowing ncol > INT_MAX returns SQLITE_NOMEM without mutating stmt. */
        g_mock_bas_rebound = 1;
        g_mock_ncol = (uint32_t)INT_MAX + 1u;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_NOMEM);
        g_mock_bas_rebound = 0;
        CHECK_EQ_INT(sqlite3_column_count(mst), 10);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* Shrink back to 1 and test long column name (>128 B) stability and rebound change. */
        char long_a[200];
        char long_b[200];
        memset(long_a, 'a', sizeof(long_a) - 1);
        long_a[sizeof(long_a) - 1] = '\0';
        memcpy(long_b, long_a, sizeof(long_b));
        long_b[190] = 'b';
        g_mock_ncol = 1u;
        g_mock_col_name = long_a;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW); /* retries latched BS_META_DIRTY */
        CHECK_EQ_INT(sqlite3_column_count(mst), 1);
        const char *p_a1 = sqlite3_column_name(mst, 0);
        CHECK(p_a1 != NULL && strcmp(p_a1, long_a) == 0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        int info0 = g_mock_stmt_info_calls;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK_EQ_INT(g_mock_stmt_info_calls, info0);
        CHECK(sqlite3_column_name(mst, 0) == p_a1);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        g_mock_bas_rebound = 1;
        g_mock_col_name = long_b;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        g_mock_bas_rebound = 0;
        const char *p_b = sqlite3_column_name(mst, 0);
        CHECK(p_b != NULL && strcmp(p_b, long_b) == 0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* Batch path without rebound bit skips bsqlite_stmt_info polling. */
        g_mock_ncol = 1u;
        g_mock_col_name = "x";
        g_mock_bas_rebound = 0;
        info0 = g_mock_stmt_info_calls;
        int basb0 = g_mock_basb_calls;
        CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK_EQ_INT(g_mock_basb_calls, basb0 + 1);
        CHECK_EQ_INT(g_mock_stmt_info_calls, info0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* Batch path with width change + out_rows=0 (DRAIN_NEED_BYTES) must not UAF freed batch. */
        basb0 = g_mock_basb_calls;
        g_mock_basb_mode = 9; /* DRAIN_NEED_BYTES (out_rows=0) when bytes_len < 4 */
        g_mock_bas_rebound = 1;
        g_mock_ncol = 3u;     /* width changes from 1 -> 3 during step */
        CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK_EQ_INT(g_mock_basb_calls, basb0 + 1);
        CHECK_EQ_INT(sqlite3_column_count(mst), 3);
        g_mock_bas_rebound = 0;
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* Batch path with width change + out_rows>0 rejects malformed descriptor cleanly. */
        g_mock_basb_mode = 0;
        CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 3), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW); /* warm has_seen_row at ncol=3 */
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        basb0 = g_mock_basb_calls;
        rst0 = g_mock_reset_calls;
        g_mock_basb_mode = 10; /* out_rows=2 */
        g_mock_bas_rebound = 1;
        g_mock_ncol = 2u;      /* width changes from 3 -> 2 while out_rows>0 */
        CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 4), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
        CHECK_EQ_INT(g_mock_basb_calls, basb0 + 1);
        CHECK_EQ_INT(g_mock_reset_calls, rst0 + 1);
        CHECK_EQ_INT(sqlite3_stmt_busy(mst), 0);
        CHECK_EQ_INT(sqlite3_column_count(mst), 2);
        CHECK_EQ_INT(sqlite3_data_count(mst), 0);
        g_mock_basb_mode = 0;
        g_mock_bas_rebound = 0;
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* BS_META_DIRTY retry: OOM on rebound bind_and_step retries even when rebound clears. */
        g_mock_bas_rebound = 1;
        g_mock_ncol = 10u;
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 5), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_NOMEM);
        CHECK_EQ_INT(sqlite3_stmt_busy(mst), 0);
        CHECK_EQ_INT(sqlite3_column_count(mst), 2);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        g_mock_bas_rebound = 0;
        CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 6), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_count(mst), 10);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* stmt_info error keeps cached col_names intact; retry drops meta lazily on rebound. */
        g_mock_bas_rebound = 1;
        g_mock_ncol = 1u;
        g_mock_col_name = "keep";
        g_mock_col_decl = "INT";
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        g_mock_bas_rebound = 0;
        const char *kp = sqlite3_column_name(mst, 0);
        CHECK(kp != NULL && strcmp(kp, "keep") == 0);
        CHECK(strcmp(sqlite3_column_decltype(mst, 0), "INT") == 0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        g_mock_bas_rebound = 1;
        g_mock_col_name = "changed";
        g_mock_stmt_info_rc = BSQLITE_LIMIT;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_TOOBIG);
        g_mock_bas_rebound = 0;
        g_mock_stmt_info_rc = BSQLITE_OK;
        CHECK_EQ_INT(sqlite3_stmt_busy(mst), 0);
        CHECK(sqlite3_column_name(mst, 0) == kp);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        g_mock_col_decl_rc = BSQLITE_LIMIT;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW); /* retries BS_META_DIRTY */
        CHECK(sqlite3_column_decltype(mst, 0) == NULL); /* lazy decltype error */
        CHECK(strcmp(sqlite3_column_name(mst, 0), "changed") == 0);
        g_mock_col_decl_rc = BSQLITE_OK;
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);

        /* Pending-fast refresh-failure on write stmt still bumps db->write_epoch. */
        sqlite3 *wdb = NULL;
        sqlite3_stmt *rd = NULL;
        sqlite3_stmt *wr = NULL;
        g_mock_ncol = 1u;
        g_mock_ro = 1u;
        g_mock_drain_mode = 1;
        g_mock_drain_status = 1; /* BS_DRAIN_ROWS (BS_BATCH_MAT, 4 rows) */
        g_mock_drain_calls = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &wdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "SELECT 1", -1, &rd, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(rd), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(rd), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(rd), SQLITE_ROW); /* fills 4-row batch */
        CHECK_EQ_INT(g_mock_drain_calls, 1);
        CHECK_EQ_INT(sqlite3_step(rd), SQLITE_ROW); /* served from batch, no drain */
        CHECK_EQ_INT(g_mock_drain_calls, 1);
        g_mock_ro = 0u;
        g_mock_nparam = 1u;
        CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "INSERT ?1", -1, &wr, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_stmt_readonly(wr), 0);
        g_mock_bas_rebound = 1;
        g_mock_ncol = 10u;
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_bind_int64(wr, 1, 7), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(wr), SQLITE_NOMEM);
        CHECK_EQ_INT(sqlite3_stmt_busy(wr), 0);
        g_mock_bas_rebound = 0;
        g_mock_ro = 1u;
        /* Reset wr to clear errmsg_dirty so rd probes solely due to bumped write_epoch. */
        CHECK_EQ_INT(sqlite3_reset(wr), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(rd), SQLITE_ROW);
        CHECK_EQ_INT(g_mock_drain_calls, 2);
        g_mock_drain_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(wr), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(rd), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(wdb), SQLITE_OK);

        /* sqlite3_deserialize OOM via bs_reset_stmt_cols_locked leaves stmt consistent. */
        g_mock_ncol = 2u;
        g_mock_nparam = 0u;
        g_mock_col_name = "pre";
        g_mock_stmt_sql_text = "SELECT 1, 2";
        sqlite3_stmt *ds = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(mdb, g_mock_stmt_sql_text, -1, &ds, NULL), SQLITE_OK);
        const char *dp = sqlite3_column_name(ds, 0);
        CHECK(dp != NULL && strcmp(dp, "pre") == 0);
        g_mock_ncol = 10u;
        g_mock_calloc_fail_next = 1;
        CHECK_EQ_INT(sqlite3_deserialize(mdb, "main", NULL, 0, 0, 0), SQLITE_OK);
        CHECK_EQ_INT(g_mock_calloc_fail_next, 0);
        CHECK_EQ_INT(sqlite3_column_count(ds), 2);
        CHECK(sqlite3_column_name(ds, 0) == dp);
        CHECK_EQ_INT(sqlite3_step(ds), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_finalize(ds), SQLITE_OK);
        g_mock_stmt_sql_text = NULL;
        g_mock_col_name = NULL;
        g_mock_col_decl = NULL;
        g_mock_nparam = 1u;

        CHECK_EQ_INT(sqlite3_finalize(mst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(mdb), SQLITE_OK);

        /* TRAP_STMT_INFO during rebound step (FULLMUTEX & NOMUTEX) latches db->trapped. */
        int mmodes[2] = { SQLITE_OPEN_FULLMUTEX, SQLITE_OPEN_NOMUTEX };
        for (int i = 0; i < 2; i++) {
            g_mock_ncol = 1u;
            g_mock_bas_rebound = 0;
            g_trap = TRAP_NONE;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &mdb,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mmodes[i], NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT 1", -1, &mst, NULL), SQLITE_OK);
            /* Unchanged armed step skips stmt_info polling in both mutex modes. */
            int si0 = g_mock_stmt_info_calls;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
            CHECK_EQ_INT(g_mock_stmt_info_calls, si0);
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            g_mock_bas_rebound = 1;
            g_trap = TRAP_STMT_INFO;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
            g_mock_bas_rebound = 0;
            g_trap = TRAP_NONE;
            check_trapped_latched(mdb, mst);
        }

        /* Protocol-violation paths with BS_BAS_OUT_REBOUND latch BS_META_DIRTY. */
        for (int i = 0; i < 2; i++) {
            g_mock_ncol = 2u;
            g_mock_nparam = 1u;
            g_mock_bas_mode = 0;
            g_mock_basb_mode = 0;
            g_mock_bas_rebound = 0;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &mdb,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mmodes[i], NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT ?1", -1, &mst, NULL), SQLITE_OK);
            /* Armed bs_step_bas_locked malformed descriptor with REBOUND latches DIRTY. */
            g_mock_bas_mode = 2;
            g_mock_bas_rebound = 1;
            g_mock_ncol = 4u;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
            g_mock_bas_mode = 0;
            g_mock_bas_rebound = 0;
            CHECK_EQ_INT(sqlite3_column_count(mst), 2);
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_column_count(mst), 4);
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            /* Armed bs_step_bas_locked BSQLITE_OK with REBOUND rejects and latches DIRTY. */
            g_mock_bas_mode = 5;
            g_mock_bas_rebound = 1;
            g_mock_ncol = 3u;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
            g_mock_bas_mode = 0;
            g_mock_bas_rebound = 0;
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_column_count(mst), 3);
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            if (mmodes[i] == SQLITE_OPEN_NOMUTEX) {
                /* bs_bas_reconcile / bs_bas_fail_clear rejection with REBOUND latches DIRTY. */
                g_mock_bas_mode = 2;
                g_mock_bas_rebound = 1;
                g_mock_ncol = 5u;
                CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 1), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
                g_mock_bas_mode = 0;
                g_mock_bas_rebound = 0;
                CHECK_EQ_INT(sqlite3_column_count(mst), 3);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_column_count(mst), 5);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                /* Pending-fast DONE with out_rows>0 and REBOUND latches DIRTY. */
                g_mock_basb_mode = 5;
                g_mock_bas_rebound = 1;
                g_mock_ncol = 6u;
                CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 2), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
                g_mock_basb_mode = 0;
                g_mock_bas_rebound = 0;
                CHECK_EQ_INT(sqlite3_column_count(mst), 5);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_column_count(mst), 6);
                /* BS_ROW_ONE malformed descriptor with REBOUND latches DIRTY. */
                g_mock_bas_mode = 2;
                g_mock_bas_rebound = 1;
                g_mock_ncol = 7u;
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
                g_mock_bas_mode = 0;
                g_mock_bas_rebound = 0;
                CHECK_EQ_INT(sqlite3_column_count(mst), 6);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_column_count(mst), 7);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                /* Pending-fast BSQLITE_OK with REBOUND rejects and latches DIRTY. */
                g_mock_bas_mode = 5;
                g_mock_bas_rebound = 1;
                g_mock_ncol = 8u;
                CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 3), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
                g_mock_bas_mode = 0;
                g_mock_bas_rebound = 0;
                CHECK_EQ_INT(sqlite3_column_count(mst), 7);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_column_count(mst), 8);
                /* BS_ROW_ONE BSQLITE_OK with REBOUND rejects and latches DIRTY. */
                g_mock_bas_mode = 5;
                g_mock_bas_rebound = 1;
                g_mock_ncol = 9u;
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
                g_mock_bas_mode = 0;
                g_mock_bas_rebound = 0;
                CHECK_EQ_INT(sqlite3_column_count(mst), 8);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
                CHECK_EQ_INT(sqlite3_column_count(mst), 9);
                CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            }
            /* Pending-bind error (before BS_FLAG_POISONED) + OOM keeps error and latches DIRTY. */
            int prev_nc = sqlite3_column_count(mst);
            CHECK_EQ_INT(sqlite3_bind_int64(mst, 1, 1), SQLITE_OK);
            g_mock_bas_mode = 6; g_mock_bas_rebound = 1; g_mock_ncol = 10u; g_mock_calloc_fail_next = 1;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_TOOBIG);
            if (mmodes[i] == SQLITE_OPEN_NOMUTEX) CHECK_EQ_INT((int)g_mock_bas_last_count, 1);
            CHECK_EQ_INT(sqlite3_errcode(mdb), SQLITE_TOOBIG);
            CHECK_EQ_INT(sqlite3_column_count(mst), prev_nc);
            g_mock_bas_mode = 0; g_mock_bas_rebound = 0;
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_column_count(mst), 10);
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            /* Normal step error refreshes, preserves error, and stays armed without reset. */
            g_mock_bas_mode = 6; g_mock_bas_rebound = 1; g_mock_ncol = 4u;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_TOOBIG);
            CHECK_EQ_INT(sqlite3_errcode(mdb), SQLITE_TOOBIG);
            CHECK_EQ_INT(sqlite3_column_count(mst), 4);
            g_mock_bas_mode = 0; g_mock_ncol = 5u;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_column_count(mst), 5);
            g_mock_bas_rebound = 0;
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            /* BSQLITE_FILE_BUSY + REBOUND syncs before busy_handler (even if it interrupts). */
            int bcalls = 0;
            CHECK_EQ_INT(sqlite3_busy_handler(mdb, mock_busy_cb, &bcalls), SQLITE_OK);
            g_busy_interrupt_db = mdb; g_file_busy_left = 1; g_mock_bas_rebound = 1; g_mock_ncol = 2u;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERRUPT);
            g_busy_interrupt_db = NULL; CHECK_EQ_INT(bcalls, 1);
            CHECK_EQ_INT(sqlite3_column_count(mst), 2);
            CHECK_EQ_INT(sqlite3_busy_handler(mdb, NULL, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
            /* TRAP_STMT_INFO during error-path refresh returns SQLITE_INTERNAL and traps db. */
            g_mock_bas_mode = 6; g_mock_bas_rebound = 1; g_trap = TRAP_STMT_INFO;
            CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
            g_mock_bas_mode = 0; g_mock_bas_rebound = 0; g_trap = TRAP_NONE;
            check_trapped_latched(mdb, mst);
        }

        /* TRAP_COL_NAME after same-width rebound (dropped lazily on step) latches db->trapped. */
        g_mock_ncol = 1u;
        g_trap = TRAP_NONE;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &mdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT 1", -1, &mst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        CHECK(strcmp(sqlite3_column_name(mst, 0), "x") == 0);
        CHECK_EQ_INT(sqlite3_reset(mst), SQLITE_OK);
        g_mock_bas_rebound = 1;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_ROW);
        g_mock_bas_rebound = 0;
        g_trap = TRAP_COL_NAME;
        CHECK(sqlite3_column_name(mst, 0) == NULL);
        g_trap = TRAP_NONE;
        check_trapped_latched(mdb, mst);

        /* TRAP_RESET during bs_step_meta_fail cursor reset latches db->trapped. */
        g_mock_ncol = 2u;
        g_trap = TRAP_NONE;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &mdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT 1", -1, &mst, NULL), SQLITE_OK);
        g_mock_bas_rebound = 1;
        g_mock_ncol = 10u;
        g_mock_calloc_fail_next = 1;
        g_trap = TRAP_RESET;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_INTERNAL);
        g_mock_bas_rebound = 0;
        g_trap = TRAP_NONE;
        check_trapped_latched(mdb, mst);

        /* bs_step_meta_fail with BSQLITE_IO on reset marks db poisoned without clobbering mrc. */
        g_mock_ncol = 2u;
        g_mock_ro = 1u;
        g_mock_drain_mode = 1;
        g_mock_drain_status = 1;
        g_mock_poisoned = 0;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &mdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT 1", -1, &mst, NULL), SQLITE_OK);
        g_mock_bas_rebound = 1;
        g_mock_ncol = 10u;
        g_mock_calloc_fail_next = 1;
        g_mock_reset_rc = BSQLITE_IO;
        CHECK_EQ_INT(sqlite3_step(mst), SQLITE_NOMEM);
        g_mock_reset_rc = BSQLITE_OK;
        g_mock_bas_rebound = 0;
        CHECK_EQ_INT(sqlite3_errcode(mdb), SQLITE_NOMEM);
        CHECK(strcmp(sqlite3_errmsg(mdb), "out of memory") == 0);
        CHECK_EQ_INT(sqlite3_exec(mdb, "", NULL, NULL, NULL), SQLITE_OK);
        g_mock_ncol = 1u;
        sqlite3_stmt *pst = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(mdb, "SELECT 1", -1, &pst, NULL), SQLITE_OK);
        g_mock_drain_calls = 0;
        for (int k = 0; k < 5; k++) {
            CHECK_EQ_INT(sqlite3_step(pst), SQLITE_ROW);
        }
        CHECK_EQ_INT(g_mock_drain_calls, 0); /* confirmed poison suppresses batch arming */
        g_mock_drain_mode = 0;
        CHECK_EQ_INT(sqlite3_finalize(pst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(mst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(mdb), SQLITE_OK);

        g_mock_ro = 1u;
        g_mock_ncol = 1u;
        g_mock_col_name = NULL;
        g_mock_col_decl = NULL;
        g_mock_col_decl_rc = BSQLITE_OK;
        g_mock_bas_rebound = 0;
        g_mock_basb_mode = 0;
        g_mock_reset_rc = BSQLITE_OK;
    }

    printf("PASS trap mock (%d checks)\n", g_checks);
    return 0;
}

#else

/* =========================================================================
 * Mode 3: Full end-to-end ABI suite against libsqlite3.so.0.
 * ========================================================================= */

#include <sqlite3.h>

static char g_tmp_db_dir[512];
static int g_tmp_db_atexit = 0;

static void cleanup_temp_db(void) {
    if (!g_tmp_db_dir[0]) return;
    static const char *const suf[] = { "", "-wal", "-shm", "-journal" };
    char p[544];
    for (size_t i = 0; i < sizeof(suf) / sizeof(suf[0]); i++) {
        snprintf(p, sizeof(p), "%s/t.db%s", g_tmp_db_dir, suf[i]);
        (void)unlink(p);
    }
    (void)rmdir(g_tmp_db_dir);
    g_tmp_db_dir[0] = '\0';
}

static void make_temp_db(char *path, size_t cap) {
    CHECK(!g_tmp_db_dir[0]);
    if (!g_tmp_db_atexit) { (void)atexit(cleanup_temp_db); g_tmp_db_atexit = 1; }
    const char *base = getenv("TMPDIR");
    if (!base || !base[0]) base = "/tmp";
    size_t blen = strlen(base);
    while (blen > 0 && base[blen - 1] == '/') blen--;
    char dir[sizeof(g_tmp_db_dir)]; CHECK(blen < sizeof(dir));
    int n = snprintf(dir, sizeof(dir), "%.*s/bsqlite_abi_XXXXXX", (int)blen, base);
    CHECK(n > 0 && (size_t)n < sizeof(dir));
    CHECK(mkdtemp(dir) != NULL);
    memcpy(g_tmp_db_dir, dir, (size_t)n + 1);
    n = snprintf(path, cap, "%s/t.db", g_tmp_db_dir);
    CHECK(n > 0 && (size_t)n < cap);
}

static int g_del_count = 0;
static void *g_del_last = NULL;

static void test_xdel(void *p) {
    g_del_count++;
    g_del_last = p;
}

typedef struct exec_cap {
    int rows;
    int abort_at;
    char first_col0[64];
    char first_val0[64];
    int saw_null_val;
    int saw_empty_val;
} exec_cap;

static int test_exec_cb(void *arg, int ncol, char **vals, char **cols) {
    exec_cap *c = (exec_cap *)arg;
    CHECK_EQ_INT(ncol, 3);
    if (c->rows == 0) {
        snprintf(c->first_col0, sizeof(c->first_col0), "%s", cols[0]);
        snprintf(c->first_val0, sizeof(c->first_val0), "%s", vals[0]);
    }
    if (vals[1] == NULL) c->saw_null_val = 1;
    if (vals[2] != NULL && vals[2][0] == '\0') c->saw_empty_val = 1;
    c->rows++;
    if (c->abort_at > 0 && c->rows >= c->abort_at) return 1;
    return 0;
}

static void test_version_and_lifecycle(void) {
    CHECK_EQ_INT(sqlite3_initialize(), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_shutdown(), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_threadsafe(), 1);
    CHECK(strcmp(sqlite3_libversion(), "3.55.0") == 0);
    CHECK_EQ_INT(sqlite3_libversion_number(), 3055000);
    CHECK(strcmp(sqlite3_sourceid(), "bsqlite-compat 3.55.0") == 0);
    if (strncmp(SQLITE_SOURCE_ID, "bsqlite-compat ", 15) == 0) {
        CHECK(strcmp(sqlite3_libversion(), SQLITE_VERSION) == 0);
        CHECK_EQ_INT(sqlite3_libversion_number(), SQLITE_VERSION_NUMBER);
        CHECK(strcmp(sqlite3_sourceid(), SQLITE_SOURCE_ID) == 0);
    }

    /* NULL safety */
    CHECK_EQ_INT(sqlite3_close(NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close_v2(NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_reset(NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(NULL), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_column_count(NULL), 0);
    CHECK_EQ_INT(sqlite3_data_count(NULL), 0);
    CHECK_EQ_INT(sqlite3_errcode(NULL), SQLITE_NOMEM);
    CHECK_EQ_INT(sqlite3_extended_errcode(NULL), SQLITE_NOMEM);
    CHECK(strcmp(sqlite3_errmsg(NULL), "out of memory") == 0);
    CHECK_EQ_INT(sqlite3_error_offset(NULL), -1);
    errno = ENOENT;
    CHECK_EQ_INT(sqlite3_system_errno(NULL), 0);
    errno = 0;
    CHECK_EQ_INT(sqlite3_db_config(NULL, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, NULL), SQLITE_MISUSE);
    CHECK(sqlite3_db_handle(NULL) == NULL);
    CHECK(sqlite3_next_stmt(NULL, NULL) == NULL);
    CHECK_EQ_INT(sqlite3_stmt_readonly(NULL), 1);
    CHECK_EQ_INT(sqlite3_stmt_busy(NULL), 0);
    CHECK(sqlite3_sql(NULL) == NULL);
    CHECK_EQ_INT(sqlite3_changes(NULL), 0);
    CHECK_EQ_I64(sqlite3_changes64(NULL), 0);
    CHECK_EQ_INT(sqlite3_total_changes(NULL), 0);
    CHECK_EQ_I64(sqlite3_total_changes64(NULL), 0);
    CHECK_EQ_I64(sqlite3_last_insert_rowid(NULL), 0);
    CHECK_EQ_INT(sqlite3_busy_timeout(NULL, 100), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_extended_result_codes(NULL, 1), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_clear_bindings(NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(NULL, "SELECT 1", NULL, NULL, NULL), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_get_autocommit(NULL), 0);
}

static void test_allocator(void) {
    CHECK(sqlite3_malloc(0) == NULL);
    CHECK(sqlite3_malloc(-16) == NULL);
    CHECK(sqlite3_malloc64(0) == NULL);
    CHECK(sqlite3_malloc64(UINT64_MAX) == NULL);
    CHECK(sqlite3_malloc64(UINT64_MAX - 8) == NULL);
    sqlite3_free(NULL);
    CHECK_EQ_I64((long long)sqlite3_msize(NULL), 0);

    void *p = sqlite3_malloc(37);
    CHECK(p != NULL);
    CHECK(((uintptr_t)p % 16u) == 0u);
    CHECK_EQ_I64((long long)sqlite3_msize(p), 37);
    memset(p, 0x5A, 37);

    void *p2 = sqlite3_realloc(p, 200);
    CHECK(p2 != NULL);
    CHECK(((uintptr_t)p2 % 16u) == 0u);
    CHECK_EQ_I64((long long)sqlite3_msize(p2), 200);
    for (int i = 0; i < 37; i++) {
        CHECK(((unsigned char *)p2)[i] == 0x5A);
    }

    /* Overflow realloc64 must leave p2 intact. */
    CHECK(sqlite3_realloc64(p2, UINT64_MAX) == NULL);
    CHECK(((unsigned char *)p2)[0] == 0x5A);

    void *p3 = sqlite3_realloc64(p2, 64);
    CHECK(p3 != NULL);
    CHECK_EQ_I64((long long)sqlite3_msize(p3), 64);
    CHECK(((unsigned char *)p3)[36] == 0x5A);

    CHECK(sqlite3_realloc(p3, 0) == NULL);

    void *p4 = sqlite3_malloc64(128);
    CHECK(p4 != NULL);
    CHECK(((uintptr_t)p4 % 16u) == 0u);
    CHECK(sqlite3_realloc(p4, -1) == NULL);
    void *p5 = sqlite3_realloc64(NULL, 16);
    CHECK(p5 != NULL);
    sqlite3_free(p5);
}

static void test_open_uri_and_close(void) {
    sqlite3 *db = NULL;

    /* Invalid flags return failed-open zombie with errmsg. */
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, 0, NULL), SQLITE_MISUSE);
    CHECK(db != NULL);
    CHECK(strlen(sqlite3_errmsg(db)) > 0);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_READWRITE, NULL), SQLITE_MISUSE);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_CREATE, NULL), SQLITE_MISUSE);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* Unknown VFS rejected; "" and "unix" allowed. */
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, "no_such_vfs"), SQLITE_ERROR);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, ""), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, "unix"), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Temp directory for file-backed open tests. */
    char dir[] = "/tmp/bsq-abi-XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    char missing[256], path[256], spaced[256], linkpath[256], uri[512];
    snprintf(missing, sizeof(missing), "%s/missing.db", dir);
    snprintf(path, sizeof(path), "%s/real.db", dir);
    snprintf(spaced, sizeof(spaced), "%s/my db.sqlite", dir);
    snprintf(linkpath, sizeof(linkpath), "%s/sym.db", dir);

    /* READWRITE without CREATE on missing file -> SQLITE_CANTOPEN, file not created. */
    CHECK_EQ_INT(sqlite3_open_v2(missing, &db, SQLITE_OPEN_READWRITE, NULL), SQLITE_CANTOPEN);
    CHECK(db != NULL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CANTOPEN);
    errno = EACCES;
    CHECK_EQ_INT(sqlite3_system_errno(db), 0);
    errno = 0;
    CHECK(strlen(sqlite3_errmsg(db)) > 0);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, NULL), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
    struct stat stbuf;
    CHECK(stat(missing, &stbuf) != 0);

    /* READONLY on missing file -> SQLITE_CANTOPEN. */
    CHECK_EQ_INT(sqlite3_open_v2(missing, &db, SQLITE_OPEN_READONLY, NULL), SQLITE_CANTOPEN);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* Create file, populate, reopen READWRITE and READONLY. */
    CHECK_EQ_INT(sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE t(a INT); INSERT INTO t VALUES(7);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO t VALUES(8);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO t VALUES(9);", NULL, NULL, NULL), SQLITE_READONLY);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_READONLY);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN IMMEDIATE;", NULL, NULL, NULL), SQLITE_READONLY);
    /* Transaction-state errors on a read-only handle must remain SQLITE_ERROR, not SQLITE_READONLY. */
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT;", NULL, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK;", NULL, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "RELEASE no_such_sp;", NULL, NULL, NULL), SQLITE_ERROR);
    /* PRAGMA trusted_schema and SQLITE_DBCONFIG_TRUSTED_SCHEMA work on read-only handles. */
    {
        int ts_ro = -1;
        CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_ro), SQLITE_OK);
        CHECK_EQ_INT(ts_ro, 1);
        CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA trusted_schema = OFF;", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_ro), SQLITE_OK);
        CHECK_EQ_INT(ts_ro, 0);
        CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, &ts_ro), SQLITE_OK);
        CHECK_EQ_INT(ts_ro, 1);
    }
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Symlink with NOFOLLOW -> SQLITE_CANTOPEN; without NOFOLLOW -> follows target inode. */
    CHECK_EQ_INT(symlink(path, linkpath), 0);
    CHECK_EQ_INT(sqlite3_open_v2(linkpath, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW, NULL), SQLITE_CANTOPEN);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(linkpath, &db, SQLITE_OPEN_READONLY, NULL), SQLITE_OK);
    sqlite3_stmt *sym_st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT count(*) FROM t", -1, &sym_st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sym_st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(sym_st, 0), 2);
    CHECK_EQ_INT(sqlite3_finalize(sym_st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(linkpath, &db, SQLITE_OPEN_READWRITE, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO t VALUES(10);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT count(*) FROM t", -1, &sym_st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sym_st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(sym_st, 0), 3);
    CHECK_EQ_INT(sqlite3_finalize(sym_st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Dangling symlink without NOFOLLOW -> SQLITE_CANTOPEN. */
    char dangle[256];
    snprintf(dangle, sizeof(dangle), "%s/dangle.db", dir);
    CHECK_EQ_INT(symlink(missing, dangle), 0);
    CHECK_EQ_INT(sqlite3_open_v2(dangle, &db, SQLITE_OPEN_READONLY, NULL), SQLITE_CANTOPEN);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);
    unlink(dangle);

    /* Empty path -> temp DB. */
    CHECK_EQ_INT(sqlite3_open_v2("", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE tmp(x INT); INSERT INTO tmp VALUES(1);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* SQLITE_OPEN_MEMORY with arbitrary name (RW and RO). */
    CHECK_EQ_INT(sqlite3_open_v2("not_a_file", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_MEMORY, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE m(x INT);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_open_v2("not_a_file", &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_MEMORY, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE m(x INT);", NULL, NULL, NULL), SQLITE_READONLY);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* URI parsing: percent-decode, mode=rwc, cache=private, unknown param ignored. */
    snprintf(uri, sizeof(uri), "file:%s/my%%20db.sqlite?mode=rwc&cache=private&foo=bar#frag", dir);
    CHECK_EQ_INT(sqlite3_open_v2(uri, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE u(v INT); INSERT INTO u VALUES(42);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
    CHECK_EQ_INT(stat(spaced, &stbuf), 0);

    /* URI empty authority + mode=ro narrowing. */
    snprintf(uri, sizeof(uri), "file://%s/my%%20db.sqlite?mode=ro", dir);
    CHECK_EQ_INT(sqlite3_open_v2(uri, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO u VALUES(43);", NULL, NULL, NULL), SQLITE_READONLY);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* URI mode=rw narrowing on missing file -> SQLITE_CANTOPEN. */
    snprintf(uri, sizeof(uri), "file:%s?mode=rw", missing);
    CHECK_EQ_INT(sqlite3_open_v2(uri, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_CANTOPEN);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* URI mode=memory. */
    CHECK_EQ_INT(sqlite3_open_v2("file:ignored?mode=memory", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE mm(x);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* URI cache=shared rejected. */
    CHECK_EQ_INT(sqlite3_open_v2("file:ignored?mode=memory&cache=shared", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_ERROR);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* URI remote authority rejected. */
    CHECK_EQ_INT(sqlite3_open_v2("file://example.com/tmp/x.db", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_ERROR);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* URI mode elevation rejected. */
    snprintf(uri, sizeof(uri), "file:%s?mode=rw", path);
    CHECK_EQ_INT(sqlite3_open_v2(uri, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, NULL), SQLITE_ERROR);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* Oversized URI mode/cache values (> 64 bytes) rejected. */
    char long_val[80];
    memset(long_val, 'a', 72);
    long_val[72] = '\0';
    snprintf(uri, sizeof(uri), "file:ignored?mode=%s", long_val);
    CHECK_EQ_INT(sqlite3_open_v2(uri, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_ERROR);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);
    snprintf(uri, sizeof(uri), "file:ignored?cache=%s", long_val);
    CHECK_EQ_INT(sqlite3_open_v2(uri, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL), SQLITE_ERROR);
    CHECK(db != NULL && sqlite3_close(db) == SQLITE_OK);

    /* close vs close_v2 with live statements. */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    sqlite3_stmt *s1 = NULL, *s2 = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &s1, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 2", -1, &s2, NULL), SQLITE_OK);

    /* db_handle + next_stmt walk both live statements. */
    CHECK(sqlite3_db_handle(s1) == db);
    CHECK(sqlite3_db_handle(s2) == db);
    sqlite3_stmt *a = sqlite3_next_stmt(db, NULL);
    sqlite3_stmt *b = sqlite3_next_stmt(db, a);
    CHECK(a != NULL && b != NULL && a != b);
    CHECK(sqlite3_next_stmt(db, b) == NULL);

    CHECK_EQ_INT(sqlite3_close_v2(db), SQLITE_OK);
    sqlite3_stmt *s3 = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 3", -1, &s3, NULL), SQLITE_MISUSE);
    errno = EIO;
    CHECK_EQ_INT(sqlite3_system_errno(db), 0);
    errno = 0;
    CHECK_EQ_INT(sqlite3_step(s1), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(s1, 0), 1);
    CHECK_EQ_INT(sqlite3_finalize(s1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(s2), SQLITE_OK); /* triggers deferred close + free */

    unlink(linkpath);
    unlink(path);
    unlink(spaced);
    rmdir(dir);
}

static void test_prepare_and_introspection(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);

    sqlite3_stmt *st = (sqlite3_stmt *)0x1;
    const char *tail = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", 0, &st, &tail), SQLITE_OK);
    CHECK(st == NULL);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, NULL, 0, &st, &tail), SQLITE_OK);
    CHECK(st == NULL && tail == NULL);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, NULL, -1, &st, &tail), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, NULL, 5, &st, &tail), SQLITE_MISUSE);

    /* Empty / comment-only SQL. */
    const char *ws = "  -- comment\n /* block */ ";
    CHECK_EQ_INT(sqlite3_prepare(db, ws, -1, &st, &tail), SQLITE_OK);
    CHECK(st == NULL && tail == ws + strlen(ws));

    /* Multi-statement prepare_v2 loop with pzTail. */
    const char *script = "; CREATE TABLE p(id INTEGER PRIMARY KEY, name VARCHAR(32), raw BLOB); INSERT INTO p VALUES(1, 'a', X'01'), (2, 'b', X'02');  ";
    const char *cur = script;
    int ran = 0;
    while (*cur) {
        CHECK_EQ_INT(sqlite3_prepare_v3(db, cur, -1, SQLITE_PREPARE_PERSISTENT, &st, &tail), SQLITE_OK);
        CHECK(tail > cur);
        if (st) {
            CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
            ran++;
        }
        cur = tail;
    }
    CHECK_EQ_INT(ran, 2);

    /* Embedded NUL truncation even when nByte is larger. */
    const char nul_sql[] = "SELECT 99\0NOT VALID SQL";
    CHECK_EQ_INT(sqlite3_prepare_v2(db, nul_sql, (int)(sizeof(nul_sql) - 1), &st, &tail), SQLITE_OK);
    CHECK(st != NULL);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(st, 0), 99);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Explicit short nByte. */
    const char *two = "SELECT 11; SELECT 22";
    CHECK_EQ_INT(sqlite3_prepare_v2(db, two, 9, &st, &tail), SQLITE_OK);
    CHECK(st != NULL && tail == two + 9);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(st, 0), 11);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Syntax error offset & missing column (BSQLITE_NOTFOUND -> SQLITE_ERROR, not 12). */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "   SELECT 1 FROM", -1, &st, NULL), SQLITE_ERROR);
    CHECK(sqlite3_error_offset(db) >= 12);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT missing_col FROM p", -1, &st, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_ERROR);

    /* stmt_readonly, stmt_busy, sql, column_decltype, active-cursor prepare. */
    sqlite3_stmt *sel = NULL, *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, name, id + 1, raw FROM p ORDER BY id", -1, &sel, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_readonly(sel), 1);
    CHECK_EQ_INT(sqlite3_stmt_busy(sel), 0);
    CHECK(strstr(sqlite3_sql(sel), "SELECT id, name") != NULL);
    CHECK(strcmp(sqlite3_column_decltype(sel, 0), "INTEGER") == 0);
    CHECK(strcmp(sqlite3_column_decltype(sel, 1), "VARCHAR(32)") == 0);
    CHECK(sqlite3_column_decltype(sel, 2) == NULL);
    CHECK(strcmp(sqlite3_column_decltype(sel, 3), "BLOB") == 0);
    CHECK(sqlite3_column_decltype(sel, 4) == NULL);
    CHECK(sqlite3_column_decltype(sel, -1) == NULL);

    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_stmt_busy(sel), 1);
    /* Counters readable mid-cursor (do not return BUSY). */
    CHECK_EQ_INT(sqlite3_changes(db), 2);
    CHECK_EQ_I64(sqlite3_changes64(db), 2);
    CHECK_EQ_INT(sqlite3_total_changes(db), 2);
    CHECK_EQ_I64(sqlite3_total_changes64(db), 2);
    CHECK_EQ_I64(sqlite3_last_insert_rowid(db), 2);

    /* Prepare while sel is parked on ROW. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO p VALUES(?1, ?2, ?3)", -1, &ins, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_readonly(ins), 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_busy(sel), 0);
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sel), SQLITE_OK);

    /* Exercise statement freelist recycling (> 4 prepares/finalizes). */
    for (int i = 0; i < 12; i++) {
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    }

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_bind_and_columns(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);

    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_column_count(st), 10);
    CHECK_EQ_INT(sqlite3_data_count(st), 0);

    char txt_buf[] = "hello";
    char big_txt[160];
    memset(big_txt, 'Z', sizeof(big_txt) - 1);
    big_txt[sizeof(big_txt) - 1] = '\0';
    const char nul_txt[3] = {'A', '\0', 'B'};
    const unsigned char blob_buf[3] = {0x01, 0x00, 0xFF};

    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_null(st, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, 2, -42), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 9000000000LL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_double(st, 4, 3.25), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 5, txt_buf, -1, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 0); /* deferred until rebind / clear_bindings / finalize */
    CHECK_EQ_INT(sqlite3_bind_text64(st, 6, big_txt, strlen(big_txt), SQLITE_TRANSIENT, SQLITE_UTF8), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 7, nul_txt, 3, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 8, blob_buf, 3, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob64(st, 9, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob(st, 10, 5000), SQLITE_OK);

    /* NULL zData binds NULL and does NOT call xDel. */
    sqlite3_stmt *snull = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1, ?2", -1, &snull, NULL), SQLITE_OK);
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_text(snull, 1, NULL, 5, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(snull, 2, NULL, 5, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 0);
    CHECK_EQ_INT(sqlite3_step(snull), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(snull, 0), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(snull, 1), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_finalize(snull), SQLITE_OK);

    /* xDel MUST be called on SQLITE_RANGE and errors, and error propagates to db. */
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_text(st, 0, txt_buf, 5, test_xdel), SQLITE_RANGE);
    CHECK_EQ_INT(g_del_count, 1);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_RANGE);
    CHECK(strlen(sqlite3_errmsg(db)) > 0);

    CHECK_EQ_INT(sqlite3_bind_text(st, 99, txt_buf, 5, test_xdel), SQLITE_RANGE);
    CHECK_EQ_INT(g_del_count, 2);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_RANGE);

    CHECK_EQ_INT(sqlite3_bind_text(NULL, 1, txt_buf, 5, test_xdel), SQLITE_MISUSE);
    CHECK_EQ_INT(g_del_count, 3);

    CHECK_EQ_INT(sqlite3_bind_text64(st, 5, txt_buf, 5, test_xdel, SQLITE_UTF16LE), SQLITE_ERROR);
    CHECK_EQ_INT(g_del_count, 4);

    /* Negative nBytes on bind_blob fails closed with SQLITE_MISUSE without invoking xDel. */
    CHECK_EQ_INT(sqlite3_bind_blob(st, 8, blob_buf, -1, test_xdel), SQLITE_MISUSE);
    CHECK_EQ_INT(g_del_count, 4);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_MISUSE);

    /* Huge 64-bit lengths must return SQLITE_TOOBIG + call xDel without tripping Blood slice trap. */
    CHECK_EQ_INT(sqlite3_bind_blob64(st, 8, blob_buf, UINT64_MAX, test_xdel), SQLITE_TOOBIG);
    CHECK_EQ_INT(g_del_count, 5);
    CHECK_EQ_INT(sqlite3_bind_text64(st, 5, txt_buf, UINT64_MAX, test_xdel, SQLITE_UTF8), SQLITE_TOOBIG);
    CHECK_EQ_INT(g_del_count, 6);
    CHECK_EQ_INT(sqlite3_bind_blob64(st, 8, blob_buf, (sqlite3_uint64)INT_MAX + 1u, test_xdel), SQLITE_TOOBIG);
    CHECK_EQ_INT(g_del_count, 7);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_TOOBIG);

    /* Step and verify values + cross-column pointer stability (including > 8 cols & heap spill). */
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_data_count(st), 10);
    CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_NULL);
    CHECK(sqlite3_column_text(st, 0) == NULL);
    CHECK(sqlite3_column_blob(st, 0) == NULL);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 0), 0);

    CHECK_EQ_INT(sqlite3_column_int(st, 1), -42);
    CHECK_EQ_I64(sqlite3_column_int64(st, 2), 9000000000LL);
    CHECK(sqlite3_column_double(st, 3) == 3.25);

    const unsigned char *p4 = sqlite3_column_text(st, 4);
    const unsigned char *p5 = sqlite3_column_text(st, 5);
    const unsigned char *p6 = sqlite3_column_text(st, 6);
    CHECK(p4 != NULL && strcmp((const char *)p4, "hello") == 0);
    CHECK(p5 != NULL && strlen((const char *)p5) == 159 && p5[0] == 'Z' && p5[158] == 'Z');
    CHECK(p6 != NULL && p6[0] == 'A' && p6[1] == '\0' && p6[2] == 'B' && p6[3] == '\0');
    CHECK_EQ_INT(sqlite3_column_bytes(st, 6), 3);

    const unsigned char *b7 = (const unsigned char *)sqlite3_column_blob(st, 7);
    CHECK(b7 != NULL && b7[0] == 0x01 && b7[1] == 0x00 && b7[2] == 0xFF);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 7), 3);

    /* Empty blob X'' -> column_blob returns NULL, bytes == 0. */
    CHECK(sqlite3_column_blob(st, 8) == NULL);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 8), 0);

    /* Large zeroblob (5000 > 4096 stack buffer). */
    const unsigned char *z9 = (const unsigned char *)sqlite3_column_blob(st, 9);
    CHECK(z9 != NULL && sqlite3_column_bytes(st, 9) == 5000);
    CHECK(z9[0] == 0 && z9[4999] == 0);

    /* OOB columns return safe defaults. */
    CHECK_EQ_INT(sqlite3_column_type(st, -1), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(st, 10), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_int(st, 10), 0);
    CHECK_EQ_I64(sqlite3_column_int64(st, 10), 0);
    CHECK(sqlite3_column_double(st, 10) == 0.0);
    CHECK(sqlite3_column_text(st, 10) == NULL);
    CHECK(sqlite3_column_blob(st, 10) == NULL);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 10), 0);
    CHECK(sqlite3_column_name(st, 10) == NULL);

    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_data_count(st), 0);
    /* Deferred destructor from slot 5 must still be pending after step + reset. */
    CHECK_EQ_INT(g_del_count, 7);
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 8);
    CHECK(g_del_last == txt_buf);
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(st, 1, 64), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob(st, 2, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(st, 3, UINT64_MAX), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 0), 64);
    CHECK(sqlite3_column_blob(st, 1) == NULL);
    CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_column_type(st, 2), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Empty text '' -> column_text returns non-NULL "", bytes == 0; X'' -> blob NULL. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT '', X'', NULL", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    const unsigned char *et = sqlite3_column_text(st, 0);
    CHECK(et != NULL && et[0] == '\0');
    CHECK_EQ_INT(sqlite3_column_bytes(st, 0), 0);
    CHECK(sqlite3_column_blob(st, 1) == NULL);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 0);
    CHECK(sqlite3_column_text(st, 2) == NULL);
    CHECK(sqlite3_column_blob(st, 2) == NULL);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

typedef struct exec_reent_ctx {
    sqlite3 *db;
    int rows;
    int close_v1_rc;
    int close_v2_rc;
} exec_reent_ctx;

static int exec_reent_cb(void *arg, int ncol, char **vals, char **cols) {
    exec_reent_ctx *ctx = (exec_reent_ctx *)arg;
    (void)ncol; (void)vals; (void)cols;
    ctx->rows++;
    if (ctx->rows == 1) {
        ctx->close_v1_rc = sqlite3_close(ctx->db);
        ctx->close_v2_rc = sqlite3_close_v2(ctx->db);
    }
    return 0;
}

static void test_exec_and_errors(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db, NULL, NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE e(id INTEGER PRIMARY KEY, a TEXT, b TEXT); "
                                  "INSERT INTO e VALUES(1, NULL, ''), (2, 'x', 'y'), (3, 'm', 'n');",
                              NULL, NULL, NULL), SQLITE_OK);

    exec_cap cap;
    memset(&cap, 0, sizeof(cap));
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT id, a, b FROM e ORDER BY id;", test_exec_cb, &cap, NULL), SQLITE_OK);
    CHECK_EQ_INT(cap.rows, 3);
    CHECK(strcmp(cap.first_col0, "id") == 0);
    CHECK(strcmp(cap.first_val0, "1") == 0);
    CHECK_EQ_INT(cap.saw_null_val, 1);
    CHECK_EQ_INT(cap.saw_empty_val, 1);

    /* Callback abort. */
    memset(&cap, 0, sizeof(cap));
    cap.abort_at = 2;
    char *em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT id, a, b FROM e ORDER BY id;", test_exec_cb, &cap, &em), SQLITE_ABORT);
    CHECK_EQ_INT(cap.rows, 2);
    CHECK(em != NULL);
    sqlite3_free(em);

    /* Error populates pzErrMsg freed via sqlite3_free. */
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT nope FROM e;", NULL, NULL, &em), SQLITE_ERROR);
    CHECK(em != NULL && strlen(em) > 0);
    sqlite3_free(em);

    /* Extended result codes (off -> on -> reset retention). */
    CHECK_EQ_INT(sqlite3_exec(db,
        "PRAGMA foreign_keys = ON;"
        "CREATE TABLE p(id INTEGER PRIMARY KEY, u INT UNIQUE, nn INT NOT NULL, ck INT CHECK(ck > 0));"
        "INSERT INTO p VALUES(1, 10, 1, 5);"
        "CREATE TABLE c(id INT, pid INT REFERENCES p(id));",
        NULL, NULL, NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO p VALUES(1, 20, 1, 5);", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_PRIMARYKEY);

    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO p VALUES(2, 10, 1, 5);", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_UNIQUE);

    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO p VALUES(2, 20, NULL, 5);", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_NOTNULL);

    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO p VALUES(2, 20, 1, -1);", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_CHECK);

    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO c VALUES(1, 999);", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_FOREIGNKEY);

    /* OR IGNORE skip must not leak stale err_ext into a later CREATE TABLE duplicate error. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE ign_n(x INT NOT NULL);"
        "CREATE TABLE ign_t(y INT);"
        "INSERT OR IGNORE INTO ign_n VALUES(NULL);"
        "CREATE TABLE ign_t(y INT);",
        NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_UNIQUE);

    /* Enable extended result codes via API. */
    CHECK_EQ_INT(sqlite3_extended_result_codes(db, 1), SQLITE_OK);
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO p VALUES(3, 10, 1, 5);", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_CONSTRAINT_UNIQUE);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT_UNIQUE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_CONSTRAINT_UNIQUE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Enable extended result codes at open via SQLITE_OPEN_EXRESCODE. */
    sqlite3 *db2 = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db2,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_EXRESCODE, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db2, "CREATE TABLE u(x INT UNIQUE); INSERT INTO u VALUES(1);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db2, "INSERT INTO u VALUES(1);", NULL, NULL, NULL), SQLITE_CONSTRAINT_UNIQUE);
    CHECK_EQ_INT(sqlite3_errcode(db2), SQLITE_CONSTRAINT_UNIQUE);
    CHECK_EQ_INT(sqlite3_close(db2), SQLITE_OK);

    /* errstr checks */
    CHECK(strcmp(sqlite3_errstr(SQLITE_OK), "not an error") == 0);
    CHECK(strstr(sqlite3_errstr(SQLITE_CONSTRAINT_UNIQUE), "UNIQUE") != NULL);
    CHECK(strlen(sqlite3_errstr(SQLITE_CANTOPEN)) > 0);
    errno = ENOENT;
    CHECK_EQ_INT(sqlite3_system_errno(db), 0);
    errno = 0;

    /* get_autocommit + busy_timeout */
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_busy_timeout(db, 250), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_busy_timeout(db, 0), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Re-entrant close_v2 inside sqlite3_exec callback: single multi-row statement. */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    exec_reent_ctx rctx = { db, 0, -1, -1 };
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1 UNION ALL SELECT 2", exec_reent_cb, &rctx, NULL), SQLITE_OK);
    CHECK_EQ_INT(rctx.rows, 2);
    CHECK_EQ_INT(rctx.close_v1_rc, SQLITE_BUSY);
    CHECK_EQ_INT(rctx.close_v2_rc, SQLITE_OK);

    /* Re-entrant close_v2 inside sqlite3_exec callback: multi-statement returns SQLITE_MISUSE & valid errmsg. */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    rctx = (exec_reent_ctx){ db, 0, -1, -1 };
    em = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1; SELECT 2;", exec_reent_cb, &rctx, &em), SQLITE_MISUSE);
    CHECK_EQ_INT(rctx.rows, 1);
    CHECK_EQ_INT(rctx.close_v2_rc, SQLITE_OK);
    CHECK(em != NULL);
    sqlite3_free(em);

    /* Re-entrant close_v2 inside sqlite3_exec with another live statement: deferred until sibling finalized. */
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    sqlite3_stmt *sib = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 99", -1, &sib, NULL), SQLITE_OK);
    rctx = (exec_reent_ctx){ db, 0, -1, -1 };
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 1", exec_reent_cb, &rctx, NULL), SQLITE_OK);
    CHECK_EQ_INT(rctx.close_v2_rc, SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sib), SQLITE_OK);
}

static void test_real_clock(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT unixepoch('now')", -1, &st, NULL), SQLITE_OK);
    time_t before = time(NULL);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    sqlite3_int64 got = sqlite3_column_int64(st, 0);
    time_t after = time(NULL);
    CHECK(got >= 1767225600LL); /* >= 2026-01-01T00:00:00Z */
    CHECK(got >= (sqlite3_int64)before - 5 && got <= (sqlite3_int64)after + 5);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

typedef struct mt_arg {
    sqlite3 *db;
    int tid;
    int errs;
} mt_arg;

static void *mt_worker(void *p) {
    mt_arg *a = (mt_arg *)p;
    for (int i = 0; i < 200; i++) {
        char sql[96];
        snprintf(sql, sizeof(sql), "INSERT INTO mt(v) VALUES(%d);", a->tid * 1000 + i);
        if (sqlite3_exec(a->db, sql, NULL, NULL, NULL) != SQLITE_OK) {
            a->errs++;
            break;
        }
    }
    return NULL;
}

static void test_fullmutex_concurrent(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE mt(id INTEGER PRIMARY KEY, v INT);", NULL, NULL, NULL), SQLITE_OK);

    pthread_t th[4];
    mt_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].db = db;
        args[i].tid = i;
        args[i].errs = 0;
        CHECK_EQ_INT(pthread_create(&th[i], NULL, mt_worker, &args[i]), 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK_EQ_INT(pthread_join(th[i], NULL), 0);
        CHECK_EQ_INT(args[i].errs, 0);
    }

    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT count(*) FROM mt", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(st, 0), 800);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_nomutex_fastpath(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE nm(id INTEGER PRIMARY KEY, s TEXT, v REAL);"
        "INSERT INTO nm VALUES(1, 'alpha', 1.5), (2, 'beta', 2.5);",
        NULL, NULL, NULL), SQLITE_OK);

    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, s, v FROM nm WHERE id = ?1", -1, &st, NULL), SQLITE_OK);

    /* Trigger error on NOMUTEX, verify fast_flags clears on subsequent bind/step/reset. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 0, 1), SQLITE_RANGE);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_RANGE);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_I64(sqlite3_column_int64(st, 0), 1);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 1), "alpha") == 0);
    CHECK(sqlite3_column_double(st, 2) == 1.5);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);

    /* Next row must NOT see stale cached "alpha" after col_dirty invalidation. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_I64(sqlite3_column_int64(st, 0), 2);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 1), "beta") == 0);
    CHECK(sqlite3_column_double(st, 2) == 2.5);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Error before step clears when step succeeds (fast_flags ERRMSG_DIRTY -> slow path). */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT no_such_col", NULL, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_OK);
    /* Prepare error while parked on ROW sets ERRMSG_DIRTY; reset clears it. */
    sqlite3_stmt *bad = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT no_such_col", -1, &bad, NULL), SQLITE_ERROR);
    CHECK(bad == NULL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

#if SQLITE_VERSION_NUMBER < 3049000
extern int sqlite3_set_errmsg(sqlite3 *db, int errcode, const char *zErrMsg);
#endif

static int g_log_count = 0;
static int g_log_last_code = 0;
static char g_log_last_msg[256];

static void test_log_cb(void *arg, int code, const char *msg) {
    int *tag = (int *)arg;
    if (tag && *tag == 77) g_log_count++;
    g_log_last_code = code;
    snprintf(g_log_last_msg, sizeof(g_log_last_msg), "%s", msg ? msg : "");
}

static int dummy_busy_cb(void *arg, int count) {
    int *c = (int *)arg;
    if (c) (*c)++;
    (void)count;
    return 0;
}

static void dummy_udf(sqlite3_context *ctx, int n, sqlite3_value **v) {
    (void)ctx; (void)n; (void)v;
}

static void dummy_win_final(sqlite3_context *ctx) { (void)ctx; }

static int dummy_coll(void *arg, int n1, const void *p1, int n2, const void *p2) {
    (void)arg; (void)n1; (void)p1; (void)n2; (void)p2;
    return 0;
}

static int dummy_auth(void *arg, int code, const char *a, const char *b, const char *c, const char *d) {
    (void)arg; (void)code; (void)a; (void)b; (void)c; (void)d;
    return SQLITE_OK;
}

static int dummy_trace(unsigned m, void *c, void *p, void *x) {
    (void)m; (void)c; (void)p; (void)x;
    return 0;
}

static void test_named_params_and_expanded_sql(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE np(id INT, foo$bar INT, s TEXT);", NULL, NULL, NULL), SQLITE_OK);

    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT :a, ?, :a, ?5, ?, @a, $a, :A, $ns::k(1)", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_parameter_count(st), 10);
    CHECK(sqlite3_bind_parameter_name(st, 0) == NULL);
    const char *p1 = sqlite3_bind_parameter_name(st, 1);
    CHECK(p1 != NULL && strcmp(p1, ":a") == 0);
    CHECK(sqlite3_bind_parameter_name(st, 1) == p1); /* cached pointer stability */
    CHECK(sqlite3_bind_parameter_name(st, 2) == NULL);
    CHECK(sqlite3_bind_parameter_name(st, 3) == NULL);
    CHECK(strcmp(sqlite3_bind_parameter_name(st, 5), "?5") == 0);
    CHECK(sqlite3_bind_parameter_name(st, 6) == NULL);
    CHECK(strcmp(sqlite3_bind_parameter_name(st, 7), "@a") == 0);
    CHECK(strcmp(sqlite3_bind_parameter_name(st, 8), "$a") == 0);
    CHECK(strcmp(sqlite3_bind_parameter_name(st, 9), ":A") == 0);
    CHECK(strcmp(sqlite3_bind_parameter_name(st, 10), "$ns::k(1)") == 0);
    CHECK(sqlite3_bind_parameter_name(st, 11) == NULL);

    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, ":a"), 1);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, "?5"), 5);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, "@a"), 7);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, "$a"), 8);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, ":A"), 9);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, "$ns::k(1)"), 10);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, "?"), 0);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, ":nope"), 0);
    CHECK_EQ_INT(sqlite3_bind_parameter_index(st, NULL), 0);

    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 10), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_double(st, 2, 1.0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 5, "it's", -1, SQLITE_TRANSIENT), SQLITE_OK);
    const unsigned char raw[2] = { 0xDE, 0xAD };
    CHECK_EQ_INT(sqlite3_bind_blob(st, 6, raw, 2, SQLITE_TRANSIENT), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob(st, 7, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, 8, -3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_null(st, 9), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, 10, 42), SQLITE_OK);

    char *exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "SELECT 10, 1.0, 10, 'it''s', X'DEAD', X'0000', -3, NULL, 42") == 0);
    sqlite3_free(exp);

    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(st, 0), 10);
    CHECK_EQ_INT(sqlite3_column_int(st, 2), 10);
    CHECK_EQ_INT(sqlite3_column_int(st, 8), 42);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);

    /* clear_bindings resets shadow values to NULL. */
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "SELECT NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL") == 0);
    sqlite3_free(exp);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* DML + foo$bar identifier + duplicate param. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "INSERT INTO np(id, foo$bar, s) VALUES(:x, :x + 5, @s)", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, sqlite3_bind_parameter_index(st, ":x"), 4), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, sqlite3_bind_parameter_index(st, "@s"), "ok", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT foo$bar FROM np WHERE id = :id", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, 1, 4), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(st, 0), 9);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Statement with 0 params copies verbatim. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ':not_a_param', 1", -1, &st, NULL), SQLITE_OK);
    exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL && strcmp(exp, "SELECT ':not_a_param', 1") == 0);
    sqlite3_free(exp);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_LENGTH, 5), 67108864);
    CHECK(sqlite3_expanded_sql(st) == NULL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_LENGTH, 67108864), 5);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* >16 distinct named params exercises expanded_sql hash lookup. */
    char wsql[512];
    size_t wp = (size_t)snprintf(wsql, sizeof(wsql), "SELECT ");
    for (int i = 1; i <= 20; i++) {
        wp += (size_t)snprintf(wsql + wp, sizeof(wsql) - wp, "%s:p%d", i == 1 ? "" : ",", i);
    }
    (void)snprintf(wsql + wp, sizeof(wsql) - wp, ",:p1,:p20");
    CHECK_EQ_INT(sqlite3_prepare_v2(db, wsql, -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, 1, 111), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(st, 20, 222), SQLITE_OK);
    exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strstr(exp, "SELECT 111,NULL") != NULL);
    CHECK(strstr(exp, ",222,111,222") != NULL);
    sqlite3_free(exp);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_bind_text16(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1", -1, &st, NULL), SQLITE_OK);

    /* "Hi " + U+00E9 + " " + U+1F680 (rocket surrogate pair D83D DE80) */
    uint16_t u16[] = { 'H', 'i', ' ', 0x00E9, ' ', 0xD83D, 0xDE80, 0 };
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_text16(st, 1, u16, -1, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 1);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    const unsigned char *txt = sqlite3_column_text(st, 0);
    const char *want = "Hi \xC3\xA9 \xF0\x9F\x9A\x80";
    CHECK(txt != NULL && strcmp((const char *)txt, want) == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 0), (int)strlen(want));
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);

    /* Odd trailing byte ignored (5 bytes -> 2 UTF-16 units = "Hi"). */
    CHECK_EQ_INT(sqlite3_bind_text16(st, 1, u16, 5, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 0), "Hi") == 0);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);

    /* Unpaired surrogate -> U+FFFD (EF BF BD). */
    uint16_t bad[] = { 'a', 0xD800, 'b' };
    CHECK_EQ_INT(sqlite3_bind_text16(st, 1, bad, 6, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 0), "a\xEF\xBF\xBD" "b") == 0);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);

    /* NULL -> SQL NULL (xDel NOT called). */
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_text16(st, 1, NULL, -1, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 0);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);

    /* xDel called on error (out-of-range idx and NULL stmt). */
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_text16(st, 0, u16, 4, test_xdel), SQLITE_RANGE);
    CHECK_EQ_INT(g_del_count, 1);
    CHECK_EQ_INT(sqlite3_bind_text16(NULL, 1, u16, 4, test_xdel), SQLITE_MISUSE);
    CHECK_EQ_INT(g_del_count, 2);

    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_column_value(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT 42, 3.25, 'hi\xF0\x9F\x9A\x80', X'0102', NULL, ' -9223372036854775808 ', '9223372036854775808', '1.5e2', '0x10', '12x'",
        -1, &st, NULL), SQLITE_OK);
    CHECK(sqlite3_column_value(st, 0) == NULL); /* before step */
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);

    sqlite3_value *v0 = sqlite3_column_value(st, 0);
    sqlite3_value *v1 = sqlite3_column_value(st, 1);
    sqlite3_value *v2 = sqlite3_column_value(st, 2);
    sqlite3_value *v3 = sqlite3_column_value(st, 3);
    sqlite3_value *v4 = sqlite3_column_value(st, 4);
    CHECK(v0 && v1 && v2 && v3 && v4);
    CHECK(sqlite3_column_value(st, 99) == NULL);

    CHECK_EQ_INT(sqlite3_value_type(v0), SQLITE_INTEGER);
    CHECK_EQ_INT(sqlite3_value_numeric_type(v0), SQLITE_INTEGER);
    CHECK_EQ_INT(sqlite3_value_int(v0), 42);
    CHECK_EQ_I64(sqlite3_value_int64(v0), 42);

    CHECK_EQ_INT(sqlite3_value_type(v1), SQLITE_FLOAT);
    CHECK(sqlite3_value_double(v1) == 3.25);

    CHECK_EQ_INT(sqlite3_value_type(v2), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_value_numeric_type(v2), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_value_bytes(v2), 6);
    CHECK_EQ_INT(sqlite3_value_bytes16(v2), 8); /* 'h'(2) + 'i'(2) + rocket(4) */
    CHECK(strcmp((const char *)sqlite3_value_text(v2), "hi\xF0\x9F\x9A\x80") == 0);

    CHECK_EQ_INT(sqlite3_value_type(v3), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_value_numeric_type(v3), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_value_bytes(v3), 2);
    CHECK_EQ_INT(sqlite3_value_bytes16(v3), 2); /* raw byte length for BLOB, not 2*len */
    const unsigned char *b = (const unsigned char *)sqlite3_value_blob(v3);
    CHECK(b != NULL && b[0] == 1 && b[1] == 2);

    CHECK_EQ_INT(sqlite3_value_type(v4), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_value_numeric_type(v4), SQLITE_NULL);

    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 5)), SQLITE_INTEGER);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 6)), SQLITE_FLOAT);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 7)), SQLITE_FLOAT);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 8)), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 9)), SQLITE_TEXT);

    CHECK_EQ_INT(sqlite3_value_nochange(v0), 0);
    CHECK_EQ_INT(sqlite3_value_frombind(v0), 0);
    CHECK(sqlite3_value_pointer(v0, "p") == NULL);
    CHECK_EQ_INT((int)sqlite3_value_subtype(v0), 0);
    CHECK_EQ_INT(sqlite3_value_type(NULL), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_value_bytes16(NULL), 0);

    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* SQLite numeric_type: vertical tab is whitespace and NUL terminates numeric scan. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1, ?2, ?3", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, "\v42", 3, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2, "42\0" "abc", 6, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 3, "\0" "42", 3, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 0)), SQLITE_INTEGER);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 1)), SQLITE_INTEGER);
    CHECK_EQ_INT(sqlite3_value_numeric_type(sqlite3_column_value(st, 2)), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_complete_and_strings(void) {
    CHECK_EQ_INT(sqlite3_complete(NULL), 0);
    CHECK_EQ_INT(sqlite3_complete(""), 0);
    CHECK_EQ_INT(sqlite3_complete("   \t\n "), 0);
    CHECK_EQ_INT(sqlite3_complete("-- just a comment\n"), 0);
    CHECK_EQ_INT(sqlite3_complete("/* ; */"), 0);
    CHECK_EQ_INT(sqlite3_complete(";"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1"), 0);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1;"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1; -- ok"), 0);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1; -- ok\n"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1; /* ok */"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1; SELECT 2"), 0);
    CHECK_EQ_INT(sqlite3_complete("SELECT 1; SELECT 2;"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT ';'"), 0);
    CHECK_EQ_INT(sqlite3_complete("SELECT ';';"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT 'it''s;';"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT 'unterminated;"), 0);
    CHECK_EQ_INT(sqlite3_complete("SELECT \"a;b\";"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT [a;b];"), 1);
    CHECK_EQ_INT(sqlite3_complete("SELECT /* unterminated;"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER tr;"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER tr AFTER INSERT ON t BEGIN INSERT INTO l VALUES(1);"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER tr AFTER INSERT ON t BEGIN INSERT INTO l VALUES(1); END"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER tr AFTER INSERT ON t BEGIN INSERT INTO l VALUES(1); END;"), 1);
    CHECK_EQ_INT(sqlite3_complete("CREATE TEMP TRIGGER tr BEGIN SELECT CASE WHEN 1 THEN 1 END; END;"), 1);
    CHECK_EQ_INT(sqlite3_complete("CREATE TEMP TRIGGER tr BEGIN SELECT CASE WHEN 1 THEN 1 END;"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER tr BEGIN SELECT 1; -- END\n;"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER t AFTER INSERT ON x BEGIN SELECT x.end; SELECT 2;"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER t AFTER INSERT ON x BEGIN SELECT x.end; SELECT 2; END;"), 1);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER t BEGIN END;"), 0);
    CHECK_EQ_INT(sqlite3_complete("CREATE TRIGGER t BEGIN SELECT 1; CASE; END;"), 1);
    CHECK_EQ_INT(sqlite3_complete("EXPLAIN CREATE TRIGGER tr BEGIN SELECT 1; END;"), 1);

    CHECK_EQ_INT(sqlite3_stricmp(NULL, NULL), 0);
    CHECK(sqlite3_stricmp(NULL, "a") < 0);
    CHECK(sqlite3_stricmp("a", NULL) > 0);
    CHECK_EQ_INT(sqlite3_stricmp("AbC", "aBc"), 0);
    CHECK(sqlite3_stricmp("abc", "abd") < 0);
    CHECK_EQ_INT(sqlite3_strnicmp("AbCx", "aBcy", 3), 0);
    CHECK(sqlite3_strnicmp("AbCx", "aBcy", 4) < 0);
    CHECK(sqlite3_strnicmp(NULL, "a", 0) < 0);
    CHECK(sqlite3_strnicmp(NULL, "a", -1) < 0);
    CHECK(sqlite3_strnicmp("a", NULL, 0) > 0);
    CHECK_EQ_INT(sqlite3_strnicmp(NULL, NULL, 0), 0);
    CHECK_EQ_INT(sqlite3_strnicmp("a", "b", -1), 0);

    CHECK_EQ_INT(sqlite3_sleep(0), 0);
    CHECK_EQ_INT(sqlite3_sleep(-10), 0);
    CHECK(sqlite3_sleep(2) >= 0);
}

static void test_introspection_and_config(void) {
    /* sqlite3_config after shutdown. */
    CHECK_EQ_INT(sqlite3_shutdown(), SQLITE_OK);
    int log_tag = 77;
    CHECK_EQ_INT(sqlite3_config(SQLITE_CONFIG_LOG, test_log_cb, &log_tag), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_config(SQLITE_CONFIG_MEMSTATUS, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_config(SQLITE_CONFIG_MULTITHREAD), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_config(SQLITE_CONFIG_SERIALIZED), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_config(99999), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_initialize(), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_config(SQLITE_CONFIG_MEMSTATUS, 0), SQLITE_MISUSE);

    g_log_count = 0;
    sqlite3_log(SQLITE_WARNING, "hello %s %d", "bsqlite", 7);
    CHECK_EQ_INT(g_log_count, 1);
    CHECK_EQ_INT(g_log_last_code, SQLITE_WARNING);
    CHECK(strcmp(g_log_last_msg, "hello bsqlite 7") == 0);

    /* SQLITE_CONFIG_LOG is allowed anytime (even while initialized). */
    CHECK_EQ_INT(sqlite3_config(SQLITE_CONFIG_LOG, NULL, NULL), SQLITE_OK);

    /* Compile options (including inputs longer than all option strings). */
    CHECK_EQ_INT(sqlite3_compileoption_used("ENABLE_JSON1"), 1);
    CHECK_EQ_INT(sqlite3_compileoption_used("VERY_LONG_NONEXISTENT_COMPILE_OPTION_NAME_1234567890"), 0);
    CHECK_EQ_INT(sqlite3_compileoption_used("SQLITE_ENABLE_JSON1"), 1);
    CHECK_EQ_INT(sqlite3_compileoption_used("sqlite_threadsafe"), 1);
    CHECK_EQ_INT(sqlite3_compileoption_used("THREADSAFE=1"), 1);
    CHECK_EQ_INT(sqlite3_compileoption_used("OMIT_LOAD_EXTENSION"), 1);
    CHECK_EQ_INT(sqlite3_compileoption_used("ENABLE_FTS5"), 0);
    CHECK_EQ_INT(sqlite3_compileoption_used(NULL), 0);
    CHECK(sqlite3_compileoption_get(0) != NULL);
    CHECK(sqlite3_compileoption_get(-1) == NULL);
    CHECK(sqlite3_compileoption_get(100) == NULL);

    /* Keywords. */
    int kw_n = sqlite3_keyword_count();
    CHECK_EQ_INT(kw_n, 147);
    const char *prev = NULL;
    for (int i = 0; i < kw_n; i++) {
        const char *nm = NULL;
        int nl = 0;
        CHECK_EQ_INT(sqlite3_keyword_name(i, &nm, &nl), SQLITE_OK);
        CHECK(nm != NULL && nl == (int)strlen(nm));
        if (prev) CHECK(strcmp(prev, nm) < 0);
        prev = nm;
    }
    CHECK_EQ_INT(sqlite3_keyword_name(-1, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_keyword_name(kw_n, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_keyword_check("SELECT", 6), 1);
    CHECK_EQ_INT(sqlite3_keyword_check("select", 6), 1);
    CHECK_EQ_INT(sqlite3_keyword_check("SELECTX", 6), 1);
    CHECK_EQ_INT(sqlite3_keyword_check("SELECTX", 7), 0);
    CHECK_EQ_INT(sqlite3_keyword_check("NOTAKW", 6), 0);
    CHECK_EQ_INT(sqlite3_keyword_check("AS\0", 3), 0);
    CHECK_EQ_INT(sqlite3_keyword_check("AS\0EXTRA", 8), 0);
    CHECK_EQ_INT(sqlite3_keyword_check(NULL, 3), 0);

    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK(strcmp(sqlite3_db_filename(db, "main"), "") == 0);
    CHECK(strcmp(sqlite3_db_filename(db, NULL), "") == 0);
    CHECK(sqlite3_db_filename(db, "temp") == NULL);
    CHECK(strcmp(sqlite3_db_name(db, 0), "main") == 0);
    CHECK(sqlite3_db_name(db, 1) == NULL);
    CHECK_EQ_INT(sqlite3_db_readonly(db, "main"), 0);
    CHECK_EQ_INT(sqlite3_db_readonly(db, "other"), -1);
    CHECK_EQ_INT(sqlite3_db_readonly(db, NULL), -1);

    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);
    CHECK_EQ_INT(sqlite3_txn_state(db, NULL), SQLITE_TXN_NONE);
    CHECK_EQ_INT(sqlite3_txn_state(db, "temp"), -1);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE tx(x INT); BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_READ);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO tx VALUES(1);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_WRITE);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* db_config. */
    int res = -1;
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_MAINDBNAME, "alt"), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_LOOKASIDE, NULL, 128, 32), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_FKEY, 1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 1);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_FKEY, 0, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 0);
    res = -1;
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 1);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 0);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 5, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -9, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 1);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA trusted_schema = OFF;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 0);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA main.trusted_schema(ON);", NULL, NULL, NULL), SQLITE_OK);
    {
        sqlite3_stmt *ps = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "PRAGMA trusted_schema", -1, &ps, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_stmt_readonly(ps), 1);
        CHECK_EQ_INT(sqlite3_column_count(ps), 1);
        CHECK(strcmp(sqlite3_column_name(ps, 0), "trusted_schema") == 0);
        CHECK_EQ_INT(sqlite3_step(ps), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_type(ps, 0), SQLITE_INTEGER);
        CHECK_EQ_INT(sqlite3_column_int(ps, 0), 1);
        CHECK_EQ_INT(sqlite3_step(ps), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_finalize(ps), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "PRAGMA trusted_schema = OFF", -1, &ps, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_stmt_readonly(ps), 1);
        CHECK_EQ_INT(sqlite3_column_count(ps), 0);
        CHECK_EQ_INT(sqlite3_step(ps), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_finalize(ps), SQLITE_OK);
        /* SELECT sqlite_version() stays in sync with sqlite3_libversion(). */
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT sqlite_version()", -1, &ps, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ps), SQLITE_ROW);
        CHECK(strcmp((const char *)sqlite3_column_text(ps, 0), sqlite3_libversion()) == 0);
        CHECK_EQ_INT(sqlite3_finalize(ps), SQLITE_OK);
    }
    /* PRAGMA trusted_schema toggles inside transactions and temp_store = MEMORY stays refused. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN; PRAGMA trusted_schema = ON;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 1);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA trusted_schema = 0; ROLLBACK;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 0);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA trusted_schema = 1;", NULL, NULL, NULL), SQLITE_OK);
    /* P1-7 / P1-8 / P2-10: direct db_config(1017), prepare-time PRAGMA, and SQLite 3.55.0 bools. */
    {
        sqlite3 *tdb = NULL;
        CHECK_EQ_INT(sqlite3_open(":memory:", &tdb), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "CREATE TABLE t(x INT); INSERT INTO t VALUES(1),(2);",
                                  NULL, NULL, NULL), SQLITE_OK);
        sqlite3_stmt *bad = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT FROM", -1, &bad, NULL), SQLITE_ERROR);
        CHECK(bad == NULL);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1 +", -1, &bad, NULL), SQLITE_ERROR);
        CHECK(bad == NULL);
        int e_code = sqlite3_errcode(tdb);
        int e_ext = sqlite3_extended_errcode(tdb);
        int e_off = sqlite3_error_offset(tdb);
        char e_msg[256];
        snprintf(e_msg, sizeof(e_msg), "%s", sqlite3_errmsg(tdb));

        int prev_lim = sqlite3_limit(tdb, SQLITE_LIMIT_SQL_LENGTH, 8);
        int tv = -1;
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, INT_MIN, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 5, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_errcode(tdb), e_code);
        CHECK_EQ_INT(sqlite3_extended_errcode(tdb), e_ext);
        CHECK_EQ_INT(sqlite3_error_offset(tdb), e_off);
        CHECK(strcmp(sqlite3_errmsg(tdb), e_msg) == 0);
        CHECK_EQ_INT(sqlite3_changes(tdb), 2);
        CHECK_EQ_INT(sqlite3_total_changes(tdb), 2);
        (void)sqlite3_limit(tdb, SQLITE_LIMIT_SQL_LENGTH, prev_lim);

        /* db_config(1017) succeeds during a paused SELECT without aborting the cursor. */
        sqlite3_stmt *sel = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT x FROM t ORDER BY x", -1, &sel, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(sel, 0), 1);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(sel, 0), 2);
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_finalize(sel), SQLITE_OK);

        /* P1-8: PRAGMA trusted_schema applies immediately at prepare and survives finalize without step. */
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        sqlite3_stmt *p1 = NULL, *p2 = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);

        /* Prepare OFF then prepare ON: stepping OFF without expiration is a no-op (stays ON). */
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=ON", -1, &p2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        /* Stepping p1 expired p2 (SQLite OP_Expire), so stepping p2 re-prepares ON; reset/re-step OFF after db_config re-prepares OFF. */
        CHECK_EQ_INT(sqlite3_finalize(p2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_reset(p1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);

        /* db_config(1017) expires un-stepped prepare_v2 statements only when the boolean flag changes (SQLite 3.55.0). */
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);

        /* No-op db_config(1017, 0/1/2) does not expire prepared statements. */
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=ON", -1, &p2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(p2), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=ON", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(p2), SQLITE_OK);

        /* sqlite3_exec(NULL, NULL, NULL) with PRAGMA trusted_schema ticks semantics even when value is unchanged. */
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema=ON", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=ON", -1, &p2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema=ON", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(p2), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=ON", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema=OFF; PRAGMA TRUSTED_SCHEMA=ON; PRAGMA main.trusted_schema(OFF);",
                                  NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(p1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);

        /* Failed prepares and P2-10 overflow/invalid PRAGMA values. */
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=1_0", -1, &p1, NULL), SQLITE_ERROR);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=SELECT", -1, &p1, NULL), SQLITE_ERROR);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=WHERE", -1, &p1, NULL), SQLITE_ERROR);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "EXPLAIN PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_ERROR);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema=2147483648;", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema=2147483647;", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema='999999999999';", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema='1abc';", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);

        /* P1-3: comments/strings mentioning trusted_schema stay on direct exec during a paused SELECT. */
        sqlite3_stmt *psel = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT 1 UNION ALL SELECT 2", -1, &psel, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(psel), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_exec(tdb, "/* trusted_schema */ PRAGMA foreign_keys", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA foreign_keys; SELECT 'trusted_schema'", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema = OFF", NULL, NULL, NULL), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 1);
        CHECK_EQ_INT(sqlite3_finalize(psel), SQLITE_OK);

        /* P1-2: PRAGMA trusted_schema getter returns its prepare-time snapshot until reset after run. */
        sqlite3_stmt *qg = NULL, *qg2 = NULL;
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema", -1, &qg, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema", -1, &qg2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema=OFF", -1, &p1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(p1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &tv), SQLITE_OK);
        CHECK_EQ_INT(tv, 0);
        /* Reset before first step does not expire the snapshot. */
        CHECK_EQ_INT(sqlite3_reset(qg), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(qg), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(qg, 0), 1);
        CHECK_EQ_INT(sqlite3_step(qg), SQLITE_DONE);
        /* Stepping qg expires only qg, not sibling qg2; exec getter also does not expire qg2. */
        CHECK_EQ_INT(sqlite3_exec(tdb, "PRAGMA trusted_schema", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(qg2), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(qg2, 0), 1);
        /* Reset after stepping (both DONE and mid-row) recompiles on next step and sees 0. */
        CHECK_EQ_INT(sqlite3_reset(qg), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(qg), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(qg, 0), 0);
        CHECK_EQ_INT(sqlite3_step(qg), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(qg2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(qg2), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(qg2, 0), 0);
        CHECK_EQ_INT(sqlite3_finalize(qg), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(qg2), SQLITE_OK);
        /* db_config(1017, 0) ticks semantics and expires an unstepped getter. */
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "PRAGMA trusted_schema", -1, &qg, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(tdb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(qg), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(qg, 0), 0);
        CHECK_EQ_INT(sqlite3_finalize(qg), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA temp_store = MEMORY;", NULL, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_TRIGGER, -1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 1);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_TRIGGER, 0, &res), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION, 0, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 0);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION, 1, &res), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_DEFENSIVE, 1, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 1);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_DQS_DML, 0, &res), SQLITE_OK);
    CHECK_EQ_INT(res, 0);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_DQS_DDL, 1, &res), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_db_config(db, 9999, 0, &res), SQLITE_ERROR);

    /* limits. */
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_VARIABLE_NUMBER, -1), 32766);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_EXPR_DEPTH, -1), 96);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_LENGTH, -1), 67108864);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_VARIABLE_NUMBER, 999999), 32766);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_VARIABLE_NUMBER, -1), 32766);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_SQL_LENGTH, 10), 1048576);
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1234567890", -1, &st, NULL), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_SQL_LENGTH, 1048576), 10);
    CHECK_EQ_INT(sqlite3_limit(db, 99, -1), -1);

    /* stmt_status & stmt_isexplain. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_status(st, 1, 0), 0);
    CHECK_EQ_INT(sqlite3_stmt_isexplain(st), 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* set_errmsg returns SQLITE_OK when error is set. */
    CHECK_EQ_INT(sqlite3_set_errmsg(db, SQLITE_CONSTRAINT_UNIQUE, "custom msg"), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_extended_errcode(db), SQLITE_CONSTRAINT_UNIQUE);
    CHECK(strcmp(sqlite3_errmsg(db), "custom msg") == 0);
    CHECK_EQ_INT(sqlite3_set_errmsg(db, SQLITE_OK, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_db_release_memory(db), 0);
    CHECK_EQ_INT(sqlite3_release_memory(1024), 0);
    CHECK_EQ_INT(sqlite3_db_cacheflush(db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_file_control(db, "main", 1, NULL), SQLITE_NOTFOUND);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_concurrency_mutex_clientdata(void) {
    sqlite3 *db = NULL;
    sqlite3 *db_nm = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db_nm,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);

    /* busy_handler / busy_timeout. */
    int cnt = 0;
    CHECK_EQ_INT(sqlite3_busy_timeout(db, 200), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_busy_handler(db, dummy_busy_cb, &cnt), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_busy_timeout(db, 50), SQLITE_OK);

    /* interrupt / is_interrupted. */
    CHECK_EQ_INT(sqlite3_is_interrupted(db), 0);
    sqlite3_interrupt(db);
    CHECK_EQ_INT(sqlite3_is_interrupted(db), 1);
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1", -1, &st, NULL), SQLITE_INTERRUPT);
    CHECK(st == NULL);
    CHECK_EQ_INT(sqlite3_is_interrupted(db), 0);

    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1 UNION ALL SELECT 2", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    sqlite3_interrupt(db);
    CHECK_EQ_INT(sqlite3_is_interrupted(db), 1);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_INTERRUPT);
    CHECK_EQ_INT(sqlite3_is_interrupted(db), 0);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    sqlite3_interrupt(db);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_is_interrupted(db), 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Mutexes. */
    sqlite3_mutex *dm = sqlite3_db_mutex(db);
    CHECK(dm != NULL);
    sqlite3_mutex_enter(dm);
    CHECK_EQ_INT(sqlite3_mutex_try(dm), SQLITE_OK); /* recursive */
    sqlite3_mutex_leave(dm);
    sqlite3_mutex_leave(dm);
    sqlite3_mutex_free(dm); /* static no-op */
    CHECK(sqlite3_db_mutex(db_nm) == NULL);

    sqlite3_mutex *mf = sqlite3_mutex_alloc(SQLITE_MUTEX_FAST);
    sqlite3_mutex *mr = sqlite3_mutex_alloc(SQLITE_MUTEX_RECURSIVE);
    sqlite3_mutex *ms = sqlite3_mutex_alloc(SQLITE_MUTEX_STATIC_APP1);
    CHECK(mf != NULL && mr != NULL && ms != NULL);
    CHECK(sqlite3_mutex_alloc(99) == NULL);
    sqlite3_mutex_enter(mf);
    sqlite3_mutex_leave(mf);
    sqlite3_mutex_enter(mr);
    CHECK_EQ_INT(sqlite3_mutex_try(mr), SQLITE_OK);
    sqlite3_mutex_leave(mr);
    sqlite3_mutex_leave(mr);
    sqlite3_mutex_enter(ms);
    sqlite3_mutex_leave(ms);
    sqlite3_mutex_free(mf);
    sqlite3_mutex_free(mr);
    sqlite3_mutex_free(ms); /* static no-op */
    sqlite3_mutex_enter(NULL);
    CHECK_EQ_INT(sqlite3_mutex_try(NULL), SQLITE_OK);
    sqlite3_mutex_leave(NULL);
    sqlite3_mutex_free(NULL);

    /* Clientdata. */
    int v1 = 1, v2 = 2, v3 = 3;
    g_del_count = 0;
    CHECK(sqlite3_get_clientdata(db, "k") == NULL);
    CHECK_EQ_INT(sqlite3_set_clientdata(db, "k", &v1, test_xdel), SQLITE_OK);
    CHECK(sqlite3_get_clientdata(db, "k") == &v1);
    CHECK_EQ_INT(sqlite3_set_clientdata(db, "k", &v2, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 1);
    CHECK(sqlite3_get_clientdata(db, "k") == &v2);
    CHECK_EQ_INT(sqlite3_set_clientdata(db, "k", NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 2);
    CHECK(sqlite3_get_clientdata(db, "k") == NULL);
    CHECK_EQ_INT(sqlite3_set_clientdata(db, "keep", &v3, test_xdel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_close(db_nm), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 3); /* destroyed on close */
}

static void test_wal_serialize_memory(void) {
    /* memory_used / highwater. */
    (void)sqlite3_memory_highwater(1);
    sqlite3_int64 base = sqlite3_memory_used();
    void *p = sqlite3_malloc64(1024);
    CHECK(p != NULL);
    CHECK_EQ_I64(sqlite3_memory_used(), base + 1024);
    p = sqlite3_realloc64(p, 4096);
    CHECK(p != NULL);
    CHECK_EQ_I64(sqlite3_memory_used(), base + 4096);
    CHECK(sqlite3_memory_highwater(0) >= base + 4096);
    p = sqlite3_realloc64(p, 512);
    CHECK(p != NULL);
    CHECK_EQ_I64(sqlite3_memory_used(), base + 512);
    sqlite3_free(p);
    CHECK_EQ_I64(sqlite3_memory_used(), base);
    sqlite3_int64 prev_hi = sqlite3_memory_highwater(1);
    CHECK(prev_hi >= base + 4096);
    CHECK_EQ_I64(sqlite3_memory_highwater(0), base);

    /* File-backed WAL checkpoint + filename + readonly + serialize. */
    char dir[] = "/tmp/bsqlite_abi_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    char path[256];
    snprintf(path, sizeof(path), "%s/t.db", dir);

    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(path, &db), SQLITE_OK);
    CHECK(strcmp(sqlite3_db_filename(db, "main"), path) == 0);
    CHECK_EQ_INT(sqlite3_db_readonly(db, "main"), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA journal_mode=WAL; CREATE TABLE s(v INT); INSERT INTO s VALUES(1),(2);",
                              NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_wal_autocheckpoint(db, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO s VALUES(3);", NULL, NULL, NULL), SQLITE_OK);

    int nlog = -1, nckpt = -1;
    CHECK_EQ_INT(sqlite3_wal_checkpoint_v2(db, "main", SQLITE_CHECKPOINT_TRUNCATE, &nlog, &nckpt), SQLITE_OK);
    CHECK(nlog == 0 && nckpt == 0);
    CHECK_EQ_INT(sqlite3_wal_checkpoint(db, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_wal_checkpoint_v2(db, "other", SQLITE_CHECKPOINT_PASSIVE, &nlog, &nckpt), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_wal_checkpoint_v2(db, "main", 99, &nlog, &nckpt), SQLITE_MISUSE);

    /* Serialize file DB with uncheckpointed WAL row. */
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO s VALUES(4);", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_int64 sz = 0;
    CHECK(sqlite3_serialize(db, "main", &sz, SQLITE_SERIALIZE_NOCOPY) == NULL);
    CHECK(sz >= 4096);
    unsigned char *img = sqlite3_serialize(db, "main", &sz, 0);
    CHECK(img != NULL && sz >= 4096);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Deserialize with FREEONCLOSE + READONLY + idle cached stmt. */
    sqlite3 *m = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &m), SQLITE_OK);
    sqlite3_int64 esz = -1;
    CHECK(sqlite3_serialize(m, "main", &esz, 0) == NULL);
    CHECK_EQ_I64(esz, 0);

    sqlite3_stmt *cached = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(m, "SELECT 1", -1, &cached, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_deserialize(m, "main", img, sz, sz,
        SQLITE_DESERIALIZE_FREEONCLOSE | SQLITE_DESERIALIZE_READONLY), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_readonly(m, "main"), 1);
    CHECK_EQ_INT(sqlite3_step(cached), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(cached, 0), 1);
    /* Active stmt blocks deserialize with SQLITE_BUSY; FREEONCLOSE still frees on error. */
    unsigned char *tmpbuf = (unsigned char *)sqlite3_malloc64(64);
    CHECK_EQ_INT(sqlite3_deserialize(m, "main", tmpbuf, 64, 64, SQLITE_DESERIALIZE_FREEONCLOSE), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_finalize(cached), SQLITE_OK);

    sqlite3_stmt *q = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(m, "SELECT count(*) FROM s", -1, &q, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(q), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(q, 0), 4);
    CHECK_EQ_INT(sqlite3_finalize(q), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(m, "INSERT INTO s VALUES(5);", NULL, NULL, NULL), SQLITE_READONLY);

    /* Real clock stays enabled after deserialize of non-empty image. */
    CHECK_EQ_INT(sqlite3_prepare_v2(m, "SELECT unixepoch('now')", -1, &q, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(q), SQLITE_ROW);
    CHECK(sqlite3_column_int64(q, 0) >= 1767225600LL);
    CHECK_EQ_INT(sqlite3_finalize(q), SQLITE_OK);

    /* Open transaction blocks deserialize with SQLITE_BUSY. */
    CHECK_EQ_INT(sqlite3_exec(m, "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_deserialize(m, "main", NULL, 0, 0, 0), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_exec(m, "ROLLBACK;", NULL, NULL, NULL), SQLITE_OK);

    /* Self-alias deserialize without FREEONCLOSE still frees prior owned buffer and preserves trusted_schema=OFF even when READONLY. */
    CHECK_EQ_INT(sqlite3_db_config(m, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
    sqlite3_int64 mem_before_alias = sqlite3_memory_used();
    CHECK_EQ_INT(sqlite3_deserialize(m, "main", img, sz, sz, SQLITE_DESERIALIZE_READONLY), SQLITE_OK);
    CHECK_EQ_I64(sqlite3_memory_used(), mem_before_alias - sz);
    {
        int ts_ro = -1;
        CHECK_EQ_INT(sqlite3_db_config(m, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_ro), SQLITE_OK);
        CHECK_EQ_INT(ts_ro, 0);
    }

    /* Deserialize empty image resets to empty writable memory db. */
    CHECK_EQ_INT(sqlite3_deserialize(m, "main", NULL, 0, 0, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_db_readonly(m, "main"), 0);
    CHECK_EQ_INT(sqlite3_exec(m, "CREATE TABLE z(x INT); INSERT INTO z VALUES(9);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(m), SQLITE_OK);

    /* Deserialize refreshes equal-width column names, preserves foreign_keys, and returns SQLITE_SCHEMA on invalidated bind. */
    {
        sqlite3 *d1 = NULL, *d2 = NULL;
        sqlite3_stmt *s1 = NULL;
        CHECK_EQ_INT(sqlite3_open(":memory:", &d1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_open(":memory:", &d2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(d1, "PRAGMA foreign_keys = ON; PRAGMA trusted_schema = OFF; CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE c(pid INT REFERENCES p(id)); CREATE TABLE t(a INT, b TEXT);", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(d2, "CREATE TABLE t(x INT, y TEXT); INSERT INTO t VALUES(7, 'z');", NULL, NULL, NULL), SQLITE_OK);
        sqlite3_int64 sz2 = 0;
        unsigned char *img2 = sqlite3_serialize(d2, "main", &sz2, 0);
        CHECK(img2 != NULL && sz2 >= 4096);
        CHECK_EQ_INT(sqlite3_prepare_v2(d1, "SELECT * FROM t", -1, &s1, NULL), SQLITE_OK);
        CHECK(strcmp(sqlite3_column_name(s1, 0), "a") == 0);
        sqlite3_stmt *sbad = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(d1, "SELECT id FROM p WHERE id = ?1", -1, &sbad, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_deserialize(d1, "main", img2, sz2, sz2, SQLITE_DESERIALIZE_FREEONCLOSE), SQLITE_OK);
        /* Equal-width column names refreshed. */
        CHECK(strcmp(sqlite3_column_name(s1, 0), "x") == 0);
        CHECK(strcmp(sqlite3_column_name(s1, 1), "y") == 0);
        /* Invalidated statement returns SQLITE_SCHEMA on step and all bind/clear APIs. */
        CHECK_EQ_INT(sqlite3_step(sbad), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_bind_int(sbad, 1, 1), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_bind_null(sbad, 1), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_bind_double(sbad, 1, 1.0), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_bind_text(sbad, 1, "a", 1, SQLITE_STATIC), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_bind_zeroblob64(sbad, 1, 10), SQLITE_SCHEMA);
        CHECK_EQ_INT(sqlite3_clear_bindings(sbad), SQLITE_SCHEMA);
        /* foreign_keys = ON and trusted_schema = OFF preserved across deserialize. */
        int fk_val = -1, ts_val = -1;
        CHECK_EQ_INT(sqlite3_db_config(d1, SQLITE_DBCONFIG_ENABLE_FKEY, -1, &fk_val), SQLITE_OK);
        CHECK_EQ_INT(fk_val, 1);
        CHECK_EQ_INT(sqlite3_db_config(d1, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_val), SQLITE_OK);
        CHECK_EQ_INT(ts_val, 0);
        CHECK_EQ_INT(sqlite3_finalize(s1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(sbad), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(d1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(d2), SQLITE_OK);
    }

    /* P1-9: deserialize on renamed DELETE-mode file preserves trusted_schema=OFF,
     * and an idle PRAGMA trusted_schema=OFF statement does not flip saved ON to OFF. */
    {
        char rdir[] = "/tmp/bsqlite_ts_deser_XXXXXX";
        CHECK(mkdtemp(rdir) != NULL);
        char p1[256], p2[256];
        snprintf(p1, sizeof(p1), "%s/orig.db", rdir);
        snprintf(p2, sizeof(p2), "%s/moved.db", rdir);
        sqlite3 *fd = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(p1, &fd, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(fd, "PRAGMA journal_mode=DELETE; CREATE TABLE t(x INT); INSERT INTO t VALUES(1);",
                                  NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(fd, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
        CHECK_EQ_INT(rename(p1, p2), 0);
        CHECK_EQ_INT(sqlite3_deserialize(fd, "main", NULL, 0, 0, 0), SQLITE_OK);
        int ts_after = -1;
        CHECK_EQ_INT(sqlite3_db_config(fd, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 0);
        CHECK_EQ_INT(sqlite3_close(fd), SQLITE_OK);
        (void)unlink(p2);
        (void)rmdir(rdir);

        sqlite3 *idb = NULL;
        sqlite3_stmt *idle_p = NULL;
        CHECK_EQ_INT(sqlite3_open(":memory:", &idb), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=OFF", -1, &idle_p, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_deserialize(idb, "main", NULL, 0, 0, 0), SQLITE_OK);
        ts_after = -1;
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 1);
        CHECK_EQ_INT(sqlite3_finalize(idle_p), SQLITE_OK);

        /* Deserialize expires idle PRAGMA trusted_schema even when net value matches saved_trusted. */
        sqlite3_stmt *dp1 = NULL, *dp2 = NULL, *dp3 = NULL;
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=OFF", -1, &dp1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_deserialize(idb, "main", NULL, 0, 0, 0), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=ON", -1, &dp2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(dp1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 0);
        CHECK_EQ_INT(sqlite3_finalize(dp1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(dp2), SQLITE_OK);

        /* Conflicting idle statements canceling to saved_trusted=0 still expire on deserialize. */
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=OFF", -1, &dp1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=ON", -1, &dp2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_deserialize(idb, "main", NULL, 0, 0, 0), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 0);
        CHECK_EQ_INT(sqlite3_step(dp2), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 1);
        CHECK_EQ_INT(sqlite3_finalize(dp1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(dp2), SQLITE_OK);

        /* Three conflicting idle statements canceling to saved_trusted=1 still expire on deserialize. */
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=ON", -1, &dp3, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=OFF", -1, &dp1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=ON", -1, &dp2, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_deserialize(idb, "main", NULL, 0, 0, 0), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 1);
        CHECK_EQ_INT(sqlite3_step(dp1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, -1, &ts_after), SQLITE_OK);
        CHECK_EQ_INT(ts_after, 0);
        CHECK_EQ_INT(sqlite3_finalize(dp1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(dp2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(dp3), SQLITE_OK);

        /* Deserialize expires an idle PRAGMA trusted_schema getter so a later unstepped OFF is observed. */
        sqlite3_stmt *dg = NULL;
        CHECK_EQ_INT(sqlite3_db_config(idb, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema", -1, &dg, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_deserialize(idb, "main", NULL, 0, 0, 0), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(idb, "PRAGMA trusted_schema=OFF", -1, &dp1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(dg), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(dg, 0), 0);
        CHECK_EQ_INT(sqlite3_finalize(dg), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(dp1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(idb), SQLITE_OK);
    }

    /* Positive bind_text16 exceeding limit returns SQLITE_TOOBIG without huge alloc, and calls xDel. */
    sqlite3 *tdb = NULL;
    sqlite3_stmt *tst = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &tdb), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(tdb, "SELECT ?1", -1, &tst, NULL), SQLITE_OK);
    uint16_t tiny16[2] = { 'a', 0 };
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_text16(tst, 1, tiny16, INT_MAX, test_xdel), SQLITE_TOOBIG);
    CHECK_EQ_INT(g_del_count, 1);
    /* SQLITE_LIMIT_LENGTH enforced on bind_text, bind_blob, and bind_zeroblob64 (no huge alloc). */
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, (sqlite3_uint64)INT_MAX), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_limit(tdb, SQLITE_LIMIT_LENGTH, 4), 67108864);
    CHECK_EQ_INT(sqlite3_bind_text(tst, 1, "12345", 5, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_bind_blob(tst, 1, "12345", 5, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, 5), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(tst, 1, 4), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_limit(tdb, SQLITE_LIMIT_LENGTH, 67108864), 4);
    CHECK_EQ_INT(sqlite3_finalize(tst), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(tdb), SQLITE_OK);

    /* Remove temp dir files. */
    char side[280];
    snprintf(side, sizeof(side), "%s-wal", path); (void)unlink(side);
    snprintf(side, sizeof(side), "%s-shm", path); (void)unlink(side);
    (void)unlink(path);
    (void)rmdir(dir);
}

typedef struct live_busy_ctx {
    sqlite3 *release_db;
    sqlite3 *close_db;
    int calls;
    int close_rc;
    int keep;
} live_busy_ctx;

static int live_busy_cb(void *arg, int count) {
    live_busy_ctx *ctx = (live_busy_ctx *)arg;
    ctx->calls++;
    if (ctx->release_db && count == 0) {
        CHECK_EQ_INT(sqlite3_exec(ctx->release_db, "COMMIT;", NULL, NULL, NULL), SQLITE_OK);
    }
    if (ctx->close_db && count == 0) {
        ctx->close_rc = sqlite3_close_v2(ctx->close_db);
        return 0;
    }
    return (ctx->keep && count < 64) ? 1 : 0;
}

static sqlite3_int64 query_i64(sqlite3 *db, const char *sql) {
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, sql, -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    sqlite3_int64 v = sqlite3_column_int64(st, 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    return v;
}

static void test_exec_limit_and_busy_contention(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);

    /* SQLITE_LIMIT_SQL_LENGTH enforced by sqlite3_exec (with and without busy_handler). */
    char *err = NULL;
    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_SQL_LENGTH, 10), 1048576);
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 123456789;", NULL, NULL, &err), SQLITE_TOOBIG);
    CHECK(err != NULL);
    sqlite3_free(err);
    err = NULL;

    int bcnt = 0;
    CHECK_EQ_INT(sqlite3_busy_handler(db, dummy_busy_cb, &bcnt), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 123456789;", NULL, NULL, &err), SQLITE_TOOBIG);
    CHECK(err != NULL);
    sqlite3_free(err);
    err = NULL;

    CHECK_EQ_INT(sqlite3_limit(db, SQLITE_LIMIT_SQL_LENGTH, 1048576), 10);
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT 123456789;", NULL, NULL, &err), SQLITE_OK);
    CHECK(err == NULL);

    /* sqlite3_exec(xCallback==NULL) with busy_handler: empty, comment-only, and multi-stmt. */
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT nope;", NULL, NULL, &err), SQLITE_ERROR);
    sqlite3_free(err);
    err = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "", NULL, NULL, &err), SQLITE_OK);
    CHECK(err == NULL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "   -- hi\n", NULL, NULL, &err), SQLITE_OK);
    CHECK(err == NULL);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE t(x INT);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO t VALUES(1); INSERT INTO t VALUES(2);",
                              NULL, NULL, &err), SQLITE_OK);
    CHECK(err == NULL);
    CHECK_EQ_I64(query_i64(db, "SELECT COUNT(*) FROM t;"), 2);
    CHECK_EQ_I64(query_i64(db, "SELECT SUM(x) FROM t;"), 3);

    /* Zombie guard on sqlite3_db_config and sqlite3_wal_checkpoint_v2. */
    sqlite3_stmt *sib = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT 1;", -1, &sib, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close_v2(db), SQLITE_OK);
    int out = -1, nlog = 0, nckpt = 0;
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_LOOKASIDE, NULL, 0, 0), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_ENABLE_FKEY, 1, &out), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_db_config(db, SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0, &out), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_wal_checkpoint_v2(db, "main", SQLITE_CHECKPOINT_PASSIVE, &nlog, &nckpt),
                 SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_finalize(sib), SQLITE_OK);

    /* Live two-connection lock contention on a file-backed WAL DB (bsqlite shares presence
     * in WAL mode and releases the write lock on COMMIT). */
    char dir[] = "/tmp/bsqlite_busy_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    char path[256];
    snprintf(path, sizeof(path), "%s/t.db", dir);
    const int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;

    sqlite3 *dbA = NULL, *dbB = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(path, &dbA, flags, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(dbA, "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; "
                                   "CREATE TABLE t(x INT);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_open_v2(path, &dbB, flags, NULL), SQLITE_OK);

    /* Handler returns 0: returns SQLITE_BUSY and preserves error message. */
    CHECK_EQ_INT(sqlite3_exec(dbA, "BEGIN IMMEDIATE;", NULL, NULL, NULL), SQLITE_OK);
    live_busy_ctx bctx = { NULL, NULL, 0, -1, 0 };
    CHECK_EQ_INT(sqlite3_busy_handler(dbB, live_busy_cb, &bctx), SQLITE_OK);
    err = NULL;
    CHECK_EQ_INT(sqlite3_exec(dbB, "INSERT INTO t VALUES(1);", NULL, NULL, &err), SQLITE_BUSY);
    CHECK_EQ_INT(bctx.calls, 1);
    CHECK(err != NULL && strcmp(err, "not an error") != 0);
    CHECK_EQ_INT(sqlite3_errcode(dbB), SQLITE_BUSY);
    sqlite3_free(err);
    err = NULL;

    /* Handler releases dbA on retry: multi-stmt exec with NULL callback commits once. */
    bctx = (live_busy_ctx){ dbA, NULL, 0, -1, 1 };
    CHECK_EQ_INT(sqlite3_busy_handler(dbB, live_busy_cb, &bctx), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(dbB, "SELECT 1; SELECT 2; INSERT INTO t VALUES(9);",
                              NULL, NULL, &err), SQLITE_OK);
    CHECK_EQ_INT(bctx.calls, 1);
    CHECK(err == NULL);
    CHECK_EQ_I64(query_i64(dbB, "SELECT COUNT(*) FROM t;"), 1);
    CHECK_EQ_I64(query_i64(dbB, "SELECT SUM(x) FROM t;"), 9);

    /* Prepared statement with bound parameter survives busy_handler reset+retry. */
    sqlite3_stmt *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(dbB, "INSERT INTO t VALUES(?1);", -1, &ins, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 42), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(dbA, "BEGIN IMMEDIATE;", NULL, NULL, NULL), SQLITE_OK);
    bctx = (live_busy_ctx){ dbA, NULL, 0, -1, 1 };
    CHECK_EQ_INT(sqlite3_busy_handler(dbB, live_busy_cb, &bctx), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(bctx.calls, 1);
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_I64(query_i64(dbB, "SELECT SUM(x) FROM t;"), 51);

    /* Re-entrant sqlite3_close_v2 from busy_handler during sqlite3_exec(NULL). */
    sqlite3 *dbB2 = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(path, &dbB2, flags, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(dbA, "BEGIN IMMEDIATE;", NULL, NULL, NULL), SQLITE_OK);
    live_busy_ctx cctx = { NULL, dbB2, 0, -1, 0 };
    CHECK_EQ_INT(sqlite3_busy_handler(dbB2, live_busy_cb, &cctx), SQLITE_OK);
    err = NULL;
    CHECK_EQ_INT(sqlite3_exec(dbB2, "INSERT INTO t VALUES(99);", NULL, NULL, &err), SQLITE_MISUSE);
    CHECK_EQ_INT(cctx.calls, 1);
    CHECK_EQ_INT(cctx.close_rc, SQLITE_OK);
    CHECK(err != NULL);
    sqlite3_free(err);
    CHECK_EQ_INT(sqlite3_exec(dbA, "COMMIT;", NULL, NULL, NULL), SQLITE_OK);

    /* WAL mode + live write lock: wal_checkpoint_v2 & db_config(ENABLE_FKEY) with close_v2. */
    CHECK_EQ_INT(sqlite3_exec(dbA, "INSERT INTO t VALUES(10);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(dbA, "BEGIN IMMEDIATE;", NULL, NULL, NULL), SQLITE_OK);

    sqlite3 *dbB3 = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(path, &dbB3, flags, NULL), SQLITE_OK);
    cctx = (live_busy_ctx){ NULL, dbB3, 0, -1, 0 };
    CHECK_EQ_INT(sqlite3_busy_handler(dbB3, live_busy_cb, &cctx), SQLITE_OK);
    int wrc = sqlite3_wal_checkpoint_v2(dbB3, NULL, SQLITE_CHECKPOINT_PASSIVE, &nlog, &nckpt);
    if (cctx.calls > 0) {
        CHECK_EQ_INT(wrc, SQLITE_MISUSE);
        CHECK_EQ_INT(cctx.close_rc, SQLITE_OK);
    } else {
        CHECK(wrc == SQLITE_OK || wrc == SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_close(dbB3), SQLITE_OK);
    }

    sqlite3 *dbB4 = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(path, &dbB4, flags, NULL), SQLITE_OK);
    cctx = (live_busy_ctx){ NULL, dbB4, 0, -1, 0 };
    CHECK_EQ_INT(sqlite3_busy_handler(dbB4, live_busy_cb, &cctx), SQLITE_OK);
    out = -1;
    int drc = sqlite3_db_config(dbB4, SQLITE_DBCONFIG_ENABLE_FKEY, 1, &out);
    if (cctx.calls > 0) {
        CHECK_EQ_INT(drc, SQLITE_MISUSE);
        CHECK_EQ_INT(cctx.close_rc, SQLITE_OK);
    } else {
        CHECK_EQ_INT(drc, SQLITE_OK);
        CHECK_EQ_INT(out, 1);
        CHECK_EQ_INT(sqlite3_close(dbB4), SQLITE_OK);
    }

    CHECK_EQ_INT(sqlite3_exec(dbA, "COMMIT;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(dbB), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(dbA), SQLITE_OK);

    char side[280];
    snprintf(side, sizeof(side), "%s-wal", path); (void)unlink(side);
    snprintf(side, sizeof(side), "%s-shm", path); (void)unlink(side);
    snprintf(side, sizeof(side), "%s-journal", path); (void)unlink(side);
    (void)unlink(path);
    (void)rmdir(dir);
}

static void test_tier2_stubs(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_enable_load_extension(db, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_enable_load_extension(db, 1), SQLITE_ERROR);
    CHECK(strstr(sqlite3_errmsg(db), "not supported") != NULL);

    char *em = NULL;
    CHECK_EQ_INT(sqlite3_load_extension(db, "foo.so", NULL, &em), SQLITE_ERROR);
    CHECK(em != NULL && strstr(em, "not supported") != NULL);
    sqlite3_free(em);

    int dummy = 1;
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_create_function(db, "f", 1, SQLITE_UTF8, &dummy, dummy_udf, NULL, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_create_function_v2(db, "f", 1, SQLITE_UTF8, &dummy, dummy_udf, NULL, NULL, test_xdel), SQLITE_ERROR);
    CHECK_EQ_INT(g_del_count, 1);
    CHECK_EQ_INT(sqlite3_create_window_function(db, "w", 1, SQLITE_UTF8, &dummy, dummy_udf, dummy_win_final, dummy_win_final, dummy_udf, test_xdel), SQLITE_ERROR);
    CHECK_EQ_INT(g_del_count, 2);
    CHECK_EQ_INT(sqlite3_create_collation(db, "c", SQLITE_UTF8, &dummy, dummy_coll), SQLITE_ERROR);
    /* SQLite contract: create_collation_v2 does NOT call xDestroy on failure. */
    CHECK_EQ_INT(sqlite3_create_collation_v2(db, "c", SQLITE_UTF8, &dummy, dummy_coll, test_xdel), SQLITE_ERROR);
    CHECK_EQ_INT(g_del_count, 2);
    CHECK_EQ_INT(sqlite3_create_module_v2(db, "m", NULL, &dummy, test_xdel), SQLITE_ERROR);
    CHECK_EQ_INT(g_del_count, 3);

    CHECK(sqlite3_backup_init(db, "main", db, "main") == NULL);
    CHECK_EQ_INT(sqlite3_backup_finish(NULL), SQLITE_OK);
    sqlite3_blob *bl = (sqlite3_blob *)&dummy;
    CHECK_EQ_INT(sqlite3_blob_open(db, "main", "t", "c", 1, 0, &bl), SQLITE_ERROR);
    CHECK(bl == NULL);
    CHECK_EQ_INT(sqlite3_blob_close(NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_set_authorizer(db, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_set_authorizer(db, dummy_auth, NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_trace_v2(db, 0, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_trace_v2(db, 1, dummy_trace, NULL), SQLITE_ERROR);

    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_pointer(st, 1, &dummy, "pt", test_xdel), SQLITE_ERROR);
    CHECK_EQ_INT(g_del_count, 4);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK(sqlite3_vfs_find("unix") == NULL);
    CHECK_EQ_INT(sqlite3_vfs_register(NULL, 0), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_vfs_unregister(NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_auto_extension(NULL), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_cancel_auto_extension(NULL), 0);
    sqlite3_reset_auto_extension();

    char **res_tbl = (char **)&dummy;
    int nr = -1, nc = -1;
    em = NULL;
    CHECK_EQ_INT(sqlite3_get_table(db, "SELECT 1", &res_tbl, &nr, &nc, &em), SQLITE_ERROR);
    CHECK(res_tbl == NULL && nr == 0 && nc == 0 && em != NULL);
    sqlite3_free(em);
    sqlite3_free_table(NULL);

    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static sqlite3 *g_reent_db = NULL;
static int g_reent_dtor_calls = 0;
static int g_reent_errcode = -1;

static void reent_dtor_free(void *p) {
    g_reent_dtor_calls++;
    if (g_reent_db) {
        /* Calling sqlite3_errcode acquires db->db_mtx on FULLMUTEX connections;
         * if a bind/clear/finalize path still held the lock, this would deadlock. */
        g_reent_errcode = sqlite3_errcode(g_reent_db);
    }
    free(p);
}

static void *bs_test_dup_bytes(const void *src, size_t n) {
    void *p = malloc(n > 0 ? n : 1);
    CHECK(p != NULL);
    if (n > 0) memcpy(p, src, n);
    return p;
}

static void test_bind_destructors(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1, ?2, ?3, ?4", -1, &st, NULL), SQLITE_OK);

    /* 1. bind_blob with nBytes < 0: SQLITE_MISUSE, xDel NOT invoked, caller free() is ASan-clean. */
    void *neg_buf = bs_test_dup_bytes("abcd", 4);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 1, neg_buf, -1, free), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_MISUSE);
    free(neg_buf);

    void *neg_buf_null_stmt = bs_test_dup_bytes("efgh", 4);
    CHECK_EQ_INT(sqlite3_bind_blob(NULL, 1, neg_buf_null_stmt, -1, free), SQLITE_MISUSE);
    free(neg_buf_null_stmt);

    /* bind_blob with NULL zData and nBytes < 0 still binds NULL without invoking xDel. */
    g_del_count = 0;
    CHECK_EQ_INT(sqlite3_bind_blob(st, 1, NULL, -1, test_xdel), SQLITE_OK);
    CHECK_EQ_INT(g_del_count, 0);

    /* 2. Deferred lifecycle across bind -> step -> reset -> step -> rebind (every bind_* type). */
    g_reent_db = db;
    g_reent_dtor_calls = 0;
    g_reent_errcode = -1;

    char *t1 = (char *)bs_test_dup_bytes("hello", 6);
    char *t2 = (char *)bs_test_dup_bytes("text64", 7);
    unsigned char *b1 = (unsigned char *)bs_test_dup_bytes("\x01\x02\x03", 3);
    unsigned char *b2 = (unsigned char *)bs_test_dup_bytes("\x04\x05", 2);

    CHECK_EQ_INT(sqlite3_bind_text(st, 1, t1, 5, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text64(st, 2, t2, 6, reent_dtor_free, SQLITE_UTF8), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 3, b1, 3, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob64(st, 4, b2, 2, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 0);

    /* First step + reset must NOT invoke any custom destructor. */
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 0), "hello") == 0);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 1), "text64") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 2), 3);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 3), 2);
    CHECK_EQ_INT(g_reent_dtor_calls, 0);

    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 0);

    /* Re-stepping after reset keeps all bindings alive. */
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(st, 0), "hello") == 0);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 0);

    /* Failed negative-length bind_blob on slot 3 must leave b1 alive AND not free neg2. */
    void *neg2 = bs_test_dup_bytes("nope", 4);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 3, neg2, -1, reent_dtor_free), SQLITE_MISUSE);
    CHECK_EQ_INT(g_reent_dtor_calls, 0);
    free(neg2);

    /* Failed SQLITE_RANGE and SQLITE_TOOBIG call xDel for rejected ptr only, leaving slots alive. */
    void *bad_range = bs_test_dup_bytes("rng", 3);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 99, bad_range, 3, reent_dtor_free), SQLITE_RANGE);
    CHECK_EQ_INT(g_reent_dtor_calls, 1);
    CHECK_EQ_INT(g_reent_errcode, SQLITE_RANGE);

    void *bad_big = bs_test_dup_bytes("big", 3);
    CHECK_EQ_INT(sqlite3_bind_blob64(st, 3, bad_big, UINT64_MAX, reent_dtor_free), SQLITE_TOOBIG);
    CHECK_EQ_INT(g_reent_dtor_calls, 2);
    CHECK_EQ_INT(g_reent_errcode, SQLITE_TOOBIG);

    /* Rebind slot 1 with bind_null -> frees t1 (mutex unlocked!). */
    CHECK_EQ_INT(sqlite3_bind_null(st, 1), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 3);
    CHECK_EQ_INT(g_reent_errcode, SQLITE_OK);

    /* Rebind slot 2 with bind_int -> frees t2. */
    CHECK_EQ_INT(sqlite3_bind_int(st, 2, 7), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 4);

    /* Rebind slot 3 with bind_double -> frees b1. */
    CHECK_EQ_INT(sqlite3_bind_double(st, 3, 1.5), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 5);

    /* Rebind slot 4 with bind_zeroblob64 -> frees b2. */
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(st, 4, 8), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 6);

    /* Rebind chain: text -> text -> text16 -> empty non-NULL blob -> clear_bindings. */
    char *r1 = (char *)bs_test_dup_bytes("one", 4);
    char *r2 = (char *)bs_test_dup_bytes("two", 4);
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, r1, 3, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 6);
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, r2, 3, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 7); /* r1 freed, r2 still alive */

    uint16_t *u16 = (uint16_t *)bs_test_dup_bytes((const uint16_t[]){'A', 'B', 0}, 6);
    CHECK_EQ_INT(sqlite3_bind_text16(st, 1, u16, 4, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 9); /* r2 freed + u16 transcoded and freed */

    /* Zero-length non-NULL blob with custom destructor is deferred until clear_bindings. */
    void *z0 = bs_test_dup_bytes("", 0);
    char *c2 = (char *)bs_test_dup_bytes("clearme", 8);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 1, z0, 0, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 4, c2, 7, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 9);

    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 11); /* z0 + c2 freed outside lock */
    CHECK_EQ_INT(g_reent_errcode, SQLITE_OK);

    /* Second clear_bindings is a no-op (no double-free). */
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 11);

    /* Finalize frees all remaining deferred destructors (outside lock). */
    char *f1 = (char *)bs_test_dup_bytes("fin1", 5);
    unsigned char *f2 = (unsigned char *)bs_test_dup_bytes("\xAA\xBB", 2);
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, f1, 4, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 4, f2, 2, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 11);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 13);
    CHECK_EQ_INT(g_reent_errcode, SQLITE_OK);

    /* 3. NOMUTEX fast-path bind_int64 must still fire deferred destructor on slot rebind. */
    sqlite3 *ndb = NULL;
    sqlite3_stmt *nst = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &ndb,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
    errno = EBUSY;
    CHECK_EQ_INT(sqlite3_system_errno(ndb), 0);
    errno = 0;
    CHECK_EQ_INT(sqlite3_prepare_v2(ndb, "SELECT ?1, ?2", -1, &nst, NULL), SQLITE_OK);
    g_reent_db = ndb;
    g_reent_dtor_calls = 0;
    char *nf1 = (char *)bs_test_dup_bytes("fast", 5);
    CHECK_EQ_INT(sqlite3_bind_text(nst, 1, nf1, 4, reent_dtor_free), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 0);
    CHECK_EQ_INT(sqlite3_bind_int64(nst, 1, 99), SQLITE_OK);
    CHECK_EQ_INT(g_reent_dtor_calls, 1);

    /* Zombie close_v2 + finalize still runs deferred destructors without leaking. */
    char *zf = (char *)bs_test_dup_bytes("zombie", 7);
    CHECK_EQ_INT(sqlite3_bind_text(nst, 2, zf, 6, free), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close_v2(ndb), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(nst), SQLITE_OK);

    g_reent_db = NULL;
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_batch_drain_mode(int mutex_flag) {
    sqlite3 *db = NULL;
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mutex_flag;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, flags, NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE bt(id INTEGER PRIMARY KEY, k INTEGER, s TEXT, b BLOB, r REAL);"
        "CREATE TABLE rng(id INTEGER PRIMARY KEY, v INTEGER);",
        NULL, NULL, NULL), SQLITE_OK);

    char *big_txt = (char *)malloc(40000);
    unsigned char *big_blob = (unsigned char *)malloc(40000);
    CHECK(big_txt != NULL && big_blob != NULL);
    memset(big_txt, 'Z', 39999);
    big_txt[0] = 'A';
    big_txt[39998] = 'Q';
    big_txt[39999] = '\0';
    memset(big_blob, 0x5Au, 40000);
    big_blob[0] = 0x00u;
    big_blob[39999] = 0xFFu;

    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO bt VALUES(?1, ?2, ?3, ?4, ?5)", -1, &ins, NULL), SQLITE_OK);
    for (int i = 1; i <= 260; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 2, i), SQLITE_OK);
        if (i == 1) {
            /* Row 1 (unbatched reference) matches row 10 (batched) for float/text conversion parity. */
            double third = 1.0 / 3.0;
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "  -0e", 5, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, "123.5abc", 8, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, third), SQLITE_OK);
        } else if (i == 3) {
            /* Oversized text right on batch start (row 0 of first drain). */
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, big_txt, 39999, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, "", 0, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, -0.0), SQLITE_OK);
        } else if (i == 4) {
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "", 0, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, "", 0, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, -0.0), SQLITE_OK);
        } else if (i == 5) {
            const char nul_str[5] = {'a', '\0', 'b', '\0', 'c'};
            const unsigned char nul_blob[4] = {0x00u, 0x11u, 0x00u, 0x22u};
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, nul_str, 5, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, nul_blob, 4, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, 1e308), SQLITE_OK);
        } else if (i == 6) {
            CHECK_EQ_INT(sqlite3_bind_null(ins, 3), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_null(ins, 4), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_null(ins, 5), SQLITE_OK);
        } else if (i == 10) {
            double third = 1.0 / 3.0;
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "  -0e", 5, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, "123.5abc", 8, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, third), SQLITE_OK);
        } else if (i == 11) {
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "  -9223372036854775808tail", -1, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_text(ins, 4, "99999999999999999999999", -1, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, 1e30), SQLITE_OK);
        } else if (i == 12) {
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "42", 2, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_text(ins, 4, "3.14", 4, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, -1e30), SQLITE_OK);
        } else if (i == 70) {
            /* Oversized blob mid-batch. */
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "mid", 3, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, big_blob, 40000, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, 2.5), SQLITE_OK);
        } else {
            char tmp[32];
            int n = snprintf(tmp, sizeof(tmp), "row_%04d", i);
            CHECK_EQ_INT(sqlite3_bind_text(ins, 3, tmp, n, SQLITE_TRANSIENT), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_blob(ins, 4, tmp, n, SQLITE_TRANSIENT), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(ins, 5, (double)i * 0.5), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);

    /* INT64_MIN / INT64_MAX in k on a dedicated table. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE i64t(ord INTEGER, v INTEGER);"
        "INSERT INTO i64t VALUES(1, 0),(2, 1),(3, -9223372036854775808),(4, 9223372036854775807),(5, -1);",
        NULL, NULL, NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO rng VALUES(?1, ?2)", -1, &ins, NULL), SQLITE_OK);
    for (int i = 1; i <= 500; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 2, (sqlite3_int64)i * 7 - 13), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);

    /* 1. Multi-row ORDER BY spanning multiple batches + all types/conversions/oversized. */
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT k, s, b, r FROM bt ORDER BY k", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_data_count(st), 0);
    CHECK_EQ_INT(sqlite3_stmt_busy(st), 0);
    CHECK(strcmp(sqlite3_column_name(st, 0), "k") == 0);
    CHECK(strcmp(sqlite3_column_name(st, 1), "s") == 0);
    char ref_third[64] = {0};
    double ref_neg0 = 0.0;
    double ref_d123 = 0.0;
    int seen = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        seen++;
        CHECK_EQ_INT(sqlite3_data_count(st), 4);
        CHECK_EQ_INT(sqlite3_stmt_busy(st), 1);
        CHECK_EQ_I64(sqlite3_column_int64(st, 0), seen);
        CHECK_EQ_INT(sqlite3_column_int(st, 0), seen);
        CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_INTEGER);
        if (seen == 1) {
            const unsigned char *rt = sqlite3_column_text(st, 3);
            CHECK(rt != NULL);
            snprintf(ref_third, sizeof(ref_third), "%s", (const char *)rt);
            ref_neg0 = sqlite3_column_double(st, 1);
            ref_d123 = sqlite3_column_double(st, 2);
        } else if (seen == 3) {
            CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 39999);
            const unsigned char *t = sqlite3_column_text(st, 1);
            CHECK(t != NULL && memcmp(t, big_txt, 40000) == 0);
            CHECK(sqlite3_column_blob(st, 2) == NULL);
            CHECK_EQ_INT(sqlite3_column_bytes(st, 2), 0);
        } else if (seen == 4) {
            const unsigned char *t = sqlite3_column_text(st, 1);
            CHECK(t != NULL && t[0] == '\0');
            CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 0);
            CHECK(sqlite3_column_blob(st, 1) == NULL);
            CHECK(sqlite3_column_blob(st, 2) == NULL);
            CHECK_EQ_INT(sqlite3_column_bytes(st, 2), 0);
            double rv = sqlite3_column_double(st, 3);
            uint64_t rbits = 0;
            memcpy(&rbits, &rv, sizeof(rbits));
            CHECK(rbits == 0x8000000000000000ULL);
            const unsigned char *rt = sqlite3_column_text(st, 3);
            CHECK(rt != NULL && strcmp((const char *)rt, "0.0") == 0);
        } else if (seen == 5) {
            CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 5);
            const unsigned char *t = sqlite3_column_text(st, 1);
            CHECK(t != NULL && t[0] == 'a' && t[1] == '\0' && t[2] == 'b' && t[3] == '\0' && t[4] == 'c' && t[5] == '\0');
            CHECK_EQ_INT(sqlite3_column_bytes(st, 2), 4);
            const unsigned char *bl = (const unsigned char *)sqlite3_column_blob(st, 2);
            CHECK(bl != NULL && bl[0] == 0x00u && bl[1] == 0x11u && bl[2] == 0x00u && bl[3] == 0x22u);
            CHECK(sqlite3_column_double(st, 3) == 1e308);
            sqlite3_value *v = sqlite3_column_value(st, 1);
            CHECK(v != NULL);
            CHECK_EQ_INT(sqlite3_value_type(v), SQLITE_TEXT);
            CHECK_EQ_INT(sqlite3_value_bytes(v), 5);
            CHECK_EQ_INT(sqlite3_value_bytes16(v), 10);
        } else if (seen == 6) {
            CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_NULL);
            CHECK(sqlite3_column_text(st, 1) == NULL);
            CHECK(sqlite3_column_blob(st, 1) == NULL);
            CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 0);
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), 0);
            CHECK(sqlite3_column_double(st, 1) == 0.0);
        } else if (seen == 10) {
            const unsigned char *rt = sqlite3_column_text(st, 3);
            CHECK(rt != NULL && strcmp((const char *)rt, ref_third) == 0);
            double dneg0 = sqlite3_column_double(st, 1);
            uint64_t b1 = 0, b2 = 0;
            memcpy(&b1, &ref_neg0, sizeof(b1));
            memcpy(&b2, &dneg0, sizeof(b2));
            CHECK(b1 == b2);
            CHECK(sqlite3_column_double(st, 2) == ref_d123);
            const unsigned char *kt = sqlite3_column_text(st, 0);
            CHECK(kt != NULL && strcmp((const char *)kt, "10") == 0);
            CHECK_EQ_INT(sqlite3_column_bytes(st, 0), 2);
            const void *kb = sqlite3_column_blob(st, 0);
            CHECK(kb != NULL && memcmp(kb, "10", 2) == 0);
            CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_INTEGER);
        } else if (seen == 11) {
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), INT64_MIN);
            CHECK_EQ_I64(sqlite3_column_int64(st, 2), INT64_MAX);
            CHECK_EQ_I64(sqlite3_column_int64(st, 3), INT64_MAX);
        } else if (seen == 12) {
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), 42);
            CHECK_EQ_I64(sqlite3_column_int64(st, 3), INT64_MIN);
            sqlite3_value *vi = sqlite3_column_value(st, 1);
            sqlite3_value *vf = sqlite3_column_value(st, 2);
            CHECK_EQ_INT(sqlite3_value_numeric_type(vi), SQLITE_INTEGER);
            CHECK_EQ_INT(sqlite3_value_numeric_type(vf), SQLITE_FLOAT);
            CHECK_EQ_INT(sqlite3_value_int(vi), 42);
        } else if (seen == 70) {
            CHECK_EQ_INT(sqlite3_column_bytes(st, 2), 40000);
            const void *bl = sqlite3_column_blob(st, 2);
            CHECK(bl != NULL && memcmp(bl, big_blob, 40000) == 0);
        } else {
            char exp[32];
            int n = snprintf(exp, sizeof(exp), "row_%04d", seen);
            CHECK_EQ_INT(sqlite3_column_bytes(st, 1), n);
            const unsigned char *t = sqlite3_column_text(st, 1);
            CHECK(t != NULL && memcmp(t, exp, (size_t)n + 1) == 0);
        }
    }
    CHECK_EQ_INT(seen, 260);
    CHECK_EQ_INT(sqlite3_data_count(st), 0);
    CHECK_EQ_INT(sqlite3_stmt_busy(st), 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 2. INT64_MIN / INT64_MAX through batch. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ord, v FROM i64t ORDER BY ord", -1, &st, NULL), SQLITE_OK);
    const sqlite3_int64 exp_i64[5] = {0, 1, INT64_MIN, INT64_MAX, -1};
    for (int i = 0; i < 5; i++) {
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(st, 1), exp_i64[i]);
    }
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 3. LIMIT boundary counts: 0, 1, 2, 63, 64, 65, 127, 128, 129. */
    const int limits[9] = {0, 1, 2, 63, 64, 65, 127, 128, 129};
    for (int li = 0; li < 9; li++) {
        char q[128];
        snprintf(q, sizeof(q), "SELECT k, s FROM bt ORDER BY k LIMIT %d", limits[li]);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, q, -1, &st, NULL), SQLITE_OK);
        int cnt = 0;
        while (sqlite3_step(st) == SQLITE_ROW) {
            cnt++;
            CHECK_EQ_I64(sqlite3_column_int64(st, 0), cnt);
        }
        CHECK_EQ_INT(cnt, limits[li]);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    }

    /* 4. ORDER BY text (matches 09_order_text_50k shape). */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT s, k FROM bt WHERE k BETWEEN 20 AND 220 ORDER BY s", -1, &st, NULL), SQLITE_OK);
    int tcnt = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        tcnt++;
        CHECK(sqlite3_column_text(st, 0) != NULL);
    }
    CHECK_EQ_INT(tcnt, 201);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 5. Lifecycle: busy & write conflict mid-batch even after batch reached EOF, reset & re-bind, finalize mid-batch. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT k, s FROM bt WHERE k BETWEEN 20 AND ?1 ORDER BY k", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 30), SQLITE_OK);
    for (int i = 20; i <= 23; i++) {
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(st, 0), i);
    }
    /* Rows 22..30 were all drained into the batch (cursor at EOF), yet stmt must stay busy. */
    CHECK_EQ_INT(sqlite3_stmt_busy(st), 1);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE blocked_ddl(x INT)", NULL, NULL, NULL), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_busy(st), 0);
    CHECK_EQ_INT(sqlite3_data_count(st), 0);
    /* Transaction and DDL succeed once reset. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN; CREATE TABLE blocked_ddl(x INT); DROP TABLE blocked_ddl; COMMIT;", NULL, NULL, NULL), SQLITE_OK);
    /* Re-bind and re-execute into a buffered batch. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 28), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_I64(sqlite3_column_int64(st, 0), 20);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_I64(sqlite3_column_int64(st, 0), 22);
    /* Interrupt mid-batch must return SQLITE_INTERRUPT immediately. */
    sqlite3_interrupt(db);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_INTERRUPT);
    CHECK_EQ_INT(sqlite3_stmt_busy(st), 0);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Finalize mid-batch (frees lazy batch + byte buffers cleanly). */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 30), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 6. Rowid range scans (0, 1, 2, 64, 65, 100, 500 rows) + metadata. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, v FROM rng WHERE id BETWEEN ?1 AND ?2", -1, &st, NULL), SQLITE_OK);
    CHECK(strcmp(sqlite3_column_name(st, 0), "id") == 0);
    CHECK(strcmp(sqlite3_column_name(st, 1), "v") == 0);
    CHECK(sqlite3_column_decltype(st, 0) != NULL);
    const int rlens[7] = {0, 1, 2, 64, 65, 100, 500};
    for (int ri = 0; ri < 7; ri++) {
        int lo = 1;
        int hi = rlens[ri];
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, lo), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(st, 2, hi), SQLITE_OK);
        int cnt = 0;
        while (sqlite3_step(st) == SQLITE_ROW) {
            cnt++;
            CHECK_EQ_I64(sqlite3_column_int64(st, 0), cnt);
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), (sqlite3_int64)cnt * 7 - 13);
        }
        CHECK_EQ_INT(cnt, rlens[ri]);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 7. GROUP BY (.Stored cursor) > 200 rows. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id % 220 AS g, count(*) FROM rng GROUP BY g ORDER BY g", -1, &st, NULL), SQLITE_OK);
    int gcnt = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        CHECK_EQ_I64(sqlite3_column_int64(st, 0), gcnt);
        gcnt++;
    }
    CHECK_EQ_INT(gcnt, 220);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 8. Mid-batch bind/clear_bindings return SQLITE_MISUSE; close returns BUSY; close_v2 succeeds. */
    {
        sqlite3_stmt *bst = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT k, s FROM bt WHERE k <= ?1 ORDER BY k", -1, &bst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 20), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(bst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_bind_int64(bst, 1, 10), SQLITE_MISUSE);
        CHECK_EQ_INT(sqlite3_clear_bindings(bst), SQLITE_MISUSE);
        CHECK_EQ_INT(sqlite3_close(db), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_finalize(bst), SQLITE_OK);
    }

    /* 9. NaN / Inf values through batched ORDER BY. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE spf(ord INTEGER, r REAL);"
        "INSERT INTO spf VALUES(1, 1.0),(2, 2.0),(3, 1e999),(4, -1e999),(5, 1e999 - 1e999),(6, 0.0);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ord, r FROM spf ORDER BY ord", -1, &st, NULL), SQLITE_OK);
    for (int i = 1; i <= 6; i++) {
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        if (i == 3) {
            CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_FLOAT);
            CHECK(sqlite3_column_double(st, 1) > 1e308);
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), INT64_MAX);
        } else if (i == 4) {
            CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_FLOAT);
            CHECK(sqlite3_column_double(st, 1) < -1e308);
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), INT64_MIN);
        } else if (i == 5) {
            CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_NULL);
            CHECK_EQ_I64(sqlite3_column_int64(st, 1), 0);
            CHECK(sqlite3_column_double(st, 1) == 0.0);
        }
    }
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 10. FastRange interleaved UPDATE/DELETE/INSERT on same connection (both exec & prepared stmt),
     * paused mid-batch (rows 3..130 and rows 131..260), preserving current row columns before next step. */
    for (int via_prep = 0; via_prep <= 1; via_prep++) {
        CHECK_EQ_INT(sqlite3_exec(db, "DROP TABLE IF EXISTS rdml; CREATE TABLE rdml(id INTEGER PRIMARY KEY, v INTEGER); BEGIN;", NULL, NULL, NULL), SQLITE_OK);
        sqlite3_stmt *ri = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO rdml VALUES(?1, ?2)", -1, &ri, NULL), SQLITE_OK);
        for (int i = 1; i <= 300; i++) {
            if (i == 12 || i == 145) continue;
            CHECK_EQ_INT(sqlite3_bind_int64(ri, 1, i), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_int64(ri, 2, (sqlite3_int64)i * 10), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(ri), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_reset(ri), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_finalize(ri), SQLITE_OK);

        sqlite3_stmt *rs = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, v FROM rdml WHERE id BETWEEN 1 AND 300", -1, &rs, NULL), SQLITE_OK);
        /* Step to id = 10 (inside first FastRange batch). */
        for (int i = 1; i <= 10; i++) {
            CHECK_EQ_INT(sqlite3_step(rs), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(rs, 0), i);
            CHECK_EQ_I64(sqlite3_column_int64(rs, 1), (sqlite3_int64)i * 10);
        }
        if (!via_prep) {
            CHECK_EQ_INT(sqlite3_exec(db,
                "INSERT INTO rdml VALUES(12, 1200);"
                "DELETE FROM rdml WHERE id = 15;"
                "UPDATE rdml SET v = 20000 WHERE id = 20;",
                NULL, NULL, NULL), SQLITE_OK);
        } else {
            sqlite3_stmt *m = NULL;
            CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO rdml VALUES(12, 1200)", -1, &m, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(m), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_finalize(m), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(db, "DELETE FROM rdml WHERE id = 15", -1, &m, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(m), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_finalize(m), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(db, "UPDATE rdml SET v = 20000 WHERE id = 20", -1, &m, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(m), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_finalize(m), SQLITE_OK);
        }
        /* Current row (id = 10) columns must stay intact before next step. */
        CHECK_EQ_I64(sqlite3_column_int64(rs, 0), 10);
        CHECK_EQ_I64(sqlite3_column_int64(rs, 1), 100);
        int saw12 = 0, saw15 = 0, saw20 = 0, saw145 = 0, saw150 = 0;
        sqlite3_int64 last_k = 10;
        int mutated_hi = 0;
        while (sqlite3_step(rs) == SQLITE_ROW) {
            sqlite3_int64 k = sqlite3_column_int64(rs, 0);
            sqlite3_int64 v = sqlite3_column_int64(rs, 1);
            CHECK(k > last_k);
            if (k == 12) { CHECK_EQ_I64(v, 1200); saw12 = 1; }
            else if (k == 15) { saw15 = 1; }
            else if (k == 20) { CHECK_EQ_I64(v, 20000); saw20 = 1; }
            else if (k == 145) { CHECK_EQ_I64(v, 14500); saw145 = 1; }
            else if (k == 150) { saw150 = 1; }
            else if (k == 160) { CHECK_EQ_I64(v, 160000); }
            else { CHECK_EQ_I64(v, k * 10); }
            if (k == 140 && !mutated_hi) {
                /* Also mutate inside a second (>128) batch. */
                mutated_hi = 1;
                CHECK_EQ_INT(sqlite3_exec(db,
                    "INSERT INTO rdml VALUES(145, 14500);"
                    "DELETE FROM rdml WHERE id = 150;"
                    "UPDATE rdml SET v = 160000 WHERE id = 160;",
                    NULL, NULL, NULL), SQLITE_OK);
                CHECK_EQ_I64(sqlite3_column_int64(rs, 0), 140);
                CHECK_EQ_I64(sqlite3_column_int64(rs, 1), 1400);
            }
            last_k = k;
        }
        CHECK(saw12 && !saw15 && saw20 && saw145 && !saw150 && last_k == 300);
        CHECK_EQ_INT(sqlite3_finalize(rs), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    }

    /* 11. Interleaved prepared COMMIT while FastRange reader is mid-batch. */
    {
        CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        sqlite3_stmt *rs = NULL;
        sqlite3_stmt *cm = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, v FROM rng WHERE id BETWEEN 1 AND 200", -1, &rs, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "COMMIT", -1, &cm, NULL), SQLITE_OK);
        for (int i = 1; i <= 5; i++) {
            CHECK_EQ_INT(sqlite3_step(rs), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(rs, 0), i);
        }
        CHECK_EQ_INT(sqlite3_step(cm), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_finalize(cm), SQLITE_OK);
        int cnt = 5;
        while (sqlite3_step(rs) == SQLITE_ROW) {
            cnt++;
            CHECK_EQ_I64(sqlite3_column_int64(rs, 0), cnt);
        }
        CHECK_EQ_INT(cnt, 200);
        CHECK_EQ_INT(sqlite3_finalize(rs), SQLITE_OK);
    }

    /* 12. WAL file DB: batched scan + interleaved DML + close_v2 while paused mid-batch. */
    {
        char wpath[544];
        make_temp_db(wpath, sizeof(wpath));
        sqlite3 *wdb = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(wpath, &wdb, flags | SQLITE_OPEN_NOFOLLOW, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(wdb, "PRAGMA page_size=4096; PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE wt(id INTEGER PRIMARY KEY, v INTEGER);", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(wdb, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        sqlite3_stmt *wi = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "INSERT INTO wt VALUES(?1, ?2)", -1, &wi, NULL), SQLITE_OK);
        for (int i = 1; i <= 250; i++) {
            CHECK_EQ_INT(sqlite3_bind_int64(wi, 1, i), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_int64(wi, 2, (sqlite3_int64)i * 3), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(wi), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_reset(wi), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_finalize(wi), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(wdb, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(wdb, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        /* Warm B-tree leaves into pool so FastRange takes the pooled rb_vals batch path. */
        sqlite3_stmt *wpk = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "SELECT v FROM wt WHERE id = ?1", -1, &wpk, NULL), SQLITE_OK);
        for (int pid = 1; pid <= 250; pid += 50) {
            CHECK_EQ_INT(sqlite3_bind_int64(wpk, 1, pid), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(wpk), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_reset(wpk), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_finalize(wpk), SQLITE_OK);
        sqlite3_stmt *ws = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "SELECT id, v FROM wt WHERE id BETWEEN 1 AND 250", -1, &ws, NULL), SQLITE_OK);
        for (int i = 1; i <= 6; i++) {
            CHECK_EQ_INT(sqlite3_step(ws), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(ws, 0), i);
        }
        CHECK_EQ_INT(sqlite3_exec(wdb, "DELETE FROM wt WHERE id = 18; UPDATE wt SET v = 77777 WHERE id = 25;", NULL, NULL, NULL), SQLITE_OK);
        /* Current row (id = 6) must still be readable before next step. */
        CHECK_EQ_I64(sqlite3_column_int64(ws, 0), 6);
        CHECK_EQ_I64(sqlite3_column_int64(ws, 1), 18);
        /* Also test prepared DELETE/UPDATE inside a second (>128) batch. */
        int saw18 = 0, saw25 = 0, saw150 = 0, saw155 = 0, wcnt = 6, did_prep = 0;
        while (sqlite3_step(ws) == SQLITE_ROW) {
            sqlite3_int64 k = sqlite3_column_int64(ws, 0);
            sqlite3_int64 v = sqlite3_column_int64(ws, 1);
            if (k == 18) saw18 = 1;
            else if (k == 25) { CHECK_EQ_I64(v, 77777); saw25 = 1; }
            else if (k == 150) saw150 = 1;
            else if (k == 155) { CHECK_EQ_I64(v, 88888); saw155 = 1; }
            else CHECK_EQ_I64(v, k * 3);
            if (k == 140 && !did_prep) {
                did_prep = 1;
                sqlite3_stmt *wm = NULL;
                CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "DELETE FROM wt WHERE id = 150", -1, &wm, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(wm), SQLITE_DONE);
                CHECK_EQ_INT(sqlite3_finalize(wm), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_prepare_v2(wdb, "UPDATE wt SET v = 88888 WHERE id = 155", -1, &wm, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(wm), SQLITE_DONE);
                CHECK_EQ_INT(sqlite3_finalize(wm), SQLITE_OK);
            }
            wcnt++;
        }
        CHECK(!saw18 && saw25 && !saw150 && saw155 && wcnt == 248);
        CHECK_EQ_INT(sqlite3_reset(ws), SQLITE_OK);
        /* Pause mid-batch and call close_v2. */
        CHECK_EQ_INT(sqlite3_step(ws), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(ws), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(ws), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_close_v2(wdb), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(ws), SQLITE_OK);
        cleanup_temp_db();
    }

    /* 13. Materialized batch (.Flat and .Stored) schema revalidation on write-epoch changes. */
    {
        /* 13a. Implicit rollback (INSERT OR ROLLBACK and RAISE(ROLLBACK)) invalidates buffered
         * .Stored (GROUP BY) and .Flat (ORDER BY, with and without LIMIT) batches with SQLITE_BUSY. */
        for (int variant = 0; variant < 6; variant++) {
            int clear_after = variant % 2;
            int kind = variant / 2; /* 0=Stored 6, 1=Flat 6, 2=Flat LIMIT 6 of 10 */
            int use_trig = (kind == 1 && clear_after == 1);
            sqlite3 *db2 = NULL;
            sqlite3_stmt *s = NULL;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db2, flags, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_exec(db2,
                "CREATE TABLE g(k INTEGER PRIMARY KEY); INSERT INTO g VALUES(1);"
                "CREATE TRIGGER tr_g BEFORE INSERT ON g WHEN NEW.k < 0 BEGIN SELECT RAISE(ROLLBACK, 'rb'); END;",
                NULL, NULL, NULL), SQLITE_OK);
            if (kind == 2) {
                CHECK_EQ_INT(sqlite3_exec(db2,
                    "BEGIN; CREATE TABLE sc(id INTEGER PRIMARY KEY, k INT, v INT);"
                    "INSERT INTO sc VALUES(1,1,10),(2,2,20),(3,3,30),(4,4,40),(5,5,50),"
                    "(6,6,60),(7,7,70),(8,8,80),(9,9,90),(10,10,100);",
                    NULL, NULL, NULL), SQLITE_OK);
            } else {
                CHECK_EQ_INT(sqlite3_exec(db2,
                    "BEGIN; CREATE TABLE sc(id INTEGER PRIMARY KEY, k INT, v INT);"
                    "INSERT INTO sc VALUES(1,1,10),(2,2,20),(3,3,30),(4,4,40),(5,5,50),(6,6,60);",
                    NULL, NULL, NULL), SQLITE_OK);
            }
            const char *sql = (kind == 0)
                ? "SELECT id % 20, count(*) FROM sc GROUP BY id % 20 ORDER BY id % 20"
                : (kind == 1)
                    ? "SELECT k, v FROM sc ORDER BY k"
                    : "SELECT k, v FROM sc ORDER BY k LIMIT 6";
            CHECK_EQ_INT(sqlite3_prepare_v2(db2, sql, -1, &s, NULL), SQLITE_OK);
            for (int r = 1; r <= 3; r++) {
                CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(s, 0), r);
            }
            if (use_trig) {
                sqlite3_stmt *wi = NULL;
                CHECK_EQ_INT(sqlite3_prepare_v2(db2, "INSERT INTO g VALUES(-1)", -1, &wi, NULL), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_step(wi), SQLITE_CONSTRAINT);
                CHECK_EQ_INT(sqlite3_finalize(wi), SQLITE_CONSTRAINT);
            } else {
                CHECK_EQ_INT(sqlite3_exec(db2, "INSERT OR ROLLBACK INTO g VALUES(1)", NULL, NULL, NULL), SQLITE_CONSTRAINT);
            }
            if (clear_after) {
                CHECK_EQ_INT(sqlite3_exec(db2, "", NULL, NULL, NULL), SQLITE_OK);
            }
            CHECK_EQ_INT(sqlite3_step(s), SQLITE_BUSY);
            CHECK_EQ_INT(sqlite3_errcode(db2), SQLITE_BUSY);
            CHECK_EQ_INT(sqlite3_get_autocommit(db2), 1);
            CHECK_EQ_INT(sqlite3_stmt_busy(s), 0);
            CHECK_EQ_INT(sqlite3_data_count(s), 0);
            CHECK_EQ_INT(sqlite3_step(s), SQLITE_BUSY);
            CHECK_EQ_INT(sqlite3_reset(s), SQLITE_BUSY);
            CHECK_EQ_INT(sqlite3_step(s), SQLITE_ERROR);
            CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_ERROR);
            /* Connection must not be falsely poisoned after stale-catalog invalidation. */
            sqlite3_stmt *chk = NULL;
            CHECK_EQ_INT(sqlite3_prepare_v2(db2, "SELECT count(*) FROM g", -1, &chk, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(chk), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(chk, 0), 1);
            CHECK_EQ_INT(sqlite3_finalize(chk), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_close(db2), SQLITE_OK);
        }

        /* 13b. End-of-rows parity on implicit rollback right before SQLITE_DONE:
         * non-LIMIT .Flat already set .End on row 6 -> SQLITE_DONE;
         * LIMIT .Flat and .Stored stay active until EOF step -> SQLITE_BUSY. */
        for (int kind = 0; kind < 3; kind++) {
            sqlite3 *db2 = NULL;
            sqlite3_stmt *s = NULL;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db2, flags, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_exec(db2,
                "CREATE TABLE g(k INTEGER PRIMARY KEY); INSERT INTO g VALUES(1);"
                "BEGIN; CREATE TABLE sc(id INTEGER PRIMARY KEY, k INT, v INT);"
                "INSERT INTO sc VALUES(1,1,10),(2,2,20),(3,3,30),(4,4,40),(5,5,50),(6,6,60);",
                NULL, NULL, NULL), SQLITE_OK);
            if (kind == 2) {
                CHECK_EQ_INT(sqlite3_exec(db2,
                    "INSERT INTO sc VALUES(7,7,70),(8,8,80);", NULL, NULL, NULL), SQLITE_OK);
            }
            const char *sql = (kind == 0)
                ? "SELECT k, v FROM sc ORDER BY k"
                : (kind == 1)
                    ? "SELECT id % 20, count(*) FROM sc GROUP BY id % 20 ORDER BY id % 20"
                    : "SELECT k, v FROM sc ORDER BY k LIMIT 6";
            CHECK_EQ_INT(sqlite3_prepare_v2(db2, sql, -1, &s, NULL), SQLITE_OK);
            for (int r = 1; r <= 6; r++) {
                CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(s, 0), r);
            }
            CHECK_EQ_INT(sqlite3_exec(db2, "INSERT OR ROLLBACK INTO g VALUES(1)", NULL, NULL, NULL), SQLITE_CONSTRAINT);
            if (kind == 0) {
                CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
                CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
            } else {
                CHECK_EQ_INT(sqlite3_step(s), SQLITE_BUSY);
                CHECK_EQ_INT(sqlite3_reset(s), SQLITE_BUSY);
                CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
            }
            CHECK_EQ_INT(sqlite3_close(db2), SQLITE_OK);
        }

        /* 13c. Ordinary DML (INSERT/UPDATE/DELETE) mid-batch preserves materialized snapshots. */
        {
            sqlite3 *db2 = NULL;
            sqlite3_stmt *sf = NULL;
            sqlite3_stmt *ss = NULL;
            CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db2, flags, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_exec(db2,
                "CREATE TABLE m(id INTEGER PRIMARY KEY, k INT, v INT);"
                "INSERT INTO m VALUES(1,1,10),(2,2,20),(3,3,30),(4,4,40),(5,5,50),(6,6,60),(7,7,70),(8,8,80);",
                NULL, NULL, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(db2, "SELECT k, v FROM m ORDER BY k", -1, &sf, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_prepare_v2(db2, "SELECT id % 20, sum(v) FROM m GROUP BY id % 20 ORDER BY id % 20", -1, &ss, NULL), SQLITE_OK);
            for (int r = 1; r <= 3; r++) {
                CHECK_EQ_INT(sqlite3_step(sf), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(sf, 1), (sqlite3_int64)r * 10);
                CHECK_EQ_INT(sqlite3_step(ss), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(ss, 1), (sqlite3_int64)r * 10);
            }
            CHECK_EQ_INT(sqlite3_exec(db2,
                "INSERT INTO m VALUES(9,9,90); UPDATE m SET v = 999 WHERE id = 5; DELETE FROM m WHERE id = 6;",
                NULL, NULL, NULL), SQLITE_OK);
            for (int r = 4; r <= 8; r++) {
                CHECK_EQ_INT(sqlite3_step(sf), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(sf, 0), r);
                CHECK_EQ_I64(sqlite3_column_int64(sf, 1), (sqlite3_int64)r * 10);
                CHECK_EQ_INT(sqlite3_step(ss), SQLITE_ROW);
                CHECK_EQ_I64(sqlite3_column_int64(ss, 0), r);
                CHECK_EQ_I64(sqlite3_column_int64(ss, 1), (sqlite3_int64)r * 10);
            }
            CHECK_EQ_INT(sqlite3_step(sf), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_step(ss), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_finalize(sf), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_finalize(ss), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_close(db2), SQLITE_OK);
        }
    }

    free(big_txt);
    free(big_blob);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

typedef struct mt_batch_ctx {
    sqlite3_stmt *st;
    sqlite3_mutex *mx;
    pthread_mutex_t mu;
    int done;
} mt_batch_ctx;

static int mt_batch_is_done(mt_batch_ctx *ctx) {
    pthread_mutex_lock(&ctx->mu);
    int d = ctx->done;
    pthread_mutex_unlock(&ctx->mu);
    return d;
}

static void *mt_batch_reader(void *arg) {
    mt_batch_ctx *ctx = (mt_batch_ctx *)arg;
    sqlite3_stmt *st = ctx->st;
    while (!mt_batch_is_done(ctx)) {
        (void)sqlite3_column_int64(st, 0);
        (void)sqlite3_column_int(st, 0);
        (void)sqlite3_column_double(st, 2);
        (void)sqlite3_column_type(st, 1);
        (void)sqlite3_column_text(st, 1);
        (void)sqlite3_column_blob(st, 1);
        (void)sqlite3_column_bytes(st, 1);
        (void)sqlite3_data_count(st);
        (void)sqlite3_stmt_busy(st);
        /* sqlite3_column_value returns an unprotected sqlite3_value; hold db mutex while reading it. */
        sqlite3_mutex_enter(ctx->mx);
        sqlite3_value *v = sqlite3_column_value(st, 0);
        if (v) (void)sqlite3_value_int64(v);
        sqlite3_mutex_leave(ctx->mx);
    }
    return NULL;
}

static void test_batch_fullmutex_mt(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE mt(k INTEGER, s TEXT, r REAL); BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO mt VALUES(?1, ?2, ?3)", -1, &ins, NULL), SQLITE_OK);
    for (int i = 1; i <= 400; i++) {
        char buf[32];
        int n = snprintf(buf, sizeof(buf), "mt_%04d", i);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(ins, 2, buf, n, SQLITE_TRANSIENT), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_double(ins, 3, (double)i * 0.25), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);

    mt_batch_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    pthread_mutex_init(&ctx.mu, NULL);
    ctx.mx = sqlite3_db_mutex(db);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT k, s, r FROM mt ORDER BY k", -1, &ctx.st, NULL), SQLITE_OK);

    pthread_t th[3];
    for (int i = 0; i < 3; i++) {
        CHECK_EQ_INT(pthread_create(&th[i], NULL, mt_batch_reader, &ctx), 0);
    }
    for (int round = 0; round < 30; round++) {
        int seen = 0;
        while (sqlite3_step(ctx.st) == SQLITE_ROW) {
            seen++;
        }
        CHECK_EQ_INT(seen, 400);
        CHECK_EQ_INT(sqlite3_reset(ctx.st), SQLITE_OK);
    }
    pthread_mutex_lock(&ctx.mu);
    ctx.done = 1;
    pthread_mutex_unlock(&ctx.mu);
    for (int i = 0; i < 3; i++) {
        CHECK_EQ_INT(pthread_join(th[i], NULL), 0);
    }
    pthread_mutex_destroy(&ctx.mu);
    CHECK_EQ_INT(sqlite3_finalize(ctx.st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_batch_drain(void) {
    test_batch_drain_mode(SQLITE_OPEN_NOMUTEX);
    test_batch_drain_mode(SQLITE_OPEN_FULLMUTEX);
    test_batch_fullmutex_mt();
}

static int g_bb_dtor_calls = 0;
static void bb_free_dtor(void *p) {
    g_bb_dtor_calls++;
    free(p);
}

static int bb_noop_busy(void *arg, int n) {
    (void)arg; (void)n;
    return 0;
}

typedef struct {
    sqlite3 *db;
    int tid;
    int ok;
} bb_mt_ctx;

static void *bb_mt_worker(void *arg) {
    bb_mt_ctx *c = (bb_mt_ctx *)arg;
    sqlite3_stmt *ins = NULL;
    sqlite3_stmt *sel = NULL;
    if (sqlite3_prepare_v2(c->db, "INSERT INTO mt_bb VALUES(?1, ?2, ?3)", -1, &ins, NULL) != SQLITE_OK) {
        return NULL;
    }
    if (sqlite3_prepare_v2(c->db, "SELECT v FROM mt_bb WHERE id = ?1", -1, &sel, NULL) != SQLITE_OK) {
        sqlite3_finalize(ins);
        return NULL;
    }
    for (int i = 0; i < 150; i++) {
        int id = c->tid * 1000 + i;
        char buf[32];
        int n = snprintf(buf, sizeof(buf), "t%d_%d", c->tid, i);
        sqlite3_mutex *mx = sqlite3_db_mutex(c->db);
        sqlite3_mutex_enter(mx);
        int rc = sqlite3_bind_int64(ins, 1, id);
        if (rc == SQLITE_OK) rc = sqlite3_bind_text(ins, 2, buf, n, SQLITE_TRANSIENT);
        if (rc == SQLITE_OK) rc = sqlite3_bind_int(ins, 3, id * 3);
        if (rc == SQLITE_OK) rc = sqlite3_step(ins);
        if (rc == SQLITE_DONE) rc = sqlite3_reset(ins);
        sqlite3_mutex_leave(mx);
        if (rc != SQLITE_OK) goto fail;

        sqlite3_mutex_enter(mx);
        rc = sqlite3_bind_int64(sel, 1, id);
        int got = -1;
        if (rc == SQLITE_OK && sqlite3_step(sel) == SQLITE_ROW) {
            got = sqlite3_column_int(sel, 0);
            rc = sqlite3_reset(sel);
        } else {
            rc = SQLITE_ERROR;
        }
        sqlite3_mutex_leave(mx);
        if (rc != SQLITE_OK || got != id * 3) goto fail;
    }
    c->ok = 1;
fail:
    sqlite3_finalize(ins);
    sqlite3_finalize(sel);
    return NULL;
}

static void test_bind_batch_mode(int open_flag) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | open_flag, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE bb(id INTEGER PRIMARY KEY, a, b, c, d);"
        "CREATE TABLE bb_k(id INTEGER PRIMARY KEY, k INT, s TEXT);",
        NULL, NULL, NULL), SQLITE_OK);

    /* 1. All buffered types, TRANSIENT overwrite/free, STATIC, nBytes<0, NULL ptr, empty, NaN. */
    sqlite3_stmt *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO bb VALUES(?1, ?2, ?3, ?4, ?5)", -1, &ins, NULL), SQLITE_OK);

    char *tmp_s = (char *)malloc(16);
    CHECK(tmp_s != NULL);
    memcpy(tmp_s, "transient!", 11);
    uint8_t tmp_b[4] = { 0xde, 0xad, 0xbe, 0xef };

    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(ins, 2, -9000000000LL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_double(ins, 3, 3.25), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 4, tmp_s, -1, SQLITE_TRANSIENT), SQLITE_OK);
    memset(tmp_s, 'X', 10);
    free(tmp_s);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, tmp_b, 4, SQLITE_TRANSIENT), SQLITE_OK);
    memset(tmp_b, 0, sizeof(tmp_b));
    /* expanded_sql flushes and shows buffered values before step. */
    char *exp1 = sqlite3_expanded_sql(ins);
    CHECK(exp1 != NULL && strstr(exp1, "'transient!'") != NULL && strstr(exp1, "X'DEADBEEF'") != NULL);
    sqlite3_free(exp1);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    /* bind while unreset DONE returns SQLITE_MISUSE. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 999), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    /* Double reset on deferred reset is a clean SQLITE_OK. */
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 2. Re-bind same idx before step (type switching) + NULL ptrs + empty + NaN. */
    CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 100), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 1, "nope", 4, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 1, "ab", 2, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_double(ins, 1, 9.5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, NULL, 5, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 3, NULL, 5, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 4, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_double(ins, 5, strtod("nan", NULL)), SQLITE_OK);
    /* Out-of-range idx leaves prior buffered binds intact. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 0, 1), SQLITE_RANGE);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 6, 1), SQLITE_RANGE);
    /* Negative nBytes on blob returns SQLITE_MISUSE and keeps prior buffered binds. */
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, "zz", -1, SQLITE_STATIC), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 3. Custom xDel destructor + oversized TEXT/BLOB (> 2048 B) + empty blob + text64/blob64. */
    g_bb_dtor_calls = 0;
    char *owned = (char *)malloc(8);
    CHECK(owned != NULL);
    memcpy(owned, "custom!", 8);
    char big[4096];
    memset(big, 'Z', sizeof(big));
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "before", 6, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 3, owned, 7, bb_free_dtor), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text64(ins, 4, big, sizeof(big), SQLITE_TRANSIENT, SQLITE_UTF8), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob64(ins, 5, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    /* Replacing slot 3 fires custom destructor. */
    CHECK_EQ_INT(sqlite3_bind_null(ins, 3), SQLITE_OK);
    CHECK_EQ_INT(g_bb_dtor_calls, 1);

    /* 4. Overflow the 2048 B pending-bind arena via many small binds before step + zeroblob + text16. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 4), SQLITE_OK);
    char chunk[128];
    memset(chunk, 'A', sizeof(chunk));
    for (int r = 0; r < 30; r++) {
        chunk[0] = (char)('A' + (r % 26));
        CHECK_EQ_INT(sqlite3_bind_text(ins, 2, chunk, 100, SQLITE_TRANSIENT), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "short", 5, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob(ins, 3, 3), SQLITE_OK);
    uint16_t u16[2] = { 'o', 'k' };
    CHECK_EQ_INT(sqlite3_bind_text16(ins, 4, u16, 4, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_double(ins, 5, -0.0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 5. sqlite3_clear_bindings with pending reset and pending binds. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "discard", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_clear_bindings(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 6. Error after step: reset must return constraint error, then re-bind succeeds. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins) & 0xFF, SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 6), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_reset(ins) & 0xFF, SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 6), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "after_err", 9, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_changes(db), 1);
    CHECK_EQ_I64(sqlite3_last_insert_rowid(db), 6);

    /* Verify rows 1..6 via point-select (ROW reset is never deferred). */
    sqlite3_stmt *sel = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT a, b, c, d FROM bb WHERE id = ?1", -1, &sel, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    /* bind while at SQLITE_ROW returns SQLITE_MISUSE. */
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 2), SQLITE_MISUSE);
    CHECK_EQ_I64(sqlite3_column_int64(sel, 0), -9000000000LL);
    CHECK(sqlite3_column_double(sel, 1) == 3.25);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 2), "transient!") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 3), 4);
    const uint8_t *got_b = (const uint8_t *)sqlite3_column_blob(sel, 3);
    CHECK(got_b && got_b[0] == 0xde && got_b[3] == 0xef);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_busy(sel), 0);
    CHECK_EQ_INT(sqlite3_data_count(sel), 0);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(sel, 0), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(sel, 1), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(sel, 2), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 2), 0);
    CHECK_EQ_INT(sqlite3_column_type(sel, 3), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "before") == 0);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 1), "custom!") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 2), 4096);
    CHECK_EQ_INT(sqlite3_column_type(sel, 3), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 3), 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 4), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "short") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 1), 3);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 2), "ok") == 0);
    CHECK_EQ_INT(sqlite3_column_type(sel, 3), SQLITE_FLOAT);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(sel, 0), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 6), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "after_err") == 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    /* Point-select reset before exec / DML / busy_handler / changes / ROLLBACK. */
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 7), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_busy_handler(db, bb_noop_busy, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_busy_handler(db, NULL, NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 8), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 8), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    /* 7. 35-parameter query (idx > 32). */
    char ddl[1024];
    char dml[1024];
    size_t dp = (size_t)snprintf(ddl, sizeof(ddl), "CREATE TABLE p35(id INTEGER PRIMARY KEY");
    size_t mp = (size_t)snprintf(dml, sizeof(dml), "INSERT INTO p35 VALUES(?1");
    for (int i = 2; i <= 35; i++) {
        dp += (size_t)snprintf(ddl + dp, sizeof(ddl) - dp, ", c%d INT", i);
        mp += (size_t)snprintf(dml + mp, sizeof(dml) - mp, ", ?%d", i);
    }
    snprintf(ddl + dp, sizeof(ddl) - dp, ")");
    snprintf(dml + mp, sizeof(dml) - mp, ")");
    CHECK_EQ_INT(sqlite3_exec(db, ddl, NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *p35 = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, dml, -1, &p35, NULL), SQLITE_OK);
    for (int i = 1; i <= 35; i++) {
        CHECK_EQ_INT(sqlite3_bind_int(p35, i, i * 10), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_step(p35), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(p35), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(p35), SQLITE_OK);
    sqlite3_stmt *p35s = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT c35 FROM p35 WHERE id = 10", -1, &p35s, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(p35s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(p35s, 0), 350);
    CHECK_EQ_INT(sqlite3_finalize(p35s), SQLITE_OK);

    /* 8. Multi-row SELECT + drain_rows + rebind synergy. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *ik = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO bb_k VALUES(?1, ?2, ?3)", -1, &ik, NULL), SQLITE_OK);
    for (int i = 1; i <= 80; i++) {
        char sbuf[16];
        int sn = snprintf(sbuf, sizeof(sbuf), "v%d", i);
        CHECK_EQ_INT(sqlite3_bind_int(ik, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int(ik, 2, i % 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(ik, 3, sbuf, sn, SQLITE_TRANSIENT), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ik), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ik), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(ik), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);

    sqlite3_stmt *sk = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, s FROM bb_k WHERE k = ?1 ORDER BY id", -1, &sk, NULL), SQLITE_OK);
    for (int k = 0; k <= 1; k++) {
        CHECK_EQ_INT(sqlite3_bind_int(sk, 1, k), SQLITE_OK);
        int cnt = 0;
        while (sqlite3_step(sk) == SQLITE_ROW) {
            CHECK_EQ_INT(sqlite3_column_int(sk, 0) % 2, k);
            cnt++;
        }
        CHECK_EQ_INT(cnt, 40);
        CHECK_EQ_INT(sqlite3_reset(sk), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(sk), SQLITE_OK);

    /* 9. INSERT ... RETURNING. */
    sqlite3_stmt *ret_st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO bb(id, a) VALUES(?1, ?2) RETURNING id, a", -1, &ret_st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ret_st, 1, 20), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ret_st, 2, "ret", 3, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ret_st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(ret_st, 0), 20);
    CHECK(strcmp((const char *)sqlite3_column_text(ret_st, 1), "ret") == 0);
    CHECK_EQ_INT(sqlite3_step(ret_st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ret_st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(ret_st), SQLITE_OK);

    /* 10. Serialize + deserialize preserves pending binds on idle stmt & flushes pending reset. */
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 20), SQLITE_OK);
    sqlite3_int64 img_sz = 0;
    unsigned char *img = sqlite3_serialize(db, "main", &img_sz, 0);
    CHECK(img != NULL && img_sz > 0);
    CHECK_EQ_INT(sqlite3_deserialize(db, "main", img, img_sz, img_sz,
        SQLITE_DESERIALIZE_FREEONCLOSE), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "ret") == 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    /* 11. SQLITE_LIMIT_LENGTH checked at bind time (before buffering). */
    int old_lim = sqlite3_limit(db, SQLITE_LIMIT_LENGTH, 4);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "12345", 5, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "1234", 4, SQLITE_STATIC), SQLITE_OK);
    (void)sqlite3_limit(db, SQLITE_LIMIT_LENGTH, old_lim);

    /* 12. Deferred reset followed by close (BUSY), interrupt, finalize, close. */
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_BUSY);
    sqlite3_interrupt(db);
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_INTERRUPT);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* 13. Deferred reset + pending binds finalized under close_v2 zombie. */
    sqlite3 *zdb = NULL;
    sqlite3_stmt *zst = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &zdb,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | open_flag, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(zdb, "CREATE TABLE z(id INTEGER PRIMARY KEY)", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(zdb, "INSERT INTO z VALUES(?1)", -1, &zst, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(zst, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(zst), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(zst), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(zst, 1, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close_v2(zdb), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(zst), SQLITE_OK);
}

static void test_bind_batch_fullmutex_mt(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE mt_bb(id INTEGER PRIMARY KEY, s TEXT, v INT)", NULL, NULL, NULL), SQLITE_OK);
    bb_mt_ctx ctx[3];
    pthread_t th[3];
    for (int i = 0; i < 3; i++) {
        ctx[i].db = db;
        ctx[i].tid = i;
        ctx[i].ok = 0;
        CHECK_EQ_INT(pthread_create(&th[i], NULL, bb_mt_worker, &ctx[i]), 0);
    }
    for (int i = 0; i < 3; i++) {
        CHECK_EQ_INT(pthread_join(th[i], NULL), 0);
        CHECK_EQ_INT(ctx[i].ok, 1);
    }
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_bind_batch_16byte_and_pragma(int open_flag) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | open_flag, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE b16(id INTEGER PRIMARY KEY, a, b);", NULL, NULL, NULL), SQLITE_OK);

    sqlite3_stmt *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO b16 VALUES(?1, ?2, ?3)", -1, &ins, NULL), SQLITE_OK);

    /* 1. Single 8-byte TEXT (8+8=16B) and single 8-byte BLOB (8+8=16B) via expanded_sql and step. */
    const uint8_t blob8[8] = { 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 1), SQLITE_OK);
    char *e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "abcdefgh", 8, SQLITE_STATIC), SQLITE_OK);
    e = sqlite3_expanded_sql(ins);
    CHECK(e != NULL && strstr(e, "'abcdefgh'") != NULL);
    sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 3, blob8, 8, SQLITE_TRANSIENT), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* Also via sqlite3_expanded_sql for 8-byte BLOB and step for 8-byte TEXT. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 2), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 3, blob8, 8, SQLITE_STATIC), SQLITE_OK);
    e = sqlite3_expanded_sql(ins);
    CHECK(e != NULL && strstr(e, "X'1020304050607080'") != NULL);
    sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "ijklmnop", 8, SQLITE_TRANSIENT), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 2. NULL + NULL (8+8=16B) via expanded_sql and step. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 3), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 3), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 3. NULL + "" TEXT (8+8=16B) via expanded_sql and step. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 4), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "", 0, SQLITE_STATIC), SQLITE_OK);
    e = sqlite3_expanded_sql(ins);
    CHECK(e != NULL && strstr(e, "''") != NULL);
    sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 3, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 4. "" TEXT + "" BLOB (8+8=16B) via expanded_sql and step. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 5), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 3, "", 0, SQLITE_STATIC), SQLITE_OK);
    e = sqlite3_expanded_sql(ins);
    CHECK(e != NULL && strstr(e, "X''") != NULL);
    sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(ins, 3, "", 0, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* 5. Slow-bind flush (zeroblob) and arena-overflow flush (16B + 2040B > 2048B) of 16-byte batch. */
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 6), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "slowflsh", 8, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob(ins, 3, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    char fill2032[2032];
    memset(fill2032, 'F', sizeof(fill2032));
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 7), SQLITE_OK);
    e = sqlite3_expanded_sql(ins); CHECK(e != NULL); sqlite3_free(e);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "ovfflush", 8, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 3, fill2032, (int)sizeof(fill2032), SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    /* Verify rows 1..7. */
    sqlite3_stmt *sel = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT a, b FROM b16 WHERE id = ?1", -1, &sel, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "abcdefgh") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 1), 8);
    CHECK(memcmp(sqlite3_column_blob(sel, 1), blob8, 8) == 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "ijklmnop") == 0);
    CHECK(memcmp(sqlite3_column_blob(sel, 1), blob8, 8) == 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(sel, 0), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(sel, 1), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 4), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(sel, 0), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(sel, 1), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 1), 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(sel, 0), SQLITE_TEXT);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 0), 0);
    CHECK_EQ_INT(sqlite3_column_type(sel, 1), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 1), 0);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 6), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "slowflsh") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 1), 2);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 7), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
    CHECK(strcmp((const char *)sqlite3_column_text(sel, 0), "ovfflush") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sel, 1), 2032);
    CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

    /* PRAGMA bsqlite_fast_paths = 0 via exec and via prepare+step between step(ins)==DONE and reset(ins). */
    sqlite3_stmt *pg0 = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "PRAGMA bsqlite_fast_paths = 0", -1, &pg0, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 8), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "p1", 2, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_null(ins, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA bsqlite_fast_paths = 0", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA bsqlite_fast_paths = 1", NULL, NULL, NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 9), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_step(pg0), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(pg0, 0), 0);
    CHECK_EQ_INT(sqlite3_step(pg0), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(pg0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA bsqlite_fast_paths = 1", NULL, NULL, NULL), SQLITE_OK);

    /* Deferred CLEAN_DONE reset flushed cleanly before drain_rows scan step. */
    sqlite3_stmt *scan = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id FROM b16 ORDER BY id", -1, &scan, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(scan), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(scan), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(scan), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 10), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(scan), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_finalize(scan), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(pg0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sel), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_bind_batch_file_lock_release(int use_wal) {
    char dir[] = "/tmp/bsqlite_b18_lock_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    char path[256];
    char side[272];
    snprintf(path, sizeof(path), "%s/t.db", dir);
    const int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX;
    {
        sqlite3 *db = NULL;
        sqlite3 *db2 = NULL;
        sqlite3_stmt *sel = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(path, &db, flags, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db,
            use_wal
                ? "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE t(id INTEGER PRIMARY KEY, v INT); INSERT INTO t VALUES(1, 10);"
                : "PRAGMA journal_mode=DELETE; CREATE TABLE t(id INTEGER PRIMARY KEY, v INT); INSERT INTO t VALUES(1, 10);",
            NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_open_v2(path, &db2, flags, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_busy_timeout(db2, 0), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT v FROM t WHERE id = ?1", -1, &sel, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int(sel, 1, 1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(sel), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_column_int(sel, 0), 10);
        CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
        /* Reset must release the reader lock immediately with NO intermediate call on db. */
        CHECK_EQ_INT(sqlite3_reset(sel), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_exec(db2, "BEGIN IMMEDIATE", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db2, "INSERT INTO t VALUES(2, 20)", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db2, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
        if (use_wal) {
            sqlite3_stmt *ck = NULL;
            CHECK_EQ_INT(sqlite3_prepare_v2(db2, "PRAGMA main.wal_checkpoint(TRUNCATE)", -1, &ck, NULL), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(ck), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_column_int(ck, 0), 0);
            CHECK_EQ_INT(sqlite3_finalize(ck), SQLITE_OK);
        }

        CHECK_EQ_INT(sqlite3_finalize(sel), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(db2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
    }
    snprintf(side, sizeof(side), "%s-wal", path); (void)unlink(side);
    snprintf(side, sizeof(side), "%s-shm", path); (void)unlink(side);
    snprintf(side, sizeof(side), "%s-journal", path); (void)unlink(side);
    (void)unlink(path);
    (void)rmdir(dir);
}

static void *bb_mt_unlocked_worker(void *arg) {
    bb_mt_ctx *c = (bb_mt_ctx *)arg;
    sqlite3_stmt *ins = NULL;
    sqlite3_stmt *upd = NULL;
    if (sqlite3_prepare_v2(c->db, "INSERT INTO mt_bb_u VALUES(?1, ?2, ?3)", -1, &ins, NULL) != SQLITE_OK) {
        return NULL;
    }
    if (sqlite3_prepare_v2(c->db, "UPDATE mt_bb_u SET v = ?2 WHERE id = ?1", -1, &upd, NULL) != SQLITE_OK) {
        sqlite3_finalize(ins);
        return NULL;
    }
    for (int i = 0; i < 150; i++) {
        int id = c->tid * 1000 + i;
        char buf[32];
        int n = snprintf(buf, sizeof(buf), "u%d_%d", c->tid, i);
        if (sqlite3_bind_int64(ins, 1, id) != SQLITE_OK) goto fail;
        if (sqlite3_bind_text(ins, 2, buf, n, SQLITE_TRANSIENT) != SQLITE_OK) goto fail;
        if (sqlite3_bind_int(ins, 3, id) != SQLITE_OK) goto fail;
        if (sqlite3_step(ins) != SQLITE_DONE) goto fail;
        if (sqlite3_reset(ins) != SQLITE_OK) goto fail;

        if (sqlite3_bind_int64(upd, 1, id) != SQLITE_OK) goto fail;
        if (sqlite3_bind_int(upd, 2, id * 5) != SQLITE_OK) goto fail;
        if (sqlite3_step(upd) != SQLITE_DONE) goto fail;
        if (sqlite3_reset(upd) != SQLITE_OK) goto fail;
    }
    c->ok = 1;
fail:
    sqlite3_finalize(ins);
    sqlite3_finalize(upd);
    return NULL;
}

static void test_bind_batch_fullmutex_unlocked_mt(void) {
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE mt_bb_u(id INTEGER PRIMARY KEY, s TEXT, v INT)", NULL, NULL, NULL), SQLITE_OK);
    bb_mt_ctx ctx[3];
    pthread_t th[3];
    for (int i = 0; i < 3; i++) {
        ctx[i].db = db;
        ctx[i].tid = i;
        ctx[i].ok = 0;
        CHECK_EQ_INT(pthread_create(&th[i], NULL, bb_mt_unlocked_worker, &ctx[i]), 0);
    }
    for (int i = 0; i < 3; i++) {
        CHECK_EQ_INT(pthread_join(th[i], NULL), 0);
        CHECK_EQ_INT(ctx[i].ok, 1);
    }
    sqlite3_stmt *cnt = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT COUNT(*), SUM(v) FROM mt_bb_u", -1, &cnt, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(cnt), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(cnt, 0), 450);
    CHECK_EQ_I64(sqlite3_column_int64(cnt, 1), 2417625LL);
    CHECK_EQ_INT(sqlite3_finalize(cnt), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define BS_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define BS_TEST_SANITIZED 1
#else
#define BS_TEST_SANITIZED 0
#endif
#else
#define BS_TEST_SANITIZED 0
#endif

#if defined(__linux__) && !BS_TEST_SANITIZED
static long bs_read_vmrss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            if (sscanf(line + 6, "%ld", &kb) != 1) kb = -1;
            break;
        }
    }
    fclose(f);
    return kb;
}
#endif

static void test_bind_batch_r3_retained_and_shrink(void) {
    const int sz64k = 65536;
    const int sz64m = 64 * 1024 * 1024;
    const int sz64m_m2k = sz64m - 2048;
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);

    /* 1. 2048 x 65536 B fills exact 128 MiB; 1 B on slot 2049 fails synchronously with SQLITE_TOOBIG. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1, ?2048, ?2049", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_parameter_count(st), 2049);
    char *chunk = (char *)malloc((size_t)sz64k);
    CHECK(chunk != NULL);
    memset(chunk, 'A', (size_t)sz64k);
    for (int i = 1; i <= 2048; i++) {
        chunk[0] = (i == 1) ? '1' : ((i == 2048) ? '8' : 'A');
        CHECK_EQ_INT(sqlite3_bind_blob(st, i, chunk, sz64k, SQLITE_TRANSIENT), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_bind_blob(st, 2049, "Z", 1, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 0), sz64k);
    CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 0))[0], '1');
    CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 0))[sz64k - 1], 'A');
    CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_BLOB);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 1), sz64k);
    CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 1))[0], '8');
    CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 1))[sz64k - 1], 'A');
    CHECK_EQ_INT(sqlite3_column_type(st, 2), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, "x", 1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2048, "y", 1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2049, "z", 1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(strcmp((const char *)sqlite3_column_text(st, 0), "x"), 0);
    CHECK_EQ_INT(strcmp((const char *)sqlite3_column_text(st, 1), "y"), 0);
    CHECK_EQ_INT(strcmp((const char *)sqlite3_column_text(st, 2), "z"), 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    free(chunk);

    /* 2. Exact boundary with buffered small binds + overwrite + zeroblob charging. */
    st = NULL;
    char *big = (char *)malloc((size_t)sz64m + 1u);
    CHECK(big != NULL);
    memset(big, 'B', (size_t)sz64m + 1u);
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT length(?3), length(?4), length(?5), ?6, ?7",
        -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_parameter_count(st), 7);
    /* Single bind > 64 MiB fails immediately without charging retained budget. */
    CHECK_EQ_INT(sqlite3_bind_blob(st, 1, big, sz64m + 1, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 1, big, sz64m, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 2, big, sz64m_m2k, SQLITE_STATIC), SQLITE_OK);
    /* Retained == 128 MiB - 2048: 1 B buffers; 2040 B triggers flush and activates has_large_bind. */
    CHECK_EQ_INT(sqlite3_bind_blob(st, 3, big, 1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 4, big, 2040, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 5, big, 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 6, big, 1, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_int(st, 0), 1);
    CHECK_EQ_INT(sqlite3_column_int(st, 1), 2040);
    CHECK_EQ_INT(sqlite3_column_int(st, 2), 7);
    CHECK_EQ_INT(sqlite3_column_type(st, 3), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_column_type(st, 4), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Overwrite slot 1 with int64 -> frees 64 MiB; slot 6 accepts 64 MiB, slot 7 rejects 1 B. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 42), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 6, big, sz64m, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 7, big, 1, SQLITE_STATIC), SQLITE_TOOBIG);
    /* Zeroblob charges 64 MiB; overwriting it with int64 frees 64 MiB. */
    CHECK_EQ_INT(sqlite3_bind_null(st, 6), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_zeroblob64(st, 6, (sqlite3_uint64)sz64m), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 7, big, 1, SQLITE_STATIC), SQLITE_TOOBIG);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 6, 99), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_blob(st, 7, big, sz64m, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Recycled statement wrapper from freelist starts with zero retained_bytes. */
    st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 1, "ok", 2, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(strcmp((const char *)sqlite3_column_text(st, 0), "ok"), 0);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 3. Shadow capacity shrinkage: 64 MiB -> 1 B across 16 slots does not pin 1 GiB. */
    st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT ?1, ?16", -1, &st, NULL), SQLITE_OK);
    for (int i = 1; i <= 16; i++) {
        char one = (char)('A' + (i - 1));
        CHECK_EQ_INT(sqlite3_bind_blob(st, i, big, sz64m, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_blob(st, i, &one, 1, SQLITE_TRANSIENT), SQLITE_OK);
    }
    free(big);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_bytes(st, 0), 1);
    CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 0))[0], 'A');
    CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 1);
    CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 1))[0], 'P');
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    {
        char *exp = sqlite3_expanded_sql(st);
        CHECK(exp != NULL);
        CHECK_EQ_INT(strcmp(exp, "SELECT X'41', X'50'"), 0);
        sqlite3_free(exp);
    }
#if defined(__linux__) && !BS_TEST_SANITIZED
    {
        long rss_kb = bs_read_vmrss_kb();
        CHECK(rss_kb > 0 && rss_kb < 256L * 1024L);
    }
#endif
    /* Exercise small/medium reuse boundaries (65536 -> 32768 -> 1000 -> 4096 -> 1 -> 4096). */
    {
        static const int lens[] = { 65536, 32768, 1000, 4096, 1, 4096 };
        char *med = (char *)malloc(65536u);
        CHECK(med != NULL);
        for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
            char ch = (char)('a' + (int)i);
            memset(med, ch, (size_t)lens[i]);
            CHECK_EQ_INT(sqlite3_bind_blob(st, 1, med, lens[i], SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_column_bytes(st, 0), lens[i]);
            CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 0))[0], ch);
            CHECK_EQ_INT(((const char *)sqlite3_column_blob(st, 0))[lens[i] - 1], ch);
            CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
        }
        free(med);
    }
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_bind_batch(void) {
    test_bind_batch_mode(SQLITE_OPEN_NOMUTEX);
    test_bind_batch_mode(SQLITE_OPEN_FULLMUTEX);
    test_bind_batch_16byte_and_pragma(SQLITE_OPEN_NOMUTEX);
    test_bind_batch_16byte_and_pragma(SQLITE_OPEN_FULLMUTEX);
    test_bind_batch_file_lock_release(0);
    test_bind_batch_file_lock_release(1);
    test_bind_batch_fullmutex_mt();
    test_bind_batch_fullmutex_unlocked_mt();
    test_bind_batch_r3_retained_and_shrink();
}

static void fill_abi_bytes(unsigned char *buf, size_t len, unsigned int seed, int allow_nul) {
    for (size_t i = 0; i < len; i++) {
        if (allow_nul && (i % 17u) == 5u) {
            buf[i] = 0u;
        } else if ((i % 13u) == 3u) {
            buf[i] = (unsigned char)(0x80u + ((unsigned int)(i + seed) & 0x7fu));
        } else {
            buf[i] = (unsigned char)(1u + ((unsigned int)(i * 31u + seed * 17u) % 126u));
        }
    }
}

static void test_row_fast_and_deferred_reset(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);

    /* 1. Every integer TEXT & BLOB length 0..=65 plus boundary large sizes via ORDER BY drain. */
    static const size_t extra_lens[] = {
        127, 128, 129, 255, 256, 2047, 2048, 4095, 4096, 65536, 131072
    };
    size_t total_lens = 66u + sizeof(extra_lens) / sizeof(extra_lens[0]);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE lens(k INTEGER, t TEXT, b BLOB);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO lens VALUES(?1, ?2, ?3);", -1, &st, NULL), SQLITE_OK);
    unsigned char *tmp = (unsigned char *)malloc(131072u);
    CHECK(tmp != NULL);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    for (size_t i = 0; i < total_lens; i++) {
        size_t n = (i < 66u) ? i : extra_lens[i - 66u];
        fill_abi_bytes(tmp, n, (unsigned int)(i + 11u), 1);
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, (sqlite3_int64)(i + 1u)), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(st, 2, (const char *)tmp, (int)n, SQLITE_TRANSIENT), SQLITE_OK);
        fill_abi_bytes(tmp, n, (unsigned int)(i + 97u), 1);
        CHECK_EQ_INT(sqlite3_bind_blob(st, 3, tmp, (int)n, SQLITE_TRANSIENT), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    unsigned char *want = (unsigned char *)malloc(131072u);
    CHECK(want != NULL);
    /* Reverse-ordered query forces ORDER BY sort + drain_flat_cursor + >32KiB fallback. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT t, k, b FROM lens ORDER BY k DESC;", -1, &st, NULL), SQLITE_OK);
    for (size_t r = 0; r < total_lens; r++) {
        size_t i = total_lens - 1u - r;
        size_t n = (i < 66u) ? i : extra_lens[i - 66u];
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(st, 1), (sqlite3_int64)(i + 1u));
        CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_TEXT);
        CHECK_EQ_INT(sqlite3_column_bytes(st, 0), (int)n);
        const unsigned char *gt = sqlite3_column_text(st, 0);
        CHECK(gt != NULL);
        CHECK_EQ_INT(gt[n], '\0');
        fill_abi_bytes(want, n, (unsigned int)(i + 11u), 1);
        if (n > 0u) CHECK_EQ_INT(memcmp(gt, want, n), 0);
        CHECK_EQ_INT(sqlite3_column_type(st, 2), SQLITE_BLOB);
        CHECK_EQ_INT(sqlite3_column_bytes(st, 2), (int)n);
        const void *gb = sqlite3_column_blob(st, 2);
        fill_abi_bytes(want, n, (unsigned int)(i + 97u), 1);
        if (n == 0u) {
            CHECK(gb == NULL);
        } else {
            CHECK(gb != NULL);
            CHECK_EQ_INT(memcmp(gb, want, n), 0);
        }
    }
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Also exercise w==2 (TEXT, INT) fast path across every length 0..=65 + large sizes. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT t, k FROM lens ORDER BY k ASC;", -1, &st, NULL), SQLITE_OK);
    for (size_t i = 0; i < total_lens; i++) {
        size_t n = (i < 66u) ? i : extra_lens[i - 66u];
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(st, 1), (sqlite3_int64)(i + 1u));
        CHECK_EQ_INT(sqlite3_column_bytes(st, 0), (int)n);
        const unsigned char *gt = sqlite3_column_text(st, 0);
        CHECK(gt != NULL && gt[n] == '\0');
        fill_abi_bytes(want, n, (unsigned int)(i + 11u), 1);
        if (n > 0u) CHECK_EQ_INT(memcmp(gt, want, n), 0);
    }
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    free(want);
    free(tmp);

    /* 2. Mixed column types (NULL, INT edges, REAL edges incl. -0.0 and NaN->NULL, TEXT, BLOB). */
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE mix(k INT, a, b, c, d, e);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO mix VALUES(?1,?2,?3,?4,?5,?6);", -1, &st, NULL), SQLITE_OK);
    double neg_zero = 0.0, nan_val = 0.0;
    uint64_t nz_bits = 0x8000000000000000ULL, nan_bits = 0x7ff8000000000000ULL;
    memcpy(&neg_zero, &nz_bits, 8u);
    memcpy(&nan_val, &nan_bits, 8u);
    static const sqlite3_int64 iedges[4] = { 0, -1, INT64_MIN, INT64_MAX };
    double redges[4] = { 0.0, neg_zero, 1.5, 1e308 };
    for (int i = 0; i < 6; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, i), SQLITE_OK);
        if (i == 4) {
            CHECK_EQ_INT(sqlite3_bind_null(st, 2), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(st, 3, nan_val), SQLITE_OK);
        } else {
            CHECK_EQ_INT(sqlite3_bind_int64(st, 2, iedges[i & 3]), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_bind_double(st, 3, redges[i & 3]), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_bind_text(st, 4, "a\0b", 3, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_blob(st, 5, "\xff\x00\x80", 3, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_null(st, 6), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT a, b, c, d, e FROM mix ORDER BY k;", -1, &st, NULL), SQLITE_OK);
    for (int i = 0; i < 6; i++) {
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        if (i == 4) {
            CHECK_EQ_INT(sqlite3_column_type(st, 0), SQLITE_NULL);
            CHECK_EQ_INT(sqlite3_column_type(st, 1), SQLITE_NULL);
        } else {
            CHECK_EQ_I64(sqlite3_column_int64(st, 0), iedges[i & 3]);
            double got_d = sqlite3_column_double(st, 1);
            uint64_t got_b = 0, exp_b = 0;
            memcpy(&got_b, &got_d, 8u);
            memcpy(&exp_b, &redges[i & 3], 8u);
            CHECK(got_b == exp_b);
        }
        CHECK_EQ_INT(sqlite3_column_bytes(st, 2), 3);
        const unsigned char *s = sqlite3_column_text(st, 2);
        CHECK(s != NULL && s[0] == 'a' && s[1] == '\0' && s[2] == 'b' && s[3] == '\0');
        CHECK_EQ_INT(sqlite3_column_bytes(st, 3), 3);
        const unsigned char *bl = (const unsigned char *)sqlite3_column_blob(st, 3);
        CHECK(bl != NULL && bl[0] == 0xffu && bl[1] == 0x00u && bl[2] == 0x80u);
        CHECK_EQ_INT(sqlite3_column_type(st, 4), SQLITE_NULL);
    }
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* 3. Column widths 1, 2, 16, and 64 (> BS_BATCH_MAX_COLS=32 fallback). */
    static const int widths[4] = { 1, 2, 16, 64 };
    for (int wi = 0; wi < 4; wi++) {
        int w = widths[wi];
        char sql[2048];
        int off = snprintf(sql, sizeof(sql), "CREATE TABLE cw%d(", w);
        for (int c = 0; c < w; c++) off += snprintf(sql + off, sizeof(sql) - (size_t)off, "%sc%d", c ? "," : "", c);
        snprintf(sql + off, sizeof(sql) - (size_t)off, ");");
        CHECK_EQ_INT(sqlite3_exec(db, sql, NULL, NULL, NULL), SQLITE_OK);
        off = snprintf(sql, sizeof(sql), "INSERT INTO cw%d VALUES(", w);
        for (int c = 0; c < w; c++) off += snprintf(sql + off, sizeof(sql) - (size_t)off, "%s?", c ? "," : "");
        snprintf(sql + off, sizeof(sql) - (size_t)off, ");");
        CHECK_EQ_INT(sqlite3_prepare_v2(db, sql, -1, &st, NULL), SQLITE_OK);
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < w; c++) {
                if ((c & 1) == 0) {
                    CHECK_EQ_INT(sqlite3_bind_int64(st, c + 1, r * 100 + c), SQLITE_OK);
                } else {
                    char vbuf[16];
                    int vl = snprintf(vbuf, sizeof(vbuf), "v%d_%d", r, c);
                    CHECK_EQ_INT(sqlite3_bind_text(st, c + 1, vbuf, vl, SQLITE_TRANSIENT), SQLITE_OK);
                }
            }
            CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
        snprintf(sql, sizeof(sql), "SELECT * FROM cw%d ORDER BY c0 DESC;", w);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, sql, -1, &st, NULL), SQLITE_OK);
        for (int ri = 0; ri < 6; ri++) {
            int r = 5 - ri;
            CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
            for (int c = 0; c < w; c++) {
                if ((c & 1) == 0) {
                    CHECK_EQ_I64(sqlite3_column_int64(st, c), r * 100 + c);
                } else {
                    char vbuf[16];
                    int vl = snprintf(vbuf, sizeof(vbuf), "v%d_%d", r, c);
                    CHECK_EQ_INT(sqlite3_column_bytes(st, c), vl);
                    CHECK_EQ_INT(memcmp(sqlite3_column_text(st, c), vbuf, (size_t)vl + 1u), 0);
                }
            }
        }
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    }

    /* 4. Multi-batch drain of 5,120 sorted rows (duplicates, empty, NULL), early reset, interleaved statements. */
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE many(id INTEGER PRIMARY KEY, s TEXT);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO many VALUES(?1, ?2);", -1, &st, NULL), SQLITE_OK);
    for (int i = 0; i < 5120; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, i), SQLITE_OK);
        if ((i % 25) == 0) {
            CHECK_EQ_INT(sqlite3_bind_null(st, 2), SQLITE_OK);
        } else if ((i % 25) == 1) {
            CHECK_EQ_INT(sqlite3_bind_text(st, 2, "", 0, SQLITE_STATIC), SQLITE_OK);
        } else {
            char mbuf[40];
            int key = (i * 37) % 1000; /* intentional duplicates */
            int ml = snprintf(mbuf, sizeof(mbuf), "k%04d_payload_%02d", key, key % 19);
            CHECK_EQ_INT(sqlite3_bind_text(st, 2, mbuf, ml, SQLITE_TRANSIENT), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    sqlite3_stmt *sa = NULL, *sb = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT s, id FROM many ORDER BY s, id;", -1, &sa, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT s, id FROM many ORDER BY s, id;", -1, &sb, NULL), SQLITE_OK);
    /* Early reset mid-batch on sa. */
    for (int i = 0; i < 300; i++) CHECK_EQ_INT(sqlite3_step(sa), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sa), SQLITE_OK);
    /* Interleave sa and sb across all 5,120 rows and verify identical sorted output. */
    char prev[64] = "";
    int prev_null = 1;
    int seen = 0;
    for (;;) {
        int rca = sqlite3_step(sa);
        int rcb = sqlite3_step(sb);
        CHECK_EQ_INT(rca, rcb);
        if (rca == SQLITE_DONE) break;
        CHECK_EQ_INT(rca, SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(sa, 1), sqlite3_column_int64(sb, 1));
        int ta = sqlite3_column_type(sa, 0);
        int tb = sqlite3_column_type(sb, 0);
        CHECK_EQ_INT(ta, tb);
        if (ta == SQLITE_NULL) {
            CHECK(prev_null);
        } else {
            const unsigned char *pa = sqlite3_column_text(sa, 0);
            const unsigned char *pb = sqlite3_column_text(sb, 0);
            int la = sqlite3_column_bytes(sa, 0);
            int lb = sqlite3_column_bytes(sb, 0);
            CHECK_EQ_INT(la, lb);
            CHECK(pa != NULL && pb != NULL && pa[la] == '\0' && pb[lb] == '\0');
            if (la > 0) CHECK_EQ_INT(memcmp(pa, pb, (size_t)la), 0);
            if (!prev_null) CHECK(strcmp(prev, (const char *)pa) <= 0);
            prev_null = 0;
            memcpy(prev, pa, (size_t)la + 1u);
        }
        seen++;
    }
    CHECK_EQ_INT(seen, 5120);
    CHECK_EQ_INT(sqlite3_finalize(sa), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sb), SQLITE_OK);

    /* 5. Single-row SELECT BS_ROW_ONE deferred reset (fast path + interleaved reset_epoch + fast_paths=0). */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT s FROM many WHERE id = ?1;", -1, &sa, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id FROM many WHERE id = ?1;", -1, &sb, NULL), SQLITE_OK);
    for (int i = 2; i < 60; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(sa, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(sa), SQLITE_ROW);
        (void)sqlite3_column_type(sa, 0);
        CHECK_EQ_INT(sqlite3_step(sa), SQLITE_DONE);
        if (i == 30) {
            /* Interleaved step bumps reset_epoch before sa resets. */
            CHECK_EQ_INT(sqlite3_bind_int64(sb, 1, i), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(sb), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(sb, 0), i);
            CHECK_EQ_INT(sqlite3_step(sb), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_reset(sb), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_reset(sa), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA bsqlite_fast_paths = 0;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sa, 1, 5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sa), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(sa), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sa), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sa), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sb), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

typedef struct {
    sqlite3 *db;
    int seen_ac[4];
    int count;
} autocommit_cb_ctx;

static int autocommit_exec_cb(void *arg, int ncol, char **vals, char **cols) {
    autocommit_cb_ctx *ctx = (autocommit_cb_ctx *)arg;
    (void)ncol; (void)vals; (void)cols;
    if (ctx->count < 4) ctx->seen_ac[ctx->count] = sqlite3_get_autocommit(ctx->db);
    ctx->count++;
    return 0;
}

static void check_autocommit_lifecycle(sqlite3 *db) {
    sqlite3_stmt *st = NULL;
    sqlite3_stmt *ret = NULL;

    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE t(id INTEGER PRIMARY KEY, v INT);"
        "INSERT INTO t VALUES(1, 10), (2, 20);"
        "CREATE TABLE u(x INT UNIQUE);"
        "INSERT INTO u VALUES(1);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* Prepared and parked SELECT: autocommit stays 1 while txn_state is READ. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id FROM t ORDER BY id", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_READ);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_READ);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* Reset while parked on SQLITE_ROW. */
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_READ);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* Parked autocommit INSERT ... RETURNING: autocommit stays 1 while txn_state is WRITE. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO t VALUES(3, 30), (4, 40) RETURNING id", -1, &ret, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_step(ret), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_WRITE);
    CHECK_EQ_INT(sqlite3_reset(ret), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);
    CHECK_EQ_INT(sqlite3_finalize(ret), SQLITE_OK);
    ret = NULL;

    /* Explicit BEGIN DEFERRED: autocommit = 0 before read, parked on SELECT, and after finalize. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN DEFERRED", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_READ);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    st = NULL;
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO t VALUES(5, 50) RETURNING id", -1, &ret, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ret), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_WRITE);
    CHECK_EQ_INT(sqlite3_finalize(ret), SQLITE_OK);
    ret = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* BEGIN IMMEDIATE and BEGIN EXCLUSIVE. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN IMMEDIATE", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_WRITE);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN EXCLUSIVE", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_WRITE);
    CHECK_EQ_INT(sqlite3_exec(db, "END", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_txn_state(db, "main"), SQLITE_TXN_NONE);

    /* Standalone SAVEPOINT / ROLLBACK TO / RELEASE / ROLLBACK. */
    CHECK_EQ_INT(sqlite3_exec(db, "SAVEPOINT sp1", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO t VALUES(6, 60)", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK TO sp1", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "RELEASE sp1", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);

    CHECK_EQ_INT(sqlite3_exec(db, "SAVEPOINT sp2", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);

    /* Nested SAVEPOINT inside BEGIN keeps autocommit = 0 after RELEASE. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN; SAVEPOINT inner_sp;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "RELEASE inner_sp", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);

    /* INSERT OR ABORT stays in BEGIN; INSERT OR ROLLBACK restores autocommit = 1. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN; SAVEPOINT rb_sp;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT OR ABORT INTO u VALUES(1)", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT OR ROLLBACK INTO u VALUES(1)", NULL, NULL, NULL), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT);

    /* Multi-statement sqlite3_exec and inside exec callback. */
    autocommit_cb_ctx c1 = { db, { -1, -1, -1, -1 }, 0 };
    CHECK_EQ_INT(sqlite3_exec(db, "SELECT id FROM t WHERE id <= 2 ORDER BY id", autocommit_exec_cb, &c1, NULL), SQLITE_OK);
    CHECK_EQ_INT(c1.count, 2);
    CHECK_EQ_INT(c1.seen_ac[0], 1);
    CHECK_EQ_INT(c1.seen_ac[1], 1);

    autocommit_cb_ctx c2 = { db, { -1, -1, -1, -1 }, 0 };
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN; SELECT 1; COMMIT;", autocommit_exec_cb, &c2, NULL), SQLITE_OK);
    CHECK_EQ_INT(c2.count, 1);
    CHECK_EQ_INT(c2.seen_ac[0], 0);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);

    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 0);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_get_autocommit(db), 1);
}

static void test_get_autocommit(void) {
    CHECK_EQ_INT(sqlite3_get_autocommit(NULL), 0);

    /* In-memory */
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open(":memory:", &db), SQLITE_OK);
    check_autocommit_lifecycle(db);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* File-backed DELETE and WAL modes, plus read-only reopen. */
    char path[544];
    for (int wal = 0; wal <= 1; wal++) {
        make_temp_db(path, sizeof(path));

        CHECK_EQ_INT(sqlite3_open(path, &db), SQLITE_OK);
        if (wal) {
            CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA journal_mode=WAL;", NULL, NULL, NULL), SQLITE_OK);
        }
        check_autocommit_lifecycle(db);
        CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

        sqlite3 *ro = NULL;
        sqlite3_stmt *rst = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(path, &ro, SQLITE_OPEN_READONLY, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 1);
        CHECK_EQ_INT(sqlite3_prepare_v2(ro, "SELECT id FROM t ORDER BY id", -1, &rst, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(rst), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 1);
        CHECK_EQ_INT(sqlite3_txn_state(ro, "main"), SQLITE_TXN_READ);
        CHECK_EQ_INT(sqlite3_finalize(rst), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(ro, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 0);
        CHECK_EQ_INT(sqlite3_exec(ro, "SAVEPOINT sp", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 0);
        CHECK_EQ_INT(sqlite3_exec(ro, "RELEASE sp", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 0);
        CHECK_EQ_INT(sqlite3_exec(ro, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 1);
        CHECK_EQ_INT(sqlite3_exec(ro, "SAVEPOINT sp_outer", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 0);
        CHECK_EQ_INT(sqlite3_exec(ro, "RELEASE sp_outer", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_get_autocommit(ro), 1);
        CHECK_EQ_INT(sqlite3_close(ro), SQLITE_OK);

        cleanup_temp_db();
    }
}

static uint64_t tpd_mix(uint64_t h, uint64_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

static uint64_t tpd_digest(sqlite3 *db, sqlite3_stmt *st, int ncol, uint64_t *out_rows) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint64_t rows = 0;
    int rc;
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
        rows++;
        for (int c = 0; c < ncol; c++) {
            int t = sqlite3_column_type(st, c);
            h = tpd_mix(h, (uint64_t)(uint32_t)t);
            if (t == SQLITE_INTEGER) {
                h = tpd_mix(h, (uint64_t)sqlite3_column_int64(st, c));
            } else if (t == SQLITE_FLOAT) {
                double d = sqlite3_column_double(st, c);
                uint64_t bits = 0;
                memcpy(&bits, &d, 8);
                h = tpd_mix(h, bits);
            } else if (t == SQLITE_TEXT) {
                const unsigned char *p = sqlite3_column_text(st, c);
                int n = sqlite3_column_bytes(st, c);
                CHECK(p != NULL);
                CHECK(p[n] == '\0');
                h = tpd_mix(h, (uint64_t)(uint32_t)n);
                for (int i = 0; i < n; i++) h = tpd_mix(h, p[i]);
            } else if (t == SQLITE_BLOB) {
                const unsigned char *p = (const unsigned char *)sqlite3_column_blob(st, c);
                int n = sqlite3_column_bytes(st, c);
                h = tpd_mix(h, (uint64_t)(uint32_t)n);
                if (n > 0) {
                    CHECK(p != NULL);
                    for (int i = 0; i < n; i++) h = tpd_mix(h, p[i]);
                }
            }
        }
    }
    CHECK_EQ_INT(rc, SQLITE_DONE);
    (void)db;
    if (out_rows) *out_rows = rows;
    return h;
}

static void tpd_check_parity(sqlite3 *db, const char *sql, int ncol) {
    sqlite3_stmt *s0 = NULL, *s1 = NULL;
    uint64_t r0 = 0, r1 = 0;
    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA bsqlite_fast_paths = 0", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, sql, -1, &s0, NULL), SQLITE_OK);
    uint64_t h0 = tpd_digest(db, s0, ncol, &r0);
    CHECK_EQ_INT(sqlite3_finalize(s0), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db, "PRAGMA bsqlite_fast_paths = 1", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, sql, -1, &s1, NULL), SQLITE_OK);
    uint64_t h1 = tpd_digest(db, s1, ncol, &r1);
    CHECK_EQ_INT(sqlite3_finalize(s1), SQLITE_OK);

    CHECK(r0 == r1);
    CHECK(h0 == h1);
}

static void test_pull_index_drain(void) {
    /* 1. All types, REAL affinity, embedded NUL, overflow, ALTER TABLE defaults,
     *    cross-type getters, LIMIT/OFFSET, exact 0/1/128/129/130/2000 counts. */
    const int mutex_modes[2] = { SQLITE_OPEN_NOMUTEX, SQLITE_OPEN_FULLMUTEX };
    for (int mi = 0; mi < 2; mi++) {
        sqlite3 *db = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mutex_modes[mi], NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db,
            "CREATE TABLE t(id INTEGER PRIMARY KEY, c TEXT, a INT, v REAL, b BLOB);"
            "CREATE TABLE empty_t(id INTEGER PRIMARY KEY, c TEXT);"
            "CREATE TABLE one_t(id INTEGER PRIMARY KEY, c TEXT);"
            "INSERT INTO one_t VALUES(1, 'solo');",
            NULL, NULL, NULL), SQLITE_OK);

        char *big10k = (char *)malloc(10240);
        CHECK(big10k != NULL);
        memset(big10k, 'K', 10240);
        big10k[0] = 'S'; big10k[10239] = 'E';

        CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        sqlite3_stmt *ins = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO t VALUES(?1,?2,?3,?4,?5)", -1, &ins, NULL), SQLITE_OK);
        for (int i = 1; i <= 2000; i++) {
            CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
            if (i == 5) {
                const char ns[5] = {'x', '\0', 'y', '\0', 'z'};
                CHECK_EQ_INT(sqlite3_bind_text(ins, 2, ns, 5, SQLITE_TRANSIENT), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, INT64_MIN), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 4, 42), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, "", 0, SQLITE_STATIC), SQLITE_OK);
            } else if (i == 6) {
                CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "", 0, SQLITE_STATIC), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, INT64_MAX), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_double(ins, 4, -0.0), SQLITE_OK);
                const unsigned char nb[3] = {0, 255, 0};
                CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, nb, 3, SQLITE_TRANSIENT), SQLITE_OK);
            } else if (i == 7) {
                CHECK_EQ_INT(sqlite3_bind_null(ins, 2), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_null(ins, 3), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_double(ins, 4, strtod("nan", NULL)), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_null(ins, 5), SQLITE_OK);
            } else if (i == 10) {
                CHECK_EQ_INT(sqlite3_bind_text(ins, 2, big10k, 10240, SQLITE_STATIC), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, -1), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 4, 0), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, "ovf", 3, SQLITE_STATIC), SQLITE_OK);
            } else if (i == 12) {
                CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "12345", 5, SQLITE_STATIC), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, 67890), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 4, 1), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, "ab", 2, SQLITE_STATIC), SQLITE_OK);
            } else if (i == 13 || i == 131) {
                /* 64-byte string exercises 2-byte serial type varint (>= 129). */
                char s64[65];
                memset(s64, 'a' + (i % 26), 64);
                s64[64] = '\0';
                CHECK_EQ_INT(sqlite3_bind_text(ins, 2, s64, 64, SQLITE_TRANSIENT), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, i), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_double(ins, 4, 3.14159), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, s64, 64, SQLITE_TRANSIENT), SQLITE_OK);
            } else {
                char buf[40];
                int n = snprintf(buf, sizeof(buf), "str_%05d_utf8_\xc3\xa9", i);
                CHECK_EQ_INT(sqlite3_bind_text(ins, 2, buf, n, SQLITE_TRANSIENT), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, (sqlite3_int64)i * 7 - 500), SQLITE_OK);
                if (i % 5 == 0) CHECK_EQ_INT(sqlite3_bind_int64(ins, 4, i), SQLITE_OK);
                else CHECK_EQ_INT(sqlite3_bind_double(ins, 4, (double)i * 0.5), SQLITE_OK);
                CHECK_EQ_INT(sqlite3_bind_blob(ins, 5, buf, n > 8 ? 8 : n, SQLITE_TRANSIENT), SQLITE_OK);
            }
            CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
        free(big10k);
        CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db,
            "ALTER TABLE t ADD COLUMN dn TEXT;"
            "ALTER TABLE t ADD COLUMN dd INT DEFAULT 42;",
            NULL, NULL, NULL), SQLITE_OK);

        tpd_check_parity(db, "SELECT c, id FROM empty_t", 2);
        tpd_check_parity(db, "SELECT c, id FROM one_t", 2);
        tpd_check_parity(db, "SELECT c, a FROM t", 2);
        tpd_check_parity(db, "SELECT id, c FROM t", 2);
        tpd_check_parity(db, "SELECT c, id FROM t", 2);
        tpd_check_parity(db, "SELECT id, a FROM t", 2);
        tpd_check_parity(db, "SELECT c, a, v, b FROM t", 4);
        tpd_check_parity(db, "SELECT id, c, dn FROM t", 3);
        tpd_check_parity(db, "SELECT id, c, dd FROM t", 3);
        tpd_check_parity(db, "SELECT c, a FROM t WHERE id <= 0", 2);
        tpd_check_parity(db, "SELECT c, a FROM t WHERE id <= 1", 2);
        tpd_check_parity(db, "SELECT c, a FROM t WHERE id <= 128", 2);
        tpd_check_parity(db, "SELECT c, a FROM t WHERE id <= 129", 2);
        tpd_check_parity(db, "SELECT c, a FROM t WHERE id <= 130", 2);
        tpd_check_parity(db, "SELECT c, a FROM t WHERE id <= 131", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 0", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 1", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 128", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 129", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 130", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 5000", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 100 OFFSET 0", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 100 OFFSET 1", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 100 OFFSET 10", 2);
        tpd_check_parity(db, "SELECT c, a FROM t LIMIT 100 OFFSET 5000", 2);

        /* Cross-type getters + REAL affinity on batched rows 5 and 12. */
        sqlite3_stmt *st = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT c, a, v FROM t", -1, &st, NULL), SQLITE_OK);
        for (int i = 1; i <= 12; i++) {
            CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
            if (i == 5) {
                CHECK_EQ_INT(sqlite3_column_type(st, 2), SQLITE_FLOAT);
                CHECK(sqlite3_column_double(st, 2) == 42.0);
                const unsigned char *s = sqlite3_column_text(st, 0);
                CHECK_EQ_INT(sqlite3_column_bytes(st, 0), 5);
                CHECK(memcmp(s, "x\0y\0z\0", 6) == 0);
            } else if (i == 7) {
                CHECK_EQ_INT(sqlite3_column_type(st, 2), SQLITE_NULL);
            } else if (i == 12) {
                CHECK_EQ_INT(sqlite3_column_int(st, 0), 12345);
                const unsigned char *as = sqlite3_column_text(st, 1);
                CHECK(as != NULL && strcmp((const char *)as, "67890") == 0);
            }
        }
        /* Early break + reset + step 1 + reset + finalize. */
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

        /* 2-statement interleaved stepping on same connection. */
        sqlite3_stmt *s1 = NULL, *s2 = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, c FROM t WHERE id <= 300", -1, &s1, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, a FROM t WHERE id <= 300", -1, &s2, NULL), SQLITE_OK);
        for (int i = 1; i <= 300; i++) {
            CHECK_EQ_INT(sqlite3_step(s1), SQLITE_ROW);
            CHECK_EQ_INT(sqlite3_step(s2), SQLITE_ROW);
            CHECK_EQ_I64(sqlite3_column_int64(s1, 0), i);
            CHECK_EQ_I64(sqlite3_column_int64(s2, 0), i);
        }
        CHECK_EQ_INT(sqlite3_step(s1), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_step(s2), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_finalize(s1), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_finalize(s2), SQLITE_OK);

        /* Same-connection DML mid-batch on table scan (after row 3, inside buffered batch). */
        CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, c, a FROM t", -1, &st, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_exec(db,
            "DELETE FROM t WHERE id = 20;"
            "UPDATE t SET a = -77777 WHERE id = 25;"
            "INSERT INTO t(id, c, a, v, b) VALUES(2001, 'tail_ins', 99999, 1.0, x'00');",
            NULL, NULL, NULL), SQLITE_OK);
        int64_t prev = 3;
        int saw20 = 0, saw25 = 0, saw2001 = 0;
        while (sqlite3_step(st) == SQLITE_ROW) {
            int64_t id = sqlite3_column_int64(st, 0);
            int64_t a = sqlite3_column_int64(st, 2);
            CHECK(id > prev);
            if (id == 20) saw20 = 1;
            if (id == 25) { CHECK_EQ_I64(a, -77777); saw25 = 1; }
            if (id == 2001) { CHECK_EQ_I64(a, 99999); saw2001 = 1; }
            prev = id;
        }
        CHECK(!saw20 && saw25 && saw2001 && prev == 2001);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

        /* SAVEPOINT / ROLLBACK / ALTER TABLE / DROP TABLE mid-batch:
         * bsqlite refuses DDL/ROLLBACK with SQLITE_BUSY while a reader is open;
         * verify the active buffered scan survives intact and ROLLBACK succeeds after finalize. */
        CHECK_EQ_INT(sqlite3_exec(db, "SAVEPOINT sp1", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db, "UPDATE t SET a = 555 WHERE id = 30", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, c, a FROM t", -1, &st, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK TO sp1", NULL, NULL, NULL), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_exec(db, "ALTER TABLE t ADD COLUMN extra_tmp INT", NULL, NULL, NULL), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_exec(db, "DROP TABLE empty_t", NULL, NULL, NULL), SQLITE_BUSY);
        int64_t a30 = 0;
        int64_t prev_sp = 3;
        while (sqlite3_step(st) == SQLITE_ROW) {
            int64_t id = sqlite3_column_int64(st, 0);
            CHECK(id > prev_sp);
            if (id == 30) a30 = sqlite3_column_int64(st, 2);
            prev_sp = id;
        }
        CHECK_EQ_I64(a30, 555);
        CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK TO sp1; RELEASE sp1;", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL), SQLITE_OK);

        /* 64 KiB page: 40 KiB local string exceeding 32 KiB batch byte buffer mid-batch. */
        sqlite3 *db64 = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db64,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mutex_modes[mi], NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(db64, "PRAGMA page_size = 65536; CREATE TABLE bigp(id INTEGER PRIMARY KEY, c TEXT); BEGIN;", NULL, NULL, NULL), SQLITE_OK);
        char *s40k = (char *)malloc(40000);
        CHECK(s40k != NULL);
        memset(s40k, 'W', 40000);
        s40k[0] = 'P'; s40k[39999] = 'Q';
        CHECK_EQ_INT(sqlite3_prepare_v2(db64, "INSERT INTO bigp VALUES(?1, ?2)", -1, &ins, NULL), SQLITE_OK);
        for (int i = 1; i <= 30; i++) {
            CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
            if (i == 10) CHECK_EQ_INT(sqlite3_bind_text(ins, 2, s40k, 40000, SQLITE_STATIC), SQLITE_OK);
            else CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "small", 5, SQLITE_STATIC), SQLITE_OK);
            CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
            CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
        }
        CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
        free(s40k);
        CHECK_EQ_INT(sqlite3_exec(db64, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
        tpd_check_parity(db64, "SELECT c, id FROM bigp", 2);
        CHECK_EQ_INT(sqlite3_close(db64), SQLITE_OK);

        CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
    }

    /* 2. File-backed RO (.Window) + RW index range scan, re-bind, DESC, NULL bounds,
     *    mid-batch index DML, ALTER TABLE / DROP TABLE mid-batch. */
    char path[544];
    make_temp_db(path, sizeof(path));
    sqlite3 *db = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(path, &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX | SQLITE_OPEN_NOFOLLOW, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "PRAGMA page_size = 4096;"
        "CREATE TABLE comp(id INTEGER PRIMARY KEY, a INT, b INT, c TEXT);"
        "CREATE INDEX idx_ab ON comp(a, b);"
        "CREATE TABLE dr(id INTEGER PRIMARY KEY, k INT, v TEXT);"
        "CREATE INDEX idx_dr ON dr(k DESC);"
        "BEGIN;", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *ins = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO comp VALUES(?1,?2,?3,?4)", -1, &ins, NULL), SQLITE_OK);
    for (int i = 1; i <= 500; i++) {
        char buf[32];
        int n = snprintf(buf, sizeof(buf), "c_%04d_payload_abcdef", i);
        int a = (i - 1) / 250;
        int b = (i - 1) % 250;
        if (a == 0 && b == 40) continue;
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 2, a), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 3, b), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(ins, 4, buf, n, SQLITE_TRANSIENT), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO dr VALUES(?1,?2,?3)", -1, &ins, NULL), SQLITE_OK);
    for (int i = 1; i <= 200; i++) {
        char buf[24];
        int n = snprintf(buf, sizeof(buf), "d_%04d", i);
        CHECK_EQ_INT(sqlite3_bind_int64(ins, 1, i), SQLITE_OK);
        if (i <= 5) CHECK_EQ_INT(sqlite3_bind_null(ins, 2), SQLITE_OK);
        else CHECK_EQ_INT(sqlite3_bind_int64(ins, 2, (i - 6) / 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(ins, 3, buf, n, SQLITE_TRANSIENT), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Read-only file scan (.Window + index need_keys==false). */
    sqlite3 *ro = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(path, &ro, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(ro, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    tpd_check_parity(ro, "SELECT c, b FROM comp", 2);
    tpd_check_parity(ro, "SELECT id, b FROM comp", 2);
    /* Warm pool once then re-check parity on resident index path. */
    tpd_check_parity(ro, "SELECT id, c FROM comp WHERE a = 0 AND b BETWEEN 0 AND 240", 2);
    tpd_check_parity(ro, "SELECT id, c FROM comp WHERE a = 0 AND b BETWEEN 0 AND 240", 2);
    tpd_check_parity(ro, "SELECT id, v FROM dr WHERE k BETWEEN 10 AND 80", 2);
    tpd_check_parity(ro, "SELECT id, v FROM dr WHERE k BETWEEN 10 AND 80", 2);
    tpd_check_parity(ro, "SELECT a, b FROM comp WHERE a = 0 AND b BETWEEN 0 AND 240", 2);
    tpd_check_parity(ro, "SELECT id, c FROM comp WHERE a = 0 AND b IN (5, 10, 15, 200)", 2);
    tpd_check_parity(ro, "SELECT id, c FROM comp WHERE a = 0 AND (b BETWEEN 5 AND 10 OR b BETWEEN 100 AND 120)", 2);
    tpd_check_parity(ro, "SELECT id, v FROM dr WHERE k IS NULL", 2);
    CHECK_EQ_INT(sqlite3_exec(ro, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(ro), SQLITE_OK);

    /* Read-write: index range re-bind (empty, 1 row, >129 rows) + mid-batch index DML. */
    CHECK_EQ_INT(sqlite3_open_v2(path, &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT id, b, c FROM comp WHERE a = ?1 AND b BETWEEN ?2 AND ?3", -1, &st, NULL), SQLITE_OK);
    /* Warm scan (>129 rows). */
    uint64_t cnt = 0;
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 240), SQLITE_OK);
    (void)tpd_digest(db, st, 3, &cnt);
    CHECK_EQ_INT((int)cnt, 240);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Re-bind empty. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 900), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 950), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Re-bind 1 row. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 10), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 10), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Re-bind NULL bound -> 0 rows. */
    CHECK_EQ_INT(sqlite3_bind_null(st, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Early break mid-batch (3 rows) + reset + rebind + full verify on index range. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 240), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 100), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 150), SQLITE_OK);
    (void)tpd_digest(db, st, 3, &cnt);
    CHECK_EQ_INT((int)cnt, 51);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Covering index parameterized re-bind. */
    {
        sqlite3_stmt *cov = NULL;
        CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT a, b FROM comp WHERE a = ?1 AND b BETWEEN ?2 AND ?3", -1, &cov, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(cov, 1, 0), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(cov, 2, 10), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(cov, 3, 190), SQLITE_OK);
        uint64_t cc = 0;
        (void)tpd_digest(db, cov, 2, &cc);
        CHECK_EQ_INT((int)cc, 180);
        CHECK_EQ_INT(sqlite3_finalize(cov), SQLITE_OK);
    }
    /* sqlite3_clear_bindings: mid-batch returns SQLITE_MISUSE; post-reset clears to NULL. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 240), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_MISUSE);
    CHECK_EQ_I64(sqlite3_column_int64(st, 1), 2);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_I64(sqlite3_column_int64(st, 1), 3);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    /* Re-bind only ?2 and ?3; ?1 must be NULL so 0 rows match. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 0), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 240), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 0), SQLITE_OK);
    /* Re-bind 10..200, step 4 rows (into batch), then INSERT/DELETE/UPDATE indexed rows! */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 2, 10), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 200), SQLITE_OK);
    for (int i = 0; i < 4; i++) {
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_I64(sqlite3_column_int64(st, 1), 10 + i);
    }
    CHECK_EQ_INT(sqlite3_exec(db,
        "INSERT INTO comp VALUES(999, 0, 40, 'ins40');"
        "DELETE FROM comp WHERE a = 0 AND b = 50;"
        "UPDATE comp SET c = 'upd60' WHERE a = 0 AND b = 60;",
        NULL, NULL, NULL), SQLITE_OK);
    int64_t last_b = 13;
    int saw40 = 0, saw50 = 0, saw60 = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        int64_t bv = sqlite3_column_int64(st, 1);
        CHECK(bv > last_b);
        if (bv == 40) saw40 = 1;
        if (bv == 50) saw50 = 1;
        if (bv == 60) {
            const unsigned char *s = sqlite3_column_text(st, 2);
            CHECK(s != NULL && strcmp((const char *)s, "upd60") == 0);
            saw60 = 1;
        }
        last_b = bv;
    }
    CHECK(saw40 && !saw50 && saw60 && last_b == 200);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
    cleanup_temp_db();
}
static void test_w11_eager_done_and_batch_step(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *sp = NULL;
    sqlite3_stmt *sj = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE wr(k TEXT PRIMARY KEY, v INT, pad TEXT) WITHOUT ROWID;"
        "CREATE TABLE t1(a INT PRIMARY KEY, c INT);"
        "CREATE TABLE t2(a INT PRIMARY KEY, b INT);"
        "INSERT INTO wr VALUES('k000001', 10, 'alpha'),('k000002', 20, 'beta'),('k000003', 30, 'gamma');"
        "INSERT INTO t1 VALUES(1,100),(2,200),(3,300);"
        "INSERT INTO t2 VALUES(1,1),(2,2),(3,3);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT v, pad FROM wr WHERE k=?1", -1, &sp, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT t1.a, t1.c FROM t1, t2 WHERE t1.a=t2.b AND t2.a BETWEEN ?1 AND ?2 ORDER BY t1.a",
        -1, &sj, NULL), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    /* Warm has_seen_row on both statements, then exercise eager-done CLEAN_DONE path. */
    for (int i = 1; i <= 3; i++) {
        char key[8];
        snprintf(key, sizeof(key), "k%06d", i);
        CHECK_EQ_INT(sqlite3_bind_text(sp, 1, key, 7, SQLITE_TRANSIENT), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(sp), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_stmt_busy(sp), 1);
        CHECK_EQ_INT(sqlite3_data_count(sp), 2);
        CHECK_EQ_INT((int)sqlite3_column_int64(sp, 0), i * 10);
        CHECK(sqlite3_column_text(sp, 1) != NULL);
        CHECK_EQ_INT(sqlite3_step(sp), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_stmt_busy(sp), 0);
        CHECK_EQ_INT(sqlite3_data_count(sp), 0);
        CHECK_EQ_INT(sqlite3_reset(sp), SQLITE_OK);
    }
    /* Binding while paused mid-batch on an eager-done point query must reenter and return SQLITE_MISUSE. */
    CHECK_EQ_INT(sqlite3_bind_text(sp, 1, "k000002", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sp), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_bind_text(sp, 1, "k000001", 7, SQLITE_STATIC), SQLITE_MISUSE);
    CHECK_EQ_INT((int)sqlite3_column_int64(sp, 0), 20);
    /* Stepping another query while sp is paused on row 0 must reenter cleanly and keep sp readable. */
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 2, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT((int)sqlite3_column_int64(sj, 1), 100);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT((int)sqlite3_column_int64(sj, 1), 200);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sj), SQLITE_OK);
    /* Finish sp after reenter. */
    CHECK_EQ_INT(sqlite3_step(sp), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sp), SQLITE_OK);
    /* Re-run multi-row stored join on eager-done path across two consecutive executions. */
    for (int r = 0; r < 2; r++) {
        CHECK_EQ_INT(sqlite3_bind_int64(sj, 1, 2), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(sj, 2, 3), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_stmt_busy(sj), 1);
        CHECK_EQ_INT((int)sqlite3_column_int64(sj, 0), 2);
        CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
        CHECK_EQ_INT((int)sqlite3_column_int64(sj, 0), 3);
        CHECK_EQ_INT(sqlite3_step(sj), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_stmt_busy(sj), 0);
        CHECK_EQ_INT(sqlite3_reset(sj), SQLITE_OK);
    }
    /* Early reset mid-batch on eager-done row and miss query. */
    CHECK_EQ_INT(sqlite3_bind_text(sp, 1, "k000003", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sp), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sp), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_busy(sp), 0);
    CHECK_EQ_INT(sqlite3_bind_text(sp, 1, "k999999", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sp), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sp), SQLITE_OK);
    /* Early finalize mid-batch on eager-done row. */
    CHECK_EQ_INT(sqlite3_bind_text(sp, 1, "k000001", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sp), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_finalize(sp), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sj), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);

    /* Autocommit, sqlite3_interrupt, sqlite3_clear_bindings, write/COMMIT, sqlite3_close SQLITE_BUSY,
     * txn_state/changes/last_insert_rowid, column-type conversions, and >2048 B bind overflow while paused. */
    sqlite3_stmt *sa = NULL;
    sqlite3_stmt *sb = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT v, pad FROM wr WHERE k=?1", -1, &sa, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT v, pad FROM wr WHERE k=?1", -1, &sb, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT t1.a, t1.c FROM t1, t2 WHERE t1.a=t2.b AND t2.a BETWEEN ?1 AND ?2 ORDER BY t1.a",
        -1, &sj, NULL), SQLITE_OK);
    /* Warm has_seen_row and byte slab in autocommit. */
    for (int i = 0; i < 2; i++) {
        CHECK_EQ_INT(sqlite3_bind_text(sa, 1, "k000001", 7, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(sa), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(sa), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(sa), SQLITE_OK);
    }
    /* Column-type conversions on paused batch in autocommit. */
    CHECK_EQ_INT(sqlite3_bind_text(sa, 1, "k000002", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sa), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_type(sa, 0), SQLITE_INTEGER);
    CHECK_EQ_INT((int)sqlite3_column_double(sa, 0), 20);
    CHECK(strcmp((const char *)sqlite3_column_text(sa, 0), "20") == 0);
    CHECK_EQ_INT(sqlite3_column_bytes(sa, 1), 4);
    CHECK(sqlite3_column_value(sa, 1) != NULL);
    /* sqlite3_close returns SQLITE_BUSY while statements exist / paused. */
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_BUSY);
    /* sqlite3_txn_state / changes / last_insert_rowid while paused. */
    CHECK(sqlite3_txn_state(db, "main") >= SQLITE_TXN_NONE);
    (void)sqlite3_changes(db);
    (void)sqlite3_last_insert_rowid(db);
    /* sqlite3_clear_bindings while paused on sa. */
    CHECK_EQ_INT(sqlite3_clear_bindings(sa), SQLITE_MISUSE);
    CHECK_EQ_INT(sqlite3_step(sa), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sa), SQLITE_OK);

    /* >2048 B bind overflow on sb while sj is paused mid-batch inside a transaction. */
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 2, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sj), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 2, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT((int)sqlite3_column_int64(sj, 0), 1);
    char pad[300];
    memset(pad, 'p', sizeof(pad));
    for (int k = 0; k < 8; k++) {
        CHECK_EQ_INT(sqlite3_bind_text(sb, 1, pad, (int)sizeof(pad), SQLITE_STATIC), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_bind_text(sb, 1, "k000003", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sb), SQLITE_ROW);
    CHECK_EQ_INT((int)sqlite3_column_int64(sb, 0), 30);
    CHECK_EQ_INT(sqlite3_step(sb), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(sb), SQLITE_OK);
    /* Write + COMMIT while sj is still paused. */
    CHECK_EQ_INT(sqlite3_exec(db, "INSERT INTO wr VALUES('k000009', 90, 'omega')", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_changes(db), 1);
    /* Finish sj after concurrent activity. */
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sj), SQLITE_OK);
    /* sqlite3_interrupt while paused mid-batch on sj. */
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 2, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    sqlite3_interrupt(db);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_INTERRUPT);
    CHECK_EQ_INT(sqlite3_reset(sj), SQLITE_OK);
    /* COMMIT while sa is paused on an eager-done row. */
    CHECK_EQ_INT(sqlite3_bind_text(sa, 1, "k000001", 7, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sa), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_reset(sa), SQLITE_OK);
    /* Stale-catalog schema change while sj is paused mid-batch (reentered .Stored reader). */
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(sj, 2, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE z_w11(x INT)", NULL, NULL, NULL), SQLITE_BUSY);
    CHECK_EQ_INT(sqlite3_step(sj), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_reset(sj), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_finalize(sa), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sb), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(sj), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);

    /* Stale-catalog via implicit rollback (INSERT OR ROLLBACK) while eager-done .Stored reader is paused mid-batch. */
    {
        sqlite3 *sdb = NULL;
        sqlite3_stmt *ss = NULL;
        CHECK_EQ_INT(sqlite3_open_v2(":memory:", &sdb,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(sdb, "CREATE TABLE g(k INTEGER PRIMARY KEY); INSERT INTO g VALUES(1);", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_exec(sdb, "BEGIN; CREATE TABLE sc(id INTEGER PRIMARY KEY, v INT); INSERT INTO sc VALUES(1,10),(2,20),(3,30),(4,40);", NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_prepare_v2(sdb, "SELECT id, count(*) FROM sc GROUP BY id ORDER BY id", -1, &ss, NULL), SQLITE_OK);
        /* Warm has_seen_row */
        for (int i = 0; i < 4; i++) CHECK_EQ_INT(sqlite3_step(ss), SQLITE_ROW);
        CHECK_EQ_INT(sqlite3_step(ss), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(ss), SQLITE_OK);
        /* Pause on row 0 of eager-done batch */
        CHECK_EQ_INT(sqlite3_step(ss), SQLITE_ROW);
        CHECK_EQ_INT((int)sqlite3_column_int64(ss, 0), 1);
        /* Implicit rollback drops sc while ss is paused -> reenters reader, then drops table */
        CHECK_EQ_INT(sqlite3_exec(sdb, "INSERT OR ROLLBACK INTO g VALUES(1)", NULL, NULL, NULL), SQLITE_CONSTRAINT);
        /* Advancing ss past row 0 must see stale catalog and fail with SQLITE_BUSY (not silently return rows/DONE). */
        CHECK_EQ_INT(sqlite3_step(ss), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_reset(ss), SQLITE_BUSY);
        CHECK_EQ_INT(sqlite3_finalize(ss), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_close(sdb), SQLITE_OK);
    }

    /* FULLMUTEX mode eager-done batch step check. */
    sqlite3 *fm = NULL;
    sqlite3_stmt *fs = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &fm,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(fm,
        "CREATE TABLE k(id INT PRIMARY KEY, v INT); INSERT INTO k VALUES(1,11),(2,22);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(fm, "SELECT v FROM k WHERE id=?1", -1, &fs, NULL), SQLITE_OK);
    for (int i = 1; i <= 2; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(fs, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(fs), SQLITE_ROW);
        CHECK_EQ_INT((int)sqlite3_column_int64(fs, 0), i * 11);
        CHECK_EQ_INT(sqlite3_step(fs), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(fs), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(fs), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(fm), SQLITE_OK);
}
static void test_w12_last_pbinds_and_point_pack(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *st = NULL;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE t(a INT, b TEXT, c INT);"
        "CREATE TABLE big(id INTEGER PRIMARY KEY, k INT, pad TEXT);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO t VALUES(?1,?2,?3)", -1, &st, NULL), SQLITE_OK);
    /* Full rebind across multiple steps exercises last_pbinds swap. */
    for (int i = 1; i <= 5; i++) {
        char buf[16];
        snprintf(buf, sizeof(buf), "row_%d", i);
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(st, 2, buf, -1, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(st, 3, i * 10), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    /* expanded_sql must materialize the latest swapped last_pbinds. */
    char *exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "INSERT INTO t VALUES(5,'row_5',50)") == 0);
    sqlite3_free(exp);

    /* Full rebind -> partial rebind -> step -> expanded_sql retains untouched slots. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 9), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2, "nine", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 90), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2, "updated", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "INSERT INTO t VALUES(9,'updated',90)") == 0);
    sqlite3_free(exp);

    /* Duplicate bind index in one full batch: last write wins. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 100), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2, "dup", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 300), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 101), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "INSERT INTO t VALUES(101,'dup',300)") == 0);
    sqlite3_free(exp);

    /* clear_bindings discards last_pbinds cleanly. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 7), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2, "seven", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 70), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_clear_bindings(st), SQLITE_OK);
    exp = sqlite3_expanded_sql(st);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "INSERT INTO t VALUES(NULL,NULL,NULL)") == 0);
    sqlite3_free(exp);

    /* CREATE TABLE exercises Blood-side rebind; sqlite3_deserialize below exercises bs_reprepare_idle_stmts_locked. */
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 42), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st, 2, "reprep", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st, 3, 420), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE extra(x INT);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Serialize + deserialize exercises bs_reprepare_idle_stmts_locked with lazy last_pbinds (nparam = 5 > BS_INLINE_BINDS). */
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE t5(a INT, b TEXT, c INT, d TEXT, e INT);",
        NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *st5 = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO t5 VALUES(?1,?2,?3,?4,?5)", -1, &st5, NULL), SQLITE_OK);
    char tbuf[16];
    memcpy(tbuf, "alpha", 6);
    CHECK_EQ_INT(sqlite3_bind_int64(st5, 1, 11), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st5, 2, tbuf, 5, SQLITE_TRANSIENT), SQLITE_OK);
    memcpy(tbuf, "XXXXX", 6);
    CHECK_EQ_INT(sqlite3_bind_int64(st5, 3, 22), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(st5, 4, "beta", 4, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int64(st5, 5, 33), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st5), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st5), SQLITE_OK);
    sqlite3_int64 img_sz = 0;
    unsigned char *img = sqlite3_serialize(db, "main", &img_sz, 0);
    CHECK(img != NULL && img_sz > 0);
    CHECK_EQ_INT(sqlite3_deserialize(db, "main", img, img_sz, img_sz,
        SQLITE_DESERIALIZE_FREEONCLOSE), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st5), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st5), SQLITE_OK);
    exp = sqlite3_expanded_sql(st5);
    CHECK(exp != NULL);
    CHECK(strcmp(exp, "INSERT INTO t5 VALUES(11,'alpha',22,'beta',33)") == 0);
    sqlite3_free(exp);
    CHECK_EQ_INT(sqlite3_finalize(st5), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT count(*) FROM t5 WHERE a=11 AND b='alpha' AND c=22 AND d='beta' AND e=33",
        -1, &st5, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st5), SQLITE_ROW);
    CHECK_EQ_INT((int)sqlite3_column_int64(st5, 0), 2);
    CHECK_EQ_INT(sqlite3_finalize(st5), SQLITE_OK);

    /* 2-byte serial type point-pack via sqlite3_step (pad len 96 -> serial 205 >= 0x80). */
    char pad[97];
    memset(pad, 'Z', 96);
    pad[96] = '\0';
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO big VALUES(?1,?2,?3)", -1, &st, NULL), SQLITE_OK);
    for (int i = 1; i <= 4; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_int64(st, 2, i * 11), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_bind_text(st, 3, pad, 96, SQLITE_STATIC), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT k, pad FROM big WHERE id=?1", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "BEGIN", NULL, NULL, NULL), SQLITE_OK);
    for (int i = 1; i <= 4; i++) {
        CHECK_EQ_INT(sqlite3_bind_int64(st, 1, i), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
        CHECK_EQ_INT((int)sqlite3_column_int64(st, 0), i * 11);
        CHECK_EQ_INT(sqlite3_column_bytes(st, 1), 96);
        const unsigned char *p = sqlite3_column_text(st, 1);
        CHECK(p != NULL && memcmp(p, pad, 97) == 0);
        CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
        CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_bind_int64(st, 1, 999), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db, "COMMIT", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);

    /* Verify row count and reprepared duplicate row. */
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT count(*) FROM t WHERE a=42 AND b='reprep' AND c=420", -1, &st, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(st), SQLITE_ROW);
    CHECK_EQ_INT((int)sqlite3_column_int64(st, 0), 2);
    CHECK_EQ_INT(sqlite3_finalize(st), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void check_col_str(const char *got, const char *want) {
    if (!want) {
        CHECK(got == NULL);
    } else {
        CHECK(got != NULL && strcmp(got, want) == 0);
    }
}

static void run_schema_rebind_case(int mutex_flag) {
    sqlite3 *db = NULL;
    sqlite3_stmt *s = NULL;
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | mutex_flag;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, flags, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE fruit(name TEXT, price INT);"
        "INSERT INTO fruit VALUES('apple', 3);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT * FROM fruit", -1, &s, NULL), SQLITE_OK);

    /* Initial 2 columns + pointer stability across unchanged reset/step. */
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 2);
    CHECK_EQ_INT(sqlite3_data_count(s), 2);
    const char *n0 = sqlite3_column_name(s, 0);
    const char *n1 = sqlite3_column_name(s, 1);
    const char *d0 = sqlite3_column_decltype(s, 0);
    const char *d1 = sqlite3_column_decltype(s, 1);
    check_col_str(n0, "name");
    check_col_str(n1, "price");
    check_col_str(d0, "TEXT");
    check_col_str(d1, "INT");
    check_col_str((const char *)sqlite3_column_text(s, 0), "apple");
    check_col_str((const char *)sqlite3_column_text(s, 1), "3");
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK(sqlite3_column_name(s, 0) == n0);
    CHECK(sqlite3_column_name(s, 1) == n1);
    CHECK(sqlite3_column_decltype(s, 0) == d0);
    CHECK(sqlite3_column_decltype(s, 1) == d1);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* ALTER TABLE ADD COLUMN (2 -> 3): stale count before step, refreshed on step. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE fruit ADD COLUMN colour TEXT DEFAULT 'red';",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_column_count(s), 2);
    CHECK_EQ_INT(sqlite3_data_count(s), 0);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    CHECK_EQ_INT(sqlite3_data_count(s), 3);
    check_col_str(sqlite3_column_name(s, 0), "name");
    check_col_str(sqlite3_column_name(s, 1), "price");
    check_col_str(sqlite3_column_name(s, 2), "colour");
    check_col_str(sqlite3_column_decltype(s, 2), "TEXT");
    check_col_str((const char *)sqlite3_column_text(s, 2), "red");
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Same-width RENAME COLUMN updates cached name. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE fruit RENAME COLUMN price TO cost;",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    check_col_str(sqlite3_column_name(s, 0), "name");
    check_col_str(sqlite3_column_name(s, 1), "cost");
    check_col_str(sqlite3_column_name(s, 2), "colour");
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Same-width DROP/CREATE changes names and decltypes (including NULL sentinel). */
    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(x REAL, y, z BLOB);"
        "INSERT INTO fruit VALUES(1.5, 'mid', X'AB');",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    check_col_str(sqlite3_column_name(s, 0), "x");
    check_col_str(sqlite3_column_name(s, 1), "y");
    check_col_str(sqlite3_column_name(s, 2), "z");
    check_col_str(sqlite3_column_decltype(s, 0), "REAL");
    check_col_str(sqlite3_column_decltype(s, 1), NULL);
    check_col_str(sqlite3_column_decltype(s, 2), "BLOB");
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Same-width DROP/CREATE from NULL decltype back to typed column. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(x REAL, y INT, z BLOB);"
        "INSERT INTO fruit VALUES(2.5, 9, X'CD');",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    check_col_str(sqlite3_column_decltype(s, 1), "INT");
    CHECK_EQ_INT(sqlite3_column_int(s, 1), 9);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Shrink (3 -> 1). */
    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(id);"
        "INSERT INTO fruit VALUES(7);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 1);
    CHECK_EQ_INT(sqlite3_data_count(s), 1);
    check_col_str(sqlite3_column_name(s, 0), "id");
    check_col_str(sqlite3_column_decltype(s, 0), NULL);
    check_col_str((const char *)sqlite3_column_text(s, 0), "7");
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Empty SELECT * returning SQLITE_DONE refreshes metadata (1 -> 2). */
    CHECK_EQ_INT(sqlite3_exec(db,
        "DELETE FROM fruit;"
        "ALTER TABLE fruit ADD COLUMN note TEXT;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_column_count(s), 2);
    CHECK_EQ_INT(sqlite3_data_count(s), 0);
    check_col_str(sqlite3_column_name(s, 0), "id");
    check_col_str(sqlite3_column_name(s, 1), "note");
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Grow past BS_INLINE_COLS (2 -> 10) with heap-spilled >64 B text, shrink to 3, grow to 10. */
    char long_val[129];
    memset(long_val, 'q', 128);
    long_val[128] = '\0';
    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(c0,c1,c2,c3,c4,c5,c6,c7,c8,c9 TEXT);"
        "INSERT INTO fruit VALUES(0,1,2,3,4,5,6,7,8,printf('%.*c',128,'q'));",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 10);
    CHECK_EQ_INT(sqlite3_data_count(s), 10);
    check_col_str(sqlite3_column_name(s, 9), "c9");
    check_col_str(sqlite3_column_decltype(s, 9), "TEXT");
    check_col_str((const char *)sqlite3_column_text(s, 9), long_val);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(a, b, c);"
        "INSERT INTO fruit VALUES(10, 20, 30);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    check_col_str(sqlite3_column_name(s, 2), "c");
    CHECK_EQ_INT(sqlite3_column_int(s, 2), 30);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(k0,k1,k2,k3,k4,k5,k6,k7,k8,k9);"
        "INSERT INTO fruit VALUES(0,1,2,3,4,5,6,7,8,99);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 10);
    check_col_str(sqlite3_column_name(s, 9), "k9");
    CHECK_EQ_INT(sqlite3_column_int(s, 9), 99);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Failed step after rebind (before any error sets BS_FLAG_POISONED) refreshes metadata. */
    sqlite3_stmt *rf = NULL;
    CHECK_EQ_INT(sqlite3_exec(db, "CREATE TABLE rf(id INTEGER PRIMARY KEY, a TEXT, b INT);"
        " INSERT INTO rf VALUES(1, 'x', 10);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "INSERT INTO rf(id) VALUES(?1) RETURNING *", -1, &rf, NULL), SQLITE_OK);
    check_col_str(sqlite3_column_name(rf, 0), "id"); check_col_str(sqlite3_column_name(rf, 2), "b");
    CHECK_EQ_INT(sqlite3_exec(db, "DROP TABLE rf; CREATE TABLE rf(id INTEGER PRIMARY KEY, z REAL);"
        " INSERT INTO rf VALUES(1, 2.5);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(rf, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(rf), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_column_count(rf), 2);
    check_col_str(sqlite3_column_name(rf, 1), "z"); check_col_str(sqlite3_column_decltype(rf, 1), "REAL");
    CHECK(sqlite3_column_name(rf, 2) == NULL);
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_reset(rf), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_exec(db, "ALTER TABLE rf ADD COLUMN w BLOB;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(rf), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_column_count(rf), 3);
    check_col_str(sqlite3_column_name(rf, 2), "w"); check_col_str(sqlite3_column_decltype(rf, 2), "BLOB");
    CHECK_EQ_INT(sqlite3_errcode(db), SQLITE_CONSTRAINT);
    CHECK_EQ_INT(sqlite3_finalize(rf), SQLITE_CONSTRAINT);

    /* DROP TABLE -> step error -> reset (returns error) -> recreate -> step succeeds. */
    CHECK_EQ_INT(sqlite3_exec(db, "DROP TABLE fruit;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_ERROR);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE fruit(only_one INT); INSERT INTO fruit VALUES(42);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 1);
    check_col_str(sqlite3_column_name(s, 0), "only_one");
    CHECK_EQ_INT(sqlite3_column_int(s, 0), 42);
    CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
    s = NULL;

    /* DDL between sqlite3_prepare_v2 and the very first sqlite3_step. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit; CREATE TABLE fruit(a INT, b INT); INSERT INTO fruit VALUES(1, 2);",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT * FROM fruit", -1, &s, NULL), SQLITE_OK);
    check_col_str(sqlite3_column_name(s, 0), "a");
    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE fruit RENAME COLUMN a TO a2;"
        "ALTER TABLE fruit ADD COLUMN c INT DEFAULT 3;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_column_count(s), 2);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    check_col_str(sqlite3_column_name(s, 0), "a2");
    check_col_str(sqlite3_column_name(s, 2), "c");
    CHECK_EQ_INT(sqlite3_column_int(s, 2), 3);
    CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
    s = NULL;

    /* Parameterized SELECT *, ?1 survives schema change (incl. deferred reset / batch path). */
    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE fruit;"
        "CREATE TABLE fruit(id INT, name TEXT);"
        "INSERT INTO fruit VALUES(1, 'apple'),(2, 'pear');", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "SELECT *, ?1 FROM fruit WHERE id = ?2", -1, &s, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_parameter_count(s), 2);
    CHECK_EQ_INT(sqlite3_bind_text(s, 1, "tag", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 2, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Warm a second run on the batch/pending-bind path before ALTER TABLE. */
    CHECK_EQ_INT(sqlite3_bind_int(s, 2, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    check_col_str((const char *)sqlite3_column_text(s, 1), "pear");
    check_col_str((const char *)sqlite3_column_text(s, 2), "tag");
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE fruit ADD COLUMN colour TEXT DEFAULT 'green';",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 2, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_bind_parameter_count(s), 2);
    CHECK_EQ_INT(sqlite3_column_count(s), 4);
    check_col_str(sqlite3_column_name(s, 2), "colour");
    check_col_str((const char *)sqlite3_column_text(s, 2), "green");
    check_col_str((const char *)sqlite3_column_text(s, 3), "tag");
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Subsequent run after refresh uses the resized 4-column batch cleanly. */
    CHECK_EQ_INT(sqlite3_bind_int(s, 2, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 4);
    check_col_str((const char *)sqlite3_column_text(s, 1), "pear");
    check_col_str((const char *)sqlite3_column_text(s, 2), "green");
    check_col_str((const char *)sqlite3_column_text(s, 3), "tag");
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    /* Prepared ALTER TABLE statement (not sqlite3_exec) also refreshes sibling SELECT *. */
    sqlite3_stmt *alt = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "ALTER TABLE fruit ADD COLUMN qty INT DEFAULT 5", -1, &alt, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(alt), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(alt), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 5);
    check_col_str(sqlite3_column_name(s, 3), "qty");
    CHECK_EQ_INT(sqlite3_column_int(s, 3), 5);
    check_col_str((const char *)sqlite3_column_text(s, 4), "tag");
    /* sqlite3_stmt_readonly and sqlite3_clear_bindings across rebind. */
    CHECK_EQ_INT(sqlite3_stmt_readonly(s), 1);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_clear_bindings(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE fruit ADD COLUMN extra INT DEFAULT 7;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 2, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 6);
    CHECK_EQ_INT(sqlite3_column_int(s, 4), 7);
    CHECK_EQ_INT(sqlite3_column_type(s, 5), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(s, 1, "again", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE fruit ADD COLUMN extra2 INT DEFAULT 8;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_clear_bindings(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 2, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 7);
    CHECK_EQ_INT(sqlite3_column_int(s, 5), 8);
    CHECK_EQ_INT(sqlite3_column_type(s, 6), SQLITE_NULL);
    CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
    s = NULL;

    /* INSERT and UPDATE ... RETURNING * rebind across ALTER TABLE and DROP/CREATE. */
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE rt(a INT, b TEXT);", NULL, NULL, NULL), SQLITE_OK);
    sqlite3_stmt *ins = NULL, *upd = NULL;
    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "INSERT INTO rt(a, b) VALUES(?1, ?2) RETURNING *", -1, &ins, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_readonly(ins), 0);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "one", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(ins), 2);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_prepare_v2(db,
        "UPDATE rt SET b = ?1 WHERE a = ?2 RETURNING *", -1, &upd, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_stmt_readonly(upd), 0);
    CHECK_EQ_INT(sqlite3_bind_text(upd, 1, "uno", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(upd, 2, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(upd), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(upd), 2);
    CHECK_EQ_INT(sqlite3_step(upd), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(upd), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db,
        "ALTER TABLE rt ADD COLUMN c TEXT DEFAULT 'z';", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "two", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_stmt_readonly(ins), 0);
    CHECK_EQ_INT(sqlite3_column_count(ins), 3);
    check_col_str(sqlite3_column_name(ins, 2), "c");
    check_col_str((const char *)sqlite3_column_text(ins, 2), "z");
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_text(upd, 1, "dos", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(upd, 2, 2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(upd), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_stmt_readonly(upd), 0);
    CHECK_EQ_INT(sqlite3_column_count(upd), 3);
    check_col_str(sqlite3_column_name(upd, 2), "c");
    check_col_str((const char *)sqlite3_column_text(upd, 2), "z");
    CHECK_EQ_INT(sqlite3_step(upd), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(upd), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(db,
        "DROP TABLE rt; CREATE TABLE rt(a INT, b TEXT, d INT DEFAULT 9, e TEXT DEFAULT 'q');",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(ins, 1, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_text(ins, 2, "three", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_stmt_readonly(ins), 0);
    CHECK_EQ_INT(sqlite3_column_count(ins), 4);
    check_col_str(sqlite3_column_name(ins, 2), "d");
    check_col_str(sqlite3_column_name(ins, 3), "e");
    CHECK_EQ_INT(sqlite3_column_int(ins, 2), 9);
    check_col_str((const char *)sqlite3_column_text(ins, 3), "q");
    CHECK_EQ_INT(sqlite3_step(ins), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(ins), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_bind_text(upd, 1, "tres", -1, SQLITE_STATIC), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(upd, 2, 3), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(upd), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_stmt_readonly(upd), 0);
    CHECK_EQ_INT(sqlite3_column_count(upd), 4);
    check_col_str(sqlite3_column_name(upd, 2), "d");
    check_col_str(sqlite3_column_name(upd, 3), "e");
    CHECK_EQ_INT(sqlite3_column_int(upd, 2), 9);
    check_col_str((const char *)sqlite3_column_text(upd, 3), "q");
    CHECK_EQ_INT(sqlite3_step(upd), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_finalize(upd), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_finalize(ins), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

typedef struct rebind_race_ctx {
    sqlite3_stmt *stmt;
    atomic_int stop;
    atomic_uint_fast64_t sink;
} rebind_race_ctx;

static void *rebind_race_reader(void *arg) {
    rebind_race_ctx *ctx = (rebind_race_ctx *)arg;
    uint64_t acc = 0;
    static const int cols[] = { -1, 0, 1, 2, 5, 9, 10 };
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        acc += (uint64_t)sqlite3_column_count(ctx->stmt);
        acc += (uint64_t)sqlite3_data_count(ctx->stmt);
        acc += (uint64_t)sqlite3_stmt_readonly(ctx->stmt);
        for (size_t i = 0; i < sizeof(cols) / sizeof(cols[0]); i++) {
            int c = cols[i];
            acc += (uint64_t)sqlite3_column_type(ctx->stmt, c);
            acc += (uint64_t)sqlite3_column_int64(ctx->stmt, c);
            acc += (uint64_t)(sqlite3_column_double(ctx->stmt, c) != 0.0);
            acc += (uint64_t)sqlite3_column_bytes(ctx->stmt, c);
            acc += (uint64_t)(sqlite3_column_text(ctx->stmt, c) != NULL);
            acc += (uint64_t)(sqlite3_column_blob(ctx->stmt, c) != NULL);
            acc += (uint64_t)(sqlite3_column_name(ctx->stmt, c) != NULL);
            acc += (uint64_t)(sqlite3_column_decltype(ctx->stmt, c) != NULL);
            acc += (uint64_t)(sqlite3_column_value(ctx->stmt, c) != NULL);
        }
    }
    atomic_fetch_add_explicit(&ctx->sink, acc, memory_order_relaxed);
    return NULL;
}

static void test_schema_rebind_fullmutex_race(void) {
    sqlite3 *db = NULL;
    sqlite3_stmt *s = NULL;
    int f = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
    CHECK_EQ_INT(sqlite3_open_v2(":memory:", &db, f, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(db,
        "CREATE TABLE r(a INT, b REAL, c TEXT); INSERT INTO r VALUES(1, 2.5, 'hi');",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(db, "SELECT * FROM r", -1, &s, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);

    rebind_race_ctx ctx;
    ctx.stmt = s;
    atomic_init(&ctx.stop, 0);
    atomic_init(&ctx.sink, 0);
    pthread_t th[2];
    for (int i = 0; i < 2; i++) {
        CHECK_EQ_INT(pthread_create(&th[i], NULL, rebind_race_reader, &ctx), 0);
    }
    for (int it = 0; it < 150; it++) {
        CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);
        const char *ddl = (it % 3 == 0)
            ? "DROP TABLE r; CREATE TABLE r(a INT); INSERT INTO r VALUES(7);"
            : (it % 3 == 1)
            ? "DROP TABLE r; CREATE TABLE r(a INT, b REAL, c TEXT);"
              "INSERT INTO r VALUES(1, 2.5, 'hi');"
            : "DROP TABLE r; CREATE TABLE r(c0,c1,c2,c3,c4,c5,c6,c7,c8,c9 TEXT);"
              "INSERT INTO r VALUES(0,1,2,3,4,5,6,7,8,'ten');";
        CHECK_EQ_INT(sqlite3_exec(db, ddl, NULL, NULL, NULL), SQLITE_OK);
        CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
        int want = (it % 3 == 0) ? 1 : (it % 3 == 1) ? 3 : 10;
        CHECK_EQ_INT(sqlite3_column_count(s), want);
    }
    atomic_store_explicit(&ctx.stop, 1, memory_order_release);
    for (int i = 0; i < 2; i++) {
        CHECK_EQ_INT(pthread_join(th[i], NULL), 0);
    }
    CHECK(atomic_load_explicit(&ctx.sink, memory_order_relaxed) > 0);
    CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(db), SQLITE_OK);
}

static void test_schema_rebind_meta(void) {
    run_schema_rebind_case(SQLITE_OPEN_FULLMUTEX);
    run_schema_rebind_case(SQLITE_OPEN_NOMUTEX);

    /* Cross-connection DDL on a file DB (c1 write_epoch unchanged; tests batch fallback). */
    char path[544];
    make_temp_db(path, sizeof(path));

    sqlite3 *c1 = NULL, *c2 = NULL;
    sqlite3_stmt *s = NULL;
    int f = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOMUTEX | SQLITE_OPEN_NOFOLLOW;
    CHECK_EQ_INT(sqlite3_open_v2(path, &c1, f, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(c1, "PRAGMA journal_mode=WAL;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_open_v2(path, &c2, f, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(c1,
        "CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT);"
        "INSERT INTO items VALUES(1, 'box');", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(c1,
        "SELECT * FROM items WHERE id = ?1", -1, &s, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 2);
    check_col_str(sqlite3_column_name(s, 1), "name");
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(c2,
        "ALTER TABLE items ADD COLUMN tag TEXT DEFAULT 'ok';", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    check_col_str(sqlite3_column_name(s, 2), "tag");
    check_col_str((const char *)sqlite3_column_text(s, 2), "ok");
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_DONE);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);

    CHECK_EQ_INT(sqlite3_exec(c2,
        "ALTER TABLE items RENAME COLUMN name TO label;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 1, 1), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_step(s), SQLITE_ROW);
    CHECK_EQ_INT(sqlite3_column_count(s), 3);
    check_col_str(sqlite3_column_name(s, 1), "label");
    check_col_str((const char *)sqlite3_column_text(s, 1), "box");
    CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);

    /* Multi-row cross-connection WAL SELECT * batching across grow and shrink. */
    CHECK_EQ_INT(sqlite3_exec(c1,
        "DELETE FROM items;"
        "INSERT INTO items VALUES(1,'a','t'),(2,'b','t'),(3,'c','t'),(4,'d','t'),"
        "(5,'e','t'),(6,'f','t'),(7,'g','t'),(8,'h','t'),(9,'i','t'),(10,'j','t');",
        NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_prepare_v2(c1,
        "SELECT * FROM items WHERE id >= ?1 ORDER BY id", -1, &s, NULL), SQLITE_OK);
    for (int pass = 0; pass < 2; pass++) {
        CHECK_EQ_INT(sqlite3_bind_int(s, 1, 1), SQLITE_OK);
        int rows = 0;
        while (sqlite3_step(s) == SQLITE_ROW) {
            CHECK_EQ_INT(sqlite3_column_count(s), 3);
            rows++;
        }
        CHECK_EQ_INT(rows, 10);
        CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);
    }
    CHECK_EQ_INT(sqlite3_exec(c2,
        "ALTER TABLE items ADD COLUMN extra INT DEFAULT 99;", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 1, 1), SQLITE_OK);
    int rows = 0;
    while (sqlite3_step(s) == SQLITE_ROW) {
        CHECK_EQ_INT(sqlite3_column_count(s), 4);
        CHECK_EQ_INT(sqlite3_column_int(s, 3), 99);
        rows++;
    }
    CHECK_EQ_INT(rows, 10);
    CHECK_EQ_INT(sqlite3_reset(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_exec(c2,
        "DROP TABLE items; CREATE TABLE items(id INTEGER PRIMARY KEY);"
        "INSERT INTO items VALUES(1),(2),(3),(4);", NULL, NULL, NULL), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_bind_int(s, 1, 1), SQLITE_OK);
    rows = 0;
    while (sqlite3_step(s) == SQLITE_ROW) {
        CHECK_EQ_INT(sqlite3_column_count(s), 1);
        CHECK_EQ_INT(sqlite3_column_int(s, 0), rows + 1);
        rows++;
    }
    CHECK_EQ_INT(rows, 4);
    CHECK_EQ_INT(sqlite3_finalize(s), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(c2), SQLITE_OK);
    CHECK_EQ_INT(sqlite3_close(c1), SQLITE_OK);

    cleanup_temp_db();

    test_schema_rebind_fullmutex_race();
}

int main(void) {
    test_version_and_lifecycle();
    test_get_autocommit();
    test_allocator();
    test_open_uri_and_close();
    test_prepare_and_introspection();
    test_bind_and_columns();
    test_bind_destructors();
    test_exec_and_errors();
    test_real_clock();
    test_fullmutex_concurrent();
    test_nomutex_fastpath();
    test_named_params_and_expanded_sql();
    test_bind_text16();
    test_column_value();
    test_complete_and_strings();
    test_introspection_and_config();
    test_concurrency_mutex_clientdata();
    test_wal_serialize_memory();
    test_exec_limit_and_busy_contention();
    test_tier2_stubs();
    test_batch_drain();
    test_bind_batch();
    test_row_fast_and_deferred_reset();
    test_pull_index_drain();
    test_w11_eager_done_and_batch_step();
    test_w12_last_pbinds_and_point_pack();
    test_schema_rebind_meta();
    printf("PASS abi (%d checks)\n", g_checks);
    return 0;
}

#endif
