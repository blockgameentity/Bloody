#if !defined(_XOPEN_SOURCE) || _XOPEN_SOURCE < 700
#undef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

#include "blood_sqlite.h"
#include "bsqlite_ext.h"

#ifdef BS_TEST_TRAP
extern void *bs_test_calloc(size_t nmemb, size_t size);
#define BS_CALLOC(n, s) bs_test_calloc((n), (s))
#else
#define BS_CALLOC(n, s) calloc((n), (s))
#endif

#define BS_EXPORT      __attribute__((visibility("default")))
#define BS_LIKELY(x)   __builtin_expect(!!(x), 1)
#define BS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define BS_COLD        __attribute__((cold, noinline))
#define BS_NOINLINE    __attribute__((noinline))

#define SQLITE_API BS_EXPORT
#include "sqlite3.h"

#define BS_INLINE_COLS   8
#define BS_INLINE_BINDS  4
#define BS_FREELIST_MAX  4
#define BS_ERRMSG_INLINE 256
#define BS_COL_INLINE    64
#define BS_ALLOC_HDR     16u
#define BS_ZERO_BUF_SIZE 4096u
#define BS_SHADOW_CAP    (64u * 1024u * 1024u)
#define BS_LIMIT_COUNT   12
#define BS_STATIC_MTX_N  12 /* SQLITE_MUTEX_STATIC_MAIN (2) .. STATIC_VFS3 (13) */
#define BS_INTERRUPT     (-9)

#define BS_FLAG_LOCKED       1u
#define BS_FLAG_TRAPPED      2u
#define BS_FLAG_ERRMSG_DIRTY 4u
#define BS_FLAG_BUSY_HANDLER 8u
#define BS_FLAG_INTERRUPTED  16u
#define BS_FLAG_POISONED     32u

#define BS_POISON_CLEAN      0u
#define BS_POISON_PROBE      1u
#define BS_POISON_CONFIRMED  2u

#define BS_ROW_NONE   0u
#define BS_ROW_ONE    1u
#define BS_ROW_BATCH  2u
#define BS_ROW_ARMED  3u
#define BS_ROW_PLAIN  4u

#define BS_BATCH_MAX_ROWS   129u
#define BS_BATCH_MAX_COLS   32u
#define BS_BATCH_MAX_CELLS  512u
#define BS_BATCH_BYTES_CAP  32768u
#define BS_BATCH_MAX_MISSES 4u

#define BS_BATCH_MAT   0u
#define BS_BATCH_RANGE 1u

#define BS_DRAIN_FALLBACK_KEEP        0
#define BS_DRAIN_ROWS                 1
#define BS_DRAIN_INELIGIBLE           2
#define BS_DRAIN_ROWS_STEP_NEXT       3
#define BS_DRAIN_NEED_BYTES           4
#define BS_DRAIN_RANGE_ROWS           5
#define BS_DRAIN_RANGE_ROWS_STEP_NEXT 6
#define BS_DRAIN_RANGE_B1             7
#define BS_DRAIN_RANGE_B1_STEP_NEXT   8
#define BS_DRAIN_STALE                9
#define BS_DRAIN_ROWS_CLEAN_DONE      10

#define BS_STEP_READY      0u
#define BS_STEP_CLEAN_DONE 1u
#define BS_STEP_OTHER      2u

#define BS_PEND_BINDS      1u
#define BS_PEND_RESET      2u

#define BS_PBINDS_CAP           2048u
/* Must match priv const MAX_RETAINED: u64 = 134_217_728 in pkg/bsqlite/query/results.blood:52. */
#define BS_MAX_RETAINED         (128u * 1024u * 1024u)
_Static_assert(BS_MAX_RETAINED == 134217728u, "BS_MAX_RETAINED must match query/results.blood MAX_RETAINED");
_Static_assert(BS_PBINDS_CAP < BS_MAX_RETAINED, "BS_PBINDS_CAP must be smaller than BS_MAX_RETAINED");

#define BS_META_CLEAN           0u
#define BS_META_ARMED           1u
#define BS_META_DIRTY           2u

#define BS_BAS_RESET_FIRST      1u
#define BS_BAS_STEP             2u
#define BS_BAS_EAGER_DONE       4u
#define BS_BAS_OUT_APPLIED_MASK 0x0fffffffu
#define BS_BAS_OUT_RESET_DONE   0x10000000u
#define BS_BAS_OUT_CLEAN_DONE   0x20000000u
#define BS_BAS_OUT_REBOUND      0x40000000u

typedef struct bs_alloc_hdr {
    uint64_t size;
    uint64_t reserved; /* 1 if tracked in bs_mem_used, 0 otherwise */
} bs_alloc_hdr;

_Static_assert(sizeof(bs_alloc_hdr) == BS_ALLOC_HDR, "alloc header must be 16 bytes");
_Static_assert(BS_ALLOC_HDR % _Alignof(max_align_t) == 0, "alloc header must preserve max_align_t");

struct sqlite3_value {
    sqlite3_stmt *stmt;
    int           col;
};

struct sqlite3_mutex {
    pthread_mutex_t mtx;
    int             is_static;
};

typedef struct bs_clientdata {
    char                 *name;
    void                 *data;
    void                (*dtor)(void *);
    struct bs_clientdata *next;
} bs_clientdata;

typedef struct bs_bind_val {
    uint8_t type;        /* 0 or SQLITE_NULL..SQLITE_BLOB */
    uint8_t is_heap;     /* 1 if u.p is malloc-owned */
    uint8_t is_zeroblob; /* 1 if BLOB of len zero bytes */
    uint8_t too_big;     /* 1 if payload exceeded BS_SHADOW_CAP */
    size_t  len;
    size_t  cap;
    union {
        sqlite3_int64 i;
        double        d;
        uint8_t      *p;
    } u;
} bs_bind_val;

typedef struct bs_bind_dtor {
    void                   *ptr;
    sqlite3_destructor_type xDel;
} bs_bind_dtor;

typedef struct bs_col_buf {
    uint8_t             *ptr;       /* NULL until first fetch, then inline_buf or heap */
    uint64_t             len;       /* byte length excluding trailing NUL */
    uint64_t             cap;       /* usable capacity excluding trailing NUL */
    uint64_t             row_epoch; /* matches stmt->row_epoch when valid */
    uint8_t              type;      /* 0=unfetched, 1..5=SQLITE_INTEGER..SQLITE_NULL */
    struct sqlite3_value val;       /* embedded unprotected sqlite3_value */
    uint8_t              inline_buf[BS_COL_INLINE];
} bs_col_buf;

typedef struct bs_row_batch {
    uint32_t  pos;
    uint32_t  len;
    uint32_t  row_off;
    uint32_t  ncol;
    uint32_t  max_rows;
    uint8_t   eof;
    uint8_t   kind;
    uint8_t   rb_base;
    uint8_t   pad;
    uint64_t  write_epoch;
    uint8_t  *bytes;
    uint64_t  vals[BS_BATCH_MAX_CELLS];
    uint8_t   tags[BS_BATCH_MAX_CELLS];
    uint32_t  bytes_cap;
} bs_row_batch;

typedef struct bs_pending_binds {
    uint32_t len;
    uint32_t count;
    uint64_t mask;
    uint8_t  buf[BS_PBINDS_CAP];
} bs_pending_binds;

struct sqlite3_stmt {
    /* Leading cache line: hot-path fields touched by step/bind/column_int64/reset. */
    uint64_t             handle;
    struct sqlite3      *db;
    uint64_t             row_epoch;
    int                  ncol;
    int                  nparam;
    uint8_t              on_row;
    uint8_t              col_dirty;
    uint8_t              ever_col_fetched;
    uint8_t              readonly;
    uint8_t              has_heap_binds;
    uint8_t              bind_oom;
    uint8_t              has_bind_dtors;
    uint8_t              batch_misses;
    bs_col_buf          *cols;
    bs_bind_val         *binds;
    int                  binds_cap;
    uint8_t              step_state;
    uint8_t              pending_flags;
    uint8_t              has_large_bind;
    uint8_t              has_seen_row;
    uint8_t              has_last_pbinds;
    uint8_t              meta_state;
    uint64_t             clean_done_epoch;
    uint64_t             retained_bytes;
    bs_bind_dtor        *bind_dtors;
    int                  bind_dtors_cap;
    int                  bind_dtors_active;
    struct sqlite3_stmt *prev;
    struct sqlite3_stmt *next;
    struct sqlite3_stmt *free_next;
    struct sqlite3_stmt *pr_prev;
    struct sqlite3_stmt *pr_next;
    char               **col_names;
    char               **col_decls;
    char               **param_names;
    char                *sql_text;
    bs_row_batch        *batch;
    bs_pending_binds    *pbinds;
    bs_pending_binds    *last_pbinds;
    bs_bind_val          inline_binds[BS_INLINE_BINDS];
    bs_col_buf           inline_cols[BS_INLINE_COLS];
};

struct sqlite3 {
    /* Leading cache line: hot-path fields read on every statement operation. */
    uint64_t             handle;       /* 0 for failed-open zombie carrying errmsg */
    _Atomic uint8_t      fast_flags;   /* LOCKED|TRAPPED|ERRMSG_DIRTY|BUSY_HANDLER|INTERRUPTED|POISONED */
    uint8_t              locked;       /* 0 if NOMUTEX, 1 if FULLMUTEX/default */
    uint8_t              ext_codes;    /* 1 if extended result codes enabled */
    uint8_t              zombie;       /* 1 after sqlite3_close_v2 with live stmts */
    uint8_t              readonly;     /* 1 if opened read-only */
    uint8_t              trapped;      /* 1 once a Blood trap fires on this handle */
    uint8_t              errmsg_dirty; /* 0 => "not an error" literal */
    uint8_t              mtx_inited;   /* 1 if db_mtx was initialized */
    int                  last_primary;
    int                  last_extended;
    int                  last_err_off;
    int                  stmt_freelist_len;
    int                  busy_timeout_ms;
    uint32_t             exec_depth;   /* active sqlite3_exec callback invocations */
    struct sqlite3_stmt *stmts_head;
    struct sqlite3_stmt *stmt_freelist;
    struct sqlite3_stmt *pending_reset_head;
    struct sqlite3_stmt *deferred_done_stmt;
    uint64_t             write_epoch;  /* bumped on any DML/DDL/tx/exec mutation */
    uint64_t             reset_epoch;  /* bumped on any state transition invalidating CLEAN_DONE */
    uint8_t              poisoned;     /* 0=clean, 1=probe pending, 2=confirmed poisoned */
    struct sqlite3_mutex db_mtx;
    int                (*busy_handler)(void *, int);
    void                *busy_arg;
    bs_clientdata       *clientdata;
    void                *deser_buf;    /* owned by sqlite3_free on close/replace */
    int                  limits[BS_LIMIT_COUNT];
    char                *filename;
    char                *errmsg;       /* points to errmsg_inline or heap spill */
    size_t               errmsg_cap;
    char                 errmsg_inline[BS_ERRMSG_INLINE];
};

static const int bs_default_limits[BS_LIMIT_COUNT] = {
    67108864,  /* SQLITE_LIMIT_LENGTH (MAX_BUFFERED_RECORD) */
    1048576,   /* SQLITE_LIMIT_SQL_LENGTH (MAX_SQL_BYTES) */
    2000,      /* SQLITE_LIMIT_COLUMN */
    96,        /* SQLITE_LIMIT_EXPR_DEPTH (MAX_EXPR_DEPTH) */
    500,       /* SQLITE_LIMIT_COMPOUND_SELECT */
    250000000, /* SQLITE_LIMIT_VDBE_OP */
    127,       /* SQLITE_LIMIT_FUNCTION_ARG */
    0,         /* SQLITE_LIMIT_ATTACHED */
    50000,     /* SQLITE_LIMIT_LIKE_PATTERN_LENGTH */
    32766,     /* SQLITE_LIMIT_VARIABLE_NUMBER */
    100,       /* SQLITE_LIMIT_TRIGGER_DEPTH */
    0,         /* SQLITE_LIMIT_WORKER_THREADS */
};

static char bs_empty_decl_sentinel[1] = "";
static const unsigned char bs_empty_text[1] = "";
static const uint8_t bs_zero_buf[BS_ZERO_BUF_SIZE] = {0};

static inline int bs_is_space(unsigned char c);
static inline int bs_is_digit(unsigned char c);

static _Atomic int      bs_initialized    = 0;
static _Atomic int      bs_threading_mode = SQLITE_CONFIG_SERIALIZED;
static _Atomic int      bs_memstatus      = 1;
static _Atomic uint64_t bs_mem_used       = 0;
static _Atomic uint64_t bs_mem_high       = 0;

static pthread_mutex_t bs_config_mtx = PTHREAD_MUTEX_INITIALIZER;
static void (*bs_log_fn)(void *, int, const char *) = NULL;
static void  *bs_log_arg = NULL;

static pthread_once_t bs_static_mtx_once = PTHREAD_ONCE_INIT;
static struct sqlite3_mutex bs_static_mtx[BS_STATIC_MTX_N];

static void __attribute__((constructor)) bs_shim_init(void) {
    (void)blood_thread_enter();
#if defined(__APPLE__)
    Dl_info info;
    if (dladdr((const void *)(uintptr_t)bs_shim_init, &info) && info.dli_fname) {
        (void)dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_NODELETE);
    }
#endif
}

static inline uint8_t bs_fast_flags(const sqlite3 *db) {
    return atomic_load_explicit(&db->fast_flags, memory_order_relaxed);
}

static inline int bs_has_pending_db(const sqlite3 *db) {
    return ((uintptr_t)db->pending_reset_head | (uintptr_t)db->deferred_done_stmt) != 0;
}

static inline void bs_flag_set(sqlite3 *db, uint8_t mask) {
    (void)atomic_fetch_or_explicit(&db->fast_flags, mask, memory_order_release);
}

static inline void bs_flag_clear(sqlite3 *db, uint8_t mask) {
    (void)atomic_fetch_and_explicit(&db->fast_flags, (uint8_t)~mask, memory_order_release);
}

static inline int bs_is_interrupted(const sqlite3 *db) {
    return (atomic_load_explicit(&db->fast_flags, memory_order_acquire) & BS_FLAG_INTERRUPTED) != 0;
}

static void bs_maybe_clear_interrupt_locked(sqlite3 *db) {
    if (!bs_is_interrupted(db)) return;
    db->reset_epoch++;
    for (sqlite3_stmt *s = db->stmts_head; s; s = s->next) {
        if (s->on_row) return;
    }
    bs_flag_clear(db, BS_FLAG_INTERRUPTED);
}

static inline void bs_lock(sqlite3 *db) {
    if (BS_UNLIKELY(db->locked)) {
        (void)pthread_mutex_lock(&db->db_mtx.mtx);
    }
}

static inline void bs_unlock(sqlite3 *db) {
    if (BS_UNLIKELY(db->locked)) {
        (void)pthread_mutex_unlock(&db->db_mtx.mtx);
    }
}

static inline int bs_ret_code(const sqlite3 *db) {
    return (db->ext_codes && db->last_extended != 0) ? db->last_extended : db->last_primary;
}

static inline int bs_map_primary(int32_t rc) {
    switch (rc) {
        case BSQLITE_OK:          return SQLITE_OK;
        case BSQLITE_ROW:         return SQLITE_ROW;
        case BSQLITE_DONE:        return SQLITE_DONE;
        case BSQLITE_SQL:         return SQLITE_ERROR;
        case BSQLITE_BUSY:        return SQLITE_BUSY;
        case BSQLITE_FILE_BUSY:   return SQLITE_BUSY;
        case BSQLITE_READONLY:    return SQLITE_READONLY;
        case BS_INTERRUPT:        return SQLITE_INTERRUPT;
        case BSQLITE_IO:          return SQLITE_IOERR;
        case BSQLITE_CORRUPT:     return SQLITE_CORRUPT;
        case BSQLITE_NOTFOUND:    return SQLITE_ERROR;
        case BSQLITE_FULL:        return SQLITE_FULL;
        case BSQLITE_CANTOPEN:    return SQLITE_CANTOPEN;
        case BSQLITE_LIMIT:       return SQLITE_TOOBIG;
        case BSQLITE_CONSTRAINT:  return SQLITE_CONSTRAINT;
        case BSQLITE_MISMATCH:    return SQLITE_MISMATCH;
        case BSQLITE_MISUSE:      return SQLITE_MISUSE;
        case BSQLITE_RANGE:       return SQLITE_RANGE;
        case BSQLITE_NOTADB:      return SQLITE_NOTADB;
        case BSQLITE_PIPE:        return SQLITE_IOERR;
        case BSQLITE_UNSUPPORTED:
        case BSQLITE_TX:
        case BSQLITE_AMBIGUOUS:
        case BSQLITE_OVERFLOW:
        case BSQLITE_TRUNCATED:
        default:                  return SQLITE_ERROR;
    }
}

BS_COLD static void bs_set_err_str(sqlite3 *db, int primary, int extended, int err_off,
                                   const char *msg, size_t len) {
    if (!db) return;
    if (!msg) {
        msg = "";
        len = 0;
    }
    if (len < sizeof(db->errmsg_inline)) {
        if (len > 0) memmove(db->errmsg_inline, msg, len);
        db->errmsg_inline[len] = '\0';
        if (db->errmsg != db->errmsg_inline) {
            if (len + 1 <= db->errmsg_cap) {
                if (len > 0) memmove(db->errmsg, db->errmsg_inline, len);
                db->errmsg[len] = '\0';
            } else {
                free(db->errmsg);
                db->errmsg = db->errmsg_inline;
                db->errmsg_cap = sizeof(db->errmsg_inline);
            }
        }
    } else if (len < SIZE_MAX) {
        if (len + 1 > db->errmsg_cap) {
            char *nb = (char *)malloc(len + 1);
            if (nb) {
                if (len > 0) memcpy(nb, msg, len);
                nb[len] = '\0';
                if (db->errmsg != db->errmsg_inline) free(db->errmsg);
                db->errmsg = nb;
                db->errmsg_cap = len + 1;
            } else {
                size_t copy_len = db->errmsg_cap - 1;
                if (copy_len > 0) memmove(db->errmsg, msg, copy_len);
                db->errmsg[copy_len] = '\0';
            }
        } else {
            if (len > 0) memmove(db->errmsg, msg, len);
            db->errmsg[len] = '\0';
        }
    }
    db->last_primary = primary;
    db->last_extended = (extended != 0) ? extended : primary;
    db->last_err_off = err_off;
    db->errmsg_dirty = 1;
    db->reset_epoch++;
    if (!db->locked) bs_flag_set(db, BS_FLAG_ERRMSG_DIRTY);
}

BS_COLD static int bs_set_simple_err(sqlite3 *db, int primary, const char *msg) {
    if (!msg) msg = sqlite3_errstr(primary);
    bs_set_err_str(db, primary, primary, -1, msg, strlen(msg));
    return primary;
}

BS_COLD static void bs_clear_err_slow(sqlite3 *db) {
    db->errmsg_dirty = 0;
    db->reset_epoch++;
    if (!db->locked) bs_flag_clear(db, BS_FLAG_ERRMSG_DIRTY);
    db->last_primary = SQLITE_OK;
    db->last_extended = SQLITE_OK;
    db->last_err_off = -1;
}

static inline void bs_clear_err(sqlite3 *db) {
    if (BS_UNLIKELY(db->errmsg_dirty)) {
        bs_clear_err_slow(db);
    }
}

static inline void bs_mark_poison_probe(sqlite3 *db) {
    if (!db) return;
    if (db->poisoned == BS_POISON_CLEAN) {
        db->poisoned = BS_POISON_PROBE;
        db->reset_epoch++;
        if (!db->locked) bs_flag_set(db, BS_FLAG_POISONED);
    }
}

static inline void bs_clear_poison_probe(sqlite3 *db) {
    if (db->poisoned == BS_POISON_PROBE) {
        db->poisoned = BS_POISON_CLEAN;
        db->reset_epoch++;
        if (!db->locked) bs_flag_clear(db, BS_FLAG_POISONED);
    }
}

static inline void bs_mark_poisoned(sqlite3 *db) {
    if (!db) return;
    db->poisoned = BS_POISON_CONFIRMED;
    db->reset_epoch++;
    if (!db->locked) bs_flag_set(db, BS_FLAG_POISONED);
}

static inline void bs_maybe_mark_poisoned(sqlite3 *db, int primary) {
    int p = primary & 0xFF;
    if (BS_UNLIKELY(p == SQLITE_IOERR || p == SQLITE_CORRUPT || p == SQLITE_FULL ||
                    p == SQLITE_NOTADB || p == SQLITE_CANTOPEN)) {
        bs_mark_poisoned(db);
    }
}

BS_COLD static int bs_record_trap(sqlite3 *db) {
    const char *msg = blood_last_trap_msg();
    if (!msg || !msg[0]) msg = "internal bsqlite trap";
    if (db) {
        db->trapped = 1;
        if (!db->locked) bs_flag_set(db, BS_FLAG_TRAPPED);
        bs_set_err_str(db, SQLITE_INTERNAL, SQLITE_INTERNAL, -1, msg, strlen(msg));
    }
    return SQLITE_INTERNAL;
}

BS_COLD static int bs_record_err(sqlite3 *db, uint64_t src_handle, int32_t rc) {
    if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
        return bs_record_trap(db);
    }
    if (rc != BSQLITE_OK && rc != BSQLITE_ROW && rc != BSQLITE_DONE) {
        bs_mark_poison_probe(db);
    }
    if (rc == BSQLITE_BUSY) {
        return bs_set_simple_err(db, SQLITE_BUSY, "database is locked");
    }
    if (src_handle != 0) {
        int32_t primary = 0;
        int32_t extended = 0;
        int32_t err_off = -1;
        uint64_t needed = 0;
        uint8_t tmp[BS_ERRMSG_INLINE];
        int32_t erc = bsqlite_errinfo(src_handle, &primary, &extended, &err_off,
                                      tmp, sizeof(tmp) - 1, &needed);
        if (BS_UNLIKELY(erc == BSQLITE_TRAP)) {
            return bs_record_trap(db);
        }
        if (erc == BSQLITE_OK && primary != 0 &&
            (primary == rc || (rc == BSQLITE_TX && primary == BSQLITE_READONLY))) {
            int mp = bs_map_primary(primary);
            bs_maybe_mark_poisoned(db, mp);
            int me = (extended != 0) ? (int)extended : mp;
            if (needed < sizeof(tmp)) {
                bs_set_err_str(db, mp, me, (int)err_off, (const char *)tmp, (size_t)needed);
            } else if (needed < (uint64_t)SIZE_MAX) {
                uint8_t *big = (uint8_t *)malloc((size_t)needed + 1);
                if (big) {
                    uint64_t needed2 = 0;
                    int32_t erc2 = bsqlite_errinfo(src_handle, &primary, &extended, &err_off,
                                                   big, (size_t)needed, &needed2);
                    if (BS_UNLIKELY(erc2 == BSQLITE_TRAP)) {
                        free(big);
                        return bs_record_trap(db);
                    }
                    if (erc2 == BSQLITE_OK) {
                        size_t copy_len = (needed2 <= needed) ? (size_t)needed2 : (size_t)needed;
                        bs_set_err_str(db, mp, me, (int)err_off, (const char *)big, copy_len);
                    } else {
                        bs_set_err_str(db, mp, me, (int)err_off, (const char *)tmp, sizeof(tmp) - 1);
                    }
                    free(big);
                } else {
                    bs_set_err_str(db, mp, me, (int)err_off, (const char *)tmp, sizeof(tmp) - 1);
                }
            } else {
                bs_set_err_str(db, mp, me, (int)err_off, (const char *)tmp, sizeof(tmp) - 1);
            }
            return bs_ret_code(db);
        }
    }
    int mp = bs_map_primary(rc);
    bs_maybe_mark_poisoned(db, mp);
    return bs_set_simple_err(db, mp, sqlite3_errstr(mp));
}

BS_COLD static int bs_set_range(sqlite3 *db) {
    return bs_set_simple_err(db, SQLITE_RANGE, "column index out of range");
}

static char *bs_dup_errmsg(const sqlite3 *db) {
    const char *msg = (db && db->errmsg_dirty) ? db->errmsg : "not an error";
    size_t len = strlen(msg);
    char *out = (char *)sqlite3_malloc64((sqlite3_uint64)(len + 1));
    if (out) memcpy(out, msg, len + 1);
    return out;
}

static void bs_free_str_array(char **arr, int n) {
    if (!arr) return;
    for (int i = 0; i < n; i++) {
        if (arr[i] && arr[i] != bs_empty_decl_sentinel) {
            free(arr[i]);
        }
    }
    free(arr);
}

static inline void bs_stmt_refresh_large_bind(sqlite3_stmt *stmt) {
    stmt->has_large_bind = (uint8_t)(stmt->bind_oom ||
        stmt->retained_bytes > (uint64_t)(BS_MAX_RETAINED - BS_PBINDS_CAP));
}

static inline void bs_stmt_sub_retained(sqlite3_stmt *stmt, size_t n) {
    uint64_t u = (uint64_t)n;
    if (stmt->retained_bytes >= u) stmt->retained_bytes -= u;
    else stmt->retained_bytes = 0u;
    bs_stmt_refresh_large_bind(stmt);
}

static inline void bs_stmt_add_retained(sqlite3_stmt *stmt, size_t n) {
    uint64_t u = (uint64_t)n;
    if (u > UINT64_MAX - stmt->retained_bytes) stmt->retained_bytes = UINT64_MAX;
    else stmt->retained_bytes += u;
    bs_stmt_refresh_large_bind(stmt);
}

static void bs_bind_free_val(sqlite3_stmt *stmt, bs_bind_val *bv) {
    if ((bv->type == SQLITE_TEXT || bv->type == SQLITE_BLOB) && bv->len > 0) {
        bs_stmt_sub_retained(stmt, bv->len);
    }
    if (bv->is_heap) {
        free(bv->u.p);
        bv->u.p = NULL;
        bv->is_heap = 0;
        bv->cap = 0;
    }
    bv->is_zeroblob = 0;
    bv->too_big = 0;
    bv->len = 0;
    bv->type = SQLITE_NULL;
}

static inline int bs_is_custom_dtor(sqlite3_destructor_type xDel) {
    return xDel != SQLITE_STATIC && xDel != SQLITE_TRANSIENT;
}

static inline void bs_call_dtor(const void *ptr, sqlite3_destructor_type xDel) {
    if (ptr && bs_is_custom_dtor(xDel)) {
        xDel((void *)(uintptr_t)ptr);
    }
}

static inline void bs_run_dtor_entry(bs_bind_dtor d) {
    if (d.xDel && d.ptr) {
        d.xDel(d.ptr);
    }
}

static void bs_run_and_free_dtors(bs_bind_dtor *arr, int cap) {
    if (!arr) return;
    for (int i = 0; i < cap; i++) {
        bs_run_dtor_entry(arr[i]);
    }
    free(arr);
}

static inline bs_bind_dtor bs_bind_dtor_take_locked(sqlite3_stmt *stmt, int idx) {
    bs_bind_dtor old = {NULL, NULL};
    if (BS_UNLIKELY(stmt->bind_dtors != NULL && idx >= 1 && idx <= stmt->bind_dtors_cap)) {
        old = stmt->bind_dtors[idx - 1];
        if (old.xDel) {
            stmt->bind_dtors[idx - 1].ptr = NULL;
            stmt->bind_dtors[idx - 1].xDel = NULL;
            if (stmt->bind_dtors_active > 0) {
                stmt->bind_dtors_active--;
            }
            if (stmt->bind_dtors_active == 0) {
                stmt->has_bind_dtors = 0;
            }
        }
    }
    return old;
}

static bs_bind_dtor *bs_bind_dtors_ensure_locked(sqlite3_stmt *stmt, int idx) {
    if (idx < 1 || idx > stmt->nparam) return NULL;
    if (stmt->bind_dtors && idx <= stmt->bind_dtors_cap) {
        return &stmt->bind_dtors[idx - 1];
    }
    int need = stmt->nparam;
    if (idx > need) need = idx;
    bs_bind_dtor *arr = (bs_bind_dtor *)calloc((size_t)need, sizeof(bs_bind_dtor));
    if (!arr) return NULL;
    if (stmt->bind_dtors) {
        memcpy(arr, stmt->bind_dtors, (size_t)stmt->bind_dtors_cap * sizeof(bs_bind_dtor));
        free(stmt->bind_dtors);
    }
    stmt->bind_dtors = arr;
    stmt->bind_dtors_cap = need;
    return &stmt->bind_dtors[idx - 1];
}

static inline bs_bind_dtor *bs_bind_dtors_detach_all_locked(sqlite3_stmt *stmt, int *out_cap) {
    bs_bind_dtor *arr = stmt->bind_dtors;
    *out_cap = stmt->bind_dtors_cap;
    stmt->bind_dtors = NULL;
    stmt->bind_dtors_cap = 0;
    stmt->bind_dtors_active = 0;
    stmt->has_bind_dtors = 0;
    return arr;
}

static void bs_materialize_last_pbinds(sqlite3_stmt *stmt);

static void bs_clear_shadow_binds(sqlite3_stmt *stmt) {
    if (stmt->last_pbinds) {
        stmt->last_pbinds->len = 0u;
        stmt->last_pbinds->count = 0u;
        stmt->last_pbinds->mask = 0ULL;
    }
    stmt->has_last_pbinds = 0;
    if (stmt->binds && stmt->binds_cap > 0) {
        if (BS_UNLIKELY(stmt->has_heap_binds)) {
            for (int i = 0; i < stmt->binds_cap; i++) {
                if (stmt->binds[i].is_heap) {
                    free(stmt->binds[i].u.p);
                }
            }
            stmt->has_heap_binds = 0;
        }
        memset(stmt->binds, 0, (size_t)stmt->binds_cap * sizeof(bs_bind_val));
    }
    stmt->bind_oom = 0;
    stmt->retained_bytes = 0;
    stmt->has_large_bind = 0;
}

BS_NOINLINE static bs_bind_val *bs_ensure_bind_slot(sqlite3_stmt *stmt, int idx) {
    if (idx < 1 || idx > stmt->nparam) return NULL;
    if (stmt->binds && idx <= stmt->binds_cap) {
        return &stmt->binds[idx - 1];
    }
    if (stmt->bind_oom) {
        stmt->has_large_bind = 1;
        return NULL;
    }
    bs_bind_val *arr = (bs_bind_val *)BS_CALLOC((size_t)stmt->nparam, sizeof(bs_bind_val));
    if (!arr) {
        stmt->bind_oom = 1;
        stmt->has_large_bind = 1;
        return NULL;
    }
    stmt->binds = arr;
    stmt->binds_cap = stmt->nparam;
    return &stmt->binds[idx - 1];
}

BS_NOINLINE static void bs_bind_record_i64_slow(sqlite3_stmt *stmt, int idx, sqlite3_int64 val) {
    if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
    bs_bind_val *bv = bs_ensure_bind_slot(stmt, idx);
    if (!bv) return;
    if (bv->is_heap || bv->len != 0) bs_bind_free_val(stmt, bv);
    bv->type = SQLITE_INTEGER;
    bv->is_zeroblob = 0;
    bv->too_big = 0;
    bv->len = 0;
    bv->u.i = val;
}

static inline void bs_bind_record_i64(sqlite3_stmt *stmt, int idx, sqlite3_int64 val) {
    if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
    if (BS_LIKELY(stmt->binds != NULL && idx <= stmt->binds_cap)) {
        bs_bind_val *bv = &stmt->binds[idx - 1];
        if (BS_UNLIKELY(bv->is_heap || bv->len != 0)) bs_bind_free_val(stmt, bv);
        bv->type = SQLITE_INTEGER;
        bv->is_zeroblob = 0;
        bv->too_big = 0;
        bv->u.i = val;
        return;
    }
    bs_bind_record_i64_slow(stmt, idx, val);
}

static void bs_bind_record_null(sqlite3_stmt *stmt, int idx) {
    if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
    if (stmt->binds && idx >= 1 && idx <= stmt->binds_cap) {
        bs_bind_free_val(stmt, &stmt->binds[idx - 1]);
    }
}

static void bs_bind_record_dbl(sqlite3_stmt *stmt, int idx, double val) {
    if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
    bs_bind_val *bv = bs_ensure_bind_slot(stmt, idx);
    if (!bv) return;
    if (bv->is_heap || bv->len != 0) bs_bind_free_val(stmt, bv);
    bv->type = SQLITE_FLOAT;
    bv->is_zeroblob = 0;
    bv->too_big = 0;
    bv->len = 0;
    bv->u.d = val;
}

static void bs_bind_record_bytes(sqlite3_stmt *stmt, int idx, const void *data, size_t len,
                                 int is_text, int is_zeroblob) {
    if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
    bs_bind_val *bv = bs_ensure_bind_slot(stmt, idx);
    if (!bv) {
        if (stmt->bind_oom) stmt->has_large_bind = 1;
        return;
    }
    if (!is_zeroblob && len > 0 && len <= BS_SHADOW_CAP && bv->is_heap && len <= bv->cap &&
        (len == bv->cap || bv->cap <= 4096u || (bv->cap <= 65536u && len >= (bv->cap >> 1)))) {
        size_t old_len = (bv->type == SQLITE_TEXT || bv->type == SQLITE_BLOB) ? bv->len : 0u;
        memcpy(bv->u.p, data, len);
        bv->type = is_text ? SQLITE_TEXT : SQLITE_BLOB;
        bv->is_zeroblob = 0;
        bv->too_big = 0;
        bv->len = len;
        if (len != old_len) {
            if (len > old_len) bs_stmt_add_retained(stmt, len - old_len);
            else bs_stmt_sub_retained(stmt, old_len - len);
        }
        return;
    }
    bs_bind_free_val(stmt, bv);
    bv->type = is_text ? SQLITE_TEXT : SQLITE_BLOB;
    if (is_zeroblob) {
        bv->is_zeroblob = 1;
        bv->len = len;
        if (len > 0) bs_stmt_add_retained(stmt, len);
        return;
    }
    if (len == 0) {
        bv->len = 0;
        return;
    }
    if (len > BS_SHADOW_CAP) {
        bv->too_big = 1;
        bv->len = len;
        bs_stmt_add_retained(stmt, len);
        return;
    }
    size_t cap = (len < 64u) ? 64u : len;
    uint8_t *copy = (uint8_t *)malloc(cap);
    if (!copy) {
        bv->type = SQLITE_NULL;
        stmt->bind_oom = 1;
        stmt->has_large_bind = 1;
        return;
    }
    memcpy(copy, data, len);
    bv->u.p = copy;
    bv->len = len;
    bv->cap = cap;
    bv->is_heap = 1;
    stmt->has_heap_binds = 1;
    bs_stmt_add_retained(stmt, len);
}

static void bs_free_batch(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(stmt->batch != NULL)) {
        free(stmt->batch->bytes);
        free(stmt->batch);
        stmt->batch = NULL;
    }
}

static inline void bs_bump_row_epoch(sqlite3_stmt *stmt) {
    stmt->row_epoch++;
    if (BS_UNLIKELY(stmt->row_epoch == 0)) stmt->row_epoch = 1;
    stmt->col_dirty = 0;
}

static void bs_clear_col_slots(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(stmt->ever_col_fetched)) {
        for (int i = 0; i < stmt->ncol; i++) {
            bs_col_buf *slot = &stmt->cols[i];
            if (slot->ptr && slot->ptr != slot->inline_buf) {
                free(slot->ptr);
            }
            slot->ptr = NULL;
            slot->len = 0;
            slot->cap = 0;
            slot->row_epoch = 0;
            slot->type = 0;
        }
        stmt->ever_col_fetched = 0;
    }
}

static void bs_drop_col_meta(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(stmt->col_names != NULL)) {
        bs_free_str_array(stmt->col_names, stmt->ncol);
        stmt->col_names = NULL;
    }
    if (BS_UNLIKELY(stmt->col_decls != NULL)) {
        bs_free_str_array(stmt->col_decls, stmt->ncol);
        stmt->col_decls = NULL;
    }
}

static inline void bs_arm_meta_refresh(sqlite3_stmt *stmt) {
    if (stmt->meta_state == BS_META_CLEAN) stmt->meta_state = BS_META_ARMED;
}

static inline void bs_latch_rebound(sqlite3_stmt *stmt, uint32_t out_applied) {
    if (BS_UNLIKELY((out_applied & BS_BAS_OUT_REBOUND) != 0u)) {
        stmt->meta_state = BS_META_DIRTY;
    }
}

static int bs_reset_stmt_cols_locked(sqlite3_stmt *stmt, uint32_t new_ncols) {
    if (BS_UNLIKELY(new_ncols > (uint32_t)INT_MAX)) {
        return SQLITE_NOMEM;
    }
#if SIZE_MAX <= UINT32_MAX
    if (BS_UNLIKELY((size_t)new_ncols > SIZE_MAX / sizeof(bs_col_buf))) {
        return SQLITE_NOMEM;
    }
#endif
    bs_col_buf *new_cols = NULL;
    if (new_ncols > BS_INLINE_COLS) {
        new_cols = (bs_col_buf *)BS_CALLOC((size_t)new_ncols, sizeof(bs_col_buf));
        if (BS_UNLIKELY(!new_cols)) return SQLITE_NOMEM;
    }
    bs_drop_col_meta(stmt);
    bs_free_batch(stmt);
    stmt->batch_misses = 0;
    bs_clear_col_slots(stmt);
    bs_bump_row_epoch(stmt);
    if (stmt->cols != stmt->inline_cols) {
        free(stmt->cols);
    }
    if (new_cols) {
        stmt->cols = new_cols;
    } else {
        stmt->cols = stmt->inline_cols;
        if (new_ncols > 0) {
            memset(stmt->inline_cols, 0, (size_t)new_ncols * sizeof(bs_col_buf));
        }
    }
    stmt->ncol = (int)new_ncols;
    return SQLITE_OK;
}

BS_NOINLINE static int bs_refresh_stmt_meta_locked(sqlite3_stmt *stmt) {
    sqlite3 *db = stmt->db;
    uint32_t ro = 0, busy = 0, ncols = 0, nparams = 0;
    int32_t irc = bsqlite_stmt_info(stmt->handle, &ro, &busy, &ncols, &nparams);
    if (BS_UNLIKELY(irc != BSQLITE_OK)) {
        return bs_record_err(db, stmt->handle, irc);
    }
    (void)busy;
    (void)nparams;
    uint8_t new_ro = (ro != 0) ? 1 : 0;
    int old_ncol = stmt->ncol;
    if (BS_UNLIKELY(old_ncol < 0 || (uint32_t)old_ncol != ncols)) {
        int rrc = bs_reset_stmt_cols_locked(stmt, ncols);
        if (BS_UNLIKELY(rrc != SQLITE_OK)) {
            return bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        }
    } else {
        bs_drop_col_meta(stmt);
        bs_clear_col_slots(stmt);
        bs_bump_row_epoch(stmt);
    }
    stmt->readonly = new_ro;
    stmt->has_seen_row = 0;
    stmt->clean_done_epoch = 0;
    stmt->meta_state = BS_META_CLEAN;
    return SQLITE_OK;
}

static void bs_release_stmt_buffers(sqlite3_stmt *stmt) {
    if (stmt->db && stmt->db->deferred_done_stmt == stmt) stmt->db->deferred_done_stmt = NULL;
    bs_free_batch(stmt);
    if (BS_UNLIKELY(stmt->pbinds != NULL)) {
        free(stmt->pbinds);
        stmt->pbinds = NULL;
    }
    if (BS_UNLIKELY(stmt->last_pbinds != NULL)) {
        free(stmt->last_pbinds);
        stmt->last_pbinds = NULL;
    }
    stmt->has_last_pbinds = 0;
    stmt->meta_state = BS_META_CLEAN;
    stmt->pending_flags = 0;
    stmt->has_large_bind = 0;
    stmt->clean_done_epoch = 0;
    stmt->retained_bytes = 0;
    stmt->step_state = BS_STEP_READY;
    stmt->has_seen_row = 0;
    stmt->pr_prev = NULL;
    stmt->pr_next = NULL;
    bs_clear_col_slots(stmt);
    if (BS_UNLIKELY(stmt->cols != stmt->inline_cols)) {
        free(stmt->cols);
        stmt->cols = stmt->inline_cols;
    }
    bs_drop_col_meta(stmt);
    if (BS_UNLIKELY(stmt->param_names != NULL)) {
        bs_free_str_array(stmt->param_names, stmt->nparam);
        stmt->param_names = NULL;
    }
    if (BS_UNLIKELY(stmt->has_heap_binds)) {
        for (int i = 0; i < stmt->binds_cap; i++) {
            if (stmt->binds[i].is_heap) {
                free(stmt->binds[i].u.p);
            }
        }
        stmt->has_heap_binds = 0;
    }
    if (BS_UNLIKELY(stmt->binds && stmt->binds != stmt->inline_binds)) {
        free(stmt->binds);
    }
    stmt->binds = NULL;
    stmt->binds_cap = 0;
    stmt->bind_oom = 0;
    if (BS_UNLIKELY(stmt->bind_dtors != NULL)) {
        free(stmt->bind_dtors);
        stmt->bind_dtors = NULL;
    }
    stmt->bind_dtors_cap = 0;
    stmt->bind_dtors_active = 0;
    stmt->has_bind_dtors = 0;
    if (BS_UNLIKELY(stmt->sql_text != NULL)) {
        free(stmt->sql_text);
        stmt->sql_text = NULL;
    }
}

static void bs_destroy_db(sqlite3 *db) {
    bs_clientdata *cd;
    while ((cd = db->clientdata) != NULL) {
        db->clientdata = cd->next;
        if (cd->dtor && cd->data) {
            cd->dtor(cd->data);
        }
        free(cd->name);
        free(cd);
    }
    if (db->deser_buf) {
        sqlite3_free(db->deser_buf);
        db->deser_buf = NULL;
    }
    sqlite3_stmt *cur = db->stmt_freelist;
    while (cur) {
        sqlite3_stmt *next = cur->free_next;
        free(cur);
        cur = next;
    }
    if (db->errmsg && db->errmsg != db->errmsg_inline) {
        free(db->errmsg);
    }
    free(db->filename);
    if (db->mtx_inited) {
        (void)pthread_mutex_destroy(&db->db_mtx.mtx);
    }
    free(db);
}

/* ---------- Lifecycle & Version ---------- */

BS_EXPORT int sqlite3_initialize(void) {
    atomic_store_explicit(&bs_initialized, 1, memory_order_release);
    return SQLITE_OK;
}

BS_EXPORT int sqlite3_shutdown(void) {
    atomic_store_explicit(&bs_initialized, 0, memory_order_release);
    return SQLITE_OK;
}

BS_EXPORT int sqlite3_threadsafe(void) {
    return 1;
}

BS_EXPORT const char *sqlite3_libversion(void) {
    return SQLITE_VERSION;
}

BS_EXPORT int sqlite3_libversion_number(void) {
    return SQLITE_VERSION_NUMBER;
}

BS_EXPORT const char *sqlite3_sourceid(void) {
    return SQLITE_SOURCE_ID;
}

/* ---------- Allocator (16-byte aligned size header) ---------- */

static void bs_mem_note_add(uint64_t n) {
    uint64_t cur = atomic_fetch_add_explicit(&bs_mem_used, n, memory_order_relaxed) + n;
    uint64_t hi = atomic_load_explicit(&bs_mem_high, memory_order_relaxed);
    while (cur > hi && !atomic_compare_exchange_weak_explicit(
               &bs_mem_high, &hi, cur, memory_order_relaxed, memory_order_relaxed)) {
    }
}

static void bs_mem_note_sub(uint64_t n) {
    (void)atomic_fetch_sub_explicit(&bs_mem_used, n, memory_order_relaxed);
}

BS_EXPORT void *sqlite3_malloc64(sqlite3_uint64 n) {
    if (n == 0 || n > (sqlite3_uint64)(SIZE_MAX - BS_ALLOC_HDR)) {
        return NULL;
    }
    bs_alloc_hdr *h = (bs_alloc_hdr *)malloc((size_t)n + BS_ALLOC_HDR);
    if (!h) return NULL;
    int tracked = atomic_load_explicit(&bs_memstatus, memory_order_acquire) != 0;
    h->size = (uint64_t)n;
    h->reserved = tracked ? 1u : 0u;
    if (tracked) bs_mem_note_add((uint64_t)n);
    return (void *)(h + 1);
}

BS_EXPORT void *sqlite3_malloc(int n) {
    if (n <= 0) return NULL;
    return sqlite3_malloc64((sqlite3_uint64)n);
}

BS_EXPORT void *sqlite3_realloc64(void *p, sqlite3_uint64 n) {
    if (!p) return sqlite3_malloc64(n);
    if (n == 0) {
        sqlite3_free(p);
        return NULL;
    }
    if (n > (sqlite3_uint64)(SIZE_MAX - BS_ALLOC_HDR)) {
        return NULL;
    }
    bs_alloc_hdr *old_h = ((bs_alloc_hdr *)p) - 1;
    uint64_t old_sz = old_h->size;
    uint64_t was_tracked = old_h->reserved;
    bs_alloc_hdr *new_h = (bs_alloc_hdr *)realloc(old_h, (size_t)n + BS_ALLOC_HDR);
    if (!new_h) return NULL;
    new_h->size = (uint64_t)n;
    int now_tracked = atomic_load_explicit(&bs_memstatus, memory_order_acquire) != 0;
    if (was_tracked && now_tracked) {
        if ((uint64_t)n > old_sz) bs_mem_note_add((uint64_t)n - old_sz);
        else if (old_sz > (uint64_t)n) bs_mem_note_sub(old_sz - (uint64_t)n);
        new_h->reserved = 1u;
    } else if (was_tracked) {
        bs_mem_note_sub(old_sz);
        new_h->reserved = 0u;
    } else if (now_tracked) {
        bs_mem_note_add((uint64_t)n);
        new_h->reserved = 1u;
    } else {
        new_h->reserved = 0u;
    }
    return (void *)(new_h + 1);
}

BS_EXPORT void *sqlite3_realloc(void *p, int n) {
    if (n <= 0) {
        sqlite3_free(p);
        return NULL;
    }
    return sqlite3_realloc64(p, (sqlite3_uint64)n);
}

BS_EXPORT void sqlite3_free(void *p) {
    if (!p) return;
    bs_alloc_hdr *h = ((bs_alloc_hdr *)p) - 1;
    if (h->reserved) bs_mem_note_sub(h->size);
    free(h);
}

BS_EXPORT sqlite3_uint64 sqlite3_msize(void *p) {
    if (!p) return 0;
    return (sqlite3_uint64)(((const bs_alloc_hdr *)p) - 1)->size;
}

/* ---------- URI Parsing & Open / Close ---------- */

static int bs_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t bs_pct_decode(const char *src, size_t len, char *dst) {
    size_t out = 0;
    for (size_t i = 0; i < len; i++) {
        if (src[i] == '%' && i + 2 < len) {
            int hi = bs_hex_val(src[i + 1]);
            int lo = bs_hex_val(src[i + 2]);
            if (hi >= 0 && lo >= 0) {
                dst[out++] = (char)((hi << 4) | lo);
                i += 2;
                continue;
            }
        }
        dst[out++] = src[i];
    }
    dst[out] = '\0';
    return out;
}

static int bs_ascii_eq_ci(const char *a, size_t n, const char *lit) {
    size_t m = strlen(lit);
    if (n != m) return 0;
    for (size_t i = 0; i < n; i++) {
        char c = a[i];
        if (c >= 'A' && c <= 'Z') c = (char)(c + ('a' - 'A'));
        if (c != lit[i]) return 0;
    }
    return 1;
}

static int bs_parse_uri(sqlite3 *db, const char *uri, int orig_flags,
                        char **out_path, size_t *out_len, uint32_t *bs_flags) {
    const char *p = uri + 5; /* skip "file:" */
    if (p[0] == '/' && p[1] == '/') {
        const char *auth = p + 2;
        const char *slash = strchr(auth, '/');
        const char *q = strpbrk(auth, "?#");
        if (!slash || (q && q < slash)) {
            size_t alen = q ? (size_t)(q - auth) : strlen(auth);
            if (alen != 0 && !bs_ascii_eq_ci(auth, alen, "localhost")) {
                return bs_set_simple_err(db, SQLITE_ERROR, "invalid uri authority");
            }
            p = q ? q : (auth + alen);
        } else {
            size_t alen = (size_t)(slash - auth);
            if (alen != 0 && !bs_ascii_eq_ci(auth, alen, "localhost")) {
                return bs_set_simple_err(db, SQLITE_ERROR, "invalid uri authority");
            }
            p = slash;
        }
    }

    const char *frag = strchr(p, '#');
    const char *end = frag ? frag : (p + strlen(p));
    const char *qmark = (const char *)memchr(p, '?', (size_t)(end - p));
    size_t raw_path_len = qmark ? (size_t)(qmark - p) : (size_t)(end - p);

    char *decoded = (char *)malloc(raw_path_len + 1);
    if (!decoded) return bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
    size_t dlen = bs_pct_decode(p, raw_path_len, decoded);

    int orig_ro = (orig_flags & SQLITE_OPEN_READONLY) != 0;
    int orig_create = (orig_flags & SQLITE_OPEN_CREATE) != 0;

    if (qmark) {
        const char *qp = qmark + 1;
        while (qp < end) {
            const char *amp = (const char *)memchr(qp, '&', (size_t)(end - qp));
            const char *qend = amp ? amp : end;
            if (qend > qp) {
                const char *eq = (const char *)memchr(qp, '=', (size_t)(qend - qp));
                if (eq) {
                    size_t klen = (size_t)(eq - qp);
                    size_t vlen = (size_t)(qend - (eq + 1));
                    if (klen <= 64) {
                        char kbuf[65];
                        char vbuf[65];
                        size_t dk = bs_pct_decode(qp, klen, kbuf);
                        if (dk == 4 && memcmp(kbuf, "mode", 4) == 0) {
                            if (vlen > 64) {
                                free(decoded);
                                return bs_set_simple_err(db, SQLITE_ERROR, "no such mode");
                            }
                            size_t dv = bs_pct_decode(eq + 1, vlen, vbuf);
                            if (dv == 2 && memcmp(vbuf, "ro", 2) == 0) {
                                *bs_flags &= ~(uint32_t)(BSQLITE_OPEN_READWRITE | BSQLITE_OPEN_CREATE);
                                *bs_flags |= BSQLITE_OPEN_READONLY;
                            } else if (dv == 2 && memcmp(vbuf, "rw", 2) == 0) {
                                if (orig_ro) {
                                    free(decoded);
                                    return bs_set_simple_err(db, SQLITE_ERROR, "invalid uri mode");
                                }
                                *bs_flags &= ~(uint32_t)(BSQLITE_OPEN_READONLY | BSQLITE_OPEN_CREATE);
                                *bs_flags |= BSQLITE_OPEN_READWRITE;
                            } else if (dv == 3 && memcmp(vbuf, "rwc", 3) == 0) {
                                if (orig_ro || !orig_create) {
                                    free(decoded);
                                    return bs_set_simple_err(db, SQLITE_ERROR, "invalid uri mode");
                                }
                                *bs_flags &= ~(uint32_t)BSQLITE_OPEN_READONLY;
                                *bs_flags |= (BSQLITE_OPEN_READWRITE | BSQLITE_OPEN_CREATE);
                            } else if (dv == 6 && memcmp(vbuf, "memory", 6) == 0) {
                                *bs_flags |= BSQLITE_OPEN_MEMORY;
                            } else {
                                free(decoded);
                                return bs_set_simple_err(db, SQLITE_ERROR, "no such mode");
                            }
                        } else if (dk == 5 && memcmp(kbuf, "cache", 5) == 0) {
                            if (vlen > 64) {
                                free(decoded);
                                return bs_set_simple_err(db, SQLITE_ERROR, "no such cache mode");
                            }
                            size_t dv = bs_pct_decode(eq + 1, vlen, vbuf);
                            if (dv == 7 && memcmp(vbuf, "private", 7) == 0) {
                                /* Default private cache. */
                            } else if (dv == 6 && memcmp(vbuf, "shared", 6) == 0) {
                                free(decoded);
                                return bs_set_simple_err(db, SQLITE_ERROR,
                                                         "shared cache mode is not supported");
                            } else {
                                free(decoded);
                                return bs_set_simple_err(db, SQLITE_ERROR, "no such cache mode");
                            }
                        }
                    }
                }
            }
            if (!amp) break;
            qp = amp + 1;
        }
    }

    *out_path = decoded;
    *out_len = dlen;
    return SQLITE_OK;
}

static sqlite3 *bs_alloc_db(void) {
    sqlite3 *db = (sqlite3 *)calloc(1, sizeof(*db));
    if (!db) return NULL;
    atomic_init(&db->fast_flags, (uint8_t)0);
    memcpy(db->limits, bs_default_limits, sizeof(db->limits));
    db->errmsg = db->errmsg_inline;
    db->errmsg_cap = sizeof(db->errmsg_inline);
    db->errmsg_inline[0] = '\0';
    db->last_err_off = -1;
    db->db_mtx.is_static = 1;

    pthread_mutexattr_t attr;
    if (pthread_mutexattr_init(&attr) != 0) {
        free(db);
        return NULL;
    }
    if (pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE) != 0 ||
        pthread_mutex_init(&db->db_mtx.mtx, &attr) != 0) {
        (void)pthread_mutexattr_destroy(&attr);
        free(db);
        return NULL;
    }
    (void)pthread_mutexattr_destroy(&attr);
    db->mtx_inited = 1;
    return db;
}

BS_EXPORT int sqlite3_open_v2(const char *filename, sqlite3 **ppDb, int flags, const char *zVfs) {
    if (!ppDb) return SQLITE_MISUSE;
    *ppDb = NULL;
    atomic_store_explicit(&bs_initialized, 1, memory_order_release);

    sqlite3 *db = bs_alloc_db();
    if (!db) return SQLITE_NOMEM;

    int tmode = atomic_load_explicit(&bs_threading_mode, memory_order_acquire);
    if (tmode == SQLITE_CONFIG_SINGLETHREAD) {
        db->locked = 0;
    } else if (flags & SQLITE_OPEN_FULLMUTEX) {
        db->locked = 1;
    } else if (flags & SQLITE_OPEN_NOMUTEX) {
        db->locked = 0;
    } else {
        db->locked = (tmode == SQLITE_CONFIG_SERIALIZED) ? 1 : 0;
    }
    if (db->locked) bs_flag_set(db, BS_FLAG_LOCKED);
    db->ext_codes = (flags & SQLITE_OPEN_EXRESCODE) ? 1 : 0;

    if (zVfs && zVfs[0] != '\0' && strcmp(zVfs, "unix") != 0) {
        int rc = bs_set_simple_err(db, SQLITE_ERROR, "no such vfs");
        *ppDb = db;
        return rc;
    }

    int ro = (flags & SQLITE_OPEN_READONLY) != 0;
    int rw = (flags & SQLITE_OPEN_READWRITE) != 0;
    int create = (flags & SQLITE_OPEN_CREATE) != 0;
    if (ro == rw || (ro && create)) {
        int rc = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        *ppDb = db;
        return rc;
    }
    if (flags & SQLITE_OPEN_SHAREDCACHE) {
        int rc = bs_set_simple_err(db, SQLITE_ERROR, "shared cache mode is not supported");
        *ppDb = db;
        return rc;
    }

    uint32_t bs_flags = BSQLITE_OPEN_REAL_CLOCK;
    if (ro) bs_flags |= BSQLITE_OPEN_READONLY;
    if (rw) bs_flags |= BSQLITE_OPEN_READWRITE;
    if (create) bs_flags |= BSQLITE_OPEN_CREATE;
    if (flags & SQLITE_OPEN_MEMORY) bs_flags |= BSQLITE_OPEN_MEMORY;
    if (flags & SQLITE_OPEN_NOFOLLOW) bs_flags |= BSQLITE_OPEN_NOFOLLOW;

    const char *raw = filename ? filename : "";
    char *owned_path = NULL;
    const char *path = raw;
    size_t path_len = strlen(raw);

    if ((flags & SQLITE_OPEN_URI) && path_len >= 5 && memcmp(raw, "file:", 5) == 0) {
        int urc = bs_parse_uri(db, raw, flags, &owned_path, &path_len, &bs_flags);
        if (urc != SQLITE_OK) {
            *ppDb = db;
            return urc;
        }
        path = owned_path;
    }

    if (path_len == 0 && !(bs_flags & BSQLITE_OPEN_MEMORY)) {
        bs_flags |= BSQLITE_OPEN_TEMP;
    }

    int is_mem = ((bs_flags & (BSQLITE_OPEN_MEMORY | BSQLITE_OPEN_TEMP)) != 0) ||
                 (path_len == 8 && memcmp(path, ":memory:", 8) == 0) ||
                 path_len == 0;
    if (!is_mem && !(bs_flags & BSQLITE_OPEN_NOFOLLOW) &&
        memchr(path, '\0', path_len) == NULL) {
        struct stat st;
        if (lstat(path, &st) == 0 && S_ISLNK(st.st_mode)) {
            char *resolved = realpath(path, NULL);
            if (resolved) {
                free(owned_path);
                owned_path = resolved;
                path = resolved;
                path_len = strlen(resolved);
            } else if (errno == ENOMEM) {
                free(owned_path);
                bs_destroy_db(db);
                return SQLITE_NOMEM;
            }
        }
    }
    if (!is_mem) {
        db->filename = (char *)malloc(path_len + 1);
        if (!db->filename) {
            free(owned_path);
            bs_destroy_db(db);
            return SQLITE_NOMEM;
        }
        memcpy(db->filename, path, path_len);
        db->filename[path_len] = '\0';
    }

    uint64_t h = 0;
    uint8_t err_buf[BS_ERRMSG_INLINE];
    uint64_t err_len = 0;
    static const uint8_t empty_byte[1] = {0};
    const uint8_t *path_ptr = (path_len > 0) ? (const uint8_t *)path : empty_byte;
    int32_t rc = bsqlite_open_v2(path_ptr, path_len, bs_flags, &h,
                                 err_buf, sizeof(err_buf) - 1, &err_len);
    free(owned_path);

    if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
        int ret = bs_record_trap(db);
        *ppDb = db;
        return ret;
    }
    if (rc != BSQLITE_OK) {
        int mp = bs_map_primary(rc);
        if (err_len > 0) {
            size_t copy_len = (err_len < sizeof(err_buf)) ? (size_t)err_len : (sizeof(err_buf) - 1);
            bs_set_err_str(db, mp, mp, -1, (const char *)err_buf, copy_len);
        } else {
            (void)bs_set_simple_err(db, mp, sqlite3_errstr(mp));
        }
        db->handle = 0;
        *ppDb = db;
        return mp;
    }

    db->handle = h;
    db->readonly = (bs_flags & BSQLITE_OPEN_READONLY) ? 1 : 0;
    *ppDb = db;
    return SQLITE_OK;
}

BS_EXPORT int sqlite3_open(const char *filename, sqlite3 **ppDb) {
    return sqlite3_open_v2(filename, ppDb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL);
}

static int bs_finish_zombie_and_unlock(sqlite3 *db, int ret) {
    if (db->handle != 0) {
        int32_t crc = bsqlite_close(db->handle);
        if ((crc == BSQLITE_TRAP || (db->trapped && crc != BSQLITE_OK)) && ret == SQLITE_OK) {
            ret = SQLITE_INTERNAL;
        }
        db->handle = 0;
    }
    bs_unlock(db);
    bs_destroy_db(db);
    return ret;
}

static int bs_close_impl(sqlite3 *db, int v2) {
    if (!db) return SQLITE_OK;
    bs_lock(db);
    if (db->handle == 0) {
        bs_unlock(db);
        bs_destroy_db(db);
        return SQLITE_OK;
    }
    if (db->stmts_head != NULL || db->exec_depth != 0) {
        if (v2) {
            db->zombie = 1;
            bs_unlock(db);
            return SQLITE_OK;
        }
        static const char busy_msg[] =
            "unable to close due to unfinalized statements or unfinished backups";
        bs_set_err_str(db, SQLITE_BUSY, SQLITE_BUSY, -1, busy_msg, sizeof(busy_msg) - 1);
        bs_unlock(db);
        return SQLITE_BUSY;
    }

    int32_t rc = bsqlite_close(db->handle);
    if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
        (void)bs_record_trap(db);
        db->handle = 0;
        bs_unlock(db);
        bs_destroy_db(db);
        return SQLITE_INTERNAL;
    }
    if (rc != BSQLITE_OK) {
        if (db->trapped) {
            db->handle = 0;
            bs_unlock(db);
            bs_destroy_db(db);
            return SQLITE_INTERNAL;
        }
        int ret = bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return ret;
    }
    db->handle = 0;
    bs_unlock(db);
    bs_destroy_db(db);
    return SQLITE_OK;
}

BS_EXPORT int sqlite3_close(sqlite3 *db) {
    return bs_close_impl(db, 0);
}

BS_EXPORT int sqlite3_close_v2(sqlite3 *db) {
    return bs_close_impl(db, 1);
}

/* ---------- Prepare / Step / Reset / Finalize / Exec ---------- */

static void bs_recycle_stmt_locked(sqlite3 *db, sqlite3_stmt *stmt) {
    if (!db->zombie && db->stmt_freelist_len < BS_FREELIST_MAX) {
        stmt->db = NULL;
        stmt->free_next = db->stmt_freelist;
        db->stmt_freelist = stmt;
        db->stmt_freelist_len++;
    } else {
        free(stmt);
    }
}

static int bs_flush_deferred_done_locked(sqlite3 *db);
static int bs_flush_pending_resets_locked(sqlite3 *db, sqlite3_stmt *except);

static int bs_prepare_impl(sqlite3 *db, const char *zSql, int nByte,
                           unsigned int prepFlags, sqlite3_stmt **ppStmt, const char **pzTail) {
    (void)prepFlags;
    if (!db || !ppStmt) return SQLITE_MISUSE;
    *ppStmt = NULL;
    if (pzTail) *pzTail = zSql;

    if (nByte == 0) {
        return SQLITE_OK;
    }
    if (!zSql) {
        bs_lock(db);
        int rc = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        bs_unlock(db);
        return rc;
    }

    size_t len = (nByte < 0) ? strlen(zSql) : strnlen(zSql, (size_t)nByte);
    bs_lock(db);
    if (BS_UNLIKELY(db->handle == 0 || db->zombie)) {
        int rc = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        bs_unlock(db);
        return rc;
    }
    if (BS_UNLIKELY(db->trapped)) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (len == 0) {
        bs_clear_err(db);
        bs_unlock(db);
        return SQLITE_OK;
    }

    if (BS_UNLIKELY(len > (size_t)db->limits[SQLITE_LIMIT_SQL_LENGTH])) {
        int ret = bs_set_simple_err(db, SQLITE_TOOBIG, "statement too long");
        bs_unlock(db);
        return ret;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        int frc = bs_flush_pending_resets_locked(db, NULL);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    /* Acquire the C wrapper before preparing so OOM cannot commit prepare-time
     * PRAGMA effects (such as PRAGMA trusted_schema) on a failed prepare. */
    sqlite3_stmt *stmt = NULL;
    if (db->stmt_freelist) {
        stmt = db->stmt_freelist;
        db->stmt_freelist = stmt->free_next;
        db->stmt_freelist_len--;
        stmt->free_next = NULL;
    } else {
        stmt = (sqlite3_stmt *)BS_CALLOC(1, sizeof(*stmt));
        if (!stmt) {
            int ret = bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return ret;
        }
        stmt->cols = stmt->inline_cols;
        stmt->row_epoch = 1;
    }

    uint64_t h = 0;
    uint64_t tail = 0;
    uint32_t is_empty = 0;
    int32_t rc = BSQLITE_OK;
    int busy_count = 0;
    for (;;) {
        if (BS_UNLIKELY(bs_is_interrupted(db))) {
            bs_maybe_clear_interrupt_locked(db);
            bs_recycle_stmt_locked(db, stmt);
            int ret = bs_set_simple_err(db, SQLITE_INTERRUPT, "interrupted");
            bs_unlock(db);
            return ret;
        }
        rc = bsqlite_prepare_next(db->handle, (const uint8_t *)zSql, len,
                                  &h, &tail, &is_empty);
        if (BS_LIKELY(rc != BSQLITE_FILE_BUSY) || !db->busy_handler || busy_count == INT_MAX) {
            break;
        }
        db->exec_depth++;
        int keep = db->busy_handler(db->busy_arg, busy_count++);
        db->exec_depth--;
        if (BS_UNLIKELY(db->zombie && db->stmts_head == NULL && db->exec_depth == 0)) {
            free(stmt);
            return bs_finish_zombie_and_unlock(db, SQLITE_MISUSE);
        }
        if (BS_UNLIKELY(db->zombie || db->trapped)) {
            bs_recycle_stmt_locked(db, stmt);
            int ret = db->trapped ? SQLITE_INTERNAL
                : bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
            bs_unlock(db);
            return ret;
        }
        if (keep == 0) {
            break;
        }
        if (BS_UNLIKELY(bs_has_pending_db(db))) {
            int frc = bs_flush_pending_resets_locked(db, NULL);
            if (BS_UNLIKELY(frc != SQLITE_OK)) {
                bs_recycle_stmt_locked(db, stmt);
                bs_unlock(db);
                return frc;
            }
        }
    }
    db->reset_epoch++;
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        bs_recycle_stmt_locked(db, stmt);
        int ret = bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return ret;
    }
    if (pzTail) *pzTail = zSql + tail;
    if (is_empty || h == 0) {
        bs_recycle_stmt_locked(db, stmt);
        bs_clear_err(db);
        bs_unlock(db);
        return SQLITE_OK;
    }

    uint32_t ro = 0, busy = 0, ncols = 0, nparams = 0;
    int32_t irc = bsqlite_stmt_info(h, &ro, &busy, &ncols, &nparams);
    if (BS_UNLIKELY(irc != BSQLITE_OK)) {
        bs_recycle_stmt_locked(db, stmt);
        int ret = bs_record_err(db, h, irc);
        if (irc != BSQLITE_TRAP && bsqlite_finalize(h) == BSQLITE_TRAP) {
            ret = bs_record_trap(db);
        }
        bs_unlock(db);
        return ret;
    }
    (void)busy;

    if (ncols > BS_INLINE_COLS) {
        bs_col_buf *heap_cols = (bs_col_buf *)BS_CALLOC((size_t)ncols, sizeof(bs_col_buf));
        if (!heap_cols) {
            bs_recycle_stmt_locked(db, stmt);
            int ret = (bsqlite_finalize(h) == BSQLITE_TRAP)
                ? bs_record_trap(db)
                : bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return ret;
        }
        stmt->cols = heap_cols;
    } else {
        stmt->cols = stmt->inline_cols;
    }

    stmt->handle = h;
    stmt->db = db;
    stmt->row_epoch++;
    if (stmt->row_epoch == 0) stmt->row_epoch = 1;
    stmt->ncol = (int)ncols;
    stmt->nparam = (int)nparams;
    stmt->on_row = BS_ROW_NONE;
    stmt->batch_misses = 0;
    stmt->step_state = BS_STEP_READY;
    stmt->pending_flags = 0;
    stmt->has_large_bind = 0;
    stmt->has_seen_row = 0;
    stmt->has_last_pbinds = 0;
    stmt->meta_state = BS_META_ARMED;
    stmt->clean_done_epoch = 0;
    stmt->retained_bytes = 0;
    stmt->pr_prev = NULL;
    stmt->pr_next = NULL;
    stmt->col_dirty = 0;
    stmt->ever_col_fetched = 0;
    stmt->readonly = (ro != 0) ? 1 : 0;
    stmt->col_names = NULL;
    stmt->col_decls = NULL;
    stmt->param_names = NULL;
    stmt->sql_text = NULL;
    stmt->has_heap_binds = 0;
    stmt->bind_oom = 0;
    stmt->has_bind_dtors = 0;
    stmt->bind_dtors = NULL;
    stmt->bind_dtors_cap = 0;
    stmt->bind_dtors_active = 0;
    if (nparams <= BS_INLINE_BINDS) {
        stmt->binds = stmt->inline_binds;
        stmt->binds_cap = (int)nparams;
        if (nparams > 0) {
            memset(stmt->inline_binds, 0, (size_t)nparams * sizeof(bs_bind_val));
        }
    } else {
        stmt->binds = NULL;
        stmt->binds_cap = 0;
    }

    stmt->prev = NULL;
    stmt->next = db->stmts_head;
    if (db->stmts_head) db->stmts_head->prev = stmt;
    db->stmts_head = stmt;

    bs_clear_err(db);
    *ppStmt = stmt;
    bs_unlock(db);
    return SQLITE_OK;
}

BS_EXPORT int sqlite3_prepare(sqlite3 *db, const char *zSql, int nByte,
                              sqlite3_stmt **ppStmt, const char **pzTail) {
    return bs_prepare_impl(db, zSql, nByte, 0u, ppStmt, pzTail);
}

BS_EXPORT int sqlite3_prepare_v2(sqlite3 *db, const char *zSql, int nByte,
                                 sqlite3_stmt **ppStmt, const char **pzTail) {
    return bs_prepare_impl(db, zSql, nByte, 0u, ppStmt, pzTail);
}

BS_EXPORT int sqlite3_prepare_v3(sqlite3 *db, const char *zSql, int nByte,
                                 unsigned int prepFlags,
                                 sqlite3_stmt **ppStmt, const char **pzTail) {
    return bs_prepare_impl(db, zSql, nByte, prepFlags, ppStmt, pzTail);
}

BS_COLD static int bs_stmt_err(sqlite3_stmt *stmt, int32_t rc) {
    if (stmt->handle == 0 && rc == BSQLITE_MISUSE) {
        return bs_set_simple_err(stmt->db, SQLITE_SCHEMA, "database schema has changed");
    }
    return bs_record_err(stmt->db, stmt->handle, rc);
}

static inline void bs_flush_col_dirty(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(stmt->col_dirty)) {
        bs_bump_row_epoch(stmt);
    }
}

BS_COLD static void bs_step_clear_row(sqlite3_stmt *stmt) {
    stmt->on_row = BS_ROW_NONE;
    stmt->batch_misses = 0;
    stmt->step_state = BS_STEP_OTHER;
    bs_flush_col_dirty(stmt);
}

BS_COLD static int bs_step_one_bad(sqlite3_stmt *stmt, const char *msg) {
    bs_step_clear_row(stmt);
    return bs_set_simple_err(stmt->db, SQLITE_INTERNAL, msg);
}

BS_COLD static int bs_step_meta_fail(sqlite3_stmt *stmt, int32_t step_rc, int mrc) {
    bs_step_clear_row(stmt);
    if (step_rc == BSQLITE_ROW && stmt->handle != 0 && !stmt->db->trapped) {
        stmt->db->reset_epoch++;
        int32_t rrc = bsqlite_reset(stmt->handle);
        if (BS_UNLIKELY(rrc == BSQLITE_TRAP)) {
            return bs_record_trap(stmt->db);
        }
        if (rrc == BSQLITE_OK) {
            stmt->step_state = BS_STEP_READY;
        } else {
            bs_maybe_mark_poisoned(stmt->db, bs_map_primary(rrc));
        }
        bs_arm_meta_refresh(stmt);
    }
    return mrc;
}

static inline int bs_maybe_refresh_meta_locked(sqlite3_stmt *stmt, uint32_t out_applied) {
    uint8_t ms = stmt->meta_state;
    if (BS_LIKELY(ms == BS_META_CLEAN)) return SQLITE_OK;
    if (ms == BS_META_ARMED && BS_LIKELY((out_applied & BS_BAS_OUT_REBOUND) == 0u)) {
        stmt->meta_state = BS_META_CLEAN;
        return SQLITE_OK;
    }
    stmt->meta_state = BS_META_DIRTY;
    return bs_refresh_stmt_meta_locked(stmt);
}

static inline void bs_advance_on_row(sqlite3_stmt *stmt, uint8_t prev_on, int32_t rc) {
    if (rc == BSQLITE_ROW) {
        stmt->has_seen_row = 1;
        if (prev_on == BS_ROW_NONE) {
            stmt->on_row = BS_ROW_ONE;
        } else if (prev_on == BS_ROW_ONE) {
            stmt->on_row = ((unsigned int)(stmt->ncol - 1) < BS_BATCH_MAX_COLS)
                ? BS_ROW_ARMED
                : BS_ROW_PLAIN;
        } else {
            stmt->on_row = prev_on;
        }
    } else {
        stmt->on_row = BS_ROW_NONE;
        stmt->batch_misses = 0;
    }
}

static inline void bs_clear_batch(bs_row_batch *b) {
    if (!b) return;
    b->pos = 0;
    b->len = 0;
    b->row_off = 0;
    b->eof = 0;
    b->kind = BS_BATCH_MAT;
    b->rb_base = 0;
}

static int32_t bs_drain_ctl(sqlite3_stmt *stmt, uint32_t ncol, uint32_t advance, int32_t *out_status) {
    uint8_t dummy = 0;
    uint64_t dummy64 = 0;
    uint32_t out_rows = 0;
    uint32_t out_bytes = 0;
    int32_t st = BS_DRAIN_INELIGIBLE;
    int32_t rc = bsqlite_drain_rows(stmt->handle, ncol, 0u, advance,
                                    &dummy, 0u, &dummy64, 0u, &dummy, 0u,
                                    &out_rows, &out_bytes, &st);
    if (out_status) *out_status = (out_rows == 0 && out_bytes == 0) ? st : BS_DRAIN_STALE;
    return rc;
}

static bs_row_batch *bs_ensure_batch(sqlite3_stmt *stmt) {
    bs_row_batch *b = stmt->batch;
    if (BS_LIKELY(b != NULL)) return b;
    int ncol = stmt->ncol;
    if (ncol <= 0 || (uint32_t)ncol > BS_BATCH_MAX_COLS) return NULL;
    b = (bs_row_batch *)malloc(sizeof(*b));
    if (BS_UNLIKELY(!b)) return NULL;
    bs_clear_batch(b);
    b->ncol = (uint32_t)ncol;
    uint32_t mr = BS_BATCH_MAX_CELLS / (uint32_t)ncol;
    if (mr > BS_BATCH_MAX_ROWS) mr = BS_BATCH_MAX_ROWS;
    b->max_rows = mr;
    b->write_epoch = 0;
    b->bytes = NULL;
    b->bytes_cap = 0;
    stmt->batch = b;
    return b;
}

static inline int bs_install_batch_rows(sqlite3_stmt *stmt, bs_row_batch *b,
                                        uint32_t out_rows, uint32_t out_bytes,
                                        int32_t out_status, uint64_t epoch) {
    size_t bl = b->bytes ? (size_t)b->bytes_cap : 0u;
    if (BS_UNLIKELY(out_rows == 0 || out_rows > b->max_rows ||
                    out_bytes > bl || (out_bytes > 0 && !b->bytes))) {
        return 0;
    }
    size_t total = (size_t)out_rows * (size_t)b->ncol;
    for (size_t i = 0; i < total; i++) {
        uint8_t tag = b->tags[i];
        if (BS_UNLIKELY((uint8_t)(tag - (uint8_t)SQLITE_INTEGER) >
                        (uint8_t)(SQLITE_NULL - SQLITE_INTEGER))) {
            return 0;
        }
        if (tag == SQLITE_TEXT || tag == SQLITE_BLOB) {
            uint64_t raw = b->vals[i];
            if (raw != 0) {
                uint32_t off = (uint32_t)(raw >> 32);
                uint32_t len = (uint32_t)raw;
                if (BS_UNLIKELY(len == 0 || len >= out_bytes ||
                                off >= out_bytes - len || !b->bytes ||
                                b->bytes[off + len] != '\0')) {
                    return 0;
                }
            }
        }
    }
    b->pos = 0;
    b->len = out_rows;
    b->row_off = 0;
    b->eof = (out_status == BS_DRAIN_ROWS_CLEAN_DONE) ? 2u :
             (out_status == BS_DRAIN_ROWS_STEP_NEXT ||
              out_status == BS_DRAIN_RANGE_ROWS_STEP_NEXT ||
              out_status == BS_DRAIN_RANGE_B1_STEP_NEXT) ? 1u : 0u;
    b->kind = (out_status >= BS_DRAIN_RANGE_ROWS && out_status != BS_DRAIN_ROWS_CLEAN_DONE)
                  ? BS_BATCH_RANGE : BS_BATCH_MAT;
    b->rb_base = (out_status == BS_DRAIN_RANGE_B1 ||
                  out_status == BS_DRAIN_RANGE_B1_STEP_NEXT) ? 1u : 0u;
    if (BS_UNLIKELY(b->kind == BS_BATCH_RANGE && b->rb_base > b->len)) {
        return 0;
    }
    b->write_epoch = epoch;
    stmt->batch_misses = 0;
    stmt->on_row = BS_ROW_BATCH;
    bs_flush_col_dirty(stmt);
    return 1;
}

BS_NOINLINE static int bs_drain_refill(sqlite3_stmt *stmt, uint32_t advance, int32_t *out_err) {
    bs_row_batch *b = stmt->batch;
    if (BS_UNLIKELY(!b)) {
        int ncol = stmt->ncol;
        if (ncol <= 0 || (uint32_t)ncol > BS_BATCH_MAX_COLS) {
            stmt->on_row = BS_ROW_PLAIN;
            return 0;
        }
        b = (bs_row_batch *)malloc(sizeof(*b));
        if (BS_UNLIKELY(!b)) {
            stmt->on_row = BS_ROW_PLAIN;
            return 0;
        }
        bs_clear_batch(b);
        b->ncol = (uint32_t)ncol;
        uint32_t mr = BS_BATCH_MAX_CELLS / (uint32_t)ncol;
        if (mr > BS_BATCH_MAX_ROWS) mr = BS_BATCH_MAX_ROWS;
        b->max_rows = mr;
        b->write_epoch = 0;
        b->bytes = NULL;
        b->bytes_cap = 0;
        stmt->batch = b;
    }
    uint64_t epoch = stmt->db->write_epoch;
    uint8_t dummy = 0;
    for (int attempt = 0; attempt < 2; attempt++) {
        uint8_t *bp = b->bytes ? b->bytes : &dummy;
        size_t bl = b->bytes ? (size_t)b->bytes_cap : 0u;
        uint32_t out_rows = 0;
        uint32_t out_bytes = 0;
        int32_t out_status = BS_DRAIN_INELIGIBLE;
        size_t cell_cap = (size_t)b->max_rows * (size_t)b->ncol;
        int32_t rc = bsqlite_drain_rows(stmt->handle, b->ncol, b->max_rows, advance,
                                        b->tags, cell_cap, b->vals, cell_cap,
                                        bp, bl, &out_rows, &out_bytes, &out_status);
        if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            if (rc == BSQLITE_IO) bs_mark_poisoned(stmt->db);
            bs_clear_batch(b);
            *out_err = rc;
            return -1;
        }
        bs_clear_batch(b);
        advance = 0u;
        if (out_status == BS_DRAIN_ROWS || out_status == BS_DRAIN_ROWS_STEP_NEXT ||
            out_status == BS_DRAIN_RANGE_ROWS || out_status == BS_DRAIN_RANGE_ROWS_STEP_NEXT ||
            out_status == BS_DRAIN_RANGE_B1 || out_status == BS_DRAIN_RANGE_B1_STEP_NEXT) {
            if (BS_UNLIKELY(out_rows == 0 || out_rows > b->max_rows ||
                            out_bytes > bl || (out_bytes > 0 && !b->bytes))) {
                goto invalid_batch;
            }
            size_t total = (size_t)out_rows * (size_t)b->ncol;
            for (size_t i = 0; i < total; i++) {
                uint8_t tag = b->tags[i];
                if (BS_UNLIKELY((uint8_t)(tag - (uint8_t)SQLITE_INTEGER) >
                                (uint8_t)(SQLITE_NULL - SQLITE_INTEGER))) {
                    goto invalid_batch;
                }
                if (tag == SQLITE_TEXT || tag == SQLITE_BLOB) {
                    uint64_t raw = b->vals[i];
                    if (raw != 0) {
                        uint32_t off = (uint32_t)(raw >> 32);
                        uint32_t len = (uint32_t)raw;
                        if (BS_UNLIKELY(len == 0 || len >= out_bytes ||
                                        off >= out_bytes - len || !b->bytes ||
                                        b->bytes[off + len] != '\0')) {
                            goto invalid_batch;
                        }
                    }
                }
            }
            b->pos = 0;
            b->len = out_rows;
            b->row_off = 0;
            b->eof = (out_status == BS_DRAIN_ROWS_STEP_NEXT ||
                      out_status == BS_DRAIN_RANGE_ROWS_STEP_NEXT ||
                      out_status == BS_DRAIN_RANGE_B1_STEP_NEXT) ? 1u : 0u;
            b->kind = (out_status >= BS_DRAIN_RANGE_ROWS) ? BS_BATCH_RANGE : BS_BATCH_MAT;
            b->rb_base = (out_status == BS_DRAIN_RANGE_B1 ||
                          out_status == BS_DRAIN_RANGE_B1_STEP_NEXT) ? 1u : 0u;
            if (BS_UNLIKELY(b->kind == BS_BATCH_RANGE && b->rb_base > b->len)) {
                goto invalid_batch;
            }
            b->write_epoch = epoch;
            stmt->batch_misses = 0;
            stmt->on_row = BS_ROW_BATCH;
            bs_flush_col_dirty(stmt);
            return 1;
        }
        if (BS_UNLIKELY(out_rows != 0 || out_bytes != 0)) {
            goto invalid_batch;
        }
        if (out_status == BS_DRAIN_NEED_BYTES && !b->bytes && attempt == 0) {
            uint8_t *nb = (uint8_t *)malloc(BS_BATCH_BYTES_CAP);
            if (BS_UNLIKELY(!nb)) {
                stmt->on_row = BS_ROW_PLAIN;
                return 0;
            }
            b->bytes = nb;
            b->bytes_cap = BS_BATCH_BYTES_CAP;
            continue;
        }
        if (out_status == BS_DRAIN_FALLBACK_KEEP && stmt->batch_misses < BS_BATCH_MAX_MISSES) {
            stmt->batch_misses++;
            stmt->on_row = BS_ROW_ARMED;
            return 0;
        }
        if (out_status == BS_DRAIN_INELIGIBLE || out_status == BS_DRAIN_FALLBACK_KEEP) {
            stmt->on_row = BS_ROW_PLAIN;
            return 0;
        }
        goto invalid_batch;
    }
    stmt->on_row = BS_ROW_PLAIN;
    return 0;

invalid_batch:
    bs_clear_batch(b);
    stmt->on_row = BS_ROW_NONE;
    stmt->batch_misses = 0;
    bs_flush_col_dirty(stmt);
    (void)bs_set_simple_err(stmt->db, SQLITE_INTERNAL, "invalid batch row descriptor");
    return -2;
}

/* Returns SQLITE_ROW if served, 0 to fall through to bsqlite_step, -1 on FFI error (*out_rc),
 * or SQLITE_INTERNAL when a malformed batch descriptor was already recorded on stmt->db. */
BS_NOINLINE static int bs_step_batch_locked(sqlite3_stmt *stmt, uint8_t *prev_on, int32_t *out_rc) {
    sqlite3 *db = stmt->db;
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int drc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(drc != SQLITE_OK)) return drc;
    }
    db->reset_epoch++;
    if (*prev_on == BS_ROW_BATCH) {
        bs_row_batch *b = stmt->batch;
        int epoch_changed = (b->write_epoch != db->write_epoch);
        int has_buffered = (b->pos + 1u < b->len);
        int stale_catalog = 0;
        if (BS_UNLIKELY(db->poisoned || db->errmsg_dirty ||
                        (has_buffered && epoch_changed && b->kind == BS_BATCH_MAT))) {
            int32_t pst = BS_DRAIN_INELIGIBLE;
            int32_t prc = bs_drain_ctl(stmt, 0u, 0u, &pst);
            if (BS_UNLIKELY(prc != BSQLITE_OK)) {
                if (prc == BSQLITE_IO) {
                    bs_mark_poisoned(db);
                    bs_clear_batch(b);
                    stmt->on_row = BS_ROW_ONE;
                    *prev_on = BS_ROW_NONE;
                    return 0;
                }
                bs_clear_batch(b);
                *out_rc = prc;
                return -1;
            }
            bs_clear_poison_probe(db);
            if (BS_UNLIKELY(pst != BS_DRAIN_INELIGIBLE)) {
                stale_catalog = 1;
            } else if (epoch_changed && b->kind == BS_BATCH_MAT) {
                b->write_epoch = db->write_epoch;
            }
        }
        int invalidated = stale_catalog || (b->kind == BS_BATCH_RANGE && epoch_changed);
        if (BS_LIKELY(!invalidated && has_buffered)) {
            b->pos++;
            b->row_off += b->ncol;
            bs_flush_col_dirty(stmt);
            return SQLITE_ROW;
        }
        uint32_t adv = (b->kind == BS_BATCH_RANGE && b->pos + 1u > b->rb_base)
            ? ((b->pos + 1u) - b->rb_base)
            : 0u;
        if (invalidated || b->eof || db->poisoned) {
            if (b->kind == BS_BATCH_RANGE && (adv > 0 || invalidated)) {
                int32_t crc = bs_drain_ctl(stmt, b->ncol, adv, NULL);
                if (BS_UNLIKELY(crc != BSQLITE_OK)) {
                    if (crc == BSQLITE_IO) {
                        bs_mark_poisoned(db);
                        bs_clear_batch(b);
                        stmt->on_row = BS_ROW_ONE;
                        *prev_on = BS_ROW_NONE;
                        return 0;
                    }
                    bs_clear_batch(b);
                    *out_rc = crc;
                    return -1;
                }
            }
            bs_clear_batch(b);
            *prev_on = (db->poisoned || stale_catalog) ? BS_ROW_NONE : BS_ROW_ONE;
            stmt->on_row = BS_ROW_ONE;
            return 0;
        }
        int dr = bs_drain_refill(stmt, adv, out_rc);
        if (BS_LIKELY(dr > 0)) return SQLITE_ROW;
        if (BS_UNLIKELY(dr == -2)) return SQLITE_INTERNAL;
        if (BS_UNLIKELY(dr < 0)) {
            if (*out_rc == BSQLITE_IO) {
                stmt->on_row = BS_ROW_ONE;
                *prev_on = BS_ROW_NONE;
                return 0;
            }
            return -1;
        }
        *prev_on = stmt->on_row;
        return 0;
    }
    if (BS_UNLIKELY(db->poisoned)) {
        if (db->poisoned == BS_POISON_PROBE) {
            int32_t pst = BS_DRAIN_INELIGIBLE;
            int32_t prc = bs_drain_ctl(stmt, 0u, 0u, &pst);
            if (BS_UNLIKELY(prc != BSQLITE_OK)) {
                if (prc == BSQLITE_IO) {
                    bs_mark_poisoned(db);
                    stmt->on_row = BS_ROW_ONE;
                    *prev_on = BS_ROW_NONE;
                    return 0;
                }
                *out_rc = prc;
                return -1;
            }
            bs_clear_poison_probe(db);
            if (BS_UNLIKELY(pst != BS_DRAIN_INELIGIBLE)) {
                stmt->on_row = BS_ROW_PLAIN;
                *prev_on = BS_ROW_NONE;
                return 0;
            }
        } else {
            stmt->on_row = BS_ROW_PLAIN;
            *prev_on = BS_ROW_PLAIN;
            return 0;
        }
    }
    int dr = bs_drain_refill(stmt, 0u, out_rc);
    if (BS_LIKELY(dr > 0)) return SQLITE_ROW;
    if (BS_UNLIKELY(dr == -2)) return SQLITE_INTERNAL;
    if (BS_UNLIKELY(dr < 0)) {
        if (*out_rc == BSQLITE_IO) {
            stmt->on_row = BS_ROW_ONE;
            *prev_on = BS_ROW_NONE;
            return 0;
        }
        return -1;
    }
    *prev_on = stmt->on_row;
    return 0;
}

/* ---------- Pending-Bind & Deferred-Reset Helpers ---------- */

static inline void bs_put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static inline void bs_put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static inline void bs_put_le64(uint8_t *p, uint64_t v) {
    bs_put_le32(p, (uint32_t)v);
    bs_put_le32(p + 4, (uint32_t)(v >> 32));
}

static inline void bs_put_bind_hdr(uint8_t *dst, uint16_t idx, uint8_t tag, uint32_t rlen) {
    uint64_t hdr = (uint64_t)idx | ((uint64_t)tag << 16) | ((uint64_t)rlen << 32);
    bs_put_le64(dst, hdr);
}

static inline void bs_short_copy_64(uint8_t *dst, const void *src, uint32_t n) {
    const uint8_t *s = (const uint8_t *)src;
    if (n >= 16u) {
        if (n <= 32u) {
            memcpy(dst, s, 16);
            memcpy(dst + n - 16u, s + n - 16u, 16);
        } else {
            memcpy(dst, s, 16);
            memcpy(dst + 16u, s + 16u, 16);
            memcpy(dst + n - 32u, s + n - 32u, 16);
            memcpy(dst + n - 16u, s + n - 16u, 16);
        }
    } else if (n >= 8u) {
        memcpy(dst, s, 8);
        memcpy(dst + n - 8u, s + n - 8u, 8);
    } else if (n >= 4u) {
        memcpy(dst, s, 4);
        memcpy(dst + n - 4u, s + n - 4u, 4);
    } else if (n >= 2u) {
        dst[0] = s[0];
        dst[1] = s[1];
        dst[n - 1u] = s[n - 1u];
    } else if (n == 1u) {
        dst[0] = s[0];
    }
}

static inline uint16_t bs_get_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t bs_get_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t bs_get_le64(const uint8_t *p) {
    return (uint64_t)bs_get_le32(p) | ((uint64_t)bs_get_le32(p + 4) << 32);
}

static inline void bs_pending_reset_link(sqlite3 *db, sqlite3_stmt *stmt) {
    stmt->pr_prev = NULL;
    stmt->pr_next = db->pending_reset_head;
    if (db->pending_reset_head) db->pending_reset_head->pr_prev = stmt;
    db->pending_reset_head = stmt;
}

static inline void bs_pending_reset_unlink(sqlite3 *db, sqlite3_stmt *stmt) {
    if (stmt->pr_prev) stmt->pr_prev->pr_next = stmt->pr_next;
    else if (db->pending_reset_head == stmt) db->pending_reset_head = stmt->pr_next;
    if (stmt->pr_next) stmt->pr_next->pr_prev = stmt->pr_prev;
    stmt->pr_prev = NULL;
    stmt->pr_next = NULL;
}

static inline void bs_pbind_discard(sqlite3_stmt *stmt) {
    if (stmt->pbinds) {
        stmt->pbinds->len = 0;
        stmt->pbinds->count = 0;
        stmt->pbinds->mask = 0ULL;
    }
    stmt->pending_flags &= (uint8_t)~BS_PEND_BINDS;
}

static inline void bs_pbind_commit_prefix(sqlite3_stmt *stmt, const bs_pending_binds *pb, uint32_t n) {
    static const uint8_t empty[1] = {0};
    uint32_t p = 0;
    for (uint32_t i = 0; i < n && p + 8u <= pb->len; i++) {
        int idx = (int)bs_get_le16(pb->buf + p);
        uint8_t tag = pb->buf[p + 2];
        uint32_t rlen = bs_get_le32(pb->buf + p + 4);
        p += 8u;
        if (tag == (uint8_t)BSQLITE_INTEGER) {
            if (p + 8u > pb->len) break;
            bs_bind_record_i64(stmt, idx, (sqlite3_int64)(int64_t)bs_get_le64(pb->buf + p));
            p += 8u;
        } else if (tag == (uint8_t)BSQLITE_FLOAT) {
            if (p + 8u > pb->len) break;
            uint64_t bits = bs_get_le64(pb->buf + p);
            double d = 0.0;
            memcpy(&d, &bits, sizeof(d));
            bs_bind_record_dbl(stmt, idx, d);
            p += 8u;
        } else if (tag == (uint8_t)BSQLITE_NULL) {
            bs_bind_record_null(stmt, idx);
        } else {
            if (rlen > pb->len - p) break;
            bs_bind_record_bytes(stmt, idx, rlen ? (const void *)(pb->buf + p) : (const void *)empty,
                                 (size_t)rlen, tag == (uint8_t)BSQLITE_TEXT, 0);
            p += rlen;
        }
    }
}

BS_NOINLINE static void bs_materialize_last_pbinds(sqlite3_stmt *stmt) {
    if (!stmt->has_last_pbinds) return;
    stmt->has_last_pbinds = 0;
    bs_pending_binds *lpb = stmt->last_pbinds;
    if (!lpb || lpb->count == 0u) return;
    uint32_t cnt = lpb->count;
    uint32_t saved_len = lpb->len;
    stmt->last_pbinds = NULL;
    bs_clear_shadow_binds(stmt);
    lpb->len = saved_len;
    bs_pbind_commit_prefix(stmt, lpb, cnt);
    lpb->len = 0u;
    lpb->count = 0u;
    lpb->mask = 0ULL;
    stmt->last_pbinds = lpb;
}

static int bs_flush_pending_reset_only_locked(sqlite3_stmt *stmt) {
    if (!(stmt->pending_flags & BS_PEND_RESET)) return SQLITE_OK;
    sqlite3 *db = stmt->db;
    if (BS_UNLIKELY(stmt->handle == 0)) {
        bs_pending_reset_unlink(db, stmt);
        stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
        stmt->step_state = BS_STEP_OTHER;
        return SQLITE_OK;
    }
    int32_t rc = bsqlite_reset(stmt->handle);
    if (BS_LIKELY(rc == BSQLITE_OK)) {
        bs_pending_reset_unlink(db, stmt);
        stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
        stmt->step_state = BS_STEP_READY;
        return SQLITE_OK;
    }
    if (rc != BSQLITE_BUSY) {
        bs_pending_reset_unlink(db, stmt);
        stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
        stmt->step_state = BS_STEP_OTHER;
    }
    return bs_stmt_err(stmt, rc);
}

BS_NOINLINE static int bs_flush_deferred_done_locked(sqlite3 *db) {
    sqlite3_stmt *s = db->deferred_done_stmt;
    if (!s) return SQLITE_OK;
    db->deferred_done_stmt = NULL;
    if (BS_LIKELY(s->batch != NULL && s->batch->eof == 2u)) s->batch->eof = 1u;
    if (BS_UNLIKELY(s->handle == 0 || db->trapped)) return db->trapped ? SQLITE_INTERNAL : SQLITE_OK;
    int32_t rc = bsqlite_reenter_reader(s->handle);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        if (rc == BSQLITE_TRAP) return bs_record_trap(db);
        return bs_set_simple_err(db, SQLITE_INTERNAL, "failed to reenter deferred reader");
    }
    return SQLITE_OK;
}

BS_NOINLINE static int bs_flush_pending_resets_locked(sqlite3 *db, sqlite3_stmt *except) {
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int drc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(drc != SQLITE_OK)) return drc;
    }
    sqlite3_stmt *s = db->pending_reset_head;
    while (s) {
        sqlite3_stmt *next = s->pr_next;
        if (s != except) {
            int rc = bs_flush_pending_reset_only_locked(s);
            if (BS_UNLIKELY(rc != SQLITE_OK)) return rc;
        }
        s = next;
    }
    return SQLITE_OK;
}

BS_COLD static int bs_bas_fail_clear(sqlite3_stmt *stmt, int had_reset, int is_trap,
                                     uint32_t out_applied) {
    sqlite3 *db = stmt->db;
    if (had_reset) {
        bs_pending_reset_unlink(db, stmt);
        stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
    }
    bs_pbind_discard(stmt);
    stmt->step_state = BS_STEP_OTHER;
    if (!is_trap) bs_latch_rebound(stmt, out_applied);
    return is_trap ? bs_record_trap(db)
                   : bs_set_simple_err(db, SQLITE_INTERNAL, "invalid bind batch descriptor");
}

static inline int bs_bas_reconcile(sqlite3_stmt *stmt, uint8_t pf, int want_step,
                                   int32_t rc, uint32_t out_applied, int *out_all_applied) {
    sqlite3 *db = stmt->db;
    *out_all_applied = 0;
    int had_reset = (pf & BS_PEND_RESET) != 0;
    if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
        return bs_bas_fail_clear(stmt, had_reset, 1, 0u);
    }
    bs_pending_binds *pb = stmt->pbinds;
    uint32_t orig_count = (pf & BS_PEND_BINDS) ? pb->count : 0u;
    uint32_t applied = out_applied & BS_BAS_OUT_APPLIED_MASK;
    int reset_done = (out_applied & BS_BAS_OUT_RESET_DONE) != 0;
    int succeeded = want_step ? (rc >= BSQLITE_ROW) : (rc == BSQLITE_OK);
    if (BS_UNLIKELY(applied > orig_count || (reset_done && !had_reset) ||
                    (had_reset && !reset_done && applied > 0u) ||
                    (rc == BSQLITE_BUSY && applied > 0u && applied < orig_count) ||
                    (succeeded && (applied != orig_count || (had_reset && !reset_done))))) {
        return bs_bas_fail_clear(stmt, had_reset, 0, out_applied);
    }
    if (had_reset) {
        if (BS_LIKELY(reset_done)) {
            bs_pending_reset_unlink(db, stmt);
            stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
            stmt->step_state = BS_STEP_READY;
        } else if (rc != BSQLITE_BUSY) {
            bs_pending_reset_unlink(db, stmt);
            stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
            stmt->step_state = BS_STEP_OTHER;
        }
    }
    if (pf & BS_PEND_BINDS) {
        if (BS_LIKELY(applied > 0u)) {
            if (applied == 1u && pb->len == 16u && pb->buf[2] == (uint8_t)BSQLITE_INTEGER &&
                !stmt->has_last_pbinds) {
                bs_bind_record_i64(stmt, (int)bs_get_le16(pb->buf),
                                   (sqlite3_int64)(int64_t)bs_get_le64(pb->buf + 8));
                pb->len = 0;
                pb->count = 0;
                pb->mask = 0ULL;
            } else if (applied == orig_count && stmt->nparam >= 1 && stmt->nparam <= 64 &&
                       !stmt->has_heap_binds && !stmt->has_large_bind && !stmt->bind_oom &&
                       pb->mask == ((stmt->nparam == 64) ? ~0ULL : ((1ULL << (unsigned)stmt->nparam) - 1ULL))) {
                bs_pending_binds *lpb = stmt->last_pbinds;
                if (BS_UNLIKELY(!lpb)) lpb = (bs_pending_binds *)malloc(sizeof(*lpb));
                if (BS_LIKELY(lpb != NULL)) {
                    stmt->last_pbinds = pb;
                    stmt->has_last_pbinds = 1;
                    lpb->len = 0u;
                    lpb->count = 0u;
                    lpb->mask = 0ULL;
                    stmt->pbinds = lpb;
                } else {
                    if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
                    bs_pbind_commit_prefix(stmt, pb, applied);
                    pb->len = 0;
                    pb->count = 0;
                    pb->mask = 0ULL;
                }
            } else {
                if (BS_UNLIKELY(stmt->has_last_pbinds)) bs_materialize_last_pbinds(stmt);
                bs_pbind_commit_prefix(stmt, pb, applied);
                pb->len = 0;
                pb->count = 0;
                pb->mask = 0ULL;
            }
            stmt->pending_flags &= (uint8_t)~BS_PEND_BINDS;
        } else if (rc != BSQLITE_BUSY) {
            pb->len = 0;
            pb->count = 0;
            pb->mask = 0ULL;
            stmt->pending_flags &= (uint8_t)~BS_PEND_BINDS;
        }
    }
    *out_all_applied = (applied == orig_count && (!had_reset || reset_done));
    return -1; /* validated; caller handles rc */
}

BS_NOINLINE static int bs_flush_pending_stmt_locked(sqlite3_stmt *stmt) {
    uint8_t pf = stmt->pending_flags;
    if (pf == 0) return SQLITE_OK;
    sqlite3 *db = stmt->db;
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL && db->deferred_done_stmt != stmt)) {
        int drc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(drc != SQLITE_OK)) return drc;
    }
    if (!(pf & BS_PEND_BINDS)) {
        return bs_flush_pending_reset_only_locked(stmt);
    }
    if (BS_UNLIKELY(stmt->handle == 0)) {
        if (pf & BS_PEND_RESET) {
            bs_pending_reset_unlink(db, stmt);
            stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
        }
        bs_pbind_discard(stmt);
        stmt->step_state = BS_STEP_OTHER;
        return bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
    }
    uint32_t flags = (pf & BS_PEND_RESET) ? BS_BAS_RESET_FIRST : 0u;
    uint32_t out_applied = 0u;
    int32_t rc = bsqlite_bind_and_step(stmt->handle, flags,
                                       stmt->pbinds->buf, (size_t)stmt->pbinds->len,
                                       &out_applied);
    int all_applied = 0;
    int err = bs_bas_reconcile(stmt, pf, 0, rc, out_applied, &all_applied);
    (void)all_applied;
    if (BS_UNLIKELY(err >= 0)) return err;
    if (BS_LIKELY(rc == BSQLITE_OK)) return SQLITE_OK;
    if (rc != BSQLITE_BUSY && !(stmt->pending_flags & BS_PEND_RESET) &&
        !(out_applied & BS_BAS_OUT_RESET_DONE)) {
        stmt->step_state = BS_STEP_OTHER;
    }
    return bs_stmt_err(stmt, rc);
}

BS_NOINLINE static bs_pending_binds *bs_pbind_alloc(sqlite3_stmt *stmt) {
    bs_pending_binds *pb = (bs_pending_binds *)malloc(sizeof(*pb));
    if (!pb) return NULL;
    pb->len = 0;
    pb->count = 0;
    pb->mask = 0ULL;
    stmt->pbinds = pb;
    return pb;
}

static inline int bs_pbind_try_scalar(sqlite3_stmt *stmt, int idx, uint8_t tag, uint64_t val) {
    if (BS_UNLIKELY(stmt->handle == 0 || stmt->has_large_bind ||
                    idx < 1 || idx > stmt->nparam ||
                    (uint32_t)idx > 0xffffu ||
                    (stmt->step_state != BS_STEP_READY &&
                     !(stmt->pending_flags & BS_PEND_RESET)))) {
        return 0;
    }
    bs_pending_binds *pb = stmt->pbinds;
    if (BS_UNLIKELY(!pb)) {
        pb = bs_pbind_alloc(stmt);
        if (BS_UNLIKELY(!pb)) return 0;
    }
    uint32_t need = (tag == (uint8_t)BSQLITE_NULL) ? 8u : 16u;
    if (BS_UNLIKELY(pb->len > BS_PBINDS_CAP - need)) {
        int frc = bs_flush_pending_stmt_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) return -frc;
        pb = stmt->pbinds;
        if (BS_UNLIKELY(!pb || pb->len > BS_PBINDS_CAP - need ||
                        stmt->handle == 0 || bs_fast_flags(stmt->db) != 0 ||
                        stmt->has_large_bind || stmt->bind_oom || stmt->has_bind_dtors ||
                        (stmt->step_state != BS_STEP_READY &&
                         !(stmt->pending_flags & BS_PEND_RESET)))) {
            return 0;
        }
    }
    uint8_t *dst = pb->buf + pb->len;
    if (tag == (uint8_t)BSQLITE_NULL) {
        bs_put_bind_hdr(dst, (uint16_t)idx, tag, 0u);
    } else {
        bs_put_bind_hdr(dst, (uint16_t)idx, tag, 8u);
        bs_put_le64(dst + 8, val);
    }
    pb->len += need;
    pb->count++;
    if ((uint32_t)idx <= 64u) pb->mask |= 1ULL << (unsigned)(idx - 1);
    stmt->pending_flags |= BS_PEND_BINDS;
    return 1;
}

static inline int bs_pbind_try_bytes(sqlite3_stmt *stmt, int idx, const void *data,
                                     sqlite3_uint64 len, uint8_t tag) {
    if (BS_UNLIKELY(stmt->handle == 0 || stmt->has_large_bind ||
                    idx < 1 || idx > stmt->nparam ||
                    (uint32_t)idx > 0xffffu ||
                    len > (sqlite3_uint64)(BS_PBINDS_CAP - 8u) ||
                    len > (sqlite3_uint64)stmt->db->limits[SQLITE_LIMIT_LENGTH] ||
                    (stmt->step_state != BS_STEP_READY &&
                     !(stmt->pending_flags & BS_PEND_RESET)))) {
        return 0;
    }
    bs_pending_binds *pb = stmt->pbinds;
    if (BS_UNLIKELY(!pb)) {
        pb = bs_pbind_alloc(stmt);
        if (BS_UNLIKELY(!pb)) return 0;
    }
    uint32_t rlen = (uint32_t)len;
    uint32_t need = 8u + rlen;
    if (BS_UNLIKELY(pb->len > BS_PBINDS_CAP - need)) {
        int frc = bs_flush_pending_stmt_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) return -frc;
        pb = stmt->pbinds;
        if (BS_UNLIKELY(!pb || pb->len > BS_PBINDS_CAP - need ||
                        stmt->handle == 0 || bs_fast_flags(stmt->db) != 0 ||
                        stmt->has_large_bind || stmt->bind_oom || stmt->has_bind_dtors ||
                        (stmt->step_state != BS_STEP_READY &&
                         !(stmt->pending_flags & BS_PEND_RESET)))) {
            return 0;
        }
    }
    uint8_t *dst = pb->buf + pb->len;
    bs_put_bind_hdr(dst, (uint16_t)idx, tag, rlen);
    if (rlen <= 64u) bs_short_copy_64(dst + 8, data, rlen);
    else memcpy(dst + 8, data, (size_t)rlen);
    pb->len += need;
    pb->count++;
    if ((uint32_t)idx <= 64u) pb->mask |= 1ULL << (unsigned)(idx - 1);
    stmt->pending_flags |= BS_PEND_BINDS;
    return 1;
}

BS_COLD static int bs_sync_dirty_meta_on_err(sqlite3_stmt *stmt, int32_t rc);
BS_COLD static int bs_step_err(sqlite3_stmt *stmt, int32_t rc);

static inline int bs_step_finish_locked(sqlite3_stmt *stmt, uint8_t prev_on, int32_t rc,
                                        uint32_t out_applied) {
    int mrc = bs_maybe_refresh_meta_locked(stmt, out_applied);
    if (BS_UNLIKELY(mrc != SQLITE_OK)) return bs_step_meta_fail(stmt, rc, mrc);
    bs_advance_on_row(stmt, prev_on, rc);
    bs_flush_col_dirty(stmt);
    return (int)rc;
}

static inline int32_t bs_step_bas_locked(sqlite3_stmt *stmt, uint32_t *out_applied,
                                         int *out_bad) {
    *out_applied = 0u;
    *out_bad = 0;
    if (BS_UNLIKELY(stmt->handle == 0)) return BSQLITE_MISUSE;
    uint8_t dummy = 0u;
    uint32_t applied = 0u;
    int32_t rc = bsqlite_bind_and_step(stmt->handle, BS_BAS_STEP, &dummy, 0u, &applied);
    *out_applied = applied;
    if (BS_UNLIKELY(rc != BSQLITE_TRAP &&
                    (applied & (BS_BAS_OUT_APPLIED_MASK | BS_BAS_OUT_RESET_DONE)) != 0u)) {
        bs_latch_rebound(stmt, applied);
        *out_bad = bs_step_one_bad(stmt, "invalid bind batch descriptor");
        return rc;
    }
    if (BS_UNLIKELY(rc == BSQLITE_OK)) {
        bs_latch_rebound(stmt, applied);
        if (BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) stmt->db->write_epoch++;
        stmt->db->reset_epoch++;
        *out_bad = bs_step_one_bad(stmt, "invalid step result");
        return rc;
    }
    if (BS_UNLIKELY(rc != BSQLITE_TRAP && rc < BSQLITE_ROW)) {
        bs_latch_rebound(stmt, applied);
    }
    return rc;
}

BS_NOINLINE static int bs_step_pending_fast(sqlite3_stmt *stmt, uint8_t on) {
    sqlite3 *db = stmt->db;
    if (BS_UNLIKELY((db->pending_reset_head != NULL &&
                     (db->pending_reset_head != stmt || stmt->pr_next != NULL)) ||
                    db->deferred_done_stmt != NULL)) {
        int frc = bs_flush_pending_resets_locked(db, stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) return frc;
    }
    uint8_t pf = stmt->pending_flags;
    if (BS_UNLIKELY(pf == 0)) {
        uint32_t out_applied = 0u;
        int32_t rc;
        if (stmt->meta_state != BS_META_CLEAN) {
            int bad = 0;
            rc = bs_step_bas_locked(stmt, &out_applied, &bad);
            if (BS_UNLIKELY(bad != 0)) return bad;
        } else {
            rc = bsqlite_step(stmt->handle);
        }
        if (BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) db->write_epoch++;
        db->reset_epoch++;
        stmt->step_state = BS_STEP_OTHER;
        if (BS_LIKELY(rc >= BSQLITE_ROW)) {
            return bs_step_finish_locked(stmt, on, rc, out_applied);
        }
        return bs_step_err(stmt, rc);
    }
    if (BS_UNLIKELY(stmt->handle == 0)) {
        if (pf & BS_PEND_RESET) {
            bs_pending_reset_unlink(db, stmt);
            stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
        }
        bs_pbind_discard(stmt);
        stmt->step_state = BS_STEP_OTHER;
        return bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
    }
    uint32_t flags = BS_BAS_STEP | ((pf & BS_PEND_RESET) ? BS_BAS_RESET_FIRST : 0u);
    uint8_t dummy = 0u;
    const uint8_t *bp = (pf & BS_PEND_BINDS) ? stmt->pbinds->buf : &dummy;
    size_t bl = (pf & BS_PEND_BINDS) ? (size_t)stmt->pbinds->len : 0u;
    uint32_t out_applied = 0u;
    int32_t rc;
    int used_batch = 0;
    bs_row_batch *b = NULL;
    uint32_t out_rows = 0u;
    uint32_t out_bytes = 0u;
    int32_t out_status = BS_DRAIN_INELIGIBLE;
    uint32_t bflags = flags;
    if (stmt->has_seen_row && stmt->readonly && on == BS_ROW_NONE &&
        (unsigned int)(stmt->ncol - 1) < BS_BATCH_MAX_COLS) {
        b = bs_ensure_batch(stmt);
        if (BS_LIKELY(b != NULL)) {
            used_batch = 1;
            if (BS_LIKELY(db->deferred_done_stmt == NULL)) bflags = flags | BS_BAS_EAGER_DONE;
            uint8_t *tbp = b->bytes ? b->bytes : &dummy;
            size_t tbl = b->bytes ? (size_t)b->bytes_cap : 0u;
            size_t cell_cap = (size_t)b->max_rows * (size_t)b->ncol;
            uint32_t shape = (b->ncol & 0xffffu) | (b->max_rows << 16);
            uint64_t out_batch = 0u;
            rc = bsqlite_bind_and_step_batch(stmt->handle, bflags, bp, bl, shape,
                                             b->tags, cell_cap, b->vals, cell_cap, tbp, tbl,
                                             &out_applied, &out_batch);
            out_rows = (uint32_t)(out_batch & 0xffffu);
            out_status = (int32_t)((out_batch >> 16) & 0xffu);
            out_bytes = (uint32_t)(out_batch >> 32);
        } else {
            rc = bsqlite_bind_and_step(stmt->handle, flags, bp, bl, &out_applied);
        }
    } else {
        rc = bsqlite_bind_and_step(stmt->handle, flags, bp, bl, &out_applied);
    }
    int all_applied = 0;
    int err = bs_bas_reconcile(stmt, pf, 1, rc, out_applied, &all_applied);
    if (BS_UNLIKELY(err >= 0)) {
        if (used_batch) bs_clear_batch(b);
        return err;
    }
    if (BS_UNLIKELY(used_batch && rc != BSQLITE_ROW && (out_rows != 0u || out_bytes != 0u))) {
        bs_latch_rebound(stmt, out_applied);
        bs_clear_batch(b);
        stmt->on_row = BS_ROW_NONE;
        stmt->step_state = BS_STEP_OTHER;
        return bs_set_simple_err(db, SQLITE_INTERNAL, "invalid batch row descriptor");
    }
    if (BS_LIKELY(rc >= BSQLITE_ROW)) {
        if (BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) db->write_epoch++;
        if (stmt->meta_state != BS_META_CLEAN) {
            int mrc = bs_maybe_refresh_meta_locked(stmt, out_applied);
            if (BS_UNLIKELY(mrc != SQLITE_OK)) {
                if (used_batch && stmt->batch) bs_clear_batch(stmt->batch);
                return bs_step_meta_fail(stmt, rc, mrc);
            }
            if (used_batch && stmt->batch == NULL) {
                b = NULL;
                if (BS_UNLIKELY(rc == BSQLITE_ROW &&
                                (out_rows != 0u || out_bytes != 0u ||
                                 out_status == BS_DRAIN_ROWS_CLEAN_DONE))) {
                    int erc = bs_set_simple_err(db, SQLITE_INTERNAL,
                                                "invalid batch row descriptor");
                    return bs_step_meta_fail(stmt, rc, erc);
                }
                used_batch = 0;
            }
        }
        if (rc == BSQLITE_DONE && (out_applied & BS_BAS_OUT_CLEAN_DONE)) {
            stmt->step_state = BS_STEP_CLEAN_DONE;
            stmt->clean_done_epoch = db->reset_epoch;
        } else {
            stmt->step_state = BS_STEP_OTHER;
            db->reset_epoch++;
        }
        if (used_batch && rc == BSQLITE_ROW) {
            if (out_rows > 0u) {
                int eager_ok = (out_status == BS_DRAIN_ROWS_CLEAN_DONE &&
                                (bflags & BS_BAS_EAGER_DONE) != 0u &&
                                db->deferred_done_stmt == NULL);
                if (BS_UNLIKELY(out_status != BS_DRAIN_ROWS &&
                                out_status != BS_DRAIN_ROWS_STEP_NEXT && !eager_ok)) {
                    bs_clear_batch(b);
                    return bs_step_one_bad(stmt, "invalid batch row descriptor");
                }
                if (BS_LIKELY(bs_install_batch_rows(stmt, b, out_rows, out_bytes,
                                                    out_status, db->write_epoch))) {
                    if (eager_ok) db->deferred_done_stmt = stmt;
                    return SQLITE_ROW;
                }
                bs_clear_batch(b);
                return bs_step_one_bad(stmt, "invalid batch row descriptor");
            }
            if (BS_UNLIKELY(out_bytes != 0u || out_status == BS_DRAIN_ROWS_CLEAN_DONE)) {
                bs_clear_batch(b);
                return bs_step_one_bad(stmt, "invalid batch row descriptor");
            }
            if (out_status == BS_DRAIN_NEED_BYTES && !b->bytes) {
                uint8_t *nb = (uint8_t *)malloc(BS_BATCH_BYTES_CAP);
                if (nb) {
                    b->bytes = nb;
                    b->bytes_cap = BS_BATCH_BYTES_CAP;
                }
            }
        }
        bs_advance_on_row(stmt, on, rc);
        bs_flush_col_dirty(stmt);
        return (int)rc;
    }
    if (all_applied && BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) db->write_epoch++;
    if (BS_UNLIKELY(rc == BSQLITE_OK)) {
        bs_latch_rebound(stmt, out_applied);
        stmt->step_state = BS_STEP_OTHER;
        return bs_set_simple_err(db, SQLITE_INTERNAL, "invalid step result");
    }
    if (rc != BSQLITE_BUSY) stmt->step_state = BS_STEP_OTHER;
    bs_latch_rebound(stmt, out_applied);
    if (BS_UNLIKELY(stmt->meta_state == BS_META_DIRTY) && bs_sync_dirty_meta_on_err(stmt, rc)) {
        return SQLITE_INTERNAL;
    }
    return bs_record_err(db, stmt->handle, rc);
}

BS_COLD static int bs_sync_dirty_meta_on_err(sqlite3_stmt *stmt, int32_t rc) {
    if (stmt->meta_state != BS_META_DIRTY || rc == BSQLITE_TRAP ||
        stmt->handle == 0 || stmt->db->trapped) {
        return 0;
    }
    /* Best-effort: bsqlite_stmt_info is read-only and does not touch the
     * statement's recorded error info (a failed info call transiently records
     * on db before the caller records rc). Keep BS_META_DIRTY latched on
     * failure; on success re-arm unconditionally because pre-step errors
     * (such as BSQLITE_FILE_BUSY) can leave the statement ready. */
    (void)bs_refresh_stmt_meta_locked(stmt);
    if (stmt->db->trapped) return 1;
    bs_arm_meta_refresh(stmt);
    return 0;
}

BS_COLD static int bs_step_err(sqlite3_stmt *stmt, int32_t rc) {
    if (BS_UNLIKELY(stmt->on_row == BS_ROW_BATCH)) bs_clear_batch(stmt->batch);
    stmt->on_row = BS_ROW_NONE;
    stmt->batch_misses = 0;
    stmt->step_state = BS_STEP_OTHER;
    bs_flush_col_dirty(stmt);
    if (stmt->handle == 0 && rc == BSQLITE_MISUSE) {
        return bs_set_simple_err(stmt->db, SQLITE_SCHEMA, "database schema has changed");
    }
    if (BS_UNLIKELY(stmt->meta_state == BS_META_DIRTY) && bs_sync_dirty_meta_on_err(stmt, rc)) {
        return SQLITE_INTERNAL;
    }
    return bs_record_err(stmt->db, stmt->handle, rc);
}

BS_NOINLINE static int bs_step_slow(sqlite3_stmt *stmt) {
    if (!stmt) return SQLITE_MISUSE;
    sqlite3 *db = stmt->db;
    uint8_t locked = db->locked;
    if (locked) (void)pthread_mutex_lock(&db->db_mtx.mtx);
    if (BS_UNLIKELY(db->trapped)) {
        if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(stmt->handle == 0)) {
        int r = bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
        if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
        return r;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        int frc = bs_flush_pending_resets_locked(db, stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return frc;
        }
    }
    if (BS_UNLIKELY(stmt->pending_flags != 0)) {
        int frc = bs_flush_pending_stmt_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return frc;
        }
    }
    db->reset_epoch++;
    int32_t rc = BSQLITE_OK;
    uint32_t out_applied = 0u;
    int busy_count = 0;
    int ret = SQLITE_OK;
    uint8_t prev_on = BS_ROW_NONE;
    for (;;) {
        if (BS_UNLIKELY(bs_is_interrupted(db))) {
            int trapped = 0;
            if (stmt->on_row) {
                if (stmt->on_row == BS_ROW_BATCH) bs_clear_batch(stmt->batch);
                int32_t irrc = bsqlite_reset(stmt->handle);
                if (irrc == BSQLITE_TRAP) trapped = 1;
                stmt->step_state = (irrc == BSQLITE_OK) ? BS_STEP_READY : BS_STEP_OTHER;
                if (irrc != BSQLITE_TRAP) bs_arm_meta_refresh(stmt);
                stmt->on_row = BS_ROW_NONE;
                stmt->batch_misses = 0;
            }
            bs_flush_col_dirty(stmt);
            bs_maybe_clear_interrupt_locked(db);
            ret = trapped ? bs_record_trap(db) : bs_set_simple_err(db, SQLITE_INTERRUPT, "interrupted");
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return ret;
        }
        prev_on = stmt->on_row;
        if (BS_UNLIKELY((prev_on & 2u) != 0)) {
            int br = bs_step_batch_locked(stmt, &prev_on, &rc);
            if (br == SQLITE_ROW) {
                if (BS_UNLIKELY(db->errmsg_dirty)) bs_clear_err_slow(db);
                if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
                return SQLITE_ROW;
            }
            if (BS_UNLIKELY(br < 0)) break;
            if (BS_UNLIKELY(br > 0)) {
                stmt->step_state = BS_STEP_OTHER;
                if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
                return br;
            }
        }
        out_applied = 0u;
        if (stmt->meta_state != BS_META_CLEAN) {
            int bad = 0;
            rc = bs_step_bas_locked(stmt, &out_applied, &bad);
            if (BS_UNLIKELY(bad != 0)) {
                if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
                return bad;
            }
        } else {
            rc = bsqlite_step(stmt->handle);
        }
        if (BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) db->write_epoch++;
        db->reset_epoch++;
        stmt->step_state = BS_STEP_OTHER;
        if (BS_LIKELY(rc != BSQLITE_FILE_BUSY) || !db->busy_handler || stmt->on_row ||
            busy_count == INT_MAX) {
            break;
        }
        if (BS_UNLIKELY(stmt->meta_state == BS_META_DIRTY) && bs_sync_dirty_meta_on_err(stmt, rc)) {
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return SQLITE_INTERNAL;
        }
        int (*bh)(void *, int) = db->busy_handler;
        void *ba = db->busy_arg;
        db->exec_depth++;
        int keep = bh(ba, busy_count++);
        db->exec_depth--;
        if (BS_UNLIKELY(db->zombie && db->stmts_head == NULL && db->exec_depth == 0)) {
            return bs_finish_zombie_and_unlock(db, SQLITE_MISUSE);
        }
        if (BS_UNLIKELY(db->zombie || db->trapped)) {
            ret = db->trapped ? SQLITE_INTERNAL
                : bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return ret;
        }
        if (BS_UNLIKELY(stmt->handle == 0)) {
            ret = bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return ret;
        }
        if (keep == 0) {
            break;
        }
        if (BS_UNLIKELY(bs_has_pending_db(db))) {
            int frc = bs_flush_pending_resets_locked(db, stmt);
            if (BS_UNLIKELY(frc != SQLITE_OK)) {
                if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
                return frc;
            }
        }
        if (BS_UNLIKELY(stmt->pending_flags != 0)) {
            int frc = bs_flush_pending_stmt_locked(stmt);
            if (BS_UNLIKELY(frc != SQLITE_OK)) {
                if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
                return frc;
            }
        }
        db->reset_epoch++;
        /* bsqlite latches Statement.state = .Failed(e) on step error until reset;
         * reset preserves bound parameters and re-arms the statement for retry. */
        int32_t rrc = bsqlite_reset(stmt->handle);
        stmt->step_state = (rrc == BSQLITE_OK) ? BS_STEP_READY : BS_STEP_OTHER;
        if (rrc != BSQLITE_TRAP) bs_arm_meta_refresh(stmt);
        bs_flush_col_dirty(stmt);
        if (BS_UNLIKELY(rrc != BSQLITE_OK && rrc != BSQLITE_FILE_BUSY)) {
            rc = rrc;
            break;
        }
    }
    if (BS_LIKELY(rc >= BSQLITE_ROW)) {
        ret = bs_step_finish_locked(stmt, prev_on, rc, out_applied);
        if (BS_UNLIKELY(ret == (int)rc && db->errmsg_dirty)) bs_clear_err_slow(db);
    } else {
        ret = bs_step_err(stmt, rc);
    }
    if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
    return ret;
}

BS_EXPORT int sqlite3_step(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(!stmt || bs_fast_flags(stmt->db) != 0)) {
        return bs_step_slow(stmt);
    }
    uint8_t on = stmt->on_row;
    if ((on & 2u) != 0) {
        sqlite3 *db = stmt->db;
        if (BS_UNLIKELY(bs_has_pending_db(db) &&
                        (db->pending_reset_head != NULL || db->deferred_done_stmt != stmt))) {
            int frc = bs_flush_pending_resets_locked(db, NULL);
            if (BS_UNLIKELY(frc != SQLITE_OK)) return frc;
            if (BS_UNLIKELY(bs_fast_flags(db) != 0)) {
                return bs_step_slow(stmt);
            }
        }
        if (on == BS_ROW_BATCH) {
            bs_row_batch *b = stmt->batch;
            if (BS_LIKELY(b->pos + 1u < b->len &&
                          b->write_epoch == db->write_epoch)) {
                b->pos++;
                b->row_off += b->ncol;
                bs_flush_col_dirty(stmt);
                return SQLITE_ROW;
            }
            if (b->eof == 2u && BS_LIKELY(b->write_epoch == db->write_epoch)) {
                bs_clear_batch(b);
                db->deferred_done_stmt = NULL;
                stmt->on_row = BS_ROW_NONE;
                stmt->batch_misses = 0;
                db->reset_epoch++;
                stmt->step_state = BS_STEP_CLEAN_DONE;
                stmt->clean_done_epoch = db->reset_epoch;
                bs_flush_col_dirty(stmt);
                return SQLITE_DONE;
            }
        }
        int32_t err_rc = BSQLITE_OK;
        int br = bs_step_batch_locked(stmt, &on, &err_rc);
        if (br == SQLITE_ROW) return SQLITE_ROW;
        if (BS_UNLIKELY(br < 0)) return bs_step_err(stmt, err_rc);
        if (BS_UNLIKELY(br > 0)) {
            stmt->step_state = BS_STEP_OTHER;
            return br;
        }
    }
    if (BS_UNLIKELY(stmt->pending_flags != 0 || bs_has_pending_db(stmt->db))) {
        return bs_step_pending_fast(stmt, on);
    }
    if (on == BS_ROW_ONE) {
        sqlite3 *db = stmt->db;
        uint32_t out_applied = 0u;
        int bad = 0;
        int32_t rc = bs_step_bas_locked(stmt, &out_applied, &bad);
        if (BS_UNLIKELY(bad != 0)) return bad;
        if (BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) db->write_epoch++;
        db->reset_epoch++;
        if (BS_LIKELY(rc >= BSQLITE_ROW)) {
            int ret = bs_step_finish_locked(stmt, on, rc, out_applied);
            if (BS_UNLIKELY(ret != (int)rc)) return ret;
            if (rc == BSQLITE_DONE && (out_applied & BS_BAS_OUT_CLEAN_DONE)) {
                stmt->step_state = BS_STEP_CLEAN_DONE;
                stmt->clean_done_epoch = db->reset_epoch;
            } else {
                stmt->step_state = BS_STEP_OTHER;
            }
            return ret;
        }
        return bs_step_err(stmt, rc);
    }
    uint32_t out_applied = 0u;
    int32_t rc;
    if (stmt->meta_state != BS_META_CLEAN) {
        int bad = 0;
        rc = bs_step_bas_locked(stmt, &out_applied, &bad);
        if (BS_UNLIKELY(bad != 0)) return bad;
    } else {
        rc = bsqlite_step(stmt->handle);
    }
    if (BS_UNLIKELY(!stmt->readonly || stmt->ncol == 0)) stmt->db->write_epoch++;
    stmt->db->reset_epoch++;
    stmt->step_state = BS_STEP_OTHER;
    if (BS_LIKELY(rc >= BSQLITE_ROW)) {
        return bs_step_finish_locked(stmt, on, rc, out_applied);
    }
    return bs_step_err(stmt, rc);
}

BS_NOINLINE static int bs_reset_slow(sqlite3_stmt *stmt) {
    sqlite3 *db = stmt->db;
    uint8_t locked = db->locked;
    if (locked) (void)pthread_mutex_lock(&db->db_mtx.mtx);
    if (BS_UNLIKELY(db->trapped)) {
        if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(db->deferred_done_stmt == stmt)) {
        db->deferred_done_stmt = NULL;
    } else if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int frc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
            return frc;
        }
    }
    if (BS_UNLIKELY(stmt->handle == 0)) {
        if (BS_UNLIKELY(stmt->on_row == BS_ROW_BATCH)) bs_clear_batch(stmt->batch);
        if (stmt->pending_flags & BS_PEND_RESET) {
            bs_pending_reset_unlink(db, stmt);
            stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
        }
        stmt->on_row = BS_ROW_NONE;
        stmt->batch_misses = 0;
        stmt->step_state = BS_STEP_OTHER;
        if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
        return SQLITE_OK;
    }
    int32_t rc = bsqlite_reset(stmt->handle);
    if (BS_UNLIKELY(stmt->on_row == BS_ROW_BATCH)) bs_clear_batch(stmt->batch);
    if ((stmt->pending_flags & BS_PEND_RESET) && rc != BSQLITE_BUSY) {
        bs_pending_reset_unlink(db, stmt);
        stmt->pending_flags &= (uint8_t)~BS_PEND_RESET;
    }
    stmt->on_row = BS_ROW_NONE;
    stmt->batch_misses = 0;
    if (rc == BSQLITE_OK) stmt->step_state = BS_STEP_READY;
    else if (rc != BSQLITE_BUSY) stmt->step_state = BS_STEP_OTHER;
    if (rc != BSQLITE_TRAP) bs_arm_meta_refresh(stmt);
    bs_flush_col_dirty(stmt);
    if (BS_UNLIKELY(bs_is_interrupted(db))) {
        bs_maybe_clear_interrupt_locked(db);
    }
    int ret;
    if (BS_LIKELY(rc == BSQLITE_OK)) {
        if (BS_UNLIKELY(db->errmsg_dirty)) bs_clear_err_slow(db);
        ret = SQLITE_OK;
    } else {
        ret = bs_stmt_err(stmt, rc);
    }
    if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
    return ret;
}

BS_EXPORT int sqlite3_reset(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(!stmt)) return SQLITE_OK;
    if (BS_UNLIKELY(bs_fast_flags(stmt->db) != 0)) {
        return bs_reset_slow(stmt);
    }
    if (BS_UNLIKELY((stmt->pending_flags & BS_PEND_RESET) != 0)) {
        return SQLITE_OK;
    }
    if (stmt->step_state == BS_STEP_CLEAN_DONE &&
        BS_LIKELY(stmt->clean_done_epoch == stmt->db->reset_epoch &&
                  (stmt->pending_flags & BS_PEND_BINDS) == 0 &&
                  (stmt->on_row & 2u) == 0 &&
                  stmt->handle != 0)) {
        stmt->on_row = BS_ROW_NONE;
        stmt->batch_misses = 0;
        bs_flush_col_dirty(stmt);
        stmt->pending_flags = BS_PEND_RESET;
        bs_arm_meta_refresh(stmt);
        bs_pending_reset_link(stmt->db, stmt);
        return SQLITE_OK;
    }
    return bs_reset_slow(stmt);
}

BS_EXPORT int sqlite3_finalize(sqlite3_stmt *stmt) {
    if (!stmt) return SQLITE_OK;
    sqlite3 *db = stmt->db;
    bs_lock(db);

    if (stmt->prev) stmt->prev->next = stmt->next;
    else db->stmts_head = stmt->next;
    if (stmt->next) stmt->next->prev = stmt->prev;
    stmt->prev = NULL;
    stmt->next = NULL;
    int flush_rc = SQLITE_OK;
    if (BS_UNLIKELY(db->deferred_done_stmt == stmt)) {
        db->deferred_done_stmt = NULL;
    } else if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        flush_rc = bs_flush_deferred_done_locked(db);
    }
    if (BS_UNLIKELY(stmt->pending_flags & BS_PEND_RESET)) {
        bs_pending_reset_unlink(db, stmt);
    }
    bs_pbind_discard(stmt);
    stmt->pending_flags = 0;
    stmt->step_state = BS_STEP_READY;
    stmt->on_row = BS_ROW_NONE;
    stmt->batch_misses = 0;
    if (BS_UNLIKELY(bs_is_interrupted(db))) {
        bs_maybe_clear_interrupt_locked(db);
    }

    int ret = flush_rc;
    uint64_t h = stmt->handle;
    stmt->handle = 0;
    if (h != 0) {
        int32_t rc = bsqlite_finalize(h);
        if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
            ret = bs_record_trap(db);
        } else if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            if (db->trapped) {
                ret = SQLITE_INTERNAL;
            } else if (flush_rc == SQLITE_OK) {
                /* bsqlite_finalize already retired h; read diagnostic from db. */
                ret = bs_record_err(db, db->handle, rc);
            }
        } else if (!db->trapped && flush_rc == SQLITE_OK) {
            bs_clear_err(db);
        }
    }

    int dtors_cap = 0;
    bs_bind_dtor *dtors = bs_bind_dtors_detach_all_locked(stmt, &dtors_cap);
    bs_release_stmt_buffers(stmt);
    if (!db->zombie && db->stmt_freelist_len < BS_FREELIST_MAX) {
        stmt->db = NULL;
        stmt->free_next = db->stmt_freelist;
        db->stmt_freelist = stmt;
        db->stmt_freelist_len++;
    } else {
        free(stmt);
    }

    if (db->zombie && db->stmts_head == NULL && db->exec_depth == 0) {
        ret = bs_finish_zombie_and_unlock(db, ret);
        bs_run_and_free_dtors(dtors, dtors_cap);
        return ret;
    }

    bs_unlock(db);
    bs_run_and_free_dtors(dtors, dtors_cap);
    return ret;
}

BS_EXPORT int sqlite3_exec(sqlite3 *db, const char *sql, sqlite3_callback xCallback,
                           void *pArg, char **pzErrMsg) {
    if (pzErrMsg) *pzErrMsg = NULL;
    if (!db) return SQLITE_MISUSE;
    if (!sql) return SQLITE_OK;

    bs_lock(db);
    if (BS_UNLIKELY(db->handle == 0 || db->zombie)) {
        int rc = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
        bs_unlock(db);
        return rc;
    }
    if (BS_UNLIKELY(db->trapped)) {
        if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        int frc = bs_flush_pending_resets_locked(db, NULL);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            bs_unlock(db);
            return frc;
        }
    }
    db->reset_epoch++;

    if (!xCallback && !db->busy_handler) {
        size_t len = strlen(sql);
        if (len == 0) {
            bs_clear_err(db);
            bs_unlock(db);
            return SQLITE_OK;
        }
        if (BS_UNLIKELY(len > (size_t)db->limits[SQLITE_LIMIT_SQL_LENGTH])) {
            int ret = bs_set_simple_err(db, SQLITE_TOOBIG, "statement too long");
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            bs_unlock(db);
            return ret;
        }
        if (BS_UNLIKELY(bs_is_interrupted(db))) {
            bs_maybe_clear_interrupt_locked(db);
            int ret = bs_set_simple_err(db, SQLITE_INTERRUPT, "interrupted");
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            bs_unlock(db);
            return ret;
        }
        int32_t rc = bsqlite_exec(db->handle, (const uint8_t *)sql, len);
        db->write_epoch++;
        db->reset_epoch++;
        if (BS_LIKELY(rc == BSQLITE_OK)) {
            bs_clear_err(db);
            bs_unlock(db);
            return SQLITE_OK;
        }
        int ret = bs_record_err(db, db->handle, rc);
        if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
        bs_unlock(db);
        return ret;
    }

    const char *p = sql;
    if (*p == '\0') {
        bs_clear_err(db);
        bs_unlock(db);
        return SQLITE_OK;
    }
    int final_rc = SQLITE_OK;
    db->exec_depth++;
    while (*p) {
        sqlite3_stmt *stmt = NULL;
        const char *tail = NULL;
        int rc = sqlite3_prepare_v2(db, p, -1, &stmt, &tail);
        if (rc != SQLITE_OK) {
            final_rc = rc;
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        if (!stmt) {
            if (!tail || tail == p) break;
            p = tail;
            continue;
        }

        int aborted = 0;
        int fetch_err = 0;
        if (!xCallback) {
            while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            }
        } else {
            int ncol = sqlite3_column_count(stmt);
            char *stack_cols[16];
            char *stack_vals[16];
            char **az_cols = stack_cols;
            char **az_vals = stack_vals;
            int heap_arr = 0;
            if (ncol > 16) {
                az_cols = (char **)malloc((size_t)ncol * sizeof(char *));
                az_vals = (char **)malloc((size_t)ncol * sizeof(char *));
                if (!az_cols || !az_vals) {
                    free(az_cols);
                    free(az_vals);
                    (void)sqlite3_finalize(stmt);
                    final_rc = db->trapped ? SQLITE_INTERNAL
                        : bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
                    if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
                    break;
                }
                heap_arr = 1;
            }

            int cols_loaded = 0;
            while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
                if (!cols_loaded) {
                    for (int i = 0; i < ncol; i++) {
                        const char *nm = sqlite3_column_name(stmt, i);
                        if (BS_UNLIKELY(!nm && (db->trapped || db->errmsg_dirty))) {
                            fetch_err = 1;
                            break;
                        }
                        az_cols[i] = (char *)(nm ? nm : "");
                    }
                    if (BS_UNLIKELY(fetch_err)) break;
                    cols_loaded = 1;
                }
                for (int i = 0; i < ncol; i++) {
                    const unsigned char *v = sqlite3_column_text(stmt, i);
                    if (BS_UNLIKELY(!v && (db->trapped || db->errmsg_dirty))) {
                        fetch_err = 1;
                        break;
                    }
                    az_vals[i] = (char *)v;
                }
                if (BS_UNLIKELY(fetch_err)) break;
                if (xCallback(pArg, ncol, az_vals, az_cols) != 0) {
                    aborted = 1;
                    break;
                }
            }

            if (heap_arr) {
                free(az_cols);
                free(az_vals);
            }
        }

        int save_step_err = (!aborted && !fetch_err && rc != SQLITE_DONE);
        int saved_primary = 0;
        int saved_ext = 0;
        char saved_buf[BS_ERRMSG_INLINE];
        size_t saved_len = 0;
        if (BS_UNLIKELY((fetch_err || save_step_err) && !db->trapped)) {
            saved_primary = db->last_primary;
            saved_ext = db->last_extended;
            const char *em = db->errmsg_dirty ? db->errmsg : sqlite3_errstr(saved_primary);
            saved_len = strlen(em);
            if (saved_len >= sizeof(saved_buf)) saved_len = sizeof(saved_buf) - 1;
            if (saved_len > 0) memcpy(saved_buf, em, saved_len);
            saved_buf[saved_len] = '\0';
        }

        int frc = sqlite3_finalize(stmt);
        if (BS_UNLIKELY(db->trapped)) {
            final_rc = SQLITE_INTERNAL;
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        if (BS_UNLIKELY(fetch_err)) {
            bs_set_err_str(db, saved_primary, saved_ext, -1, saved_buf, saved_len);
            final_rc = bs_ret_code(db);
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        if (aborted) {
            final_rc = bs_set_simple_err(db, SQLITE_ABORT, "query aborted");
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        if (rc != SQLITE_DONE) {
            if ((frc == SQLITE_OK || db->zombie) && save_step_err && saved_primary != SQLITE_OK) {
                bs_set_err_str(db, saved_primary, saved_ext, -1, saved_buf, saved_len);
                final_rc = bs_ret_code(db);
            } else {
                final_rc = (frc != SQLITE_OK) ? frc : rc;
            }
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        if (frc != SQLITE_OK) {
            final_rc = frc;
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        if (!tail || tail == p || *tail == '\0') break;
        if (BS_UNLIKELY(db->zombie)) {
            final_rc = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
            if (pzErrMsg) *pzErrMsg = bs_dup_errmsg(db);
            break;
        }
        p = tail;
    }

    db->exec_depth--;
    if (BS_UNLIKELY(db->zombie && db->stmts_head == NULL && db->exec_depth == 0)) {
        return bs_finish_zombie_and_unlock(db, final_rc);
    }
    bs_unlock(db);
    return final_rc;
}

/* ---------- Bind ---------- */

BS_NOINLINE static int bs_bind_null_slow(sqlite3_stmt *stmt, int idx) {
    if (BS_UNLIKELY(!stmt)) return SQLITE_MISUSE;
    sqlite3 *db = stmt->db;
    if (bs_fast_flags(db) == 0 && !stmt->has_bind_dtors && !stmt->has_large_bind) {
        int br = bs_pbind_try_scalar(stmt, idx, (uint8_t)BSQLITE_NULL, 0u);
        if (br == 1) return SQLITE_OK;
        if (br < 0) return -br;
    }
    bs_bind_dtor old_dtor = {NULL, NULL};
    bs_lock(db);
    if (BS_UNLIKELY(db->trapped)) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int frc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(frc != SQLITE_OK)) { bs_unlock(db); return frc; }
    }
    if (BS_UNLIKELY(idx < 1)) {
        int ret = bs_set_range(db);
        bs_unlock(db);
        return ret;
    }
    if (BS_UNLIKELY(stmt->pending_flags != 0 && stmt->handle != 0 && idx <= stmt->nparam)) {
        int frc = bs_flush_pending_stmt_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    int32_t rc = bsqlite_bind_null(stmt->handle, (uint32_t)idx);
    if (BS_LIKELY(rc == BSQLITE_OK)) {
        bs_bind_record_null(stmt, idx);
        old_dtor = bs_bind_dtor_take_locked(stmt, idx);
        bs_clear_err(db);
        bs_unlock(db);
        bs_run_dtor_entry(old_dtor);
        return SQLITE_OK;
    }
    int ret = bs_stmt_err(stmt, rc);
    bs_unlock(db);
    return ret;
}

BS_EXPORT int sqlite3_bind_null(sqlite3_stmt *stmt, int idx) {
    if (BS_LIKELY(stmt != NULL && bs_fast_flags(stmt->db) == 0 &&
                  !stmt->has_bind_dtors && !stmt->has_large_bind &&
                  idx >= 1 && idx <= stmt->nparam && (uint32_t)idx <= 0xffffu &&
                  stmt->handle != 0 &&
                  (stmt->step_state == BS_STEP_READY || (stmt->pending_flags & BS_PEND_RESET)))) {
        bs_pending_binds *pb = stmt->pbinds;
        if (BS_LIKELY(pb != NULL && pb->len <= BS_PBINDS_CAP - 8u)) {
            uint8_t *dst = pb->buf + pb->len;
            bs_put_le16(dst, (uint16_t)idx);
            dst[2] = (uint8_t)BSQLITE_NULL;
            dst[3] = 0u;
            bs_put_le32(dst + 4, 0u);
            pb->len += 8u;
            pb->count++;
            if ((uint32_t)idx <= 64u) pb->mask |= 1ULL << (unsigned)(idx - 1);
            stmt->pending_flags |= BS_PEND_BINDS;
            return SQLITE_OK;
        }
    }
    return bs_bind_null_slow(stmt, idx);
}

BS_NOINLINE static int bs_bind_i64_slow(sqlite3_stmt *stmt, int idx, sqlite3_int64 val) {
    if (!stmt) return SQLITE_MISUSE;
    sqlite3 *db = stmt->db;
    if (bs_fast_flags(db) == 0 && !stmt->has_bind_dtors && !stmt->has_large_bind) {
        int br = bs_pbind_try_scalar(stmt, idx, (uint8_t)BSQLITE_INTEGER, (uint64_t)(int64_t)val);
        if (br == 1) return SQLITE_OK;
        if (br < 0) return -br;
    }
    uint8_t locked = db->locked;
    bs_bind_dtor old_dtor = {NULL, NULL};
    if (locked) (void)pthread_mutex_lock(&db->db_mtx.mtx);
    int ret;
    if (BS_UNLIKELY(db->trapped)) {
        ret = SQLITE_INTERNAL;
    } else if (BS_UNLIKELY(db->deferred_done_stmt != NULL) &&
               (ret = bs_flush_deferred_done_locked(db)) != SQLITE_OK) {
        /* flush error recorded in ret */
    } else if (BS_UNLIKELY(idx < 1)) {
        ret = bs_set_range(db);
    } else if (BS_UNLIKELY(stmt->pending_flags != 0 && stmt->handle != 0 && idx <= stmt->nparam) &&
               (ret = bs_flush_pending_stmt_locked(stmt)) != SQLITE_OK) {
        /* flush error recorded in ret */
    } else {
        int32_t rc = bsqlite_bind_int64(stmt->handle, (uint32_t)idx, (int64_t)val);
        if (BS_LIKELY(rc == BSQLITE_OK)) {
            bs_bind_record_i64(stmt, idx, val);
            old_dtor = bs_bind_dtor_take_locked(stmt, idx);
            if (BS_UNLIKELY(db->errmsg_dirty)) bs_clear_err_slow(db);
            ret = SQLITE_OK;
        } else {
            ret = bs_stmt_err(stmt, rc);
        }
    }
    if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
    bs_run_dtor_entry(old_dtor);
    return ret;
}

BS_EXPORT int sqlite3_bind_int64(sqlite3_stmt *stmt, int idx, sqlite3_int64 val) {
    if (BS_LIKELY(stmt != NULL && bs_fast_flags(stmt->db) == 0 &&
                  !stmt->has_bind_dtors && !stmt->has_large_bind &&
                  idx >= 1 && idx <= stmt->nparam && (uint32_t)idx <= 0xffffu &&
                  stmt->handle != 0 &&
                  (stmt->step_state == BS_STEP_READY || (stmt->pending_flags & BS_PEND_RESET)))) {
        bs_pending_binds *pb = stmt->pbinds;
        if (BS_LIKELY(pb != NULL && pb->len <= BS_PBINDS_CAP - 16u)) {
            uint8_t *dst = pb->buf + pb->len;
            bs_put_bind_hdr(dst, (uint16_t)idx, (uint8_t)BSQLITE_INTEGER, 8u);
            bs_put_le64(dst + 8, (uint64_t)(int64_t)val);
            pb->len += 16u;
            pb->count++;
            if ((uint32_t)idx <= 64u) pb->mask |= 1ULL << (unsigned)(idx - 1);
            stmt->pending_flags |= BS_PEND_BINDS;
            return SQLITE_OK;
        }
    }
    return bs_bind_i64_slow(stmt, idx, val);
}

BS_EXPORT int sqlite3_bind_int(sqlite3_stmt *stmt, int idx, int val) {
    return sqlite3_bind_int64(stmt, idx, (sqlite3_int64)val);
}

BS_NOINLINE static int bs_bind_dbl_slow(sqlite3_stmt *stmt, int idx, double val) {
    if (BS_UNLIKELY(!stmt)) return SQLITE_MISUSE;
    sqlite3 *db = stmt->db;
    if (bs_fast_flags(db) == 0 && !stmt->has_bind_dtors && !stmt->has_large_bind) {
        uint64_t bits = 0u;
        memcpy(&bits, &val, sizeof(bits));
        int br = bs_pbind_try_scalar(stmt, idx, (uint8_t)BSQLITE_FLOAT, bits);
        if (br == 1) return SQLITE_OK;
        if (br < 0) return -br;
    }
    bs_bind_dtor old_dtor = {NULL, NULL};
    bs_lock(db);
    if (BS_UNLIKELY(db->trapped)) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int frc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(frc != SQLITE_OK)) { bs_unlock(db); return frc; }
    }
    if (BS_UNLIKELY(idx < 1)) {
        int ret = bs_set_range(db);
        bs_unlock(db);
        return ret;
    }
    if (BS_UNLIKELY(stmt->pending_flags != 0 && stmt->handle != 0 && idx <= stmt->nparam)) {
        int frc = bs_flush_pending_stmt_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    int32_t rc = bsqlite_bind_double(stmt->handle, (uint32_t)idx, val);
    if (BS_LIKELY(rc == BSQLITE_OK)) {
        bs_bind_record_dbl(stmt, idx, val);
        old_dtor = bs_bind_dtor_take_locked(stmt, idx);
        bs_clear_err(db);
        bs_unlock(db);
        bs_run_dtor_entry(old_dtor);
        return SQLITE_OK;
    }
    int ret = bs_stmt_err(stmt, rc);
    bs_unlock(db);
    return ret;
}

BS_EXPORT int sqlite3_bind_double(sqlite3_stmt *stmt, int idx, double val) {
    if (BS_LIKELY(stmt != NULL && bs_fast_flags(stmt->db) == 0 &&
                  !stmt->has_bind_dtors && !stmt->has_large_bind &&
                  idx >= 1 && idx <= stmt->nparam && (uint32_t)idx <= 0xffffu &&
                  stmt->handle != 0 &&
                  (stmt->step_state == BS_STEP_READY || (stmt->pending_flags & BS_PEND_RESET)))) {
        bs_pending_binds *pb = stmt->pbinds;
        if (BS_LIKELY(pb != NULL && pb->len <= BS_PBINDS_CAP - 16u)) {
            uint64_t bits = 0u;
            memcpy(&bits, &val, sizeof(bits));
            uint8_t *dst = pb->buf + pb->len;
            bs_put_le16(dst, (uint16_t)idx);
            dst[2] = (uint8_t)BSQLITE_FLOAT;
            dst[3] = 0u;
            bs_put_le32(dst + 4, 8u);
            bs_put_le64(dst + 8, bits);
            pb->len += 16u;
            pb->count++;
            if ((uint32_t)idx <= 64u) pb->mask |= 1ULL << (unsigned)(idx - 1);
            stmt->pending_flags |= BS_PEND_BINDS;
            return SQLITE_OK;
        }
    }
    return bs_bind_dbl_slow(stmt, idx, val);
}

static int bs_bind_bytes_locked(sqlite3_stmt *stmt, int idx, const void *data, sqlite3_uint64 len,
                                int is_text, int is_zeroblob,
                                const void *dtor_ptr, sqlite3_destructor_type xDel,
                                bs_bind_dtor *out_old_dtor) {
    sqlite3 *db = stmt->db;
    if (BS_UNLIKELY(db->trapped)) {
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int frc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(frc != SQLITE_OK)) return frc;
    }
    if (BS_UNLIKELY(idx < 1)) {
        return bs_set_range(db);
    }
    if (BS_UNLIKELY(stmt->handle == 0)) {
        return bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
    }
    if (BS_UNLIKELY(idx > stmt->nparam)) {
        return bs_set_range(db);
    }
    if (BS_UNLIKELY(len > (sqlite3_uint64)db->limits[SQLITE_LIMIT_LENGTH])) {
        return bs_set_simple_err(db, SQLITE_TOOBIG, "string or blob too big");
    }
    bs_bind_dtor *dslot = NULL;
    if (BS_UNLIKELY(dtor_ptr != NULL && bs_is_custom_dtor(xDel))) {
        dslot = bs_bind_dtors_ensure_locked(stmt, idx);
        if (!dslot) {
            return bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        }
    }
    if (BS_UNLIKELY(stmt->pending_flags != 0)) {
        int frc = bs_flush_pending_stmt_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            return frc;
        }
    }
    int32_t rc = is_text
        ? bsqlite_bind_text(stmt->handle, (uint32_t)idx, (const uint8_t *)data, (size_t)len)
        : bsqlite_bind_blob(stmt->handle, (uint32_t)idx, (const uint8_t *)data, (size_t)len);
    if (BS_LIKELY(rc == BSQLITE_OK)) {
        bs_bind_record_bytes(stmt, idx, data, (size_t)len, is_text, is_zeroblob);
        if (BS_UNLIKELY(dslot != NULL)) {
            *out_old_dtor = *dslot;
            dslot->ptr = (void *)(uintptr_t)dtor_ptr;
            dslot->xDel = xDel;
            if (!out_old_dtor->xDel) {
                stmt->bind_dtors_active++;
                stmt->has_bind_dtors = 1;
            }
        } else {
            *out_old_dtor = bs_bind_dtor_take_locked(stmt, idx);
        }
        bs_clear_err(db);
        return SQLITE_OK;
    }
    return bs_stmt_err(stmt, rc);
}

BS_NOINLINE static int bs_bind_bytes_ex_slow(sqlite3_stmt *stmt, int idx, const void *data,
                                             sqlite3_uint64 len, sqlite3_destructor_type xDel,
                                             int is_text, int is_zeroblob) {
    if (!data) {
        return sqlite3_bind_null(stmt, idx);
    }
    if (BS_UNLIKELY(!stmt)) {
        bs_call_dtor(data, xDel);
        return SQLITE_MISUSE;
    }
    sqlite3 *db = stmt->db;
    if (!is_zeroblob && bs_fast_flags(db) == 0 &&
        !stmt->has_bind_dtors && !stmt->has_large_bind && !bs_is_custom_dtor(xDel)) {
        int br = bs_pbind_try_bytes(stmt, idx, data, len,
                                    is_text ? (uint8_t)BSQLITE_TEXT : (uint8_t)BSQLITE_BLOB);
        if (br == 1) return SQLITE_OK;
        if (br < 0) return -br;
    }
    bs_bind_dtor old_dtor = {NULL, NULL};
    bs_lock(db);
    int ret = bs_bind_bytes_locked(stmt, idx, data, len, is_text, is_zeroblob,
                                   data, xDel, &old_dtor);
    bs_unlock(db);
    if (ret != SQLITE_OK) {
        bs_call_dtor(data, xDel);
    }
    bs_run_dtor_entry(old_dtor);
    return ret;
}

static inline int bs_bind_bytes_ex(sqlite3_stmt *stmt, int idx, const void *data, sqlite3_uint64 len,
                                   sqlite3_destructor_type xDel, int is_text, int is_zeroblob) {
    if (BS_LIKELY(data != NULL && stmt != NULL && !is_zeroblob &&
                  bs_fast_flags(stmt->db) == 0 &&
                  !stmt->has_bind_dtors && !stmt->has_large_bind &&
                  !bs_is_custom_dtor(xDel) && idx >= 1 && idx <= stmt->nparam &&
                  (uint32_t)idx <= 0xffffu && stmt->handle != 0 &&
                  len <= 64u &&
                  len <= (sqlite3_uint64)stmt->db->limits[SQLITE_LIMIT_LENGTH] &&
                  (stmt->step_state == BS_STEP_READY || (stmt->pending_flags & BS_PEND_RESET)))) {
        bs_pending_binds *pb = stmt->pbinds;
        uint32_t rlen = (uint32_t)len;
        if (BS_LIKELY(pb != NULL && pb->len <= BS_PBINDS_CAP - 8u - rlen)) {
            uint8_t *dst = pb->buf + pb->len;
            bs_put_bind_hdr(dst, (uint16_t)idx,
                            is_text ? (uint8_t)BSQLITE_TEXT : (uint8_t)BSQLITE_BLOB, rlen);
            bs_short_copy_64(dst + 8, data, rlen);
            pb->len += 8u + rlen;
            pb->count++;
            if ((uint32_t)idx <= 64u) pb->mask |= 1ULL << (unsigned)(idx - 1);
            stmt->pending_flags |= BS_PEND_BINDS;
            return SQLITE_OK;
        }
    }
    return bs_bind_bytes_ex_slow(stmt, idx, data, len, xDel, is_text, is_zeroblob);
}

static inline int bs_bind_bytes(sqlite3_stmt *stmt, int idx, const void *data, sqlite3_uint64 len,
                                sqlite3_destructor_type xDel, int is_text) {
    return bs_bind_bytes_ex(stmt, idx, data, len, xDel, is_text, 0);
}

BS_EXPORT int sqlite3_bind_text(sqlite3_stmt *stmt, int idx, const char *zData, int nBytes,
                                sqlite3_destructor_type xDel) {
    if (!zData) return sqlite3_bind_null(stmt, idx);
    sqlite3_uint64 len = (nBytes < 0) ? (sqlite3_uint64)strlen(zData) : (sqlite3_uint64)nBytes;
    return bs_bind_bytes(stmt, idx, zData, len, xDel, 1);
}

BS_EXPORT int sqlite3_bind_text64(sqlite3_stmt *stmt, int idx, const char *zData,
                                  sqlite3_uint64 nBytes, sqlite3_destructor_type xDel,
                                  unsigned char encoding) {
    if (!zData) return sqlite3_bind_null(stmt, idx);
    if (encoding != SQLITE_UTF8) {
        int ret = SQLITE_MISUSE;
        if (stmt) {
            sqlite3 *db = stmt->db;
            bs_lock(db);
            ret = db->trapped ? SQLITE_INTERNAL
                : bs_set_simple_err(db, SQLITE_ERROR, "bsqlite: only UTF-8 text is supported");
            bs_unlock(db);
        }
        bs_call_dtor(zData, xDel);
        return ret;
    }
    return bs_bind_bytes(stmt, idx, zData, nBytes, xDel, 1);
}

BS_EXPORT int sqlite3_bind_blob(sqlite3_stmt *stmt, int idx, const void *zData, int nBytes,
                                sqlite3_destructor_type xDel) {
    if (!zData) return sqlite3_bind_null(stmt, idx);
    if (nBytes < 0) {
        /* SQLite documents negative nBytes for sqlite3_bind_blob as undefined
         * behavior. Fail closed with SQLITE_MISUSE without invoking xDel
         * (matching SQLITE_ENABLE_API_ARMOR / macOS SQLite 3.51.0) so callers
         * retain ownership of zData and avoid a double-free on the error path. */
        if (stmt) {
            sqlite3 *db = stmt->db;
            bs_lock(db);
            int ret = db->trapped ? SQLITE_INTERNAL
                : bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
            bs_unlock(db);
            return ret;
        }
        return SQLITE_MISUSE;
    }
    return bs_bind_bytes(stmt, idx, zData, (sqlite3_uint64)nBytes, xDel, 0);
}

BS_EXPORT int sqlite3_bind_blob64(sqlite3_stmt *stmt, int idx, const void *zData,
                                  sqlite3_uint64 nBytes, sqlite3_destructor_type xDel) {
    if (!zData) return sqlite3_bind_null(stmt, idx);
    return bs_bind_bytes(stmt, idx, zData, nBytes, xDel, 0);
}

BS_EXPORT int sqlite3_bind_zeroblob64(sqlite3_stmt *stmt, int idx, sqlite3_uint64 n) {
    if (BS_UNLIKELY(!stmt)) return SQLITE_MISUSE;
    sqlite3 *db = stmt->db;
    bs_bind_dtor old_dtor = {NULL, NULL};
    bs_lock(db);
    int ret;
    uint8_t *buf = NULL;
    if (BS_UNLIKELY(db->trapped)) {
        ret = SQLITE_INTERNAL;
    } else if (BS_UNLIKELY(db->deferred_done_stmt != NULL) &&
               (ret = bs_flush_deferred_done_locked(db)) != SQLITE_OK) {
        /* flush error recorded in ret */
    } else if (BS_UNLIKELY(idx < 1)) {
        ret = bs_set_range(db);
    } else if (BS_UNLIKELY(stmt->handle == 0)) {
        ret = bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
    } else if (BS_UNLIKELY(idx > stmt->nparam)) {
        ret = bs_set_range(db);
    } else if (BS_UNLIKELY(n > (sqlite3_uint64)db->limits[SQLITE_LIMIT_LENGTH])) {
        ret = bs_set_simple_err(db, SQLITE_TOOBIG, "string or blob too big");
    } else if (n <= BS_ZERO_BUF_SIZE) {
        ret = bs_bind_bytes_locked(stmt, idx, bs_zero_buf, n, 0, 1, NULL, SQLITE_STATIC, &old_dtor);
    } else {
        /* Keep db_mtx held across calloc (as in bs_reprepare_idle_stmts_locked) so concurrent finalize cannot retire stmt or zombie db. */
        buf = (uint8_t *)BS_CALLOC(1, (size_t)n);
        if (!buf) {
            ret = bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        } else {
            ret = bs_bind_bytes_locked(stmt, idx, buf, n, 0, 1, NULL, SQLITE_STATIC, &old_dtor);
        }
    }
    bs_unlock(db);
    free(buf);
    bs_run_dtor_entry(old_dtor);
    return ret;
}

BS_EXPORT int sqlite3_bind_zeroblob(sqlite3_stmt *stmt, int idx, int n) {
    if (n <= 0) return sqlite3_bind_zeroblob64(stmt, idx, 0);
    return sqlite3_bind_zeroblob64(stmt, idx, (sqlite3_uint64)n);
}

BS_EXPORT int sqlite3_clear_bindings(sqlite3_stmt *stmt) {
    if (BS_UNLIKELY(!stmt)) return SQLITE_OK;
    sqlite3 *db = stmt->db;
    bs_bind_dtor *dtors = NULL;
    int dtors_cap = 0;
    bs_lock(db);
    if (BS_UNLIKELY(db->trapped)) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(db->deferred_done_stmt != NULL)) {
        int frc = bs_flush_deferred_done_locked(db);
        if (BS_UNLIKELY(frc != SQLITE_OK)) { bs_unlock(db); return frc; }
    }
    if (BS_UNLIKELY(stmt->pending_flags & BS_PEND_RESET)) {
        int frc = bs_flush_pending_reset_only_locked(stmt);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    int32_t rc = bsqlite_clear_bindings(stmt->handle);
    if (BS_LIKELY(rc == BSQLITE_OK)) {
        stmt->retained_bytes = 0;
        stmt->has_large_bind = 0;
        bs_pbind_discard(stmt);
        bs_clear_shadow_binds(stmt);
        dtors = bs_bind_dtors_detach_all_locked(stmt, &dtors_cap);
        bs_clear_err(db);
        bs_unlock(db);
        bs_run_and_free_dtors(dtors, dtors_cap);
        return SQLITE_OK;
    }
    int ret = bs_stmt_err(stmt, rc);
    bs_unlock(db);
    return ret;
}

/* ---------- Columns ---------- */

BS_EXPORT int sqlite3_column_count(sqlite3_stmt *stmt) {
    if (!stmt) return 0;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int n = stmt->ncol;
    bs_unlock(db);
    return n;
}

BS_EXPORT int sqlite3_data_count(sqlite3_stmt *stmt) {
    if (!stmt) return 0;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int n = stmt->on_row ? stmt->ncol : 0;
    bs_unlock(db);
    return n;
}

BS_COLD static sqlite3_int64 bs_col_i64_err(sqlite3_stmt *stmt, int32_t rc) {
    (void)bs_record_err(stmt->db, stmt->handle, rc);
    return 0;
}

BS_COLD static double bs_col_dbl_err(sqlite3_stmt *stmt, int32_t rc) {
    (void)bs_record_err(stmt->db, stmt->handle, rc);
    return 0.0;
}

BS_NOINLINE static sqlite3_int64 bs_batch_col_i64_conv(const bs_row_batch *b, uint8_t tag, uint64_t raw) {
    if (tag == SQLITE_FLOAT) {
        double f = 0.0;
        memcpy(&f, &raw, sizeof(f));
        if (isnan(f)) return 0;
        if (f <= -9223372036854775808.0) return INT64_MIN;
        if (f >= 9223372036854775808.0) return INT64_MAX;
        return (sqlite3_int64)f;
    }
    if (tag == SQLITE_TEXT || tag == SQLITE_BLOB) {
        uint32_t len = (uint32_t)raw;
        const uint8_t *s = len ? (b->bytes + (uint32_t)(raw >> 32)) : bs_empty_text;
        uint32_t i = 0;
        while (i < len && (bs_is_space(s[i]) || s[i] == '\v')) i++;
        int neg = (i < len && s[i] == '-');
        if (i < len && (neg || s[i] == '+')) i++;
        int64_t n = 0;
        while (i < len && bs_is_digit(s[i])) {
            int64_t digit = (int64_t)(s[i] - '0');
            if (n > (INT64_MAX - digit) / 10) return neg ? INT64_MIN : INT64_MAX;
            n = n * 10 + digit;
            i++;
        }
        return neg ? -n : n;
    }
    return 0;
}

static inline sqlite3_int64 bs_batch_col_i64(const bs_row_batch *b, int iCol) {
    uint32_t idx = b->row_off + (uint32_t)iCol;
    uint8_t tag = b->tags[idx];
    uint64_t raw = b->vals[idx];
    if (BS_LIKELY(tag == SQLITE_INTEGER)) return (sqlite3_int64)raw;
    if (tag == SQLITE_NULL) return 0;
    return bs_batch_col_i64_conv(b, tag, raw);
}

BS_NOINLINE static sqlite3_int64 bs_batch_col_i64_slow(const bs_row_batch *b, int iCol) {
    return bs_batch_col_i64(b, iCol);
}

BS_NOINLINE static double bs_batch_col_dbl_locked(sqlite3_stmt *stmt, int iCol) {
    const bs_row_batch *b = stmt->batch;
    uint32_t idx = b->row_off + (uint32_t)iCol;
    uint8_t tag = b->tags[idx];
    uint64_t raw = b->vals[idx];
    if (tag == SQLITE_FLOAT) {
        double f = 0.0;
        memcpy(&f, &raw, sizeof(f));
        return f;
    }
    if (tag == SQLITE_INTEGER) return (double)(int64_t)raw;
    if (tag == SQLITE_NULL) return 0.0;
    if (BS_UNLIKELY(tag != SQLITE_TEXT && tag != SQLITE_BLOB)) {
        (void)bs_set_simple_err(stmt->db, SQLITE_INTERNAL, "invalid batch column tag");
        return 0.0;
    }
    uint32_t len = (uint32_t)raw;
    const uint8_t *s = len ? (b->bytes + (uint32_t)(raw >> 32)) : bs_empty_text;
    double v = 0.0;
    int32_t rc = bsqlite_parse_real(s, (size_t)len, &v);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        if (rc == BSQLITE_TRAP) (void)bs_record_trap(stmt->db);
        else (void)bs_record_err(stmt->db, stmt->handle, rc);
        return 0.0;
    }
    return v;
}

static int bs_col_slot_grow(sqlite3_stmt *stmt, bs_col_buf *slot, uint64_t needed) {
    if (needed >= (uint64_t)SIZE_MAX) {
        (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
        return 0;
    }
    uint8_t *nb = (uint8_t *)malloc((size_t)needed + 1u);
    if (!nb) {
        (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
        return 0;
    }
    if (slot->ptr && slot->ptr != slot->inline_buf) free(slot->ptr);
    slot->ptr = nb;
    slot->cap = needed;
    stmt->ever_col_fetched = 1;
    return 1;
}

BS_NOINLINE static bs_col_buf *bs_batch_fill_slot(sqlite3_stmt *stmt, int iCol, bs_col_buf *slot) {
    if (!slot->ptr) {
        slot->ptr = slot->inline_buf;
        slot->cap = BS_COL_INLINE - 1;
    }
    const bs_row_batch *b = stmt->batch;
    uint32_t idx = b->row_off + (uint32_t)iCol;
    uint8_t tag = b->tags[idx];
    uint64_t raw = b->vals[idx];
    if (tag == SQLITE_NULL) {
        slot->ptr[0] = '\0';
        slot->len = 0;
        slot->type = SQLITE_NULL;
    } else if (tag == SQLITE_INTEGER) {
        int n = snprintf((char *)slot->ptr, (size_t)slot->cap + 1u, "%lld", (long long)(int64_t)raw);
        if (n < 0) n = 0;
        if ((uint64_t)n > slot->cap) n = (int)slot->cap;
        slot->ptr[n] = '\0';
        slot->len = (uint64_t)n;
        slot->type = SQLITE_INTEGER;
    } else if (tag == SQLITE_FLOAT) {
        uint64_t needed = 0;
        int32_t rc = bsqlite_format_real(raw, slot->ptr, (size_t)slot->cap, &needed);
        if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            if (rc == BSQLITE_TRAP) (void)bs_record_trap(stmt->db);
            else (void)bs_record_err(stmt->db, stmt->handle, rc);
            return NULL;
        }
        if (BS_UNLIKELY(needed > slot->cap)) {
            if (needed >= (uint64_t)SIZE_MAX) {
                (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
                return NULL;
            }
            size_t new_cap = (size_t)needed;
            uint8_t *nb = (uint8_t *)malloc(new_cap + 1u);
            if (!nb) {
                (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
                return NULL;
            }
            uint64_t needed2 = 0;
            rc = bsqlite_format_real(raw, nb, new_cap, &needed2);
            if (BS_UNLIKELY(rc != BSQLITE_OK)) {
                free(nb);
                if (rc == BSQLITE_TRAP) (void)bs_record_trap(stmt->db);
                else (void)bs_record_err(stmt->db, stmt->handle, rc);
                return NULL;
            }
            if (slot->ptr != slot->inline_buf) free(slot->ptr);
            slot->ptr = nb;
            slot->cap = (uint64_t)new_cap;
            stmt->ever_col_fetched = 1;
            if (needed2 < needed) needed = needed2;
        }
        slot->ptr[needed] = '\0';
        slot->len = needed;
        slot->type = SQLITE_FLOAT;
    } else if (tag == SQLITE_TEXT || tag == SQLITE_BLOB) {
        uint32_t len = (uint32_t)raw;
        uint32_t off = (uint32_t)(raw >> 32);
        if (len > slot->cap && !bs_col_slot_grow(stmt, slot, (uint64_t)len)) return NULL;
        if (len > 0) memcpy(slot->ptr, b->bytes + off, (size_t)len);
        slot->ptr[len] = '\0';
        slot->len = (uint64_t)len;
        slot->type = tag;
    } else {
        (void)bs_set_simple_err(stmt->db, SQLITE_INTERNAL, "invalid batch column tag");
        return NULL;
    }
    slot->row_epoch = stmt->row_epoch;
    stmt->col_dirty = 1;
    stmt->ever_col_fetched = 1;
    return slot;
}

BS_NOINLINE static sqlite3_int64 bs_col_i64_slow(sqlite3_stmt *stmt, int iCol) {
    sqlite3 *db = stmt->db;
    uint8_t locked = db->locked;
    if (locked) (void)pthread_mutex_lock(&db->db_mtx.mtx);
    sqlite3_int64 out = 0;
    uint8_t on = stmt->on_row;
    if (BS_LIKELY(on && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        if (BS_UNLIKELY(on == BS_ROW_BATCH)) {
            out = bs_batch_col_i64_slow(stmt->batch, iCol);
        } else {
            int64_t v = 0;
            int32_t rc = bsqlite_column_int64(stmt->handle, (uint32_t)iCol, &v);
            out = BS_LIKELY(rc == BSQLITE_OK) ? (sqlite3_int64)v : bs_col_i64_err(stmt, rc);
        }
    }
    if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
    return out;
}

BS_EXPORT sqlite3_int64 sqlite3_column_int64(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return 0;
    if (BS_UNLIKELY(bs_fast_flags(stmt->db) != 0)) {
        return bs_col_i64_slow(stmt, iCol);
    }
    if (BS_UNLIKELY((unsigned int)iCol >= (unsigned int)stmt->ncol)) return 0;
    uint8_t on = stmt->on_row;
    if (on == BS_ROW_BATCH) {
        return bs_batch_col_i64(stmt->batch, iCol);
    }
    if (BS_UNLIKELY(on == BS_ROW_NONE)) {
        return 0;
    }
    int64_t v = 0;
    int32_t rc = bsqlite_column_int64(stmt->handle, (uint32_t)iCol, &v);
    if (BS_LIKELY(rc == BSQLITE_OK)) return (sqlite3_int64)v;
    return bs_col_i64_err(stmt, rc);
}

BS_EXPORT int sqlite3_column_int(sqlite3_stmt *stmt, int iCol) {
    return (int)sqlite3_column_int64(stmt, iCol);
}

BS_NOINLINE static double bs_col_dbl_slow(sqlite3_stmt *stmt, int iCol) {
    sqlite3 *db = stmt->db;
    uint8_t locked = db->locked;
    if (locked) (void)pthread_mutex_lock(&db->db_mtx.mtx);
    double out = 0.0;
    uint8_t on = stmt->on_row;
    if (BS_LIKELY(on && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        if (BS_UNLIKELY(on == BS_ROW_BATCH)) {
            out = bs_batch_col_dbl_locked(stmt, iCol);
        } else {
            double v = 0.0;
            int32_t rc = bsqlite_column_double(stmt->handle, (uint32_t)iCol, &v);
            out = BS_LIKELY(rc == BSQLITE_OK) ? v : bs_col_dbl_err(stmt, rc);
        }
    }
    if (locked) (void)pthread_mutex_unlock(&db->db_mtx.mtx);
    return out;
}

BS_EXPORT double sqlite3_column_double(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return 0.0;
    if (BS_UNLIKELY(bs_fast_flags(stmt->db) != 0)) {
        return bs_col_dbl_slow(stmt, iCol);
    }
    if (BS_UNLIKELY((unsigned int)iCol >= (unsigned int)stmt->ncol)) return 0.0;
    uint8_t on = stmt->on_row;
    if (on == BS_ROW_BATCH) {
        const bs_row_batch *b = stmt->batch;
        uint32_t idx = b->row_off + (uint32_t)iCol;
        uint8_t tag = b->tags[idx];
        uint64_t raw = b->vals[idx];
        if (tag == SQLITE_FLOAT) {
            double f = 0.0;
            memcpy(&f, &raw, sizeof(f));
            return f;
        }
        if (tag == SQLITE_INTEGER) return (double)(int64_t)raw;
        if (tag == SQLITE_NULL) return 0.0;
        return bs_col_dbl_slow(stmt, iCol);
    }
    if (BS_UNLIKELY(on == BS_ROW_NONE)) {
        return 0.0;
    }
    double v = 0.0;
    int32_t rc = bsqlite_column_double(stmt->handle, (uint32_t)iCol, &v);
    if (BS_LIKELY(rc == BSQLITE_OK)) return v;
    return bs_col_dbl_err(stmt, rc);
}

BS_EXPORT int sqlite3_column_type(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return SQLITE_NULL;
    if (bs_fast_flags(stmt->db) == 0) {
        if (BS_UNLIKELY((unsigned int)iCol >= (unsigned int)stmt->ncol)) return SQLITE_NULL;
        if (stmt->on_row == BS_ROW_BATCH) {
            return (int)stmt->batch->tags[stmt->batch->row_off + (uint32_t)iCol];
        }
    }
    sqlite3 *db = stmt->db;
    bs_lock(db);
    uint8_t on = stmt->on_row;
    if (BS_UNLIKELY(!on || db->trapped ||
                    (unsigned int)iCol >= (unsigned int)stmt->ncol)) {
        bs_unlock(db);
        return SQLITE_NULL;
    }
    if (on == BS_ROW_BATCH) {
        int t = (int)stmt->batch->tags[stmt->batch->row_off + (uint32_t)iCol];
        bs_unlock(db);
        return t;
    }
    if (stmt->col_dirty && stmt->cols[iCol].row_epoch == stmt->row_epoch) {
        int t = (int)stmt->cols[iCol].type;
        bs_unlock(db);
        return t;
    }
    uint32_t kind = SQLITE_NULL;
    int32_t rc = bsqlite_column_type(stmt->handle, (uint32_t)iCol, &kind);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        (void)bs_record_err(db, stmt->handle, rc);
        kind = SQLITE_NULL;
    }
    bs_unlock(db);
    return (int)kind;
}

static bs_col_buf *bs_col_fetch(sqlite3_stmt *stmt, int iCol, uint32_t as_text) {
    bs_col_buf *slot = &stmt->cols[iCol];
    if (slot->row_epoch == stmt->row_epoch) {
        return slot;
    }
    if (BS_UNLIKELY(stmt->on_row == BS_ROW_BATCH)) {
        return bs_batch_fill_slot(stmt, iCol, slot);
    }
    if (!slot->ptr) {
        slot->ptr = slot->inline_buf;
        slot->cap = BS_COL_INLINE - 1;
    }
    uint32_t kind = 0;
    uint64_t needed = 0;
    int32_t rc = bsqlite_column_fetch(stmt->handle, (uint32_t)iCol, as_text,
                                      &kind, slot->ptr, (size_t)slot->cap, &needed);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        (void)bs_record_err(stmt->db, stmt->handle, rc);
        return NULL;
    }
    if (BS_UNLIKELY(needed > slot->cap)) {
        if (needed >= (uint64_t)SIZE_MAX) {
            (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
            return NULL;
        }
        size_t new_cap = (size_t)needed;
        uint8_t *nb = (uint8_t *)malloc(new_cap + 1);
        if (!nb) {
            (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
            return NULL;
        }
        uint64_t needed2 = 0;
        rc = bsqlite_column_fetch(stmt->handle, (uint32_t)iCol, as_text,
                                  &kind, nb, new_cap, &needed2);
        if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            free(nb);
            (void)bs_record_err(stmt->db, stmt->handle, rc);
            return NULL;
        }
        if (slot->ptr != slot->inline_buf) free(slot->ptr);
        slot->ptr = nb;
        slot->cap = (uint64_t)new_cap;
        needed = (needed2 <= (uint64_t)new_cap) ? needed2 : (uint64_t)new_cap;
    }
    slot->ptr[needed] = '\0';
    slot->len = needed;
    slot->type = (uint8_t)kind;
    slot->row_epoch = stmt->row_epoch;
    stmt->col_dirty = 1;
    stmt->ever_col_fetched = 1;
    return slot;
}

BS_NOINLINE static const unsigned char *bs_batch_col_text_locked(sqlite3_stmt *stmt, int iCol) {
    const bs_row_batch *b = stmt->batch;
    uint32_t idx = b->row_off + (uint32_t)iCol;
    uint8_t tag = b->tags[idx];
    if (tag == SQLITE_TEXT || tag == SQLITE_BLOB) {
        uint64_t raw = b->vals[idx];
        uint32_t len = (uint32_t)raw;
        return len ? (const unsigned char *)(b->bytes + (uint32_t)(raw >> 32)) : bs_empty_text;
    }
    if (tag == SQLITE_NULL) return NULL;
    bs_col_buf *slot = bs_col_fetch(stmt, iCol, 1u);
    return (slot && slot->type != SQLITE_NULL) ? (const unsigned char *)slot->ptr : NULL;
}

BS_NOINLINE static const void *bs_batch_col_blob_locked(sqlite3_stmt *stmt, int iCol) {
    const bs_row_batch *b = stmt->batch;
    uint32_t idx = b->row_off + (uint32_t)iCol;
    uint8_t tag = b->tags[idx];
    if (tag == SQLITE_BLOB || tag == SQLITE_TEXT) {
        uint64_t raw = b->vals[idx];
        uint32_t len = (uint32_t)raw;
        return len ? (const void *)(b->bytes + (uint32_t)(raw >> 32)) : NULL;
    }
    if (tag == SQLITE_NULL) return NULL;
    bs_col_buf *slot = bs_col_fetch(stmt, iCol, 0u);
    return (slot && slot->type != SQLITE_NULL && slot->len > 0) ? (const void *)slot->ptr : NULL;
}

BS_NOINLINE static int bs_batch_col_bytes_locked(sqlite3_stmt *stmt, int iCol) {
    const bs_row_batch *b = stmt->batch;
    uint32_t idx = b->row_off + (uint32_t)iCol;
    uint8_t tag = b->tags[idx];
    if (tag == SQLITE_TEXT || tag == SQLITE_BLOB) {
        return (int)(uint32_t)b->vals[idx];
    }
    if (tag == SQLITE_NULL) return 0;
    bs_col_buf *slot = bs_col_fetch(stmt, iCol, 1u);
    if (!slot || slot->type == SQLITE_NULL) return 0;
    return (slot->len > (uint64_t)INT_MAX) ? INT_MAX : (int)slot->len;
}

BS_EXPORT const unsigned char *sqlite3_column_text(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return NULL;
    if (bs_fast_flags(stmt->db) == 0) {
        if (BS_UNLIKELY((unsigned int)iCol >= (unsigned int)stmt->ncol)) return NULL;
        if (stmt->on_row == BS_ROW_BATCH) {
            const bs_row_batch *b = stmt->batch;
            uint32_t idx = b->row_off + (uint32_t)iCol;
            uint8_t tag = b->tags[idx];
            if (BS_LIKELY(tag == SQLITE_TEXT || tag == SQLITE_BLOB)) {
                uint64_t raw = b->vals[idx];
                uint32_t len = (uint32_t)raw;
                return len ? (const unsigned char *)(b->bytes + (uint32_t)(raw >> 32))
                           : bs_empty_text;
            }
            if (tag == SQLITE_NULL) return NULL;
        }
    }
    sqlite3 *db = stmt->db;
    bs_lock(db);
    const unsigned char *res = NULL;
    uint8_t on = stmt->on_row;
    if (BS_LIKELY(on && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        if (BS_UNLIKELY(on == BS_ROW_BATCH)) {
            res = bs_batch_col_text_locked(stmt, iCol);
        } else {
            bs_col_buf *slot = bs_col_fetch(stmt, iCol, 1u);
            if (slot && slot->type != SQLITE_NULL) {
                res = (const unsigned char *)slot->ptr;
            }
        }
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT const void *sqlite3_column_blob(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return NULL;
    if (bs_fast_flags(stmt->db) == 0) {
        if (BS_UNLIKELY((unsigned int)iCol >= (unsigned int)stmt->ncol)) return NULL;
        if (stmt->on_row == BS_ROW_BATCH) {
            const bs_row_batch *b = stmt->batch;
            uint32_t idx = b->row_off + (uint32_t)iCol;
            uint8_t tag = b->tags[idx];
            if (BS_LIKELY(tag == SQLITE_BLOB || tag == SQLITE_TEXT)) {
                uint64_t raw = b->vals[idx];
                uint32_t len = (uint32_t)raw;
                return len ? (const void *)(b->bytes + (uint32_t)(raw >> 32)) : NULL;
            }
            if (tag == SQLITE_NULL) return NULL;
        }
    }
    sqlite3 *db = stmt->db;
    bs_lock(db);
    const void *res = NULL;
    uint8_t on = stmt->on_row;
    if (BS_LIKELY(on && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        if (BS_UNLIKELY(on == BS_ROW_BATCH)) {
            res = bs_batch_col_blob_locked(stmt, iCol);
        } else {
            bs_col_buf *slot = bs_col_fetch(stmt, iCol, 0u);
            if (slot && slot->type != SQLITE_NULL && slot->len > 0) {
                res = (const void *)slot->ptr;
            }
        }
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT int sqlite3_column_bytes(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return 0;
    if (bs_fast_flags(stmt->db) == 0) {
        if (BS_UNLIKELY((unsigned int)iCol >= (unsigned int)stmt->ncol)) return 0;
        if (stmt->on_row == BS_ROW_BATCH) {
            const bs_row_batch *b = stmt->batch;
            uint32_t idx = b->row_off + (uint32_t)iCol;
            uint8_t tag = b->tags[idx];
            if (BS_LIKELY(tag == SQLITE_TEXT || tag == SQLITE_BLOB)) {
                return (int)(uint32_t)b->vals[idx];
            }
            if (tag == SQLITE_NULL) return 0;
        }
    }
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int res = 0;
    uint8_t on = stmt->on_row;
    if (BS_LIKELY(on && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        if (BS_UNLIKELY(on == BS_ROW_BATCH)) {
            res = bs_batch_col_bytes_locked(stmt, iCol);
        } else {
            bs_col_buf *slot = bs_col_fetch(stmt, iCol, 1u);
            if (slot && slot->type != SQLITE_NULL) {
                res = (slot->len > (uint64_t)INT_MAX) ? INT_MAX : (int)slot->len;
            }
        }
    }
    bs_unlock(db);
    return res;
}

typedef int32_t (*bs_meta_fn)(uint64_t, uint32_t, uint8_t *, size_t, uint64_t *);

static char *bs_fetch_col_meta(sqlite3_stmt *stmt, int iCol, bs_meta_fn fn, int empty_is_null) {
    uint8_t tmp[128];
    uint64_t needed = 0;
    int32_t rc = fn(stmt->handle, (uint32_t)iCol, tmp, sizeof(tmp) - 1, &needed);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        (void)bs_record_err(stmt->db, stmt->handle, rc);
        return NULL;
    }
    if (needed == 0 && empty_is_null) {
        return bs_empty_decl_sentinel;
    }
    if (needed >= (uint64_t)SIZE_MAX) {
        (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
        return NULL;
    }
    char *out = (char *)malloc((size_t)needed + 1);
    if (!out) {
        (void)bs_set_simple_err(stmt->db, SQLITE_NOMEM, "out of memory");
        return NULL;
    }
    if (needed < sizeof(tmp)) {
        if (needed > 0) memcpy(out, tmp, (size_t)needed);
    } else {
        uint64_t needed2 = 0;
        rc = fn(stmt->handle, (uint32_t)iCol, (uint8_t *)out, (size_t)needed, &needed2);
        if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            free(out);
            (void)bs_record_err(stmt->db, stmt->handle, rc);
            return NULL;
        }
        if (needed2 < needed) needed = needed2;
    }
    out[needed] = '\0';
    return out;
}

BS_EXPORT const char *sqlite3_column_name(sqlite3_stmt *stmt, int N) {
    if (!stmt || N < 0) return NULL;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    if (db->trapped || N >= stmt->ncol) {
        bs_unlock(db);
        return NULL;
    }
    if (!stmt->col_names) {
        stmt->col_names = (char **)calloc((size_t)stmt->ncol, sizeof(char *));
        if (!stmt->col_names) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return NULL;
        }
    }
    if (!stmt->col_names[N]) {
        stmt->col_names[N] = bs_fetch_col_meta(stmt, N, bsqlite_column_name, 0);
    }
    const char *res = stmt->col_names[N];
    bs_unlock(db);
    return res;
}

BS_EXPORT const char *sqlite3_column_decltype(sqlite3_stmt *stmt, int N) {
    if (!stmt || N < 0) return NULL;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    if (db->trapped || N >= stmt->ncol) {
        bs_unlock(db);
        return NULL;
    }
    if (!stmt->col_decls) {
        stmt->col_decls = (char **)calloc((size_t)stmt->ncol, sizeof(char *));
        if (!stmt->col_decls) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return NULL;
        }
    }
    if (!stmt->col_decls[N]) {
        stmt->col_decls[N] = bs_fetch_col_meta(stmt, N, bsqlite_column_decltype, 1);
    }
    const char *res = (stmt->col_decls[N] == bs_empty_decl_sentinel) ? NULL : stmt->col_decls[N];
    bs_unlock(db);
    return res;
}

/* ---------- Errors & Counters ---------- */

BS_EXPORT int sqlite3_errcode(sqlite3 *db) {
    if (!db) return SQLITE_NOMEM;
    bs_lock(db);
    int rc = db->errmsg_dirty ? bs_ret_code(db) : SQLITE_OK;
    bs_unlock(db);
    return rc;
}

BS_EXPORT int sqlite3_extended_errcode(sqlite3 *db) {
    if (!db) return SQLITE_NOMEM;
    bs_lock(db);
    int rc = db->errmsg_dirty ? db->last_extended : SQLITE_OK;
    bs_unlock(db);
    return rc;
}

BS_EXPORT int sqlite3_extended_result_codes(sqlite3 *db, int onoff) {
    if (!db) return SQLITE_MISUSE;
    bs_lock(db);
    db->ext_codes = (onoff != 0) ? 1 : 0;
    bs_unlock(db);
    return SQLITE_OK;
}

BS_EXPORT const char *sqlite3_errmsg(sqlite3 *db) {
    if (!db) return "out of memory";
    bs_lock(db);
    const char *msg = db->errmsg_dirty ? db->errmsg : "not an error";
    bs_unlock(db);
    return msg;
}

BS_EXPORT const char *sqlite3_errstr(int rc) {
    switch (rc) {
        case BSQLITE_BUSY_SNAPSHOT:         return "database snapshot is no longer valid";
        case BSQLITE_CONSTRAINT_CHECK:      return "CHECK constraint failed";
        case BSQLITE_CONSTRAINT_FOREIGNKEY: return "FOREIGN KEY constraint failed";
        case BSQLITE_CONSTRAINT_NOTNULL:    return "NOT NULL constraint failed";
        case BSQLITE_CONSTRAINT_PRIMARYKEY: return "PRIMARY KEY constraint failed";
        case BSQLITE_CONSTRAINT_TRIGGER:    return "constraint failed in trigger";
        case BSQLITE_CONSTRAINT_UNIQUE:     return "UNIQUE constraint failed";
        case BSQLITE_CONSTRAINT_ROWID:      return "rowid is not unique";
        case BSQLITE_CONSTRAINT_DATATYPE:   return "cannot store value in column";
        default: break;
    }
    switch (rc & 0xFF) {
        case SQLITE_OK:         return "not an error";
        case SQLITE_ERROR:      return "SQL logic error";
        case SQLITE_INTERNAL:   return "internal error";
        case SQLITE_PERM:       return "access permission denied";
        case SQLITE_ABORT:      return "query aborted";
        case SQLITE_BUSY:       return "database is locked";
        case SQLITE_LOCKED:     return "database table is locked";
        case SQLITE_NOMEM:      return "out of memory";
        case SQLITE_READONLY:   return "attempt to write a readonly database";
        case SQLITE_INTERRUPT:  return "interrupted";
        case SQLITE_IOERR:      return "disk I/O error";
        case SQLITE_CORRUPT:    return "database disk image is malformed";
        case SQLITE_NOTFOUND:   return "unknown operation";
        case SQLITE_FULL:       return "database or disk is full";
        case SQLITE_CANTOPEN:   return "unable to open database file";
        case SQLITE_PROTOCOL:   return "locking protocol";
        case SQLITE_EMPTY:      return "table contains no data";
        case SQLITE_SCHEMA:     return "database schema has changed";
        case SQLITE_TOOBIG:     return "string or blob too big";
        case SQLITE_CONSTRAINT: return "constraint failed";
        case SQLITE_MISMATCH:   return "datatype mismatch";
        case SQLITE_MISUSE:     return "bad parameter or other API misuse";
        case SQLITE_NOLFS:      return "large file support is disabled";
        case SQLITE_AUTH:       return "authorization denied";
        case SQLITE_FORMAT:     return "not an error";
        case SQLITE_RANGE:      return "column index out of range";
        case SQLITE_NOTADB:     return "file is not a database";
        case SQLITE_NOTICE:     return "notification message";
        case SQLITE_WARNING:    return "warning message";
        case SQLITE_ROW:        return "another row available";
        case SQLITE_DONE:       return "no more rows available";
        default:                return "unknown error";
    }
}

static int bs_read_db_state(sqlite3 *db, int64_t *changes, int64_t *total,
                            int64_t *rowid, uint32_t *txn_state) {
    if (!db) return 0;
    bs_lock(db);
    if (db->handle == 0 || db->trapped) {
        bs_unlock(db);
        return 0;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        if (BS_UNLIKELY(bs_flush_pending_resets_locked(db, NULL) != SQLITE_OK)) {
            bs_unlock(db);
            return 0;
        }
    }
    int32_t rc = bsqlite_db_state(db->handle, changes, total, rowid, txn_state);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        (void)bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return 0;
    }
    bs_unlock(db);
    return 1;
}

BS_EXPORT sqlite3_int64 sqlite3_changes64(sqlite3 *db) {
    int64_t ch = 0, tot = 0, rid = 0;
    uint32_t txn = 0;
    return bs_read_db_state(db, &ch, &tot, &rid, &txn) ? (sqlite3_int64)ch : 0;
}

BS_EXPORT int sqlite3_changes(sqlite3 *db) {
    return (int)sqlite3_changes64(db);
}

BS_EXPORT sqlite3_int64 sqlite3_total_changes64(sqlite3 *db) {
    int64_t ch = 0, tot = 0, rid = 0;
    uint32_t txn = 0;
    return bs_read_db_state(db, &ch, &tot, &rid, &txn) ? (sqlite3_int64)tot : 0;
}

BS_EXPORT int sqlite3_total_changes(sqlite3 *db) {
    return (int)sqlite3_total_changes64(db);
}

BS_EXPORT sqlite3_int64 sqlite3_last_insert_rowid(sqlite3 *db) {
    int64_t ch = 0, tot = 0, rid = 0;
    uint32_t txn = 0;
    return bs_read_db_state(db, &ch, &tot, &rid, &txn) ? (sqlite3_int64)rid : 0;
}

BS_EXPORT int sqlite3_busy_timeout(sqlite3 *db, int ms) {
    if (!db) return SQLITE_MISUSE;
    bs_lock(db);
    if (db->handle == 0 || db->zombie) {
        int ret = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        bs_unlock(db);
        return ret;
    }
    if (db->trapped) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        int frc = bs_flush_pending_resets_locked(db, NULL);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    int64_t t = (ms > 0) ? (int64_t)ms : 0;
    int32_t rc = bsqlite_busy_timeout(db->handle, t);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        int ret = bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return ret;
    }
    db->busy_handler = NULL;
    db->busy_arg = NULL;
    db->busy_timeout_ms = (int)t;
    db->reset_epoch++;
    bs_flag_clear(db, BS_FLAG_BUSY_HANDLER);
    bs_clear_err(db);
    bs_unlock(db);
    return SQLITE_OK;
}

/* ---------- Introspection Helpers Backed by bsqlite_ext ---------- */

BS_EXPORT sqlite3 *sqlite3_db_handle(sqlite3_stmt *stmt) {
    return stmt ? stmt->db : NULL;
}

BS_EXPORT sqlite3_stmt *sqlite3_next_stmt(sqlite3 *pDb, sqlite3_stmt *pStmt) {
    if (!pDb) return NULL;
    bs_lock(pDb);
    sqlite3_stmt *res = pStmt ? pStmt->next : pDb->stmts_head;
    bs_unlock(pDb);
    return res;
}

BS_EXPORT int sqlite3_get_autocommit(sqlite3 *db) {
    if (!db) return 0;
    bs_lock(db);
    if (db->handle == 0 || db->trapped) {
        bs_unlock(db);
        return 0;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        if (BS_UNLIKELY(bs_flush_pending_resets_locked(db, NULL) != SQLITE_OK)) {
            bs_unlock(db);
            return 0;
        }
    }
    uint32_t autocommit = 0u;
    int32_t rc = bsqlite_get_autocommit(db->handle, &autocommit);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        (void)bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return 0;
    }
    bs_unlock(db);
    return autocommit ? 1 : 0;
}

BS_EXPORT int sqlite3_error_offset(sqlite3 *db) {
    if (!db) return -1;
    bs_lock(db);
    int off = db->errmsg_dirty ? db->last_err_off : -1;
    bs_unlock(db);
    return off;
}

BS_EXPORT int sqlite3_stmt_readonly(sqlite3_stmt *stmt) {
    if (!stmt) return 1;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int ro = (int)stmt->readonly;
    bs_unlock(db);
    return ro;
}

BS_EXPORT int sqlite3_stmt_busy(sqlite3_stmt *stmt) {
    if (!stmt) return 0;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int busy = stmt->on_row ? 1 : 0;
    bs_unlock(db);
    return busy;
}

static const char *bs_stmt_sql_locked(sqlite3_stmt *stmt) {
    sqlite3 *db = stmt->db;
    if (db->trapped) return NULL;
    if (!stmt->sql_text) {
        uint8_t tmp[256];
        uint64_t needed = 0;
        int32_t rc = bsqlite_stmt_sql(stmt->handle, tmp, sizeof(tmp) - 1, &needed);
        if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            (void)bs_record_err(db, stmt->handle, rc);
            return NULL;
        }
        if (needed >= (uint64_t)SIZE_MAX) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            return NULL;
        }
        char *out = (char *)malloc((size_t)needed + 1);
        if (!out) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            return NULL;
        }
        if (needed < sizeof(tmp)) {
            if (needed > 0) memcpy(out, tmp, (size_t)needed);
        } else {
            uint64_t needed2 = 0;
            rc = bsqlite_stmt_sql(stmt->handle, (uint8_t *)out, (size_t)needed, &needed2);
            if (BS_UNLIKELY(rc != BSQLITE_OK)) {
                free(out);
                (void)bs_record_err(db, stmt->handle, rc);
                return NULL;
            }
            if (needed2 < needed) needed = needed2;
        }
        out[needed] = '\0';
        stmt->sql_text = out;
    }
    return stmt->sql_text;
}

BS_EXPORT const char *sqlite3_sql(sqlite3_stmt *stmt) {
    if (!stmt) return NULL;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    const char *res = bs_stmt_sql_locked(stmt);
    bs_unlock(db);
    return res;
}

/* ---------- ASCII & Lexical Helpers ---------- */

static inline unsigned char bs_ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + ('a' - 'A')) : c;
}

static inline int bs_is_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f';
}

static inline int bs_is_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static inline int bs_is_ident_start(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c > 127;
}

static inline int bs_is_ident(unsigned char c) {
    return bs_is_ident_start(c) || bs_is_digit(c) || c == '$';
}

static const char *bs_skip_ws_comments(const char *p) {
    while (*p) {
        if (bs_is_space((unsigned char)*p)) {
            p++;
        } else if (p[0] == '-' && p[1] == '-') {
            p += 2;
            while (*p && *p != '\n') p++;
        } else if (p[0] == '/' && p[1] == '*') {
            p += 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) p++;
            if (!*p) return NULL; /* unterminated block comment */
            p += 2;
        } else {
            break;
        }
    }
    return p;
}

static const char *bs_skip_quoted(const char *p, char close_ch, int allow_double) {
    p++; /* skip opening delimiter */
    while (*p) {
        if (*p == close_ch) {
            if (allow_double && p[1] == close_ch) {
                p += 2;
                continue;
            }
            return p + 1;
        }
        p++;
    }
    return NULL; /* unterminated */
}

static int bs_unsupported(sqlite3 *db, const char *msg) {
    if (!db) return SQLITE_ERROR;
    bs_lock(db);
    int ret = db->trapped ? SQLITE_INTERNAL : bs_set_simple_err(db, SQLITE_ERROR, msg);
    bs_unlock(db);
    return ret;
}

static char *bs_dup_str_sqlite(const char *msg) {
    if (!msg) msg = "SQL logic error";
    size_t len = strlen(msg);
    char *out = (char *)sqlite3_malloc64((sqlite3_uint64)(len + 1));
    if (out) memcpy(out, msg, len + 1);
    return out;
}

static int bs_exec_pragma_i32(sqlite3 *db, const char *sql, int *out_val) {
    sqlite3_stmt *st = NULL;
    int rc = sqlite3_prepare_v2(db, sql, -1, &st, NULL);
    if (rc != SQLITE_OK) return rc;
    if (!st) return SQLITE_ERROR;
    int src = sqlite3_step(st);
    if (src == SQLITE_ROW) {
        if (out_val) *out_val = sqlite3_column_int(st, 0);
        int frc = sqlite3_finalize(st);
        return frc;
    }
    int frc = sqlite3_finalize(st);
    if (src == SQLITE_DONE) return SQLITE_ERROR;
    return (frc != SQLITE_OK) ? frc : src;
}

/* ---------- Tier 1: Parameters, UTF-16 Bind & Expanded SQL ---------- */

BS_EXPORT int sqlite3_bind_parameter_count(sqlite3_stmt *stmt) {
    return stmt ? stmt->nparam : 0;
}

BS_EXPORT int sqlite3_bind_parameter_index(sqlite3_stmt *stmt, const char *zName) {
    if (!stmt || !zName) return 0;
    size_t len = strlen(zName);
    if (len < 2) return 0;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int res = 0;
    if (!db->trapped) {
        uint32_t idx = 0;
        int32_t rc = bsqlite_bind_parameter_index(stmt->handle, (const uint8_t *)zName, len, &idx);
        if (BS_LIKELY(rc == BSQLITE_OK)) {
            res = (int)idx;
        } else if (rc == BSQLITE_TRAP) {
            (void)bs_record_trap(db);
        }
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT const char *sqlite3_bind_parameter_name(sqlite3_stmt *stmt, int N) {
    if (!stmt || N < 1 || N > stmt->nparam) return NULL;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    if (db->trapped) {
        bs_unlock(db);
        return NULL;
    }
    if (!stmt->param_names) {
        stmt->param_names = (char **)calloc((size_t)stmt->nparam, sizeof(char *));
        if (!stmt->param_names) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return NULL;
        }
    }
    int slot = N - 1;
    if (!stmt->param_names[slot]) {
        stmt->param_names[slot] = bs_fetch_col_meta(stmt, N, bsqlite_bind_parameter_name, 1);
    }
    const char *res = (stmt->param_names[slot] == bs_empty_decl_sentinel)
        ? NULL : stmt->param_names[slot];
    bs_unlock(db);
    return res;
}

static size_t bs_utf8_put(uint8_t *dst, uint32_t cp) {
    if (cp < 0x80u) {
        dst[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800u) {
        dst[0] = (uint8_t)(0xC0u | (cp >> 6));
        dst[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        dst[0] = (uint8_t)(0xE0u | (cp >> 12));
        dst[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    dst[0] = (uint8_t)(0xF0u | (cp >> 18));
    dst[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    dst[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    dst[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

BS_EXPORT int sqlite3_bind_text16(sqlite3_stmt *stmt, int idx, const void *zData, int nData,
                                  void (*xDel)(void *)) {
    if (!zData) {
        return sqlite3_bind_null(stmt, idx);
    }
    if (BS_UNLIKELY(!stmt)) {
        bs_call_dtor(zData, xDel);
        return SQLITE_MISUSE;
    }

    sqlite3 *db = stmt->db;
    bs_bind_dtor old_dtor = {NULL, NULL};
    bs_lock(db);
    int ret = SQLITE_OK;
    uint8_t *heap_out = NULL;

    if (BS_UNLIKELY(db->trapped)) {
        ret = SQLITE_INTERNAL;
        goto done;
    }
    if (BS_UNLIKELY(idx < 1)) {
        ret = bs_set_range(db);
        goto done;
    }
    if (BS_UNLIKELY(stmt->handle == 0)) {
        ret = bs_set_simple_err(db, SQLITE_SCHEMA, "database schema has changed");
        goto done;
    }
    if (BS_UNLIKELY(idx > stmt->nparam)) {
        ret = bs_set_range(db);
        goto done;
    }
    size_t limit = (size_t)db->limits[SQLITE_LIMIT_LENGTH];

    const uint8_t *raw = (const uint8_t *)zData;
    size_t n_units = 0;
    size_t out_len = 0;
    if (nData < 0) {
        for (;;) {
            uint16_t u = 0;
            memcpy(&u, raw + n_units * 2, 2);
            if (u == 0) break;
            size_t add = 1;
            if (u < 0x80u) add = 1;
            else if (u < 0x800u) add = 2;
            else if (u >= 0xD800u && u <= 0xDBFFu) {
                uint16_t lo = 0;
                memcpy(&lo, raw + (n_units + 1) * 2, 2);
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    add = 4;
                    n_units++;
                } else {
                    add = 3;
                }
            } else {
                add = 3;
            }
            if (add > limit || out_len > limit - add) {
                ret = bs_set_simple_err(db, SQLITE_TOOBIG, "string or blob too big");
                goto done;
            }
            out_len += add;
            n_units++;
        }
    } else {
        n_units = (size_t)nData / 2;
        if (n_units > limit) {
            ret = bs_set_simple_err(db, SQLITE_TOOBIG, "string or blob too big");
            goto done;
        }
        for (size_t i = 0; i < n_units; i++) {
            uint16_t u = 0;
            memcpy(&u, raw + i * 2, 2);
            size_t add = 1;
            if (u < 0x80u) add = 1;
            else if (u < 0x800u) add = 2;
            else if (u >= 0xD800u && u <= 0xDBFFu) {
                if (i + 1 < n_units) {
                    uint16_t lo = 0;
                    memcpy(&lo, raw + (i + 1) * 2, 2);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        add = 4;
                        i++;
                    } else {
                        add = 3;
                    }
                } else {
                    add = 3;
                }
            } else {
                add = 3;
            }
            if (add > limit || out_len > limit - add) {
                ret = bs_set_simple_err(db, SQLITE_TOOBIG, "string or blob too big");
                goto done;
            }
            out_len += add;
        }
    }

    if (out_len == 0) {
        static const char empty[1] = "";
        ret = bs_bind_bytes_locked(stmt, idx, empty, 0, 1, 0, NULL, SQLITE_STATIC, &old_dtor);
        goto done;
    }

    uint8_t stack_buf[256];
    uint8_t *out = stack_buf;
    if (out_len > sizeof(stack_buf)) {
        heap_out = (uint8_t *)malloc(out_len);
        if (!heap_out) {
            ret = bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            goto done;
        }
        out = heap_out;
    }

    size_t pos = 0;
    for (size_t i = 0; i < n_units; i++) {
        uint16_t u = 0;
        memcpy(&u, raw + i * 2, 2);
        uint32_t cp = u;
        if (u >= 0xD800u && u <= 0xDBFFu) {
            if (i + 1 < n_units) {
                uint16_t lo = 0;
                memcpy(&lo, raw + (i + 1) * 2, 2);
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cp = 0x10000u + (((uint32_t)(u - 0xD800u)) << 10) + (uint32_t)(lo - 0xDC00u);
                    i++;
                } else {
                    cp = 0xFFFDu;
                }
            } else {
                cp = 0xFFFDu;
            }
        } else if (u >= 0xDC00u && u <= 0xDFFFu) {
            cp = 0xFFFDu;
        }
        uint8_t tmp[4];
        size_t w = bs_utf8_put(tmp, cp);
        if (BS_UNLIKELY(w > out_len - pos)) {
            ret = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
            goto done;
        }
        memcpy(out + pos, tmp, w);
        pos += w;
    }

    ret = bs_bind_bytes_locked(stmt, idx, out, (sqlite3_uint64)pos, 1, 0,
                               NULL, SQLITE_STATIC, &old_dtor);

done:
    bs_unlock(db);
    free(heap_out);
    bs_run_dtor_entry(old_dtor);
    bs_call_dtor(zData, xDel);
    return ret;
}

typedef struct bs_exp_buf {
    char  *data;
    size_t len;
    size_t cap;
    size_t limit;
    int    err; /* 0=ok, SQLITE_NOMEM, SQLITE_TOOBIG */
} bs_exp_buf;

static int bs_exp_reserve(bs_exp_buf *b, size_t add) {
    if (b->err) return 0;
    if (add > b->limit || b->len > b->limit - add) {
        b->err = SQLITE_TOOBIG;
        return 0;
    }
    size_t need = b->len + add;
    if (need <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap : 128;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2) {
            ncap = need;
            break;
        }
        ncap *= 2;
    }
    if (ncap > b->limit) ncap = b->limit;
    char *nb = (char *)realloc(b->data, ncap);
    if (!nb) {
        b->err = SQLITE_NOMEM;
        return 0;
    }
    b->data = nb;
    b->cap = ncap;
    return 1;
}

static int bs_exp_append(bs_exp_buf *b, const char *s, size_t n) {
    if (n == 0) return !b->err;
    if (!bs_exp_reserve(b, n)) return 0;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    return 1;
}

static int bs_exp_putc(bs_exp_buf *b, char c) {
    return bs_exp_append(b, &c, 1);
}

static int bs_exp_append_val(bs_exp_buf *b, const sqlite3_stmt *stmt, int slot) {
    if (slot < 1 || slot > stmt->nparam || !stmt->binds || slot > stmt->binds_cap) {
        return bs_exp_append(b, "NULL", 4);
    }
    const bs_bind_val *bv = &stmt->binds[slot - 1];
    switch (bv->type) {
        case 0:
        case SQLITE_NULL:
            return bs_exp_append(b, "NULL", 4);
        case SQLITE_INTEGER: {
            char num[32];
            int n = snprintf(num, sizeof(num), "%lld", (long long)bv->u.i);
            if (n < 0) { b->err = SQLITE_ERROR; return 0; }
            return bs_exp_append(b, num, (size_t)n);
        }
        case SQLITE_FLOAT: {
            double d = bv->u.d;
            if (isnan(d)) return bs_exp_append(b, "NULL", 4);
            if (isinf(d)) return bs_exp_append(b, d < 0 ? "-9.0e+999" : "9.0e+999", d < 0 ? 9 : 8);
            char num[64];
            int n = snprintf(num, sizeof(num), "%.17g", d);
            if (n < 0 || (size_t)n >= sizeof(num) - 3) { b->err = SQLITE_ERROR; return 0; }
            /* Normalize locale decimal separator (including multi-byte UTF-8) to '.'. */
            int w = 0;
            int has_dot_or_exp = 0;
            for (int i = 0; i < n; ) {
                unsigned char ch = (unsigned char)num[i];
                if ((ch >= '0' && ch <= '9') || ch == '+' || ch == '-' ||
                    ch == '.' || ch == 'e' || ch == 'E') {
                    if (ch == '.' || ch == 'e' || ch == 'E') has_dot_or_exp = 1;
                    num[w++] = (char)ch;
                    i++;
                } else {
                    num[w++] = '.';
                    has_dot_or_exp = 1;
                    while (i < n) {
                        unsigned char c2 = (unsigned char)num[i];
                        if ((c2 >= '0' && c2 <= '9') || c2 == '+' || c2 == '-' ||
                            c2 == '.' || c2 == 'e' || c2 == 'E') break;
                        i++;
                    }
                }
            }
            n = w;
            if (!has_dot_or_exp) {
                num[n++] = '.';
                num[n++] = '0';
            }
            num[n] = '\0';
            return bs_exp_append(b, num, (size_t)n);
        }
        case SQLITE_TEXT: {
            if (bv->too_big) { b->err = SQLITE_TOOBIG; return 0; }
            const uint8_t *s = bv->u.p;
            size_t len = bv->len;
            if (!bs_exp_putc(b, '\'')) return 0;
            for (size_t i = 0; i < len; i++) {
                uint8_t c = s[i];
                if (c == '\0') break;
                if (c == '\'') {
                    if (!bs_exp_append(b, "''", 2)) return 0;
                } else {
                    if (!bs_exp_putc(b, (char)c)) return 0;
                }
            }
            return bs_exp_putc(b, '\'');
        }
        case SQLITE_BLOB: {
            static const char hex[] = "0123456789ABCDEF";
            if (bv->too_big) { b->err = SQLITE_TOOBIG; return 0; }
            if (bv->len > (b->limit > 3 ? (b->limit - 3) / 2 : 0)) {
                b->err = SQLITE_TOOBIG;
                return 0;
            }
            if (!bs_exp_reserve(b, 3 + bv->len * 2)) return 0;
            b->data[b->len++] = 'X';
            b->data[b->len++] = '\'';
            if (bv->is_zeroblob) {
                if (bv->len > 0) {
                    memset(b->data + b->len, '0', bv->len * 2);
                    b->len += bv->len * 2;
                }
            } else {
                const uint8_t *s = bv->u.p;
                for (size_t i = 0; i < bv->len; i++) {
                    b->data[b->len++] = hex[s[i] >> 4];
                    b->data[b->len++] = hex[s[i] & 0x0Fu];
                }
            }
            b->data[b->len++] = '\'';
            return 1;
        }
        default:
            return bs_exp_append(b, "NULL", 4);
    }
}

typedef struct bs_seen_param {
    const char *ptr;
    size_t      len;
    uint64_t    hash;
    int         slot;
} bs_seen_param;

static uint64_t bs_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ (unsigned char)s[i]) * 1099511628211ULL;
    }
    return h;
}

static int bs_seen_rehash(const bs_seen_param *seen, size_t seen_len,
                          size_t **pbuckets, size_t *pbcap) {
    size_t ncap = (*pbcap == 0) ? 64u : (*pbcap * 2u);
    size_t *tab = (size_t *)calloc(ncap, sizeof(size_t));
    if (!tab) return 0;
    size_t mask = ncap - 1u;
    for (size_t i = 0; i < seen_len; i++) {
        size_t pos = (size_t)seen[i].hash & mask;
        while (tab[pos] != 0) pos = (pos + 1u) & mask;
        tab[pos] = i + 1u;
    }
    free(*pbuckets);
    *pbuckets = tab;
    *pbcap = ncap;
    return 1;
}

static const char *bs_scan_named_param_end(const char *p) {
    char sigil = *p;
    const char *q = p + 1;
    if (!*q) return NULL;
    if (bs_is_ident_start((unsigned char)*q)) {
        q++;
        while (bs_is_ident((unsigned char)*q)) q++;
    } else if (bs_is_digit((unsigned char)*q)) {
        q++;
        while (bs_is_digit((unsigned char)*q)) q++;
        if (bs_is_ident((unsigned char)*q) || *q == '.') return NULL;
    } else {
        return NULL;
    }
    while (q[0] == ':' && q[1] == ':' && bs_is_ident_start((unsigned char)q[2])) {
        q += 3;
        while (bs_is_ident((unsigned char)*q)) q++;
    }
    if (sigil == '$' && *q == '(') {
        const char *j = q + 1;
        int depth = 1;
        while (*j && depth > 0) {
            if (bs_is_space((unsigned char)*j) || *j == '\'' || *j == '"' || *j == ';') return NULL;
            if (*j == '(') depth++;
            else if (*j == ')') depth--;
            j++;
        }
        if (depth != 0) return NULL;
        q = j;
    }
    return q;
}

BS_EXPORT char *sqlite3_expanded_sql(sqlite3_stmt *pStmt) {
    if (!pStmt) return NULL;
    sqlite3 *db = pStmt->db;
    bs_lock(db);
    const char *sql = bs_stmt_sql_locked(pStmt);
    if (!sql) {
        bs_unlock(db);
        return NULL;
    }
    if (BS_UNLIKELY(pStmt->pending_flags != 0)) {
        if (BS_UNLIKELY(bs_flush_pending_stmt_locked(pStmt) != SQLITE_OK)) {
            bs_unlock(db);
            return NULL;
        }
    }
    if (pStmt->nparam == 0) {
        if (strlen(sql) > (size_t)db->limits[SQLITE_LIMIT_LENGTH]) {
            (void)bs_set_simple_err(db, SQLITE_TOOBIG, "string or blob too big");
            bs_unlock(db);
            return NULL;
        }
        char *copy = bs_dup_str_sqlite(sql);
        if (!copy) (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        bs_unlock(db);
        return copy;
    }
    if (BS_UNLIKELY(pStmt->has_last_pbinds)) bs_materialize_last_pbinds(pStmt);
    if (pStmt->bind_oom) {
        (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        bs_unlock(db);
        return NULL;
    }

    bs_exp_buf out;
    memset(&out, 0, sizeof(out));
    out.limit = (size_t)db->limits[SQLITE_LIMIT_LENGTH];

    bs_seen_param stack_seen[16];
    bs_seen_param *seen = stack_seen;
    size_t seen_len = 0;
    size_t seen_cap = 16;
    size_t *seen_buckets = NULL;
    size_t seen_bcap = 0;
    int max_assigned = 0;

    const char *p = sql;
    const char *chunk = sql;
    while (*p && !out.err) {
        unsigned char c = (unsigned char)*p;
        if (bs_is_space(c)) {
            p++;
        } else if (c == '-' && p[1] == '-') {
            p += 2;
            while (*p && *p != '\n') p++;
        } else if (c == '/' && p[1] == '*') {
            p += 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) p++;
            if (*p) p += 2;
        } else if (c == '\'' || c == '"' || c == '`') {
            const char *e = bs_skip_quoted(p, (char)c, 1);
            p = e ? e : (p + strlen(p));
        } else if (c == '[') {
            const char *e = bs_skip_quoted(p, ']', 0);
            p = e ? e : (p + strlen(p));
        } else if ((c == 'x' || c == 'X') && p[1] == '\'') {
            const char *e = bs_skip_quoted(p + 1, '\'', 1);
            p = e ? e : (p + strlen(p));
        } else if (bs_is_ident_start(c)) {
            p++;
            while (bs_is_ident((unsigned char)*p)) p++;
        } else if (c == '?') {
            if (!bs_exp_append(&out, chunk, (size_t)(p - chunk))) break;
            const char *q = p + 1;
            int slot = max_assigned + 1;
            if (bs_is_digit((unsigned char)*q)) {
                int v = 0;
                while (bs_is_digit((unsigned char)*q)) {
                    v = v * 10 + (*q - '0');
                    if (v > 32766) break;
                    q++;
                }
                slot = v;
            }
            if (slot > max_assigned) max_assigned = slot;
            (void)bs_exp_append_val(&out, pStmt, slot);
            p = q;
            chunk = p;
        } else if (c == ':' || c == '@' || c == '$') {
            const char *q = bs_scan_named_param_end(p);
            if (!q) {
                p++;
                continue;
            }
            if (!bs_exp_append(&out, chunk, (size_t)(p - chunk))) break;
            size_t nlen = (size_t)(q - p);
            uint64_t nh = bs_fnv1a(p, nlen);
            int slot = 0;
            if (seen_buckets) {
                size_t mask = seen_bcap - 1u;
                size_t pos = (size_t)nh & mask;
                while (seen_buckets[pos] != 0) {
                    size_t idx = seen_buckets[pos] - 1u;
                    if (seen[idx].hash == nh && seen[idx].len == nlen &&
                        memcmp(seen[idx].ptr, p, nlen) == 0) {
                        slot = seen[idx].slot;
                        break;
                    }
                    pos = (pos + 1u) & mask;
                }
            } else {
                for (size_t i = 0; i < seen_len; i++) {
                    if (seen[i].hash == nh && seen[i].len == nlen &&
                        memcmp(seen[i].ptr, p, nlen) == 0) {
                        slot = seen[i].slot;
                        break;
                    }
                }
            }
            if (slot == 0) {
                slot = ++max_assigned;
                if (seen_len == seen_cap) {
                    size_t ncap = seen_cap * 2;
                    bs_seen_param *ns = (bs_seen_param *)malloc(ncap * sizeof(bs_seen_param));
                    if (!ns) { out.err = SQLITE_NOMEM; break; }
                    memcpy(ns, seen, seen_len * sizeof(bs_seen_param));
                    if (seen != stack_seen) free(seen);
                    seen = ns;
                    seen_cap = ncap;
                }
                seen[seen_len++] = (bs_seen_param){ p, nlen, nh, slot };
                if (seen_buckets) {
                    if (seen_len * 2u >= seen_bcap) {
                        if (!bs_seen_rehash(seen, seen_len, &seen_buckets, &seen_bcap)) {
                            out.err = SQLITE_NOMEM;
                            break;
                        }
                    } else {
                        size_t mask = seen_bcap - 1u;
                        size_t pos = (size_t)nh & mask;
                        while (seen_buckets[pos] != 0) pos = (pos + 1u) & mask;
                        seen_buckets[pos] = seen_len;
                    }
                } else if (seen_len > 16u) {
                    if (!bs_seen_rehash(seen, seen_len, &seen_buckets, &seen_bcap)) {
                        out.err = SQLITE_NOMEM;
                        break;
                    }
                }
            }
            (void)bs_exp_append_val(&out, pStmt, slot);
            p = q;
            chunk = p;
        } else {
            p++;
        }
    }
    if (!out.err && p > chunk) {
        (void)bs_exp_append(&out, chunk, (size_t)(p - chunk));
    }
    free(seen_buckets);
    if (seen != stack_seen) free(seen);

    char *res = NULL;
    if (out.err) {
        const char *emsg = (out.err == SQLITE_TOOBIG) ? "string or blob too big"
            : (out.err == SQLITE_NOMEM) ? "out of memory"
            : sqlite3_errstr(out.err);
        (void)bs_set_simple_err(db, out.err, emsg);
    } else {
        res = (char *)sqlite3_malloc64((sqlite3_uint64)(out.len + 1));
        if (!res) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        } else {
            if (out.len > 0) memcpy(res, out.data, out.len);
            res[out.len] = '\0';
        }
    }
    free(out.data);
    bs_unlock(db);
    return res;
}

/* ---------- Tier 1: Unprotected sqlite3_value ---------- */

BS_EXPORT sqlite3_value *sqlite3_column_value(sqlite3_stmt *stmt, int iCol) {
    if (BS_UNLIKELY(!stmt)) return NULL;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    sqlite3_value *res = NULL;
    if (BS_LIKELY(stmt->on_row && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        bs_col_buf *slot = &stmt->cols[iCol];
        slot->val.stmt = stmt;
        slot->val.col = iCol;
        res = &slot->val;
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT int sqlite3_value_type(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_type(v->stmt, v->col) : SQLITE_NULL;
}

BS_EXPORT int sqlite3_value_int(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_int(v->stmt, v->col) : 0;
}

BS_EXPORT sqlite3_int64 sqlite3_value_int64(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_int64(v->stmt, v->col) : 0;
}

BS_EXPORT double sqlite3_value_double(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_double(v->stmt, v->col) : 0.0;
}

BS_EXPORT const unsigned char *sqlite3_value_text(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_text(v->stmt, v->col) : NULL;
}

BS_EXPORT const void *sqlite3_value_blob(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_blob(v->stmt, v->col) : NULL;
}

BS_EXPORT int sqlite3_value_bytes(sqlite3_value *v) {
    return (v && v->stmt) ? sqlite3_column_bytes(v->stmt, v->col) : 0;
}

BS_EXPORT int sqlite3_value_bytes16(sqlite3_value *v) {
    if (!v || !v->stmt) return 0;
    sqlite3_stmt *stmt = v->stmt;
    int iCol = v->col;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int res = 0;
    if (BS_LIKELY(stmt->on_row && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        bs_col_buf *slot = bs_col_fetch(stmt, iCol, 0u);
        if (slot && slot->type != SQLITE_NULL) {
            if (slot->type == SQLITE_BLOB) {
                res = (slot->len > (uint64_t)INT_MAX) ? INT_MAX : (int)slot->len;
            } else {
                const uint8_t *s = slot->ptr;
                uint64_t n = slot->len;
                size_t units = 0;
                for (uint64_t i = 0; i < n; ) {
                    uint8_t c = s[i];
                    if (c < 0x80u) { units += 1; i += 1; }
                    else if ((c & 0xE0u) == 0xC0u && i + 1 < n) { units += 1; i += 2; }
                    else if ((c & 0xF0u) == 0xE0u && i + 2 < n) { units += 1; i += 3; }
                    else if ((c & 0xF8u) == 0xF0u && i + 3 < n) { units += 2; i += 4; }
                    else { units += 1; i += 1; }
                }
                res = (units > (size_t)INT_MAX / 2) ? INT_MAX : (int)(units * 2);
            }
        }
    }
    bs_unlock(db);
    return res;
}

static int bs_classify_numeric_text(const uint8_t *s, uint64_t n) {
    uint64_t b = 0;
    while (b < n && s[b] != '\0') b++;
    uint64_t a = 0;
    while (a < b && (bs_is_space(s[a]) || s[a] == '\v')) a++;
    while (b > a && (bs_is_space(s[b - 1]) || s[b - 1] == '\v')) b--;
    if (a == b) return SQLITE_TEXT;

    uint64_t i = a;
    int neg = 0;
    if (s[i] == '+' || s[i] == '-') {
        neg = (s[i] == '-');
        i++;
    }
    if (i == b) return SQLITE_TEXT;

    uint64_t int_digits = 0;
    uint64_t acc = 0;
    int overflow = 0;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)INT64_MAX;
    while (i < b && bs_is_digit(s[i])) {
        uint64_t d = (uint64_t)(s[i] - '0');
        if (acc > (limit - d) / 10u) overflow = 1;
        else acc = acc * 10u + d;
        int_digits++;
        i++;
    }
    uint64_t frac_digits = 0;
    int has_dot = 0;
    if (i < b && s[i] == '.') {
        has_dot = 1;
        i++;
        while (i < b && bs_is_digit(s[i])) {
            frac_digits++;
            i++;
        }
    }
    if (int_digits == 0 && frac_digits == 0) return SQLITE_TEXT;
    int has_exp = 0;
    if (i < b && (s[i] == 'e' || s[i] == 'E')) {
        has_exp = 1;
        i++;
        if (i < b && (s[i] == '+' || s[i] == '-')) i++;
        uint64_t exp_digits = 0;
        while (i < b && bs_is_digit(s[i])) {
            exp_digits++;
            i++;
        }
        if (exp_digits == 0) return SQLITE_TEXT;
    }
    if (i != b) return SQLITE_TEXT;
    if (!has_dot && !has_exp && !overflow) return SQLITE_INTEGER;
    return SQLITE_FLOAT;
}

BS_EXPORT int sqlite3_value_numeric_type(sqlite3_value *v) {
    if (!v || !v->stmt) return SQLITE_NULL;
    sqlite3_stmt *stmt = v->stmt;
    int iCol = v->col;
    sqlite3 *db = stmt->db;
    bs_lock(db);
    int res = SQLITE_NULL;
    if (BS_LIKELY(stmt->on_row && !db->trapped &&
                  (unsigned int)iCol < (unsigned int)stmt->ncol)) {
        uint32_t kind = SQLITE_NULL;
        int have_kind = 0;
        if (stmt->on_row == BS_ROW_BATCH) {
            kind = stmt->batch->tags[stmt->batch->row_off + (uint32_t)iCol];
            have_kind = 1;
        } else if (stmt->col_dirty && stmt->cols[iCol].row_epoch == stmt->row_epoch) {
            kind = stmt->cols[iCol].type;
            have_kind = 1;
        } else {
            int32_t rc = bsqlite_column_type(stmt->handle, (uint32_t)iCol, &kind);
            if (BS_LIKELY(rc == BSQLITE_OK)) {
                have_kind = 1;
            } else {
                (void)bs_record_err(db, stmt->handle, rc);
            }
        }
        if (have_kind) {
            if (kind != SQLITE_TEXT) {
                res = (int)kind;
            } else {
                bs_col_buf *slot = bs_col_fetch(stmt, iCol, 1u);
                res = (slot && slot->ptr && slot->len > 0)
                    ? bs_classify_numeric_text(slot->ptr, slot->len)
                    : SQLITE_TEXT;
            }
        }
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT int sqlite3_value_nochange(sqlite3_value *v) {
    (void)v;
    return 0;
}

BS_EXPORT int sqlite3_value_frombind(sqlite3_value *v) {
    (void)v;
    return 0;
}

BS_EXPORT void *sqlite3_value_pointer(sqlite3_value *v, const char *zPType) {
    (void)v; (void)zPType;
    return NULL;
}

BS_EXPORT unsigned int sqlite3_value_subtype(sqlite3_value *v) {
    (void)v;
    return 0u;
}

/* ---------- Tier 1: Connection / Statement Introspection & Utility ---------- */

BS_EXPORT int sqlite3_stricmp(const char *zLeft, const char *zRight) {
    if (!zLeft) return zRight ? -1 : 0;
    if (!zRight) return 1;
    const unsigned char *a = (const unsigned char *)zLeft;
    const unsigned char *b = (const unsigned char *)zRight;
    while (*a && *b) {
        int d = (int)bs_ascii_lower(*a) - (int)bs_ascii_lower(*b);
        if (d != 0) return d;
        a++;
        b++;
    }
    return (int)bs_ascii_lower(*a) - (int)bs_ascii_lower(*b);
}

BS_EXPORT int sqlite3_strnicmp(const char *zLeft, const char *zRight, int N) {
    if (!zLeft) return zRight ? -1 : 0;
    if (!zRight) return 1;
    if (N <= 0) return 0;
    const unsigned char *a = (const unsigned char *)zLeft;
    const unsigned char *b = (const unsigned char *)zRight;
    for (int i = 0; i < N; i++) {
        int d = (int)bs_ascii_lower(a[i]) - (int)bs_ascii_lower(b[i]);
        if (d != 0 || a[i] == '\0') return d;
    }
    return 0;
}

BS_EXPORT int sqlite3_txn_state(sqlite3 *db, const char *zSchema) {
    if (!db) return -1;
    if (zSchema && sqlite3_stricmp(zSchema, "main") != 0) return -1;
    int64_t ch = 0, tot = 0, rid = 0;
    uint32_t txn = 0;
    if (!bs_read_db_state(db, &ch, &tot, &rid, &txn)) return -1;
    return (txn <= BSQLITE_TXN_WRITE) ? (int)txn : SQLITE_TXN_NONE;
}

BS_EXPORT sqlite3_filename sqlite3_db_filename(sqlite3 *db, const char *zDbName) {
    if (!db) return NULL;
    if (zDbName && sqlite3_stricmp(zDbName, "main") != 0) return NULL;
    bs_lock(db);
    const char *res = db->filename ? db->filename : "";
    bs_unlock(db);
    return res;
}

BS_EXPORT const char *sqlite3_db_name(sqlite3 *db, int N) {
    if (!db || N != 0) return NULL;
    return "main";
}

BS_EXPORT int sqlite3_db_readonly(sqlite3 *db, const char *zDbName) {
    if (!db || !zDbName) return -1;
    if (sqlite3_stricmp(zDbName, "main") != 0) return -1;
    bs_lock(db);
    int ro = db->readonly ? 1 : 0;
    bs_unlock(db);
    return ro;
}

BS_EXPORT int sqlite3_stmt_status(sqlite3_stmt *stmt, int op, int resetFlg) {
    (void)stmt; (void)op; (void)resetFlg;
    return 0;
}

BS_EXPORT int sqlite3_stmt_isexplain(sqlite3_stmt *pStmt) {
    if (!pStmt) return 0;
    sqlite3 *db = pStmt->db;
    bs_lock(db);
    const char *sql = bs_stmt_sql_locked(pStmt);
    int res = 0;
    if (sql) {
        const char *p = bs_skip_ws_comments(sql);
        if (p && bs_is_ident_start((unsigned char)*p)) {
            const char *e = p;
            while (bs_is_ident((unsigned char)*e)) e++;
            if (bs_ascii_eq_ci(p, (size_t)(e - p), "explain")) {
                res = 1;
                p = bs_skip_ws_comments(e);
                if (p && bs_is_ident_start((unsigned char)*p)) {
                    e = p;
                    while (bs_is_ident((unsigned char)*e)) e++;
                    if (bs_ascii_eq_ci(p, (size_t)(e - p), "query")) {
                        p = bs_skip_ws_comments(e);
                        if (p && bs_is_ident_start((unsigned char)*p)) {
                            e = p;
                            while (bs_is_ident((unsigned char)*e)) e++;
                            if (bs_ascii_eq_ci(p, (size_t)(e - p), "plan")) {
                                res = 2;
                            }
                        }
                    }
                }
            }
        }
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT int sqlite3_complete(const char *sql) {
    if (!sql) return 0;
    enum { TR_START, TR_EXPLAIN, TR_EXPLAIN_QUERY, TR_CREATE, TR_TRIGGER, TR_BEGIN, TR_OTHER } tr = TR_START;
    int case_depth = 0;
    int seen_semi = 0;
    int after_semi = 0;
    const char *p = sql;
    for (;;) {
        while (*p) {
            if (bs_is_space((unsigned char)*p)) {
                p++;
            } else if (p[0] == '-' && p[1] == '-') {
                p += 2;
                while (*p && *p != '\n') p++;
                if (*p != '\n') return 0; /* unterminated line comment (SQLite 3.55+) */
                p++;
            } else if (p[0] == '/' && p[1] == '*') {
                p += 2;
                while (*p && !(p[0] == '*' && p[1] == '/')) p++;
                if (!*p) return 0; /* unterminated block comment */
                p += 2;
            } else {
                break;
            }
        }
        if (!*p) break;
        unsigned char c = (unsigned char)*p;
        if (c == ';') {
            if (tr != TR_BEGIN && tr != TR_TRIGGER) {
                seen_semi = 1;
                tr = TR_START;
            }
            case_depth = 0;
            after_semi = 1;
            p++;
            continue;
        }
        int was_after_semi = after_semi;
        after_semi = 0;
        seen_semi = 0;
        if (c == '\'' || c == '"' || c == '`') {
            p = bs_skip_quoted(p, (char)c, 1);
            if (!p) return 0;
            if (tr != TR_TRIGGER && tr != TR_BEGIN) tr = TR_OTHER;
        } else if (c == '[') {
            p = bs_skip_quoted(p, ']', 0);
            if (!p) return 0;
            if (tr != TR_TRIGGER && tr != TR_BEGIN) tr = TR_OTHER;
        } else if ((c == 'x' || c == 'X') && p[1] == '\'') {
            p = bs_skip_quoted(p + 1, '\'', 1);
            if (!p) return 0;
            if (tr != TR_TRIGGER && tr != TR_BEGIN) tr = TR_OTHER;
        } else if (bs_is_ident_start(c)) {
            const char *start = p++;
            while (bs_is_ident((unsigned char)*p)) p++;
            size_t len = (size_t)(p - start);
            switch (tr) {
                case TR_START:
                    if (bs_ascii_eq_ci(start, len, "explain")) tr = TR_EXPLAIN;
                    else if (bs_ascii_eq_ci(start, len, "create")) tr = TR_CREATE;
                    else tr = TR_OTHER;
                    break;
                case TR_EXPLAIN:
                    if (bs_ascii_eq_ci(start, len, "query")) tr = TR_EXPLAIN_QUERY;
                    else if (bs_ascii_eq_ci(start, len, "create")) tr = TR_CREATE;
                    else tr = TR_OTHER;
                    break;
                case TR_EXPLAIN_QUERY:
                    if (bs_ascii_eq_ci(start, len, "plan")) tr = TR_START;
                    else tr = TR_OTHER;
                    break;
                case TR_CREATE:
                    if (bs_ascii_eq_ci(start, len, "temp") || bs_ascii_eq_ci(start, len, "temporary")) {
                        /* stay in TR_CREATE */
                    } else if (bs_ascii_eq_ci(start, len, "trigger")) {
                        tr = TR_TRIGGER;
                    } else {
                        tr = TR_OTHER;
                    }
                    break;
                case TR_TRIGGER:
                    if (bs_ascii_eq_ci(start, len, "begin")) {
                        tr = TR_BEGIN;
                        case_depth = 0;
                    }
                    break;
                case TR_BEGIN:
                    if (bs_ascii_eq_ci(start, len, "case")) {
                        case_depth++;
                    } else if (bs_ascii_eq_ci(start, len, "end")) {
                        if (case_depth > 0) case_depth--;
                        else if (was_after_semi) tr = TR_OTHER;
                    }
                    break;
                case TR_OTHER:
                    break;
            }
        } else {
            p++;
            if (tr != TR_TRIGGER && tr != TR_BEGIN) tr = TR_OTHER;
        }
    }
    return seen_semi;
}

BS_EXPORT int sqlite3_sleep(int ms) {
    if (ms <= 0) return 0;
    struct timespec req;
    struct timespec rem;
    req.tv_sec = ms / 1000;
    req.tv_nsec = (long)(ms % 1000) * 1000000L;
    rem.tv_sec = 0;
    rem.tv_nsec = 0;
    if (nanosleep(&req, &rem) == 0) return ms;
    long long rem_ms = (long long)rem.tv_sec * 1000LL + (long long)(rem.tv_nsec + 999999L) / 1000000L;
    return (rem_ms >= (long long)ms) ? 0 : (int)((long long)ms - rem_ms);
}

BS_EXPORT int sqlite3_system_errno(sqlite3 *db) {
    if (!db) return 0;
    bs_lock(db);
    /* bsqlite_errinfo does not record an OS errno. Per SQLite's documented
     * contract, sqlite3_system_errno returns 0 when no OS error code is
     * available (including for handle == 0, zombie, and trapped handles);
     * never return a stale thread-local errno from unrelated libc calls. */
    bs_unlock(db);
    return 0;
}

/* ---------- Tier 1: Concurrency, Interrupts, Mutexes, Clientdata ---------- */

BS_EXPORT int sqlite3_busy_handler(sqlite3 *db, int (*xBusy)(void *, int), void *pArg) {
    if (!db) return SQLITE_MISUSE;
    bs_lock(db);
    if (db->handle == 0 || db->zombie) {
        int ret = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        bs_unlock(db);
        return ret;
    }
    if (db->trapped) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        int frc = bs_flush_pending_resets_locked(db, NULL);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    int32_t rc = bsqlite_busy_timeout(db->handle, 0);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        int ret = bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return ret;
    }
    db->busy_handler = xBusy;
    db->busy_arg = pArg;
    db->busy_timeout_ms = 0;
    db->reset_epoch++;
    if (xBusy) bs_flag_set(db, BS_FLAG_BUSY_HANDLER);
    else bs_flag_clear(db, BS_FLAG_BUSY_HANDLER);
    bs_clear_err(db);
    bs_unlock(db);
    return SQLITE_OK;
}

/* Lock-free interrupt signal. Fires at the next prepare/step/exec boundary or
 * busy_handler retry iteration (mid-single-step cancellation is not yet wired). */
BS_EXPORT void sqlite3_interrupt(sqlite3 *db) {
    if (!db) return;
    bs_flag_set(db, BS_FLAG_INTERRUPTED);
}

BS_EXPORT int sqlite3_is_interrupted(sqlite3 *db) {
    return (db && bs_is_interrupted(db)) ? 1 : 0;
}

static void bs_init_static_mutexes(void) {
    for (int i = 0; i < BS_STATIC_MTX_N; i++) {
        bs_static_mtx[i].is_static = 1;
        (void)pthread_mutex_init(&bs_static_mtx[i].mtx, NULL);
    }
}

BS_EXPORT sqlite3_mutex *sqlite3_db_mutex(sqlite3 *db) {
    return (db && db->locked) ? &db->db_mtx : NULL;
}

BS_EXPORT sqlite3_mutex *sqlite3_mutex_alloc(int id) {
    if (id >= SQLITE_MUTEX_STATIC_MAIN && id <= SQLITE_MUTEX_STATIC_VFS3) {
        (void)pthread_once(&bs_static_mtx_once, bs_init_static_mutexes);
        return &bs_static_mtx[id - SQLITE_MUTEX_STATIC_MAIN];
    }
    if (id != SQLITE_MUTEX_FAST && id != SQLITE_MUTEX_RECURSIVE) {
        return NULL;
    }
    sqlite3_mutex *m = (sqlite3_mutex *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->is_static = 0;
    if (id == SQLITE_MUTEX_RECURSIVE) {
        pthread_mutexattr_t attr;
        if (pthread_mutexattr_init(&attr) != 0) {
            free(m);
            return NULL;
        }
        int ok = (pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE) == 0 &&
                  pthread_mutex_init(&m->mtx, &attr) == 0);
        (void)pthread_mutexattr_destroy(&attr);
        if (!ok) {
            free(m);
            return NULL;
        }
    } else {
        if (pthread_mutex_init(&m->mtx, NULL) != 0) {
            free(m);
            return NULL;
        }
    }
    return m;
}

BS_EXPORT void sqlite3_mutex_free(sqlite3_mutex *m) {
    if (!m || m->is_static) return;
    (void)pthread_mutex_destroy(&m->mtx);
    free(m);
}

BS_EXPORT void sqlite3_mutex_enter(sqlite3_mutex *m) {
    if (!m) return;
    (void)pthread_mutex_lock(&m->mtx);
}

BS_EXPORT int sqlite3_mutex_try(sqlite3_mutex *m) {
    if (!m) return SQLITE_OK;
    return (pthread_mutex_trylock(&m->mtx) == 0) ? SQLITE_OK : SQLITE_BUSY;
}

BS_EXPORT void sqlite3_mutex_leave(sqlite3_mutex *m) {
    if (!m) return;
    (void)pthread_mutex_unlock(&m->mtx);
}

BS_EXPORT void *sqlite3_get_clientdata(sqlite3 *db, const char *zName) {
    if (!db || !zName) return NULL;
    bs_lock(db);
    void *res = NULL;
    for (bs_clientdata *cur = db->clientdata; cur; cur = cur->next) {
        if (strcmp(cur->name, zName) == 0) {
            res = cur->data;
            break;
        }
    }
    bs_unlock(db);
    return res;
}

BS_EXPORT int sqlite3_set_clientdata(sqlite3 *db, const char *zName, void *pData,
                                     void (*xDestructor)(void *)) {
    if (!db || !zName) return SQLITE_MISUSE;
    void *old_data = NULL;
    void (*old_dtor)(void *) = NULL;
    int ret = SQLITE_OK;

    bs_lock(db);
    bs_clientdata **pp = &db->clientdata;
    while (*pp && strcmp((*pp)->name, zName) != 0) {
        pp = &(*pp)->next;
    }
    if (*pp) {
        bs_clientdata *node = *pp;
        old_data = node->data;
        old_dtor = node->dtor;
        if (!pData) {
            *pp = node->next;
            free(node->name);
            free(node);
        } else {
            node->data = pData;
            node->dtor = xDestructor;
        }
    } else if (pData) {
        size_t nlen = strlen(zName);
        bs_clientdata *node = (bs_clientdata *)malloc(sizeof(*node));
        char *ncopy = (char *)malloc(nlen + 1);
        if (!node || !ncopy) {
            free(node);
            free(ncopy);
            old_data = pData;
            old_dtor = xDestructor;
            ret = bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
        } else {
            memcpy(ncopy, zName, nlen + 1);
            node->name = ncopy;
            node->data = pData;
            node->dtor = xDestructor;
            node->next = db->clientdata;
            db->clientdata = node;
        }
    }
    bs_unlock(db);

    if (old_dtor && old_data) {
        old_dtor(old_data);
    }
    return ret;
}

BS_EXPORT int sqlite3_set_errmsg(sqlite3 *db, int errcode, const char *zErrMsg) {
    if (!db) return SQLITE_MISUSE;
    bs_lock(db);
    if (BS_UNLIKELY(db->trapped)) {
        bs_unlock(db);
        return SQLITE_INTERNAL;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        int frc = bs_flush_pending_resets_locked(db, NULL);
        if (BS_UNLIKELY(frc != SQLITE_OK)) {
            bs_unlock(db);
            return frc;
        }
    }
    db->reset_epoch++;
    int ret = SQLITE_OK;
    if (errcode == SQLITE_OK) {
        bs_clear_err(db);
    } else {
        const char *msg = zErrMsg ? zErrMsg : sqlite3_errstr(errcode);
        size_t len = strlen(msg);
        bs_set_err_str(db, errcode & 0xFF, errcode, -1, msg, len);
        if (len >= db->errmsg_cap) ret = SQLITE_NOMEM;
    }
    bs_unlock(db);
    return ret;
}

/* ---------- Tier 1: WAL, Config, Compile Options, Keywords, Limits ---------- */

BS_EXPORT int sqlite3_wal_checkpoint_v2(sqlite3 *db, const char *zDb, int eMode,
                                        int *pnLog, int *pnCkpt) {
    if (pnLog) *pnLog = -1;
    if (pnCkpt) *pnCkpt = -1;
    if (!db) return SQLITE_MISUSE;
    const char *mode_sql = NULL;
    switch (eMode) {
        case SQLITE_CHECKPOINT_PASSIVE:  mode_sql = "PRAGMA main.wal_checkpoint(PASSIVE)";  break;
        case SQLITE_CHECKPOINT_FULL:     mode_sql = "PRAGMA main.wal_checkpoint(FULL)";     break;
        case SQLITE_CHECKPOINT_RESTART:  mode_sql = "PRAGMA main.wal_checkpoint(RESTART)";  break;
        case SQLITE_CHECKPOINT_TRUNCATE: mode_sql = "PRAGMA main.wal_checkpoint(TRUNCATE)"; break;
        default: {
            bs_lock(db);
            int ret = bs_set_simple_err(db, SQLITE_MISUSE, "invalid checkpoint mode");
            bs_unlock(db);
            return ret;
        }
    }
    bs_lock(db);
    if (BS_UNLIKELY(db->handle == 0 || db->zombie)) {
        int ret = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
        bs_unlock(db);
        return ret;
    }
    if (zDb && zDb[0] != '\0' && sqlite3_stricmp(zDb, "main") != 0) {
        int ret = bs_set_simple_err(db, SQLITE_ERROR, "unknown database");
        bs_unlock(db);
        return ret;
    }
    sqlite3_stmt *st = NULL;
    db->exec_depth++;
    int rc = sqlite3_prepare_v2(db, mode_sql, -1, &st, NULL);
    int ret = SQLITE_OK;
    if (rc != SQLITE_OK || !st) {
        ret = (rc != SQLITE_OK) ? rc : SQLITE_ERROR;
    } else {
        int busy = 0;
        int nlog = -1;
        int nckpt = -1;
        int src = sqlite3_step(st);
        if (src == SQLITE_ROW) {
            busy = sqlite3_column_int(st, 0);
            nlog = sqlite3_column_int(st, 1);
            nckpt = sqlite3_column_int(st, 2);
        }
        int frc = sqlite3_finalize(st);
        if (pnLog) *pnLog = nlog;
        if (pnCkpt) *pnCkpt = nckpt;
        if (src != SQLITE_ROW) {
            ret = db->trapped ? SQLITE_INTERNAL
                : ((!db->zombie && frc != SQLITE_OK) ? frc
                    : (src == SQLITE_DONE ? SQLITE_OK : src));
        } else if (frc != SQLITE_OK) {
            ret = frc;
        } else if (busy != 0) {
            ret = db->zombie ? SQLITE_BUSY
                : (db->trapped ? SQLITE_INTERNAL
                    : bs_set_simple_err(db, SQLITE_BUSY, "database is locked"));
        }
    }
    db->exec_depth--;
    if (BS_UNLIKELY(db->zombie && db->stmts_head == NULL && db->exec_depth == 0)) {
        return bs_finish_zombie_and_unlock(db, ret);
    }
    bs_unlock(db);
    return ret;
}

BS_EXPORT int sqlite3_wal_checkpoint(sqlite3 *db, const char *zDb) {
    return sqlite3_wal_checkpoint_v2(db, zDb, SQLITE_CHECKPOINT_PASSIVE, NULL, NULL);
}

BS_EXPORT int sqlite3_wal_autocheckpoint(sqlite3 *db, int N) {
    if (!db) return SQLITE_MISUSE;
    if (N < 0) N = 0;
    char sql[64];
    (void)snprintf(sql, sizeof(sql), "PRAGMA main.wal_autocheckpoint = %d", N);
    return sqlite3_exec(db, sql, NULL, NULL, NULL);
}

BS_EXPORT int sqlite3_db_config(sqlite3 *db, int op, ...) {
    if (!db) return SQLITE_MISUSE;
    va_list ap;
    va_start(ap, op);
    bs_lock(db);
    int ret = SQLITE_OK;
    if (BS_UNLIKELY(db->handle == 0 || db->zombie)) {
        ret = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
    } else if (BS_UNLIKELY(db->trapped)) {
        ret = SQLITE_INTERNAL;
    } else {
        db->reset_epoch++;
        switch (op) {
            case SQLITE_DBCONFIG_MAINDBNAME:
                (void)va_arg(ap, const char *);
                ret = bs_set_simple_err(db, SQLITE_ERROR,
                    "bsqlite: renaming main database is not supported");
                break;
            case SQLITE_DBCONFIG_LOOKASIDE:
                (void)va_arg(ap, void *);
                (void)va_arg(ap, int);
                (void)va_arg(ap, int);
                ret = SQLITE_OK;
                break;
            case SQLITE_DBCONFIG_ENABLE_FKEY: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                db->exec_depth++;
                if (val >= 0) {
                    ret = sqlite3_exec(db,
                        val ? "PRAGMA foreign_keys = ON" : "PRAGMA foreign_keys = OFF",
                        NULL, NULL, NULL);
                }
                if (ret == SQLITE_OK && pRes && !db->zombie && !db->trapped) {
                    ret = bs_exec_pragma_i32(db, "PRAGMA foreign_keys", pRes);
                }
                db->exec_depth--;
                if (BS_UNLIKELY(db->zombie && db->stmts_head == NULL && db->exec_depth == 0)) {
                    va_end(ap);
                    return bs_finish_zombie_and_unlock(db, ret);
                }
                break;
            }
            case SQLITE_DBCONFIG_TRUSTED_SCHEMA: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                if (BS_UNLIKELY(bs_has_pending_db(db))) {
                    int frc = bs_flush_pending_resets_locked(db, NULL);
                    if (BS_UNLIKELY(frc != SQLITE_OK)) {
                        ret = frc;
                        break;
                    }
                }
                int32_t mode = (val < 0) ? -1 : ((val != 0) ? 1 : 0);
                uint32_t cur = 0;
                int32_t rc = bsqlite_trusted_schema(db->handle, mode, 0u, &cur);
                if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
                    ret = bs_record_trap(db);
                } else if (BS_UNLIKELY(rc != BSQLITE_OK)) {
                    ret = bs_record_err(db, db->handle, rc);
                } else if (pRes) {
                    *pRes = (cur != 0u) ? 1 : 0;
                }
                break;
            }
            case SQLITE_DBCONFIG_ENABLE_TRIGGER: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                if (pRes) *pRes = 1;
                if (val == 0) {
                    ret = bs_set_simple_err(db, SQLITE_ERROR,
                        "bsqlite: disabling triggers is not supported");
                }
                break;
            }
            case SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                if (pRes) *pRes = 0;
                if (val > 0) {
                    ret = bs_set_simple_err(db, SQLITE_ERROR,
                        "bsqlite: loadable extensions are not supported");
                }
                break;
            }
            case SQLITE_DBCONFIG_DEFENSIVE: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                if (pRes) *pRes = 1;
                if (val == 0) {
                    ret = bs_set_simple_err(db, SQLITE_ERROR,
                        "bsqlite: disabling defensive mode is not supported");
                }
                break;
            }
            case SQLITE_DBCONFIG_DQS_DML:
            case SQLITE_DBCONFIG_DQS_DDL: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                if (pRes) *pRes = 0;
                if (val > 0) {
                    ret = bs_set_simple_err(db, SQLITE_ERROR,
                        "bsqlite: double-quoted string literals are not supported");
                }
                break;
            }
            case SQLITE_DBCONFIG_ENABLE_VIEW: {
                int val = va_arg(ap, int);
                int *pRes = va_arg(ap, int *);
                if (pRes) *pRes = 1;
                if (val == 0) {
                    ret = bs_set_simple_err(db, SQLITE_ERROR,
                        "bsqlite: disabling views is not supported");
                }
                break;
            }
            default:
                ret = bs_set_simple_err(db, SQLITE_ERROR,
                    "bsqlite: db_config option is not supported");
                break;
        }
    }
    bs_unlock(db);
    va_end(ap);
    return ret;
}

BS_EXPORT int sqlite3_config(int op, ...) {
    va_list ap;
    va_start(ap, op);
    int ret = SQLITE_OK;
    int inited = atomic_load_explicit(&bs_initialized, memory_order_acquire);
    switch (op) {
        case SQLITE_CONFIG_SINGLETHREAD:
        case SQLITE_CONFIG_MULTITHREAD:
        case SQLITE_CONFIG_SERIALIZED:
            if (inited) ret = SQLITE_MISUSE;
            else atomic_store_explicit(&bs_threading_mode, op, memory_order_release);
            break;
        case SQLITE_CONFIG_MEMSTATUS: {
            int on = va_arg(ap, int);
            if (inited) ret = SQLITE_MISUSE;
            else atomic_store_explicit(&bs_memstatus, on ? 1 : 0, memory_order_release);
            break;
        }
        case SQLITE_CONFIG_LOG: {
            void (*fn)(void *, int, const char *) = va_arg(ap, void (*)(void *, int, const char *));
            void *arg = va_arg(ap, void *);
            (void)pthread_mutex_lock(&bs_config_mtx);
            bs_log_fn = fn;
            bs_log_arg = arg;
            (void)pthread_mutex_unlock(&bs_config_mtx);
            break;
        }
        default:
            ret = SQLITE_ERROR;
            break;
    }
    va_end(ap);
    return ret;
}

static const char *const bs_compile_options[] = {
    "ENABLE_JSON1",
    "ENABLE_MATH_FUNCTIONS",
    "MAX_VARIABLE_NUMBER=32766",
    "OMIT_ATTACH",
    "OMIT_LOAD_EXTENSION",
    "OMIT_UTF16",
    "OMIT_VIRTUALTABLE",
    "THREADSAFE=1",
};

BS_EXPORT int sqlite3_compileoption_used(const char *zOptName) {
    if (!zOptName) return 0;
    if (sqlite3_strnicmp(zOptName, "SQLITE_", 7) == 0) {
        zOptName += 7;
    }
    size_t n = strlen(zOptName);
    if (n == 0) return 0;
    const size_t count = sizeof(bs_compile_options) / sizeof(bs_compile_options[0]);
    for (size_t i = 0; i < count; i++) {
        const char *opt = bs_compile_options[i];
        if (sqlite3_stricmp(zOptName, opt) == 0) return 1;
        size_t opt_len = strlen(opt);
        if (n < opt_len && opt[n] == '=' && sqlite3_strnicmp(zOptName, opt, (int)n) == 0) return 1;
    }
    return 0;
}

BS_EXPORT const char *sqlite3_compileoption_get(int N) {
    const int count = (int)(sizeof(bs_compile_options) / sizeof(bs_compile_options[0]));
    if (N < 0 || N >= count) return NULL;
    return bs_compile_options[N];
}

static const char *const bs_keywords[] = {
    "ABORT","ACTION","ADD","AFTER","ALL","ALTER","ALWAYS","ANALYZE","AND","AS","ASC",
    "ATTACH","AUTOINCREMENT","BEFORE","BEGIN","BETWEEN","BY","CASCADE","CASE","CAST",
    "CHECK","COLLATE","COLUMN","COMMIT","CONFLICT","CONSTRAINT","CREATE","CROSS",
    "CURRENT","CURRENT_DATE","CURRENT_TIME","CURRENT_TIMESTAMP","DATABASE","DEFAULT",
    "DEFERRABLE","DEFERRED","DELETE","DESC","DETACH","DISTINCT","DO","DROP","EACH",
    "ELSE","END","ESCAPE","EXCEPT","EXCLUDE","EXCLUSIVE","EXISTS","EXPLAIN","FAIL",
    "FILTER","FIRST","FOLLOWING","FOR","FOREIGN","FROM","FULL","GENERATED","GLOB",
    "GROUP","GROUPS","HAVING","IF","IGNORE","IMMEDIATE","IN","INDEX","INDEXED",
    "INITIALLY","INNER","INSERT","INSTEAD","INTERSECT","INTO","IS","ISNULL","JOIN",
    "KEY","LAST","LEFT","LIKE","LIMIT","MATCH","MATERIALIZED","NATURAL","NO","NOT",
    "NOTHING","NOTNULL","NULL","NULLS","OF","OFFSET","ON","OR","ORDER","OTHERS",
    "OUTER","OVER","PARTITION","PLAN","PRAGMA","PRECEDING","PRIMARY","QUERY","RAISE",
    "RANGE","RECURSIVE","REFERENCES","REGEXP","REINDEX","RELEASE","RENAME","REPLACE",
    "RESTRICT","RETURNING","RIGHT","ROLLBACK","ROW","ROWS","SAVEPOINT","SELECT","SET",
    "TABLE","TEMP","TEMPORARY","THEN","TIES","TO","TRANSACTION","TRIGGER","UNBOUNDED",
    "UNION","UNIQUE","UPDATE","USING","VACUUM","VALUES","VIEW","VIRTUAL","WHEN",
    "WHERE","WINDOW","WITH","WITHOUT",
};

#define BS_KEYWORD_COUNT ((int)(sizeof(bs_keywords) / sizeof(bs_keywords[0])))

BS_EXPORT int sqlite3_keyword_count(void) {
    return BS_KEYWORD_COUNT;
}

BS_EXPORT int sqlite3_keyword_name(int i, const char **pzName, int *pnName) {
    if (i < 0 || i >= BS_KEYWORD_COUNT) return SQLITE_ERROR;
    const char *kw = bs_keywords[i];
    if (pzName) *pzName = kw;
    if (pnName) *pnName = (int)strlen(kw);
    return SQLITE_OK;
}

BS_EXPORT int sqlite3_keyword_check(const char *zName, int nName) {
    if (!zName || nName <= 0) return 0;
    int lo = 0;
    int hi = BS_KEYWORD_COUNT - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        const char *kw = bs_keywords[mid];
        size_t kw_len = strlen(kw);
        int cmp = 0;
        for (int i = 0; i < nName; i++) {
            if ((size_t)i >= kw_len) { cmp = 1; break; }
            unsigned char a = bs_ascii_lower((unsigned char)zName[i]);
            unsigned char b = bs_ascii_lower((unsigned char)kw[i]);
            if (a != b) { cmp = (int)a - (int)b; break; }
        }
        if (cmp == 0 && (size_t)nName < kw_len) cmp = -1;
        if (cmp == 0) return 1;
        if (cmp < 0) hi = mid - 1;
        else lo = mid + 1;
    }
    return 0;
}

BS_EXPORT int sqlite3_limit(sqlite3 *db, int id, int newVal) {
    if (!db || id < 0 || id >= BS_LIMIT_COUNT) return -1;
    bs_lock(db);
    int old = db->limits[id];
    if (newVal >= 0) {
        int v = (newVal > bs_default_limits[id]) ? bs_default_limits[id] : newVal;
        db->limits[id] = v;
    }
    bs_unlock(db);
    return old;
}

/* ---------- Tier 1: Serialize / Deserialize & Memory ---------- */

BS_EXPORT unsigned char *sqlite3_serialize(sqlite3 *db, const char *zSchema,
                                           sqlite3_int64 *piSize, unsigned int mFlags) {
    if (piSize) *piSize = 0;
    if (!db) return NULL;
    if (zSchema && sqlite3_stricmp(zSchema, "main") != 0) return NULL;
    bs_lock(db);
    if (db->handle == 0 || db->zombie || db->trapped) {
        bs_unlock(db);
        return NULL;
    }
    if (BS_UNLIKELY(bs_has_pending_db(db))) {
        if (BS_UNLIKELY(bs_flush_pending_resets_locked(db, NULL) != SQLITE_OK)) {
            bs_unlock(db);
            return NULL;
        }
    }
    db->reset_epoch++;
    uint8_t dummy[1] = {0};
    uint64_t needed = 0;
    int32_t rc = bsqlite_export_db(db->handle, dummy, 0, &needed);
    if (BS_UNLIKELY(rc != BSQLITE_OK)) {
        (void)bs_record_err(db, db->handle, rc);
        bs_unlock(db);
        return NULL;
    }
    if (mFlags & SQLITE_SERIALIZE_NOCOPY) {
        if (piSize && needed <= (uint64_t)INT64_MAX) *piSize = (sqlite3_int64)needed;
        bs_clear_err(db);
        bs_unlock(db);
        return NULL;
    }
    if (needed == 0) {
        bs_clear_err(db);
        bs_unlock(db);
        return NULL;
    }

    for (int attempt = 0; attempt < 4; attempt++) {
        if (needed > (uint64_t)INT64_MAX) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return NULL;
        }
        unsigned char *buf = (unsigned char *)sqlite3_malloc64((sqlite3_uint64)needed);
        if (!buf) {
            (void)bs_set_simple_err(db, SQLITE_NOMEM, "out of memory");
            bs_unlock(db);
            return NULL;
        }
        uint64_t needed2 = 0;
        rc = bsqlite_export_db(db->handle, buf, (size_t)needed, &needed2);
        if (BS_UNLIKELY(rc != BSQLITE_OK)) {
            sqlite3_free(buf);
            (void)bs_record_err(db, db->handle, rc);
            bs_unlock(db);
            return NULL;
        }
        if (needed2 == 0) {
            sqlite3_free(buf);
            bs_clear_err(db);
            bs_unlock(db);
            return NULL;
        }
        if (needed2 <= needed) {
            if (piSize) *piSize = (sqlite3_int64)needed2;
            bs_clear_err(db);
            bs_unlock(db);
            return buf;
        }
        sqlite3_free(buf);
        needed = needed2;
    }

    (void)bs_set_simple_err(db, SQLITE_BUSY, "database size changed during serialize");
    bs_unlock(db);
    return NULL;
}

static int bs_reprepare_idle_stmts_locked(sqlite3 *db, int expire_ts) {
    for (sqlite3_stmt *s = db->stmts_head; s; s = s->next) {
        if (s->handle != 0 || !s->sql_text) continue;
        if (s->bind_oom) continue;
        size_t slen = strlen(s->sql_text);
        uint64_t nh = 0;
        uint64_t tail = 0;
        uint32_t is_empty = 0;
        int32_t rc = bsqlite_prepare_next_quiet(db->handle, (const uint8_t *)s->sql_text, slen,
                                                expire_ts ? 1u : 0u, &nh, &tail, &is_empty);
        if (BS_UNLIKELY(rc == BSQLITE_TRAP)) return bs_record_trap(db);
        if (rc != BSQLITE_OK || is_empty || nh == 0) continue;
        uint32_t ro = 0, busy = 0, ncols = 0, nparams = 0;
        int32_t irc = bsqlite_stmt_info(nh, &ro, &busy, &ncols, &nparams);
        if (BS_UNLIKELY(irc == BSQLITE_TRAP)) {
            return bs_record_trap(db);
        }
        if (irc != BSQLITE_OK || (int)nparams != s->nparam) {
            if (bsqlite_finalize(nh) == BSQLITE_TRAP) return bs_record_trap(db);
            continue;
        }
        (void)busy;

        int rebind_ok = 1;
        if (BS_UNLIKELY(s->has_last_pbinds)) bs_materialize_last_pbinds(s);
        if (s->bind_oom) {
            rebind_ok = 0;
        } else if (s->binds && s->binds_cap > 0) {
            for (int i = 0; i < s->binds_cap; i++) {
                const bs_bind_val *bv = &s->binds[i];
                uint32_t idx = (uint32_t)(i + 1);
                int32_t brc = BSQLITE_OK;
                if (bv->too_big) { rebind_ok = 0; break; }
                if (bv->type == SQLITE_INTEGER) {
                    brc = bsqlite_bind_int64(nh, idx, (int64_t)bv->u.i);
                } else if (bv->type == SQLITE_FLOAT) {
                    brc = bsqlite_bind_double(nh, idx, bv->u.d);
                } else if (bv->type == SQLITE_TEXT) {
                    static const uint8_t eb[1] = {0};
                    brc = bsqlite_bind_text(nh, idx, bv->len ? bv->u.p : eb, bv->len);
                } else if (bv->type == SQLITE_BLOB) {
                    static const uint8_t eb[1] = {0};
                    if (!bv->is_zeroblob) {
                        brc = bsqlite_bind_blob(nh, idx, bv->len ? bv->u.p : eb, bv->len);
                    } else if (bv->len <= BS_ZERO_BUF_SIZE) {
                        brc = bsqlite_bind_blob(nh, idx, bs_zero_buf, bv->len);
                    } else {
                        uint8_t *zb = (uint8_t *)calloc(1, bv->len);
                        if (!zb) { rebind_ok = 0; break; }
                        brc = bsqlite_bind_blob(nh, idx, zb, bv->len);
                        free(zb);
                    }
                }
                if (BS_UNLIKELY(brc == BSQLITE_TRAP)) return bs_record_trap(db);
                if (brc != BSQLITE_OK) { rebind_ok = 0; break; }
            }
        }
        if (!rebind_ok) {
            if (bsqlite_finalize(nh) == BSQLITE_TRAP) return bs_record_trap(db);
            continue;
        }

        if (s->ncol < 0 || (uint32_t)s->ncol != ncols) {
            if (bs_reset_stmt_cols_locked(s, ncols) != SQLITE_OK) {
                if (bsqlite_finalize(nh) == BSQLITE_TRAP) return bs_record_trap(db);
                continue;
            }
        } else {
            bs_drop_col_meta(s);
        }
        s->readonly = (ro != 0) ? 1 : 0;
        s->step_state = BS_STEP_READY;
        s->has_seen_row = 0;
        s->clean_done_epoch = 0;
        s->pending_flags = 0;
        s->meta_state = BS_META_ARMED;
        s->handle = nh;
    }
    return SQLITE_OK;
}

static int bs_raw_pragma_i64(uint64_t db_h, const char *sql, int64_t *out, int *trapped) {
    uint64_t st = 0, tail = 0;
    uint32_t empty = 0;
    int32_t rc = bsqlite_prepare_next(db_h, (const uint8_t *)sql, strlen(sql), &st, &tail, &empty);
    if (BS_UNLIKELY(rc == BSQLITE_TRAP)) { *trapped = 1; return 0; }
    if (rc != BSQLITE_OK || empty || st == 0) return 0;
    int ok = 0;
    int32_t src = bsqlite_step(st);
    if (BS_UNLIKELY(src == BSQLITE_TRAP)) {
        *trapped = 1;
    } else if (src == BSQLITE_ROW) {
        int32_t crc = bsqlite_column_int64(st, 0, out);
        if (BS_UNLIKELY(crc == BSQLITE_TRAP)) *trapped = 1;
        else if (crc == BSQLITE_OK) ok = 1;
    }
    if (BS_UNLIKELY(bsqlite_finalize(st) == BSQLITE_TRAP)) *trapped = 1;
    return ok && !*trapped;
}

BS_EXPORT int sqlite3_deserialize(sqlite3 *db, const char *zSchema, unsigned char *pData,
                                  sqlite3_int64 szDb, sqlite3_int64 szBuf, unsigned mFlags) {
    int free_on_close = (mFlags & SQLITE_DESERIALIZE_FREEONCLOSE) != 0;
    int ro = (mFlags & SQLITE_DESERIALIZE_READONLY) != 0;
    if (!db) {
        if (free_on_close) sqlite3_free(pData);
        return SQLITE_MISUSE;
    }
    bs_lock(db);
    int ret = SQLITE_OK;
    int has_active = (db->exec_depth != 0);
    for (sqlite3_stmt *s = db->stmts_head; s && !has_active; s = s->next) {
        if (s->on_row) has_active = 1;
    }
    if (db->handle == 0 || db->zombie) {
        ret = bs_set_simple_err(db, SQLITE_MISUSE, "bad parameter or other API misuse");
    } else if (db->trapped) {
        ret = SQLITE_INTERNAL;
    } else if (zSchema && sqlite3_stricmp(zSchema, "main") != 0) {
        ret = bs_set_simple_err(db, SQLITE_ERROR, "unknown database");
    } else if (szDb < 0 || szBuf < 0 || szDb > szBuf ||
               (sqlite3_uint64)szDb > (sqlite3_uint64)SIZE_MAX ||
               (szDb > 0 && !pData)) {
        ret = bs_set_simple_err(db, SQLITE_ERROR, "invalid deserialize buffer size");
    } else if (has_active) {
        ret = bs_set_simple_err(db, SQLITE_BUSY,
            "unable to deserialize with active statements");
    } else if (BS_UNLIKELY(bs_has_pending_db(db)) &&
               (ret = bs_flush_pending_resets_locked(db, NULL)) != SQLITE_OK) {
        /* flush error recorded in ret */
    } else {
        db->reset_epoch++;
        int64_t ch = 0, tot = 0, rid = 0;
        uint32_t txn = BSQLITE_TXN_NONE;
        int32_t src = bsqlite_db_state(db->handle, &ch, &tot, &rid, &txn);
        if (BS_UNLIKELY(src == BSQLITE_TRAP)) {
            ret = bs_record_trap(db);
        } else if (BS_UNLIKELY(src != BSQLITE_OK)) {
            ret = bs_record_err(db, db->handle, src);
        } else if (txn != BSQLITE_TXN_NONE) {
            ret = bs_set_simple_err(db, SQLITE_BUSY,
                "unable to deserialize during an open transaction");
        } else {
            int64_t saved_fkey = 0;
            uint32_t saved_trusted = 1u;
            int64_t saved_busy = (int64_t)db->busy_timeout_ms;
            int p_trap = 0;
            int32_t ts_save_rc = bsqlite_trusted_schema(db->handle, -1, 0u, &saved_trusted);
            if (BS_UNLIKELY(ts_save_rc == BSQLITE_TRAP)) {
                ret = bs_record_trap(db);
                goto deser_fail;
            }
            if (BS_UNLIKELY(ts_save_rc != BSQLITE_OK)) {
                ret = bs_record_err(db, db->handle, ts_save_rc);
                goto deser_fail;
            }
            (void)bs_raw_pragma_i64(db->handle, "PRAGMA foreign_keys", &saved_fkey, &p_trap);
            if (!p_trap) {
                int64_t pb = 0;
                if (bs_raw_pragma_i64(db->handle, "PRAGMA busy_timeout", &pb, &p_trap) && pb >= 0) {
                    saved_busy = pb;
                }
            }
            if (BS_UNLIKELY(p_trap)) {
                ret = bs_record_trap(db);
                goto deser_fail;
            }
            uint64_t new_h = 0;
            int32_t rc = BSQLITE_OK;
            uint8_t err_buf[BS_ERRMSG_INLINE];
            uint64_t err_len = 0;
            if (szDb == 0) {
                uint32_t bs_flags = BSQLITE_OPEN_MEMORY | BSQLITE_OPEN_REAL_CLOCK |
                    (ro ? (uint32_t)BSQLITE_OPEN_READONLY
                        : (uint32_t)(BSQLITE_OPEN_READWRITE | BSQLITE_OPEN_CREATE));
                rc = bsqlite_open_v2((const uint8_t *)":memory:", 8, bs_flags, &new_h,
                                     err_buf, sizeof(err_buf) - 1, &err_len);
            } else {
                uint32_t img_flags = ro ? (uint32_t)BSQLITE_OPEN_READONLY
                                        : (uint32_t)BSQLITE_OPEN_WRITER;
                rc = bsqlite_open_image(pData, (size_t)szDb, img_flags, &new_h);
                if (rc == BSQLITE_OK) {
                    int32_t krc = bsqlite_set_real_clock(new_h, 1u);
                    if (BS_UNLIKELY(krc != BSQLITE_OK)) {
                        (void)bsqlite_close(new_h);
                        new_h = 0;
                        rc = krc;
                    }
                }
            }
            if (BS_UNLIKELY(rc == BSQLITE_TRAP)) {
                ret = bs_record_trap(db);
            } else if (rc != BSQLITE_OK) {
                int mp = bs_map_primary(rc);
                if (szDb == 0 && err_len > 0) {
                    size_t cl = (err_len < sizeof(err_buf)) ? (size_t)err_len : sizeof(err_buf) - 1;
                    bs_set_err_str(db, mp, mp, -1, (const char *)err_buf, cl);
                    ret = bs_ret_code(db);
                } else {
                    ret = bs_set_simple_err(db, mp, sqlite3_errstr(mp));
                }
            } else {
                /* Restore trusted_schema=OFF onto new_h before retiring idle statements or closing old_h. */
                if (saved_trusted == 0u) {
                    uint32_t cur_trusted = 1u;
                    int32_t trc = bsqlite_trusted_schema(new_h, 0, 0u, &cur_trusted);
                    if (BS_UNLIKELY(trc == BSQLITE_TRAP)) {
                        ret = bs_record_trap(db);
                        (void)bsqlite_close(new_h);
                        new_h = 0;
                    } else if (BS_UNLIKELY(trc != BSQLITE_OK)) {
                        ret = bs_record_err(db, new_h, trc);
                        (void)bsqlite_close(new_h);
                        new_h = 0;
                    }
                }
                /* Pre-cache SQL for all idle statements before retiring any handle. */
                for (sqlite3_stmt *s = (ret == SQLITE_OK) ? db->stmts_head : NULL; s; s = s->next) {
                    if (s->handle != 0 && !bs_stmt_sql_locked(s)) {
                        (void)bsqlite_close(new_h);
                        ret = db->trapped ? SQLITE_INTERNAL
                            : (db->last_primary != SQLITE_OK ? bs_ret_code(db) : SQLITE_NOMEM);
                        break;
                    }
                }
                /* Flush pending binds/resets and retire idle prepared handles so old_h can close. */
                if (ret == SQLITE_OK) {
                    for (sqlite3_stmt *s = db->stmts_head; s; s = s->next) {
                        if (s->handle != 0 && s->pending_flags != 0) {
                            int frc = bs_flush_pending_stmt_locked(s);
                            if (BS_UNLIKELY(frc != SQLITE_OK)) {
                                (void)bsqlite_close(new_h);
                                ret = frc;
                                break;
                            }
                        }
                    }
                }
                if (ret == SQLITE_OK) {
                    for (sqlite3_stmt *s = db->stmts_head; s; s = s->next) {
                        if (s->handle != 0) {
                            if (bsqlite_finalize(s->handle) == BSQLITE_TRAP) {
                                (void)bsqlite_close(new_h);
                                ret = bs_record_trap(db);
                                s->handle = 0;
                                s->step_state = BS_STEP_OTHER;
                                break;
                            }
                            s->handle = 0;
                            s->step_state = BS_STEP_OTHER;
                        }
                    }
                }
                if (ret == SQLITE_OK) {
                    uint64_t old_h = db->handle;
                    int32_t crc = bsqlite_close(old_h);
                    if (BS_UNLIKELY(crc == BSQLITE_TRAP)) {
                        (void)bsqlite_close(new_h);
                        ret = bs_record_trap(db);
                    } else if (crc != BSQLITE_OK) {
                        (void)bsqlite_close(new_h);
                        int rrc = bs_reprepare_idle_stmts_locked(db, 0);
                        ret = (rrc != SQLITE_OK) ? rrc : bs_record_err(db, old_h, crc);
                    } else {
                        db->handle = new_h;
                        db->readonly = ro ? 1 : 0;
                        db->write_epoch++;
                        db->reset_epoch++;
                        db->poisoned = BS_POISON_CLEAN;
                        if (!db->locked) bs_flag_clear(db, BS_FLAG_POISONED);
                        free(db->filename);
                        db->filename = NULL;
                        void *old_deser = db->deser_buf;
                        if (old_deser && (old_deser != pData || !free_on_close)) {
                            sqlite3_free(old_deser);
                        }
                        db->deser_buf = free_on_close ? pData : NULL;
                        if (!db->busy_handler && saved_busy > 0) {
                            int32_t brc = bsqlite_busy_timeout(new_h, saved_busy);
                            if (BS_UNLIKELY(brc == BSQLITE_TRAP)) ret = bs_record_trap(db);
                            db->busy_timeout_ms = (saved_busy > INT_MAX) ? INT_MAX : (int)saved_busy;
                        } else if (!db->busy_handler) {
                            db->busy_timeout_ms = 0;
                        }
                        if (ret == SQLITE_OK && saved_fkey != 0) {
                            static const char fk_on[] = "PRAGMA foreign_keys = ON";
                            int32_t frc = bsqlite_exec(new_h, (const uint8_t *)fk_on, sizeof(fk_on) - 1);
                            if (BS_UNLIKELY(frc == BSQLITE_TRAP)) ret = bs_record_trap(db);
                        }
                        if (ret == SQLITE_OK) {
                            ret = bs_reprepare_idle_stmts_locked(db, 1);
                        }
                        if (ret == SQLITE_OK) bs_clear_err(db);
                        bs_unlock(db);
                        return ret;
                    }
                }
            }
        }
    }
deser_fail:;
    int should_free = free_on_close && pData && pData != db->deser_buf;
    bs_unlock(db);
    if (should_free) {
        sqlite3_free(pData);
    }
    return ret;
}

BS_EXPORT sqlite3_int64 sqlite3_memory_used(void) {
    if (!atomic_load_explicit(&bs_memstatus, memory_order_acquire)) return 0;
    return (sqlite3_int64)atomic_load_explicit(&bs_mem_used, memory_order_relaxed);
}

BS_EXPORT sqlite3_int64 sqlite3_memory_highwater(int resetFlag) {
    if (!atomic_load_explicit(&bs_memstatus, memory_order_acquire)) return 0;
    if (resetFlag) {
        uint64_t cur = atomic_load_explicit(&bs_mem_used, memory_order_relaxed);
        return (sqlite3_int64)atomic_exchange_explicit(&bs_mem_high, cur, memory_order_relaxed);
    }
    return (sqlite3_int64)atomic_load_explicit(&bs_mem_high, memory_order_relaxed);
}

BS_EXPORT int sqlite3_db_release_memory(sqlite3 *db) {
    (void)db;
    return 0;
}

BS_EXPORT int sqlite3_release_memory(int n) {
    (void)n;
    return 0;
}

BS_EXPORT int sqlite3_db_cacheflush(sqlite3 *db) {
    if (!db) return SQLITE_MISUSE;
    bs_lock(db);
    int ret = (db->handle == 0 || db->zombie) ? SQLITE_MISUSE
            : db->trapped ? SQLITE_INTERNAL : SQLITE_OK;
    bs_unlock(db);
    return ret;
}

BS_EXPORT int sqlite3_file_control(sqlite3 *db, const char *zDbName, int op, void *pArg) {
    (void)db; (void)zDbName; (void)op; (void)pArg;
    return SQLITE_NOTFOUND;
}

BS_EXPORT void sqlite3_log(int iErrCode, const char *zFormat, ...) {
    (void)pthread_mutex_lock(&bs_config_mtx);
    void (*fn)(void *, int, const char *) = bs_log_fn;
    void *arg = bs_log_arg;
    (void)pthread_mutex_unlock(&bs_config_mtx);
    if (!fn || !zFormat) return;
    char buf[1024];
    va_list ap;
    va_start(ap, zFormat);
    (void)vsnprintf(buf, sizeof(buf), zFormat, ap);
    va_end(ap);
    fn(arg, iErrCode, buf);
}

/* ---------- Tier 2: Honest Unsupported Stubs ---------- */

BS_EXPORT void *sqlite3_aggregate_context(sqlite3_context *ctx, int nBytes) {
    (void)ctx; (void)nBytes;
    return NULL;
}

BS_EXPORT sqlite3_backup *sqlite3_backup_init(sqlite3 *pDest, const char *zDestName,
                                              sqlite3 *pSource, const char *zSourceName) {
    (void)zDestName; (void)pSource; (void)zSourceName;
    (void)bs_unsupported(pDest, "bsqlite: online backup API is not supported");
    return NULL;
}

BS_EXPORT int sqlite3_backup_step(sqlite3_backup *p, int nPage) {
    (void)p; (void)nPage;
    return SQLITE_ERROR;
}

BS_EXPORT int sqlite3_backup_finish(sqlite3_backup *p) {
    return p ? SQLITE_ERROR : SQLITE_OK;
}

BS_EXPORT int sqlite3_backup_remaining(sqlite3_backup *p) {
    (void)p;
    return 0;
}

BS_EXPORT int sqlite3_backup_pagecount(sqlite3_backup *p) {
    (void)p;
    return 0;
}

BS_EXPORT int sqlite3_blob_open(sqlite3 *db, const char *zDb, const char *zTable,
                                const char *zColumn, sqlite3_int64 iRow, int flags,
                                sqlite3_blob **ppBlob) {
    (void)zDb; (void)zTable; (void)zColumn; (void)iRow; (void)flags;
    if (ppBlob) *ppBlob = NULL;
    return bs_unsupported(db, "bsqlite: incremental blob I/O is not supported");
}

BS_EXPORT int sqlite3_blob_reopen(sqlite3_blob *p, sqlite3_int64 iRow) {
    (void)p; (void)iRow;
    return SQLITE_ERROR;
}

BS_EXPORT int sqlite3_blob_close(sqlite3_blob *p) {
    return p ? SQLITE_ERROR : SQLITE_OK;
}

BS_EXPORT int sqlite3_blob_bytes(sqlite3_blob *p) {
    (void)p;
    return 0;
}

BS_EXPORT int sqlite3_blob_read(sqlite3_blob *p, void *Z, int N, int iOffset) {
    (void)p; (void)Z; (void)N; (void)iOffset;
    return SQLITE_ERROR;
}

BS_EXPORT int sqlite3_blob_write(sqlite3_blob *p, const void *z, int n, int iOffset) {
    (void)p; (void)z; (void)n; (void)iOffset;
    return SQLITE_ERROR;
}

BS_EXPORT sqlite3 *sqlite3_context_db_handle(sqlite3_context *ctx) {
    (void)ctx;
    return NULL;
}

BS_EXPORT int sqlite3_create_collation(sqlite3 *db, const char *zName, int eTextRep, void *pArg,
                                       int (*xCompare)(void *, int, const void *, int, const void *)) {
    (void)zName; (void)eTextRep; (void)pArg; (void)xCompare;
    return bs_unsupported(db, "bsqlite: custom collations are not supported");
}

BS_EXPORT int sqlite3_create_collation_v2(sqlite3 *db, const char *zName, int eTextRep, void *pArg,
                                          int (*xCompare)(void *, int, const void *, int, const void *),
                                          void (*xDestroy)(void *)) {
    (void)zName; (void)eTextRep; (void)pArg; (void)xCompare; (void)xDestroy;
    return bs_unsupported(db, "bsqlite: custom collations are not supported");
}

BS_EXPORT int sqlite3_create_collation16(sqlite3 *db, const void *zName, int eTextRep, void *pArg,
                                         int (*xCompare)(void *, int, const void *, int, const void *)) {
    (void)zName; (void)eTextRep; (void)pArg; (void)xCompare;
    return bs_unsupported(db, "bsqlite: custom collations are not supported");
}

BS_EXPORT int sqlite3_collation_needed(sqlite3 *db, void *pArg,
                                       void (*xColl)(void *, sqlite3 *, int, const char *)) {
    (void)pArg; (void)xColl;
    return bs_unsupported(db, "bsqlite: custom collations are not supported");
}

BS_EXPORT int sqlite3_create_function(sqlite3 *db, const char *zFunctionName, int nArg,
                                      int eTextRep, void *pApp,
                                      void (*xFunc)(sqlite3_context *, int, sqlite3_value **),
                                      void (*xStep)(sqlite3_context *, int, sqlite3_value **),
                                      void (*xFinal)(sqlite3_context *)) {
    (void)zFunctionName; (void)nArg; (void)eTextRep; (void)pApp;
    (void)xFunc; (void)xStep; (void)xFinal;
    return bs_unsupported(db, "bsqlite: user-defined functions are not supported");
}

BS_EXPORT int sqlite3_create_function_v2(sqlite3 *db, const char *zFunctionName, int nArg,
                                         int eTextRep, void *pApp,
                                         void (*xFunc)(sqlite3_context *, int, sqlite3_value **),
                                         void (*xStep)(sqlite3_context *, int, sqlite3_value **),
                                         void (*xFinal)(sqlite3_context *),
                                         void (*xDestroy)(void *)) {
    (void)zFunctionName; (void)nArg; (void)eTextRep;
    (void)xFunc; (void)xStep; (void)xFinal;
    int ret = bs_unsupported(db, "bsqlite: user-defined functions are not supported");
    if (xDestroy) xDestroy(pApp);
    return ret;
}

BS_EXPORT int sqlite3_create_function16(sqlite3 *db, const void *zFunctionName, int nArg,
                                        int eTextRep, void *pApp,
                                        void (*xFunc)(sqlite3_context *, int, sqlite3_value **),
                                        void (*xStep)(sqlite3_context *, int, sqlite3_value **),
                                        void (*xFinal)(sqlite3_context *)) {
    (void)zFunctionName; (void)nArg; (void)eTextRep; (void)pApp;
    (void)xFunc; (void)xStep; (void)xFinal;
    return bs_unsupported(db, "bsqlite: user-defined functions are not supported");
}

BS_EXPORT int sqlite3_create_window_function(sqlite3 *db, const char *zFunctionName, int nArg,
                                             int eTextRep, void *pApp,
                                             void (*xStep)(sqlite3_context *, int, sqlite3_value **),
                                             void (*xFinal)(sqlite3_context *),
                                             void (*xValue)(sqlite3_context *),
                                             void (*xInverse)(sqlite3_context *, int, sqlite3_value **),
                                             void (*xDestroy)(void *)) {
    (void)zFunctionName; (void)nArg; (void)eTextRep;
    (void)xStep; (void)xFinal; (void)xValue; (void)xInverse;
    int ret = bs_unsupported(db, "bsqlite: window functions are not supported");
    if (xDestroy) xDestroy(pApp);
    return ret;
}

BS_EXPORT int sqlite3_enable_load_extension(sqlite3 *db, int onoff) {
    if (!db) return SQLITE_MISUSE;
    if (onoff == 0) {
        bs_lock(db);
        int ret = db->trapped ? SQLITE_INTERNAL : SQLITE_OK;
        if (ret == SQLITE_OK) bs_clear_err(db);
        bs_unlock(db);
        return ret;
    }
    return bs_unsupported(db, "bsqlite: loadable extensions are not supported");
}

BS_EXPORT int sqlite3_load_extension(sqlite3 *db, const char *zFile, const char *zProc,
                                     char **pzErrMsg) {
    (void)zFile; (void)zProc;
    static const char msg[] = "bsqlite: loadable extensions are not supported";
    int ret = bs_unsupported(db, msg);
    if (pzErrMsg) *pzErrMsg = bs_dup_str_sqlite(msg);
    return ret;
}

BS_EXPORT void sqlite3_progress_handler(sqlite3 *db, int nOps, int (*xProgress)(void *), void *pArg) {
    (void)pArg;
    if (nOps > 0 && xProgress) {
        (void)bs_unsupported(db, "bsqlite: progress handler is not supported");
    }
}

BS_EXPORT void sqlite3_result_blob(sqlite3_context *ctx, const void *z, int n, void (*xDel)(void *)) {
    (void)ctx; (void)n;
    bs_call_dtor(z, xDel);
}

BS_EXPORT void sqlite3_result_blob64(sqlite3_context *ctx, const void *z, sqlite3_uint64 n,
                                     void (*xDel)(void *)) {
    (void)ctx; (void)n;
    bs_call_dtor(z, xDel);
}

BS_EXPORT void sqlite3_result_double(sqlite3_context *ctx, double r) {
    (void)ctx; (void)r;
}

BS_EXPORT void sqlite3_result_error(sqlite3_context *ctx, const char *z, int n) {
    (void)ctx; (void)z; (void)n;
}

BS_EXPORT void sqlite3_result_error_code(sqlite3_context *ctx, int errcode) {
    (void)ctx; (void)errcode;
}

BS_EXPORT void sqlite3_result_error_nomem(sqlite3_context *ctx) {
    (void)ctx;
}

BS_EXPORT void sqlite3_result_error_toobig(sqlite3_context *ctx) {
    (void)ctx;
}

BS_EXPORT void sqlite3_result_int(sqlite3_context *ctx, int v) {
    (void)ctx; (void)v;
}

BS_EXPORT void sqlite3_result_int64(sqlite3_context *ctx, sqlite3_int64 v) {
    (void)ctx; (void)v;
}

BS_EXPORT void sqlite3_result_null(sqlite3_context *ctx) {
    (void)ctx;
}

BS_EXPORT void sqlite3_result_pointer(sqlite3_context *ctx, void *p, const char *zPType,
                                      void (*xDel)(void *)) {
    (void)ctx; (void)zPType;
    bs_call_dtor(p, xDel);
}

BS_EXPORT void sqlite3_result_subtype(sqlite3_context *ctx, unsigned int s) {
    (void)ctx; (void)s;
}

BS_EXPORT void sqlite3_result_text(sqlite3_context *ctx, const char *z, int n, void (*xDel)(void *)) {
    (void)ctx; (void)n;
    bs_call_dtor(z, xDel);
}

BS_EXPORT void sqlite3_result_text64(sqlite3_context *ctx, const char *z, sqlite3_uint64 n,
                                     void (*xDel)(void *), unsigned char encoding) {
    (void)ctx; (void)n; (void)encoding;
    bs_call_dtor(z, xDel);
}

BS_EXPORT void sqlite3_result_value(sqlite3_context *ctx, sqlite3_value *v) {
    (void)ctx; (void)v;
}

BS_EXPORT void sqlite3_result_zeroblob(sqlite3_context *ctx, int n) {
    (void)ctx; (void)n;
}

BS_EXPORT int sqlite3_result_zeroblob64(sqlite3_context *ctx, sqlite3_uint64 n) {
    (void)ctx; (void)n;
    return SQLITE_ERROR;
}

BS_EXPORT int sqlite3_set_authorizer(sqlite3 *db,
                                     int (*xAuth)(void *, int, const char *, const char *,
                                                  const char *, const char *),
                                     void *pUserData) {
    (void)pUserData;
    if (!db) return SQLITE_MISUSE;
    if (!xAuth) {
        bs_lock(db);
        int ret = db->trapped ? SQLITE_INTERNAL : SQLITE_OK;
        if (ret == SQLITE_OK) bs_clear_err(db);
        bs_unlock(db);
        return ret;
    }
    return bs_unsupported(db, "bsqlite: authorizer is not supported");
}

BS_EXPORT void *sqlite3_trace(sqlite3 *db, void (*xTrace)(void *, const char *), void *pArg) {
    (void)pArg;
    if (xTrace) (void)bs_unsupported(db, "bsqlite: SQL tracing is not supported");
    return NULL;
}

BS_EXPORT int sqlite3_trace_v2(sqlite3 *db, unsigned uMask,
                               int (*xCallback)(unsigned, void *, void *, void *), void *pCtx) {
    (void)pCtx;
    if (!db) return SQLITE_MISUSE;
    if (uMask == 0u || !xCallback) {
        bs_lock(db);
        int ret = db->trapped ? SQLITE_INTERNAL : SQLITE_OK;
        if (ret == SQLITE_OK) bs_clear_err(db);
        bs_unlock(db);
        return ret;
    }
    return bs_unsupported(db, "bsqlite: SQL tracing is not supported");
}

BS_EXPORT void *sqlite3_user_data(sqlite3_context *ctx) {
    (void)ctx;
    return NULL;
}

BS_EXPORT void *sqlite3_get_auxdata(sqlite3_context *ctx, int N) {
    (void)ctx; (void)N;
    return NULL;
}

BS_EXPORT void sqlite3_set_auxdata(sqlite3_context *ctx, int N, void *pAux, void (*xDel)(void *)) {
    (void)ctx; (void)N;
    bs_call_dtor(pAux, xDel);
}

BS_EXPORT int sqlite3_auto_extension(void (*xEntryPoint)(void)) {
    (void)xEntryPoint;
    return SQLITE_ERROR;
}

BS_EXPORT int sqlite3_cancel_auto_extension(void (*xEntryPoint)(void)) {
    (void)xEntryPoint;
    return 0;
}

BS_EXPORT void sqlite3_reset_auto_extension(void) {
}

BS_EXPORT int sqlite3_bind_pointer(sqlite3_stmt *stmt, int idx, void *p, const char *zPType,
                                   void (*xDel)(void *)) {
    (void)idx; (void)zPType;
    int ret = stmt ? bs_unsupported(stmt->db, "bsqlite: pointer binding is not supported")
                   : SQLITE_MISUSE;
    bs_call_dtor(p, xDel);
    return ret;
}

BS_EXPORT void *sqlite3_commit_hook(sqlite3 *db, int (*xCallback)(void *), void *pArg) {
    (void)pArg;
    if (xCallback) (void)bs_unsupported(db, "bsqlite: commit hook is not supported");
    return NULL;
}

BS_EXPORT void *sqlite3_rollback_hook(sqlite3 *db, void (*xCallback)(void *), void *pArg) {
    (void)pArg;
    if (xCallback) (void)bs_unsupported(db, "bsqlite: rollback hook is not supported");
    return NULL;
}

BS_EXPORT void *sqlite3_update_hook(sqlite3 *db,
                                    void (*xCallback)(void *, int, const char *, const char *,
                                                      sqlite3_int64),
                                    void *pArg) {
    (void)pArg;
    if (xCallback) (void)bs_unsupported(db, "bsqlite: update hook is not supported");
    return NULL;
}

BS_EXPORT void *sqlite3_wal_hook(sqlite3 *db,
                                 int (*xCallback)(void *, sqlite3 *, const char *, int),
                                 void *pArg) {
    (void)pArg;
    if (xCallback) (void)bs_unsupported(db, "bsqlite: wal hook is not supported");
    return NULL;
}

BS_EXPORT int sqlite3_unlock_notify(sqlite3 *pBlocked,
                                    void (*xNotify)(void **apArg, int nArg),
                                    void *pNotifyArg) {
    (void)xNotify; (void)pNotifyArg;
    return bs_unsupported(pBlocked, "bsqlite: unlock notify is not supported");
}

BS_EXPORT int sqlite3_create_module(sqlite3 *db, const char *zName, const sqlite3_module *p,
                                    void *pClientData) {
    (void)zName; (void)p; (void)pClientData;
    return bs_unsupported(db, "bsqlite: virtual tables are not supported");
}

BS_EXPORT int sqlite3_create_module_v2(sqlite3 *db, const char *zName, const sqlite3_module *p,
                                       void *pClientData, void (*xDestroy)(void *)) {
    (void)zName; (void)p;
    int ret = bs_unsupported(db, "bsqlite: virtual tables are not supported");
    if (xDestroy) xDestroy(pClientData);
    return ret;
}

BS_EXPORT int sqlite3_declare_vtab(sqlite3 *db, const char *zSQL) {
    (void)zSQL;
    return bs_unsupported(db, "bsqlite: virtual tables are not supported");
}

BS_EXPORT int sqlite3_overload_function(sqlite3 *db, const char *zFuncName, int nArg) {
    (void)zFuncName; (void)nArg;
    return bs_unsupported(db, "bsqlite: virtual tables are not supported");
}

BS_EXPORT sqlite3_vfs *sqlite3_vfs_find(const char *zVfsName) {
    (void)zVfsName;
    return NULL;
}

BS_EXPORT int sqlite3_vfs_register(sqlite3_vfs *pVfs, int makeDflt) {
    (void)pVfs; (void)makeDflt;
    return SQLITE_ERROR;
}

BS_EXPORT int sqlite3_vfs_unregister(sqlite3_vfs *pVfs) {
    (void)pVfs;
    return SQLITE_ERROR;
}

BS_EXPORT const char *sqlite3_column_database_name(sqlite3_stmt *stmt, int N) {
    (void)stmt; (void)N;
    return NULL;
}

BS_EXPORT const char *sqlite3_column_table_name(sqlite3_stmt *stmt, int N) {
    (void)stmt; (void)N;
    return NULL;
}

BS_EXPORT const char *sqlite3_column_origin_name(sqlite3_stmt *stmt, int N) {
    (void)stmt; (void)N;
    return NULL;
}

BS_EXPORT int sqlite3_table_column_metadata(sqlite3 *db, const char *zDbName,
                                            const char *zTableName, const char *zColumnName,
                                            const char **pzDataType, const char **pzCollSeq,
                                            int *pNotNull, int *pPrimaryKey, int *pAutoinc) {
    (void)zDbName; (void)zTableName; (void)zColumnName;
    if (pzDataType) *pzDataType = NULL;
    if (pzCollSeq) *pzCollSeq = NULL;
    if (pNotNull) *pNotNull = 0;
    if (pPrimaryKey) *pPrimaryKey = 0;
    if (pAutoinc) *pAutoinc = 0;
    return bs_unsupported(db, "bsqlite: table column metadata is not supported");
}

BS_EXPORT int sqlite3_get_table(sqlite3 *db, const char *zSql, char ***pazResult,
                                int *pnRow, int *pnColumn, char **pzErrmsg) {
    (void)zSql;
    static const char msg[] = "bsqlite: sqlite3_get_table is not supported";
    if (pazResult) *pazResult = NULL;
    if (pnRow) *pnRow = 0;
    if (pnColumn) *pnColumn = 0;
    int ret = bs_unsupported(db, msg);
    if (pzErrmsg) *pzErrmsg = bs_dup_str_sqlite(msg);
    return ret;
}

BS_EXPORT void sqlite3_free_table(char **result) {
    (void)result;
}
