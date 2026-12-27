#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ---------------- SQLite3 C ABI constants & loader ---------------- */

enum {
    SQLITE_OK = 0,
    SQLITE_ERROR = 1,
    SQLITE_INTERNAL = 2,
    SQLITE_BUSY = 5,
    SQLITE_TOOBIG = 18,
    SQLITE_CONSTRAINT = 19,
    SQLITE_MISMATCH = 20,
    SQLITE_ROW = 100,
    SQLITE_DONE = 101
};

enum {
    SQLITE_INTEGER = 1,
    SQLITE_FLOAT = 2,
    SQLITE_TEXT = 3,
    SQLITE_BLOB = 4,
    SQLITE_NULL = 5
};

enum {
    SQLITE_OPEN_READONLY = 0x00000001,
    SQLITE_OPEN_READWRITE = 0x00000002,
    SQLITE_OPEN_CREATE = 0x00000004
};

#define SQLITE_STATIC ((void (*)(void *))0)

typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;

typedef struct {
    void *handle;
    const char *(*libversion)(void);
    int (*open_v2)(const char *, sqlite3 **, int, const char *);
    int (*close_v2)(sqlite3 *);
    int (*prepare_v2)(sqlite3 *, const char *, int, sqlite3_stmt **, const char **);
    int (*step)(sqlite3_stmt *);
    int (*reset)(sqlite3_stmt *);
    int (*finalize)(sqlite3_stmt *);
    int (*clear_bindings)(sqlite3_stmt *);
    int (*bind_null)(sqlite3_stmt *, int);
    int (*bind_int64)(sqlite3_stmt *, int, int64_t);
    int (*bind_double)(sqlite3_stmt *, int, double);
    int (*bind_text)(sqlite3_stmt *, int, const char *, int, void (*)(void *));
    int (*bind_blob)(sqlite3_stmt *, int, const void *, int, void (*)(void *));
    int (*column_count)(sqlite3_stmt *);
    int (*column_type)(sqlite3_stmt *, int);
    int64_t (*column_int64)(sqlite3_stmt *, int);
    double (*column_double)(sqlite3_stmt *, int);
    const unsigned char *(*column_text)(sqlite3_stmt *, int);
    const void *(*column_blob)(sqlite3_stmt *, int);
    int (*column_bytes)(sqlite3_stmt *, int);
    int (*errcode)(sqlite3 *);
    int (*extended_errcode)(sqlite3 *);
    const char *(*errmsg)(sqlite3 *);
    int (*changes)(sqlite3 *);
    int (*total_changes)(sqlite3 *);
    int64_t (*last_insert_rowid)(sqlite3 *);
    int (*get_autocommit)(sqlite3 *);
} SqliteApi;

static int load_sym(void *h, const char *name, void *dst, size_t sz, int required,
                    char *err, size_t err_cap) {
    (void)dlerror();
    void *sym = dlsym(h, name);
    const char *e = dlerror();
    if (e || !sym) {
        memset(dst, 0, sz);
        if (required) {
            snprintf(err, err_cap, "missing symbol %s: %s", name, e ? e : "NULL");
            return -1;
        }
        return 0;
    }
    memcpy(dst, &sym, sz);
    return 0;
}

static int load_sqlite_api(const char *path, SqliteApi *api, char *err, size_t err_cap) {
    memset(api, 0, sizeof(*api));
    api->handle = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!api->handle) {
        snprintf(err, err_cap, "dlopen(%s): %s", path, dlerror());
        return -1;
    }
#define REQ(field, name) \
    if (load_sym(api->handle, name, &api->field, sizeof(api->field), 1, err, err_cap) != 0) { \
        dlclose(api->handle); api->handle = NULL; return -1; \
    }
#define OPT(field, name) \
    (void)load_sym(api->handle, name, &api->field, sizeof(api->field), 0, err, err_cap)
    OPT(libversion, "sqlite3_libversion");
    REQ(open_v2, "sqlite3_open_v2");
    REQ(close_v2, "sqlite3_close_v2");
    REQ(prepare_v2, "sqlite3_prepare_v2");
    REQ(step, "sqlite3_step");
    REQ(reset, "sqlite3_reset");
    REQ(finalize, "sqlite3_finalize");
    REQ(clear_bindings, "sqlite3_clear_bindings");
    REQ(bind_null, "sqlite3_bind_null");
    REQ(bind_int64, "sqlite3_bind_int64");
    REQ(bind_double, "sqlite3_bind_double");
    REQ(bind_text, "sqlite3_bind_text");
    REQ(bind_blob, "sqlite3_bind_blob");
    REQ(column_count, "sqlite3_column_count");
    REQ(column_type, "sqlite3_column_type");
    REQ(column_int64, "sqlite3_column_int64");
    REQ(column_double, "sqlite3_column_double");
    REQ(column_text, "sqlite3_column_text");
    REQ(column_blob, "sqlite3_column_blob");
    REQ(column_bytes, "sqlite3_column_bytes");
    REQ(errcode, "sqlite3_errcode");
    REQ(extended_errcode, "sqlite3_extended_errcode");
    REQ(errmsg, "sqlite3_errmsg");
    REQ(changes, "sqlite3_changes");
    REQ(total_changes, "sqlite3_total_changes");
    REQ(last_insert_rowid, "sqlite3_last_insert_rowid");
    REQ(get_autocommit, "sqlite3_get_autocommit");
#undef REQ
#undef OPT
    return 0;
}

/* ---------------- Allocators, dynamic string & RNG ---------------- */

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "diff_fuzz: out of memory\n");
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t nmemb, size_t sz) {
    void *p = calloc(nmemb ? nmemb : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "diff_fuzz: out of memory\n");
        exit(2);
    }
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) {
        fprintf(stderr, "diff_fuzz: out of memory\n");
        exit(2);
    }
    return q;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = (char *)xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void *xmemdup(const void *src, size_t n) {
    void *p = xmalloc(n ? n : 1);
    if (n > 0) memcpy(p, src, n);
    return p;
}

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb) {
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

static void sb_reserve(StrBuf *sb, size_t extra) {
    size_t need = sb->len + extra + 1;
    if (need <= sb->cap) return;
    size_t ncap = sb->cap ? sb->cap * 2 : 128;
    while (ncap < need) ncap *= 2;
    sb->data = (char *)xrealloc(sb->data, ncap);
    sb->cap = ncap;
}

static void sb_putn(StrBuf *sb, const char *s, size_t n) {
    sb_reserve(sb, n);
    if (n > 0) memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_puts(StrBuf *sb, const char *s) {
    sb_putn(sb, s, strlen(s));
}

static void sb_putc(StrBuf *sb, char c) {
    sb_reserve(sb, 1);
    sb->data[sb->len++] = c;
    sb->data[sb->len] = '\0';
}

static void sb_put_i64(StrBuf *sb, int64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%" PRId64, v);
    if (n > 0) sb_putn(sb, tmp, (size_t)n);
}

static char *sb_take(StrBuf *sb) {
    if (!sb->data) return xstrdup("");
    char *out = sb->data;
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
    return out;
}

/* xoshiro256** seeded by SplitMix64 */
typedef struct {
    uint64_t s[4];
} Rng;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t rng_next(Rng *r) {
    uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static uint32_t rng_u32(Rng *r, uint32_t bound) {
    return bound ? (uint32_t)(rng_next(r) % bound) : 0;
}

static int rng_pct(Rng *r, uint32_t pct) {
    return rng_u32(r, 100) < pct;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ---------------- Traces, parameters & results ---------------- */

#define MAX_PARAMS 4
#define MAX_ROWS 4096
#define OVERFLOW_LEN 5120

typedef enum {
    PK_NULL = 0,
    PK_INT = 1,
    PK_REAL = 2,
    PK_TEXT = 3,
    PK_BLOB = 4
} ParamKind;

typedef struct {
    ParamKind kind;
    int64_t iv;
    double dv;
    uint8_t *bytes;
    size_t len;
} Param;

typedef enum {
    ST_NORMAL = 0,
    ST_TLP = 1
} StmtKind;

enum {
    SF_ORDERED = 1u << 0,     /* result order is deterministic (tie-broken ORDER BY) */
    SF_FLOAT_ARITH = 1u << 1, /* allow 1 ULP float diff in ref mode */
    SF_IS_BEGIN = 1u << 2,
    SF_IS_END_TX = 1u << 3,
    SF_IS_SAVEPOINT = 1u << 4,
    SF_IS_REL_SP = 1u << 5,
    SF_REUSE = 1u << 6,       /* reuse previous stmt handle if identical SQL */
    SF_IS_DML = 1u << 7,
    SF_FK_ON = 1u << 8
};

typedef struct {
    StmtKind kind;
    uint32_t flags;
    char *sql;
    char *tlp_sql; /* used only when kind == ST_TLP */
    uint8_t nparams;
    Param params[MAX_PARAMS];
} Stmt;

typedef struct {
    Stmt *items;
    size_t len;
    size_t cap;
    uint64_t seed;
    uint64_t features;
    int file_backed;
    int wal_mode;
} Trace;

static void param_free(Param *p) {
    free(p->bytes);
    p->bytes = NULL;
    p->len = 0;
}

static Param param_clone(const Param *p) {
    Param c = *p;
    if ((p->kind == PK_TEXT || p->kind == PK_BLOB) && p->bytes) {
        c.bytes = (uint8_t *)xmemdup(p->bytes, p->len);
    } else {
        c.bytes = NULL;
    }
    return c;
}

static void stmt_free(Stmt *st) {
    free(st->sql);
    free(st->tlp_sql);
    for (uint8_t i = 0; i < st->nparams; i++) param_free(&st->params[i]);
    memset(st, 0, sizeof(*st));
}

static Stmt stmt_clone(const Stmt *st) {
    Stmt c;
    memset(&c, 0, sizeof(c));
    c.kind = st->kind;
    c.flags = st->flags;
    c.sql = st->sql ? xstrdup(st->sql) : NULL;
    c.tlp_sql = st->tlp_sql ? xstrdup(st->tlp_sql) : NULL;
    c.nparams = st->nparams;
    for (uint8_t i = 0; i < st->nparams; i++) c.params[i] = param_clone(&st->params[i]);
    return c;
}

static void trace_init(Trace *tr, uint64_t seed, uint64_t features, int file_backed, int wal_mode) {
    memset(tr, 0, sizeof(*tr));
    tr->seed = seed;
    tr->features = features;
    tr->file_backed = file_backed;
    tr->wal_mode = wal_mode;
}

static void trace_free(Trace *tr) {
    for (size_t i = 0; i < tr->len; i++) stmt_free(&tr->items[i]);
    free(tr->items);
    memset(tr, 0, sizeof(*tr));
}

static void trace_push(Trace *tr, Stmt st) {
    if (tr->len == tr->cap) {
        size_t ncap = tr->cap ? tr->cap * 2 : 64;
        tr->items = (Stmt *)xrealloc(tr->items, ncap * sizeof(Stmt));
        tr->cap = ncap;
    }
    tr->items[tr->len++] = st;
}

static void trace_push_sql(Trace *tr, const char *sql, uint32_t flags) {
    Stmt st;
    memset(&st, 0, sizeof(st));
    st.kind = ST_NORMAL;
    st.flags = flags;
    st.sql = xstrdup(sql);
    trace_push(tr, st);
}

/* Result cells & rows */
typedef struct {
    uint8_t type; /* SQLITE_INTEGER..SQLITE_NULL */
    int64_t iv;
    uint64_t dbits; /* normalized IEEE-754 bits (all NaNs -> canonical) */
    uint8_t *bytes;
    uint32_t len;
} Cell;

typedef struct {
    Cell *cells;
    uint32_t ncols;
} Row;

typedef struct {
    int ok;
    int trapped;
    int primary_rc;
    int ext_rc;
    int changes;
    int total_changes;
    int64_t last_rowid;
    int autocommit;
    int truncated;
    uint32_t ncols;
    Row *rows;
    size_t nrows;
    size_t rcap;
    char errmsg[256];
} ExecRes;

static uint64_t dbl_to_bits(double d) {
    if (isnan(d)) return 0x7ff8000000000000ULL;
    uint64_t b = 0;
    memcpy(&b, &d, sizeof(b));
    return b;
}

static uint64_t dbl_bits_ordered(uint64_t b) {
    const uint64_t sign = 0x8000000000000000ULL;
    return (b & sign) ? ~b : (b | sign);
}

static uint64_t ulp_diff(uint64_t ab, uint64_t bb) {
    const uint64_t mag = 0x7fffffffffffffffULL;
    const uint64_t inf = 0x7ff0000000000000ULL;
    /* Canonicalize -0.0 to +0.0 so -0.0 == +0.0 and ulp_diff(-0.0, +DBL_TRUE_MIN) == 1 */
    if ((ab & mag) == 0) ab = 0;
    if ((bb & mag) == 0) bb = 0;
    if (ab == bb) return 0;
    /* Non-finite values (Inf/NaN) are never within 1 ULP of a distinct bit pattern */
    if ((ab & mag) >= inf || (bb & mag) >= inf) return UINT64_MAX;
    uint64_t ao = dbl_bits_ordered(ab);
    uint64_t bo = dbl_bits_ordered(bb);
    return (ao >= bo) ? (ao - bo) : (bo - ao);
}

static void res_init(ExecRes *r) {
    memset(r, 0, sizeof(*r));
}

static void res_free(ExecRes *r) {
    for (size_t i = 0; i < r->nrows; i++) {
        for (uint32_t c = 0; c < r->rows[i].ncols; c++) free(r->rows[i].cells[c].bytes);
        free(r->rows[i].cells);
    }
    free(r->rows);
    memset(r, 0, sizeof(*r));
}

static void res_add_row(ExecRes *r, Row row) {
    if (r->nrows == r->rcap) {
        size_t ncap = r->rcap ? r->rcap * 2 : 16;
        r->rows = (Row *)xrealloc(r->rows, ncap * sizeof(Row));
        r->rcap = ncap;
    }
    r->rows[r->nrows++] = row;
}

static int cell_cmp_canon(const Cell *a, const Cell *b) {
    if (a->type != b->type) return (a->type < b->type) ? -1 : 1;
    switch (a->type) {
        case SQLITE_NULL: return 0;
        case SQLITE_INTEGER:
            return (a->iv < b->iv) ? -1 : (a->iv > b->iv ? 1 : 0);
        case SQLITE_FLOAT: {
            if (a->dbits == b->dbits) return 0;
            /* Sort by actual numeric value so 1-ULP neighbors sort adjacent */
            double da = 0.0, db = 0.0;
            memcpy(&da, &a->dbits, sizeof(da));
            memcpy(&db, &b->dbits, sizeof(db));
            int na = isnan(da), nb = isnan(db);
            if (na != nb) return na ? 1 : -1;
            if (na) return 0;
            if (da < db) return -1;
            if (da > db) return 1;
            return (a->dbits < b->dbits) ? -1 : 1;
        }
        case SQLITE_TEXT:
        case SQLITE_BLOB: {
            uint32_t m = (a->len < b->len) ? a->len : b->len;
            int c = m ? memcmp(a->bytes, b->bytes, m) : 0;
            if (c != 0) return c;
            return (a->len < b->len) ? -1 : (a->len > b->len ? 1 : 0);
        }
        default: return 0;
    }
}

static int row_cmp_qsort(const void *pa, const void *pb) {
    const Row *a = (const Row *)pa;
    const Row *b = (const Row *)pb;
    uint32_t m = (a->ncols < b->ncols) ? a->ncols : b->ncols;
    for (uint32_t i = 0; i < m; i++) {
        int c = cell_cmp_canon(&a->cells[i], &b->cells[i]);
        if (c != 0) return c;
    }
    return (a->ncols < b->ncols) ? -1 : (a->ncols > b->ncols ? 1 : 0);
}

static void res_sort(ExecRes *r) {
    if (r->nrows > 1) qsort(r->rows, r->nrows, sizeof(Row), row_cmp_qsort);
}

static int cell_equal(const Cell *a, const Cell *b, int float_1ulp) {
    if (a->type != b->type) return 0;
    switch (a->type) {
        case SQLITE_NULL: return 1;
        case SQLITE_INTEGER: return a->iv == b->iv;
        case SQLITE_FLOAT:
            if (a->dbits == b->dbits) return 1;
            if (float_1ulp && ulp_diff(a->dbits, b->dbits) <= 1) return 1;
            return 0;
        case SQLITE_TEXT:
        case SQLITE_BLOB:
            if (a->len != b->len) return 0;
            return a->len == 0 || memcmp(a->bytes, b->bytes, a->len) == 0;
        default: return 0;
    }
}

static void fmt_cell(const Cell *c, StrBuf *sb) {
    static const char HEX[] = "0123456789abcdef";
    switch (c->type) {
        case SQLITE_NULL: sb_puts(sb, "NULL"); break;
        case SQLITE_INTEGER:
            sb_puts(sb, "INT(");
            sb_put_i64(sb, c->iv);
            sb_putc(sb, ')');
            break;
        case SQLITE_FLOAT: {
            double d = 0.0;
            memcpy(&d, &c->dbits, sizeof(d));
            char tmp[80];
            snprintf(tmp, sizeof(tmp), "REAL(%.17g/0x%016" PRIx64 ")", d, c->dbits);
            sb_puts(sb, tmp);
            break;
        }
        case SQLITE_TEXT:
        case SQLITE_BLOB: {
            sb_puts(sb, c->type == SQLITE_TEXT ? "TEXT(" : "BLOB(");
            char lenbuf[32];
            snprintf(lenbuf, sizeof(lenbuf), "%u:", c->len);
            sb_puts(sb, lenbuf);
            uint32_t show = c->len < 48 ? c->len : 48;
            if (c->type == SQLITE_TEXT) {
                for (uint32_t i = 0; i < show; i++) {
                    unsigned char ch = c->bytes[i];
                    if (ch >= 0x20 && ch < 0x7f && ch != '\\') sb_putc(sb, (char)ch);
                    else {
                        char esc[5];
                        snprintf(esc, sizeof(esc), "\\x%02x", ch);
                        sb_putn(sb, esc, 4);
                    }
                }
            } else {
                for (uint32_t i = 0; i < show; i++) {
                    sb_putc(sb, HEX[c->bytes[i] >> 4]);
                    sb_putc(sb, HEX[c->bytes[i] & 0xf]);
                }
            }
            if (c->len > show) sb_puts(sb, "...");
            sb_putc(sb, ')');
            break;
        }
        default: sb_puts(sb, "UNK"); break;
    }
}

static void fmt_param(const Param *p, StrBuf *sb) {
    Cell c;
    memset(&c, 0, sizeof(c));
    switch (p->kind) {
        case PK_NULL: c.type = SQLITE_NULL; break;
        case PK_INT: c.type = SQLITE_INTEGER; c.iv = p->iv; break;
        case PK_REAL: c.type = SQLITE_FLOAT; c.dbits = dbl_to_bits(p->dv); break;
        case PK_TEXT: c.type = SQLITE_TEXT; c.bytes = p->bytes; c.len = (uint32_t)p->len; break;
        case PK_BLOB: c.type = SQLITE_BLOB; c.bytes = p->bytes; c.len = (uint32_t)p->len; break;
    }
    fmt_cell(&c, sb);
}

static int ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int is_unsupported_res(const ExecRes *r) {
    if (r->ok || r->primary_rc != SQLITE_ERROR) return 0;
    return strstr(r->errmsg, "unsupported SQLite feature") != NULL ||
           strstr(r->errmsg, "bsqlite: unsupported") != NULL;
}

static int is_int_overflow_msg(const char *msg) {
    return ci_contains(msg, "integer overflow");
}

/* ---------------- Connection execution ---------------- */

typedef struct {
    const SqliteApi *api;
    sqlite3 *db;
    sqlite3_stmt *cached;
    char *cached_sql;
} Conn;

static void conn_close(Conn *c) {
    if (c->cached) {
        c->api->finalize(c->cached);
        c->cached = NULL;
    }
    free(c->cached_sql);
    c->cached_sql = NULL;
    if (c->db) {
        c->api->close_v2(c->db);
        c->db = NULL;
    }
}

static void conn_drop_cache(Conn *c) {
    if (c->cached) {
        c->api->finalize(c->cached);
        c->cached = NULL;
    }
    free(c->cached_sql);
    c->cached_sql = NULL;
}

static int conn_open(Conn *c, const SqliteApi *api, const char *path, int flags) {
    memset(c, 0, sizeof(*c));
    c->api = api;
    int rc = api->open_v2(path, &c->db, flags, NULL);
    if (rc != SQLITE_OK) {
        if (c->db) {
            api->close_v2(c->db);
            c->db = NULL;
        }
        return rc;
    }
    return SQLITE_OK;
}

static void copy_errmsg(char dst[256], const char *src) {
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= 255) n = 255;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static void record_api_err(Conn *c, int fallback_rc, ExecRes *out) {
    const SqliteApi *a = c->api;
    out->ok = 0;
    out->primary_rc = a->errcode(c->db);
    out->ext_rc = a->extended_errcode(c->db);
    int pcode = out->primary_rc & 0xff;
    if (pcode == SQLITE_OK || pcode == SQLITE_ROW || pcode == SQLITE_DONE) {
        out->primary_rc = fallback_rc & 0xff;
        out->ext_rc = fallback_rc;
    } else if ((out->ext_rc & 0xff) == SQLITE_OK || (out->ext_rc & 0xff) == SQLITE_ROW || (out->ext_rc & 0xff) == SQLITE_DONE) {
        out->ext_rc = fallback_rc;
    }
    out->trapped = ((fallback_rc & 0xff) == SQLITE_INTERNAL ||
                    (out->primary_rc & 0xff) == SQLITE_INTERNAL ||
                    (out->ext_rc & 0xff) == SQLITE_INTERNAL);
    copy_errmsg(out->errmsg, a->errmsg(c->db));
}

static void conn_exec(Conn *c, const char *sql, const Param *params, uint8_t nparams,
                      int keep_cache, ExecRes *out) {
    res_init(out);
    const SqliteApi *a = c->api;
    sqlite3_stmt *st = NULL;
    int reused = 0;

    if (keep_cache && c->cached && c->cached_sql && strcmp(c->cached_sql, sql) == 0) {
        st = c->cached;
        reused = 1;
        int rrc = a->reset(st);
        if (rrc == SQLITE_OK) rrc = a->clear_bindings(st);
        if (rrc != SQLITE_OK) {
            record_api_err(c, rrc, out);
            conn_drop_cache(c);
            goto snap_meta;
        }
    } else {
        conn_drop_cache(c);
        int prc = a->prepare_v2(c->db, sql, (int)strlen(sql), &st, NULL);
        if (prc != SQLITE_OK || !st) {
            record_api_err(c, prc, out);
            if (st) (void)a->finalize(st);
            goto snap_meta;
        }
    }

    for (uint8_t i = 0; i < nparams; i++) {
        int idx = (int)i + 1;
        int brc = SQLITE_OK;
        const Param *p = &params[i];
        switch (p->kind) {
            case PK_NULL: brc = a->bind_null(st, idx); break;
            case PK_INT: brc = a->bind_int64(st, idx, p->iv); break;
            case PK_REAL: brc = a->bind_double(st, idx, p->dv); break;
            case PK_TEXT:
                brc = a->bind_text(st, idx, p->bytes ? (const char *)p->bytes : "",
                                   (int)p->len, SQLITE_STATIC);
                break;
            case PK_BLOB:
                brc = a->bind_blob(st, idx, p->bytes ? (const void *)p->bytes : (const void *)"",
                                   (int)p->len, SQLITE_STATIC);
                break;
        }
        if (brc != SQLITE_OK) {
            record_api_err(c, brc, out);
            if (!reused) (void)a->finalize(st);
            else conn_drop_cache(c);
            goto snap_meta;
        }
    }

    out->ncols = (uint32_t)a->column_count(st);
    int src = SQLITE_DONE;
    for (;;) {
        src = a->step(st);
        if (src == SQLITE_ROW) {
            if (out->nrows >= MAX_ROWS) {
                out->truncated = 1;
                src = SQLITE_DONE;
                break;
            }
            uint32_t nc = out->ncols;
            Row row;
            row.ncols = nc;
            row.cells = nc ? (Cell *)xcalloc(nc, sizeof(Cell)) : NULL;
            for (uint32_t col = 0; col < nc; col++) {
                int ty = a->column_type(st, (int)col);
                int col_bad = 0;
                row.cells[col].type = (uint8_t)ty;
                switch (ty) {
                    case SQLITE_NULL: break;
                    case SQLITE_INTEGER:
                        row.cells[col].iv = a->column_int64(st, (int)col);
                        break;
                    case SQLITE_FLOAT:
                        row.cells[col].dbits = dbl_to_bits(a->column_double(st, (int)col));
                        break;
                    case SQLITE_TEXT: {
                        const unsigned char *p = a->column_text(st, (int)col);
                        int n = a->column_bytes(st, (int)col);
                        if (n < 0 || (n > 0 && !p)) {
                            col_bad = 1;
                        } else if (n > 0) {
                            row.cells[col].bytes = (uint8_t *)xmemdup(p, (size_t)n);
                            row.cells[col].len = (uint32_t)n;
                        }
                        break;
                    }
                    case SQLITE_BLOB: {
                        const void *p = a->column_blob(st, (int)col);
                        int n = a->column_bytes(st, (int)col);
                        if (n < 0 || (n > 0 && !p)) {
                            col_bad = 1;
                        } else if (n > 0) {
                            row.cells[col].bytes = (uint8_t *)xmemdup(p, (size_t)n);
                            row.cells[col].len = (uint32_t)n;
                        }
                        break;
                    }
                    default: break;
                }
                int crc = a->errcode(c->db);
                if (col_bad || (crc != SQLITE_OK && crc != SQLITE_ROW && crc != SQLITE_DONE)) {
                    int fb = (crc != SQLITE_OK && crc != SQLITE_ROW && crc != SQLITE_DONE) ? crc : SQLITE_ERROR;
                    record_api_err(c, fb, out);
                    for (uint32_t k = 0; k <= col; k++) free(row.cells[k].bytes);
                    free(row.cells);
                    if (!reused) (void)a->finalize(st);
                    else conn_drop_cache(c);
                    goto snap_meta;
                }
            }
            res_add_row(out, row);
        } else {
            break;
        }
    }

    if (src == SQLITE_DONE) {
        int frc = SQLITE_OK;
        if (keep_cache && !out->truncated) {
            frc = a->reset(st);
            if (frc == SQLITE_OK) {
                if (!reused) {
                    c->cached = st;
                    c->cached_sql = xstrdup(sql);
                }
            } else {
                (void)a->finalize(st);
                if (reused) {
                    c->cached = NULL;
                    free(c->cached_sql);
                    c->cached_sql = NULL;
                }
            }
        } else {
            frc = a->finalize(st);
            if (reused) {
                c->cached = NULL;
                free(c->cached_sql);
                c->cached_sql = NULL;
            }
        }
        if (frc == SQLITE_OK) {
            out->ok = 1;
            out->primary_rc = SQLITE_OK;
            out->ext_rc = SQLITE_OK;
        } else {
            record_api_err(c, frc, out);
        }
    } else {
        record_api_err(c, src, out);
        if (!reused) (void)a->finalize(st);
        else conn_drop_cache(c);
    }

snap_meta:
    out->changes = a->changes(c->db);
    out->total_changes = a->total_changes(c->db);
    out->last_rowid = a->last_insert_rowid(c->db);
    out->autocommit = a->get_autocommit(c->db);
}

/* ---------------- Oracles & mismatch signatures ---------------- */

typedef enum {
    OK_FAST = 0,
    OK_REF = 1,
    OK_TLP = 2
} OracleKind;

typedef enum {
    M_NONE = 0,
    M_OPEN,
    M_PRAGMA_FAST,
    M_TRAP,
    M_OK_ERR,
    M_ERRCODE,
    M_AUTOCOMMIT,
    M_CHANGES,
    M_TOTAL_CHANGES,
    M_LAST_ROWID,
    M_COL_COUNT,
    M_ROW_COUNT,
    M_TRUNCATED,
    M_ROW_DATA,
    M_ROW_ORDER,
    M_DUMP_TABLES,
    M_DUMP_DATA,
    M_INTEGRITY,
    M_FK_CHECK,
    M_TLP_ERR
} MismatchClass;

static const char *oracle_name(OracleKind k) {
    switch (k) {
        case OK_FAST: return "fast";
        case OK_REF: return "ref";
        case OK_TLP: return "tlp";
        default: return "unk";
    }
}

static const char *mismatch_name(MismatchClass m) {
    switch (m) {
        case M_NONE: return "NONE";
        case M_OPEN: return "OPEN";
        case M_PRAGMA_FAST: return "PRAGMA_FAST";
        case M_TRAP: return "TRAP";
        case M_OK_ERR: return "OK_ERR";
        case M_ERRCODE: return "ERRCODE";
        case M_AUTOCOMMIT: return "AUTOCOMMIT";
        case M_CHANGES: return "CHANGES";
        case M_TOTAL_CHANGES: return "TOTAL_CHANGES";
        case M_LAST_ROWID: return "LAST_ROWID";
        case M_COL_COUNT: return "COL_COUNT";
        case M_ROW_COUNT: return "ROW_COUNT";
        case M_TRUNCATED: return "TRUNCATED";
        case M_ROW_DATA: return "ROW_DATA";
        case M_ROW_ORDER: return "ROW_ORDER";
        case M_DUMP_TABLES: return "DUMP_TABLES";
        case M_DUMP_DATA: return "DUMP_DATA";
        case M_INTEGRITY: return "INTEGRITY";
        case M_FK_CHECK: return "FK_CHECK";
        case M_TLP_ERR: return "TLP_ERR";
        default: return "UNK";
    }
}

typedef struct {
    OracleKind oracle;
    MismatchClass cls;
    size_t step_idx;
    char detail[512];
} Failure;

typedef struct {
    uint64_t seeds;
    uint64_t stmts;
    uint64_t fast_checks;
    uint64_t ref_checks;
    uint64_t tlp_checks;
    uint64_t integrity_checks;
    uint64_t skips;
    uint64_t failures;
} Stats;

static int g_selftest_mutate = 0;

static void cleanup_temp_dir(const char *dir) {
    if (!dir || !*dir) return;
    DIR *dp = opendir(dir);
    if (dp) {
        struct dirent *ent;
        char path[PATH_MAX + 512];
        while ((ent = readdir(dp)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            int n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
            if (n >= 0 && (size_t)n < sizeof(path)) (void)unlink(path);
        }
        closedir(dp);
    }
    (void)rmdir(dir);
}

static int make_temp_dir(char out[PATH_MAX]) {
    const char *base = getenv("TMPDIR");
    if (!base || !*base || strlen(base) + 32 >= PATH_MAX) base = "/tmp";
    size_t blen = strlen(base);
    while (blen > 1 && base[blen - 1] == '/') blen--;
    if (blen == 1 && base[0] == '/') blen = 0;
    if (blen + 20 >= PATH_MAX) return -1;
    if (blen > 0) memcpy(out, base, blen);
    memcpy(out + blen, "/bsqlite-df.XXXXXX", 19);
    return mkdtemp(out) != NULL ? 0 : -1;
}

static int check_fast_pragma(Conn *c, int want, Failure *fail) {
    ExecRes p;
    conn_exec(c, want ? "PRAGMA bsqlite_fast_paths = 1" : "PRAGMA bsqlite_fast_paths = 0", NULL, 0, 0, &p);
    if (p.trapped) {
        fail->cls = M_TRAP;
        snprintf(fail->detail, sizeof(fail->detail), "PRAGMA bsqlite_fast_paths=%d trap: %.120s", want, p.errmsg);
        res_free(&p);
        return -1;
    }
    int ok = p.ok && p.nrows == 1 && p.ncols == 1 &&
             p.rows[0].cells[0].type == SQLITE_INTEGER && p.rows[0].cells[0].iv == want;
    if (!ok) {
        fail->cls = M_PRAGMA_FAST;
        snprintf(fail->detail, sizeof(fail->detail), "PRAGMA bsqlite_fast_paths=%d failed ok=%d (%.120s)",
                 want, p.ok, p.errmsg);
        res_free(&p);
        return -1;
    }
    res_free(&p);
    return 0;
}

static int compare_rows(ExecRes *a, ExecRes *b, int require_order, int float_1ulp,
                        MismatchClass *out_cls, char *detail, size_t dcap) {
    if (a->truncated != b->truncated) {
        *out_cls = M_TRUNCATED;
        snprintf(detail, dcap, "truncated a=%d b=%d", a->truncated, b->truncated);
        return -1;
    }
    if (a->ncols != b->ncols) {
        *out_cls = M_COL_COUNT;
        snprintf(detail, dcap, "ncols a=%u b=%u", a->ncols, b->ncols);
        return -1;
    }
    if (a->nrows != b->nrows) {
        *out_cls = M_ROW_COUNT;
        snprintf(detail, dcap, "nrows a=%zu b=%zu", a->nrows, b->nrows);
        return -1;
    }
    if (require_order) {
        for (size_t r = 0; r < a->nrows; r++) {
            for (uint32_t c = 0; c < a->ncols; c++) {
                if (!cell_equal(&a->rows[r].cells[c], &b->rows[r].cells[c], float_1ulp)) {
                    /* Distinguish pure ordering diff from actual data diff */
                    StrBuf sa, sb;
                    sb_init(&sa); sb_init(&sb);
                    fmt_cell(&a->rows[r].cells[c], &sa);
                    fmt_cell(&b->rows[r].cells[c], &sb);
                    snprintf(detail, dcap, "row %zu col %u: a=%s b=%s",
                             r, c, sa.data ? sa.data : "", sb.data ? sb.data : "");
                    sb_free(&sa); sb_free(&sb);
                    res_sort(a);
                    res_sort(b);
                    int multiset_eq = 1;
                    for (size_t r2 = 0; r2 < a->nrows && multiset_eq; r2++) {
                        for (uint32_t c2 = 0; c2 < a->ncols; c2++) {
                            if (!cell_equal(&a->rows[r2].cells[c2], &b->rows[r2].cells[c2], float_1ulp)) {
                                multiset_eq = 0;
                                break;
                            }
                        }
                    }
                    *out_cls = multiset_eq ? M_ROW_ORDER : M_ROW_DATA;
                    return -1;
                }
            }
        }
        return 0;
    }
    res_sort(a);
    res_sort(b);
    for (size_t r = 0; r < a->nrows; r++) {
        for (uint32_t c = 0; c < a->ncols; c++) {
            if (!cell_equal(&a->rows[r].cells[c], &b->rows[r].cells[c], float_1ulp)) {
                StrBuf sa, sb;
                sb_init(&sa); sb_init(&sb);
                fmt_cell(&a->rows[r].cells[c], &sa);
                fmt_cell(&b->rows[r].cells[c], &sb);
                *out_cls = M_ROW_DATA;
                snprintf(detail, dcap, "sorted row %zu col %u: a=%s b=%s",
                         r, c, sa.data ? sa.data : "", sb.data ? sb.data : "");
                sb_free(&sa); sb_free(&sb);
                return -1;
            }
        }
    }
    return 0;
}

static int compare_dumps(Conn *ca, Conn *cb, Failure *fail) {
    const char *list_sql =
        "SELECT name FROM sqlite_master WHERE type='table' AND substr(name, 1, 7) != 'sqlite_' ORDER BY name";
    ExecRes la, lb;
    conn_drop_cache(ca);
    conn_drop_cache(cb);
    conn_exec(ca, list_sql, NULL, 0, 0, &la);
    conn_exec(cb, list_sql, NULL, 0, 0, &lb);
    if (la.trapped || lb.trapped) {
        fail->cls = M_TRAP;
        snprintf(fail->detail, sizeof(fail->detail), "trap during dump list");
        res_free(&la); res_free(&lb);
        return -1;
    }
    MismatchClass mc = M_NONE;
    char det[256];
    if (!la.ok || !lb.ok) {
        fail->cls = M_DUMP_TABLES;
        snprintf(fail->detail, sizeof(fail->detail), "table list error ok=(%d,%d) a=(%.96s) b=(%.96s)",
                 la.ok, lb.ok, la.errmsg, lb.errmsg);
        res_free(&la); res_free(&lb);
        return -1;
    }
    if (compare_rows(&la, &lb, 1, 0, &mc, det, sizeof(det)) != 0) {
        fail->cls = M_DUMP_TABLES;
        snprintf(fail->detail, sizeof(fail->detail), "table list mismatch: %.200s", det);
        res_free(&la); res_free(&lb);
        return -1;
    }
    for (size_t i = 0; i < la.nrows; i++) {
        Cell *nc = &la.rows[i].cells[0];
        if (nc->type != SQLITE_TEXT || !nc->bytes || nc->len == 0) continue;
        StrBuf q;
        sb_init(&q);
        sb_puts(&q, "SELECT * FROM \"");
        for (uint32_t k = 0; k < nc->len; k++) {
            if (nc->bytes[k] == '"') sb_puts(&q, "\"\"");
            else sb_putc(&q, (char)nc->bytes[k]);
        }
        sb_putc(&q, '"');
        ExecRes da, db;
        conn_exec(ca, q.data, NULL, 0, 0, &da);
        conn_exec(cb, q.data, NULL, 0, 0, &db);
        sb_free(&q);
        if (da.trapped || db.trapped) {
            fail->cls = M_TRAP;
            snprintf(fail->detail, sizeof(fail->detail), "trap during table dump");
            res_free(&da); res_free(&db); res_free(&la); res_free(&lb);
            return -1;
        }
        if (!da.ok || !db.ok) {
            fail->cls = M_DUMP_DATA;
            snprintf(fail->detail, sizeof(fail->detail), "dump table #%zu error ok=(%d,%d) a=(%.96s) b=(%.96s)",
                     i, da.ok, db.ok, da.errmsg, db.errmsg);
            res_free(&da); res_free(&db); res_free(&la); res_free(&lb);
            return -1;
        }
        if (compare_rows(&da, &db, 0, 0, &mc, det, sizeof(det)) != 0) {
            fail->cls = M_DUMP_DATA;
            snprintf(fail->detail, sizeof(fail->detail), "dump table #%zu mismatch: %.200s", i, det);
            res_free(&da); res_free(&db); res_free(&la); res_free(&lb);
            return -1;
        }
        res_free(&da);
        res_free(&db);
    }
    res_free(&la);
    res_free(&lb);
    return 0;
}

static int run_fast_oracle(const SqliteApi *bs, const Trace *tr, Stats *stats, Failure *fail) {
    memset(fail, 0, sizeof(*fail));
    fail->oracle = OK_FAST;
    fail->cls = M_NONE;

    char dir[PATH_MAX] = {0};
    char pa[PATH_MAX + 32], pb[PATH_MAX + 32];
    int use_file = tr->file_backed || tr->wal_mode;
    if (use_file) {
        if (make_temp_dir(dir) != 0) {
            fail->cls = M_OPEN;
            snprintf(fail->detail, sizeof(fail->detail), "mkdtemp failed: %.120s", strerror(errno));
            return -1;
        }
        snprintf(pa, sizeof(pa), "%s/on.db", dir);
        snprintf(pb, sizeof(pb), "%s/off.db", dir);
    } else {
        snprintf(pa, sizeof(pa), ":memory:");
        snprintf(pb, sizeof(pb), ":memory:");
    }

    Conn ca, cb;
    memset(&ca, 0, sizeof(ca));
    memset(&cb, 0, sizeof(cb));
    int oflags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    int rca = conn_open(&ca, bs, pa, oflags);
    int rcb = conn_open(&cb, bs, pb, oflags);
    if (rca != SQLITE_OK || rcb != SQLITE_OK) {
        fail->cls = M_OPEN;
        snprintf(fail->detail, sizeof(fail->detail), "open failed on=%d off=%d", rca, rcb);
        goto fail_out;
    }

    if (check_fast_pragma(&ca, 1, fail) != 0 || check_fast_pragma(&cb, 0, fail) != 0) {
        goto fail_out;
    }

    for (size_t i = 0; i < tr->len; i++) {
        const Stmt *st = &tr->items[i];
        if (st->kind == ST_TLP) continue;
        int keep = (st->flags & SF_REUSE) ? 1 : 0;
        ExecRes ra, rb;
        conn_exec(&ca, st->sql, st->params, st->nparams, keep, &ra);
        conn_exec(&cb, st->sql, st->params, st->nparams, keep, &rb);
        if (stats) {
            stats->stmts++;
            stats->fast_checks++;
        }

        if (g_selftest_mutate && ra.ok && ra.nrows == 1 && ra.ncols == 1 &&
            ra.rows[0].cells[0].type == SQLITE_INTEGER && ra.rows[0].cells[0].iv == 1 &&
            strstr(st->sql, "/*mut*/") != NULL) {
            ra.rows[0].cells[0].iv += 1;
        }

        fail->step_idx = i;
        if (ra.trapped || rb.trapped) {
            fail->cls = M_TRAP;
            snprintf(fail->detail, sizeof(fail->detail), "trap on=%d(%.96s) off=%d(%.96s)",
                     ra.trapped, ra.errmsg, rb.trapped, rb.errmsg);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (ra.ok != rb.ok) {
            fail->cls = M_OK_ERR;
            snprintf(fail->detail, sizeof(fail->detail), "on_ok=%d(%d:%.96s) off_ok=%d(%d:%.96s)",
                     ra.ok, ra.primary_rc, ra.errmsg, rb.ok, rb.primary_rc, rb.errmsg);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (!ra.ok && (ra.primary_rc != rb.primary_rc || ra.ext_rc != rb.ext_rc)) {
            fail->cls = M_ERRCODE;
            snprintf(fail->detail, sizeof(fail->detail), "on=(%d/%d:%.96s) off=(%d/%d:%.96s)",
                     ra.primary_rc, ra.ext_rc, ra.errmsg, rb.primary_rc, rb.ext_rc, rb.errmsg);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (ra.autocommit != rb.autocommit) {
            fail->cls = M_AUTOCOMMIT;
            snprintf(fail->detail, sizeof(fail->detail), "on=%d off=%d", ra.autocommit, rb.autocommit);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (ra.changes != rb.changes) {
            fail->cls = M_CHANGES;
            snprintf(fail->detail, sizeof(fail->detail), "on=%d off=%d", ra.changes, rb.changes);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (ra.total_changes != rb.total_changes) {
            fail->cls = M_TOTAL_CHANGES;
            snprintf(fail->detail, sizeof(fail->detail), "on=%d off=%d", ra.total_changes, rb.total_changes);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (ra.last_rowid != rb.last_rowid) {
            fail->cls = M_LAST_ROWID;
            snprintf(fail->detail, sizeof(fail->detail), "on=%" PRId64 " off=%" PRId64,
                     ra.last_rowid, rb.last_rowid);
            res_free(&ra); res_free(&rb);
            goto fail_out;
        }
        if (ra.ok) {
            MismatchClass mc = M_NONE;
            /* Compare strictly bit-for-bit on rows (0 ULP); tag ROW_ORDER if only order differs. */
            if (compare_rows(&ra, &rb, 1, 0, &mc, fail->detail, sizeof(fail->detail)) != 0) {
                fail->cls = mc;
                res_free(&ra); res_free(&rb);
                goto fail_out;
            }
        }
        res_free(&ra);
        res_free(&rb);
    }

    /* End-of-seed sorted dump of all tables */
    fail->step_idx = tr->len;
    if (compare_dumps(&ca, &cb, fail) != 0) goto fail_out;

    conn_close(&ca);
    conn_close(&cb);
    if (use_file) cleanup_temp_dir(dir);
    return 0;

fail_out:
    conn_close(&ca);
    conn_close(&cb);
    if (use_file) cleanup_temp_dir(dir);
    return -1;
}

static void note_path_exists(int enabled, const char *path, int *ever_existed) {
    if (!enabled || *ever_existed) return;
    struct stat st;
    if (stat(path, &st) == 0) *ever_existed = 1;
}

static int run_stock_integrity(const SqliteApi *ref, const char *path, int check_fk,
                               int must_exist, Stats *stats, Failure *fail) {
    struct stat st;
    if (stat(path, &st) != 0) {
        if (errno == ENOENT && !must_exist) return 0; /* file not yet materialized */
        fail->cls = M_INTEGRITY;
        snprintf(fail->detail, sizeof(fail->detail), "stat failed: %.120s", strerror(errno));
        return -1;
    }
    Conn cr;
    int rc = conn_open(&cr, ref, path, SQLITE_OPEN_READONLY);
    if (rc != SQLITE_OK) {
        if (rc == SQLITE_BUSY) return 1;
        fail->cls = M_INTEGRITY;
        snprintf(fail->detail, sizeof(fail->detail), "stock open failed: rc=%d", rc);
        return -1;
    }
    ExecRes ic;
    conn_exec(&cr, "PRAGMA integrity_check", NULL, 0, 0, &ic);
    if (stats) stats->integrity_checks++;
    if (!ic.ok) {
        int ic_rc = ic.primary_rc;
        char ic_err[128];
        snprintf(ic_err, sizeof(ic_err), "%.120s", ic.errmsg);
        res_free(&ic);
        conn_close(&cr);
        if (ic_rc == SQLITE_BUSY) return 1;
        fail->cls = M_INTEGRITY;
        snprintf(fail->detail, sizeof(fail->detail), "integrity_check error: %d (%.120s)", ic_rc, ic_err);
        return -1;
    }
    int ok = ic.nrows == 1 && ic.ncols == 1 && ic.rows[0].cells[0].type == SQLITE_TEXT &&
             ic.rows[0].cells[0].len == 2 && memcmp(ic.rows[0].cells[0].bytes, "ok", 2) == 0;
    if (!ok) {
        StrBuf sb;
        sb_init(&sb);
        if (ic.nrows > 0 && ic.ncols > 0) fmt_cell(&ic.rows[0].cells[0], &sb);
        fail->cls = M_INTEGRITY;
        snprintf(fail->detail, sizeof(fail->detail), "integrity_check nrows=%zu first=%.180s",
                 ic.nrows, sb.data ? sb.data : "");
        sb_free(&sb);
        res_free(&ic);
        conn_close(&cr);
        return -1;
    }
    res_free(&ic);

    if (check_fk) {
        ExecRes fk;
        conn_exec(&cr, "PRAGMA foreign_key_check", NULL, 0, 0, &fk);
        if (!fk.ok) {
            int fk_rc = fk.primary_rc;
            char fk_err[128];
            snprintf(fk_err, sizeof(fk_err), "%.120s", fk.errmsg);
            res_free(&fk);
            conn_close(&cr);
            if (fk_rc == SQLITE_BUSY) return 1;
            fail->cls = M_FK_CHECK;
            snprintf(fail->detail, sizeof(fail->detail), "foreign_key_check error: %d (%.120s)", fk_rc, fk_err);
            return -1;
        }
        if (fk.nrows > 0) {
            fail->cls = M_FK_CHECK;
            snprintf(fail->detail, sizeof(fail->detail), "foreign_key_check returned %zu violations", fk.nrows);
            res_free(&fk);
            conn_close(&cr);
            return -1;
        }
        res_free(&fk);
    }
    conn_close(&cr);
    return 0;
}

static int run_ref_oracle(const SqliteApi *bs, const SqliteApi *ref, const Trace *tr,
                          Stats *stats, Failure *fail) {
    memset(fail, 0, sizeof(*fail));
    fail->oracle = OK_REF;
    fail->cls = M_NONE;

    char dir[PATH_MAX] = {0};
    char pbs[PATH_MAX + 32], pref[PATH_MAX + 32];
    int use_file = tr->file_backed || tr->wal_mode;
    if (use_file) {
        if (make_temp_dir(dir) != 0) {
            fail->cls = M_OPEN;
            snprintf(fail->detail, sizeof(fail->detail), "mkdtemp failed: %.120s", strerror(errno));
            return -1;
        }
        snprintf(pbs, sizeof(pbs), "%s/bs.db", dir);
        snprintf(pref, sizeof(pref), "%s/ref.db", dir);
    } else {
        snprintf(pbs, sizeof(pbs), ":memory:");
        snprintf(pref, sizeof(pref), ":memory:");
    }

    Conn cb, cr;
    memset(&cb, 0, sizeof(cb));
    memset(&cr, 0, sizeof(cr));
    int oflags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    if (conn_open(&cb, bs, pbs, oflags) != SQLITE_OK ||
        conn_open(&cr, ref, pref, oflags) != SQLITE_OK) {
        fail->cls = M_OPEN;
        snprintf(fail->detail, sizeof(fail->detail), "open failed");
        goto fail_out;
    }

    /* Latch once pbs appears on disk (handles lazy creation without hiding mid-run unlink). */
    int ever_existed = 0;
    note_path_exists(use_file, pbs, &ever_existed);

    if (check_fast_pragma(&cb, 1, fail) != 0) goto fail_out;
    note_path_exists(use_file, pbs, &ever_existed);

    int fk_on = 0;
    int last_ac = 1;
    int last_total = 0;
    int64_t last_rowid = 0;
    for (size_t i = 0; i < tr->len; i++) {
        const Stmt *st = &tr->items[i];
        if (st->kind == ST_TLP) continue;
        int keep = (st->flags & SF_REUSE) ? 1 : 0;

        ExecRes rb;
        conn_exec(&cb, st->sql, st->params, st->nparams, keep, &rb);
        note_path_exists(use_file, pbs, &ever_existed);
        if (stats) stats->stmts++;

        fail->step_idx = i;
        if (rb.trapped) {
            fail->cls = M_TRAP;
            snprintf(fail->detail, sizeof(fail->detail), "bsqlite trap: %.120s", rb.errmsg);
            res_free(&rb);
            goto fail_out;
        }
        /* Skip ONLY statements that bsqlite explicitly rejects as unsupported */
        if (is_unsupported_res(&rb)) {
            if (rb.autocommit != last_ac) {
                fail->cls = M_AUTOCOMMIT;
                snprintf(fail->detail, sizeof(fail->detail),
                         "unsupported stmt changed autocommit %d->%d (%.96s)",
                         last_ac, rb.autocommit, rb.errmsg);
                res_free(&rb);
                goto fail_out;
            }
            if (rb.total_changes != last_total) {
                fail->cls = M_TOTAL_CHANGES;
                snprintf(fail->detail, sizeof(fail->detail),
                         "unsupported stmt changed total_changes %d->%d (%.96s)",
                         last_total, rb.total_changes, rb.errmsg);
                res_free(&rb);
                goto fail_out;
            }
            if (rb.last_rowid != last_rowid) {
                fail->cls = M_LAST_ROWID;
                snprintf(fail->detail, sizeof(fail->detail),
                         "unsupported stmt changed last_rowid %" PRId64 "->%" PRId64 " (%.96s)",
                         last_rowid, rb.last_rowid, rb.errmsg);
                res_free(&rb);
                goto fail_out;
            }
            if (stats) stats->skips++;
            res_free(&rb);
            continue;
        }

        ExecRes rr;
        conn_exec(&cr, st->sql, st->params, st->nparams, keep, &rr);
        if (stats) stats->ref_checks++;

        if (rb.ok != rr.ok) {
            fail->cls = M_OK_ERR;
            snprintf(fail->detail, sizeof(fail->detail), "bs_ok=%d(%d:%.96s) ref_ok=%d(%d:%.96s)",
                     rb.ok, rb.primary_rc, rb.errmsg, rr.ok, rr.primary_rc, rr.errmsg);
            res_free(&rb); res_free(&rr);
            goto fail_out;
        }
        if (!rb.ok && rb.primary_rc != rr.primary_rc) {
            fail->cls = M_ERRCODE;
            snprintf(fail->detail, sizeof(fail->detail), "bs=%d(%.96s) ref=%d(%.96s)",
                     rb.primary_rc, rb.errmsg, rr.primary_rc, rr.errmsg);
            res_free(&rb); res_free(&rr);
            goto fail_out;
        }
        if (rb.autocommit != rr.autocommit) {
            fail->cls = M_AUTOCOMMIT;
            snprintf(fail->detail, sizeof(fail->detail), "bs=%d ref=%d", rb.autocommit, rr.autocommit);
            res_free(&rb); res_free(&rr);
            goto fail_out;
        }
        last_ac = rb.autocommit;
        last_total = rb.total_changes;
        last_rowid = rb.last_rowid;
        if (rb.ok) {
            if ((st->flags & SF_FK_ON) != 0) fk_on = 1;
            if ((st->flags & SF_IS_DML) != 0) {
                if (rb.changes != rr.changes) {
                    fail->cls = M_CHANGES;
                    snprintf(fail->detail, sizeof(fail->detail), "bs=%d ref=%d", rb.changes, rr.changes);
                    res_free(&rb); res_free(&rr);
                    goto fail_out;
                }
                if (rb.total_changes != rr.total_changes) {
                    fail->cls = M_TOTAL_CHANGES;
                    snprintf(fail->detail, sizeof(fail->detail), "bs=%d ref=%d", rb.total_changes, rr.total_changes);
                    res_free(&rb); res_free(&rr);
                    goto fail_out;
                }
                if (rb.last_rowid != rr.last_rowid) {
                    fail->cls = M_LAST_ROWID;
                    snprintf(fail->detail, sizeof(fail->detail), "bs=%" PRId64 " ref=%" PRId64,
                             rb.last_rowid, rr.last_rowid);
                    res_free(&rb); res_free(&rr);
                    goto fail_out;
                }
            }
            MismatchClass mc = M_NONE;
            int req_order = (st->flags & SF_ORDERED) ? 1 : 0;
            int flt_tol = (st->flags & SF_FLOAT_ARITH) ? 1 : 0;
            if (rb.truncated || rr.truncated) {
                if (rb.truncated != rr.truncated) {
                    fail->cls = M_TRUNCATED;
                    snprintf(fail->detail, sizeof(fail->detail), "truncated bs=%d ref=%d",
                             rb.truncated, rr.truncated);
                    res_free(&rb); res_free(&rr);
                    goto fail_out;
                }
                if (rb.ncols != rr.ncols) {
                    fail->cls = M_COL_COUNT;
                    snprintf(fail->detail, sizeof(fail->detail), "ncols bs=%u ref=%u (truncated)",
                             rb.ncols, rr.ncols);
                    res_free(&rb); res_free(&rr);
                    goto fail_out;
                }
                if (!req_order) {
                    res_free(&rb); res_free(&rr);
                    continue;
                }
            }
            if (compare_rows(&rb, &rr, req_order, flt_tol, &mc, fail->detail, sizeof(fail->detail)) != 0) {
                fail->cls = mc;
                res_free(&rb); res_free(&rr);
                goto fail_out;
            }
        }
        res_free(&rb);
        res_free(&rr);
    }

    /* End-of-seed sorted dump of all tables across bsqlite and stock SQLite */
    fail->step_idx = tr->len;
    if (compare_dumps(&cb, &cr, fail) != 0) goto fail_out;

    note_path_exists(use_file, pbs, &ever_existed);

    /* Live WAL check while writer is still open (SQLITE_BUSY is retried after close) */
    if (use_file && last_ac == 1 && tr->wal_mode) {
        fail->step_idx = tr->len;
        int irc = run_stock_integrity(ref, pbs, fk_on, ever_existed, stats, fail);
        if (irc < 0) goto fail_out;
    }

    note_path_exists(use_file, pbs, &ever_existed);
    conn_close(&cb);
    conn_close(&cr);

    /* Always run post-close integrity check (catches close-time WAL checkpoint corruption).
     * Once cb is closed, SQLITE_BUSY (irc > 0) is also a failure. */
    if (use_file) {
        fail->step_idx = tr->len;
        int irc = run_stock_integrity(ref, pbs, fk_on, ever_existed, stats, fail);
        if (irc < 0) goto fail_out;
        if (irc != 0) {
            fail->cls = M_INTEGRITY;
            snprintf(fail->detail, sizeof(fail->detail),
                     "stock integrity check returned SQLITE_BUSY after close");
            goto fail_out;
        }
    }

    if (use_file) cleanup_temp_dir(dir);
    return 0;

fail_out:
    conn_close(&cb);
    conn_close(&cr);
    if (use_file) cleanup_temp_dir(dir);
    return -1;
}

static int run_tlp_oracle(const SqliteApi *bs, const Trace *tr, Stats *stats, Failure *fail) {
    memset(fail, 0, sizeof(*fail));
    fail->oracle = OK_TLP;
    fail->cls = M_NONE;

    Conn c;
    if (conn_open(&c, bs, ":memory:", SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE) != SQLITE_OK) {
        fail->cls = M_OPEN;
        snprintf(fail->detail, sizeof(fail->detail), "open failed");
        return -1;
    }
    if (check_fast_pragma(&c, 1, fail) != 0) { conn_close(&c); return -1; }

    for (size_t i = 0; i < tr->len; i++) {
        const Stmt *st = &tr->items[i];
        fail->step_idx = i;
        if (st->kind == ST_NORMAL) {
            ExecRes r;
            conn_exec(&c, st->sql, st->params, st->nparams, 0, &r);
            if (stats) stats->stmts++;
            if (r.trapped) {
                fail->cls = M_TRAP;
                snprintf(fail->detail, sizeof(fail->detail), "trap: %.120s", r.errmsg);
                res_free(&r);
                conn_close(&c);
                return -1;
            }
            res_free(&r);
            continue;
        }
        /* ST_TLP */
        ExecRes r0, r1;
        conn_exec(&c, st->sql, NULL, 0, 0, &r0);
        conn_exec(&c, st->tlp_sql, NULL, 0, 0, &r1);
        if (stats) { stats->tlp_checks++; stats->stmts += 2; }
        if (r0.trapped || r1.trapped) {
            fail->cls = M_TRAP;
            snprintf(fail->detail, sizeof(fail->detail), "tlp trap base=(%d:%.96s) part=(%d:%.96s)",
                     r0.trapped, r0.errmsg, r1.trapped, r1.errmsg);
            res_free(&r0); res_free(&r1);
            conn_close(&c);
            return -1;
        }
        if (!r0.ok || !r1.ok) {
            if (is_unsupported_res(&r0) || is_unsupported_res(&r1) ||
                is_int_overflow_msg(r0.errmsg) || is_int_overflow_msg(r1.errmsg)) {
                if (stats) stats->skips++;
                res_free(&r0); res_free(&r1);
                continue;
            }
            if (!r0.ok && !r1.ok) {
                /* Both failed (e.g. table dropped/renamed): ignore */
                res_free(&r0); res_free(&r1);
                continue;
            }
            fail->cls = M_TLP_ERR;
            snprintf(fail->detail, sizeof(fail->detail), "base_ok=%d(%.96s) part_ok=%d(%.96s)",
                     r0.ok, r0.errmsg, r1.ok, r1.errmsg);
            res_free(&r0); res_free(&r1);
            conn_close(&c);
            return -1;
        }
        if (r0.truncated || r1.truncated) {
            if (r0.truncated != r1.truncated) {
                fail->cls = M_TRUNCATED;
                snprintf(fail->detail, sizeof(fail->detail), "tlp truncated base=%d part=%d",
                         r0.truncated, r1.truncated);
                res_free(&r0); res_free(&r1);
                conn_close(&c);
                return -1;
            }
            if (r0.ncols != r1.ncols) {
                fail->cls = M_COL_COUNT;
                snprintf(fail->detail, sizeof(fail->detail), "tlp ncols base=%u part=%u (truncated)",
                         r0.ncols, r1.ncols);
                res_free(&r0); res_free(&r1);
                conn_close(&c);
                return -1;
            }
            res_free(&r0); res_free(&r1);
            continue;
        }
        MismatchClass mc = M_NONE;
        if (compare_rows(&r0, &r1, 0, 0, &mc, fail->detail, sizeof(fail->detail)) != 0) {
            fail->cls = mc;
            res_free(&r0); res_free(&r1);
            conn_close(&c);
            return -1;
        }
        res_free(&r0);
        res_free(&r1);
    }

    conn_close(&c);
    return 0;
}

static int run_oracle(OracleKind kind, const SqliteApi *bs, const SqliteApi *ref,
                      const Trace *tr, Stats *stats, Failure *fail) {
    switch (kind) {
        case OK_FAST: return run_fast_oracle(bs, tr, stats, fail);
        case OK_REF: return run_ref_oracle(bs, ref, tr, stats, fail);
        case OK_TLP: return run_tlp_oracle(bs, tr, stats, fail);
        default: return 0;
    }
}

/* ---------------- Swarm-masked grammar-based SQL generator ---------------- */

enum {
    F_FILE          = 1ULL << 0,
    F_WAL           = 1ULL << 1,
    F_PS1024        = 1ULL << 2,
    F_WITHOUT_ROWID = 1ULL << 3,
    F_STRICT        = 1ULL << 4,
    F_CONSTRAINTS   = 1ULL << 5,
    F_COMP_PK       = 1ULL << 6,
    F_DESC_IDX      = 1ULL << 7,
    F_PARTIAL_IDX   = 1ULL << 8,
    F_COLLATE       = 1ULL << 9,
    F_DEFAULT       = 1ULL << 10,
    F_OVERFLOW      = 1ULL << 11,
    F_TXN           = 1ULL << 12,
    F_CONFLICT      = 1ULL << 13,
    F_UPSERT        = 1ULL << 14,
    F_RETURNING     = 1ULL << 15,
    F_TRIGGER       = 1ULL << 16,
    F_FK            = 1ULL << 17,
    F_ALTER         = 1ULL << 18,
    F_VIEW          = 1ULL << 19,
    F_CTE           = 1ULL << 20,
    F_COMPOUND      = 1ULL << 21,
    F_SUBQUERY      = 1ULL << 22,
    F_AGG           = 1ULL << 23,
    F_TOPK          = 1ULL << 24,
    F_BOUND         = 1ULL << 25,
    F_WINDOW        = 1ULL << 26
};

static int has_f(uint64_t mask, uint64_t bit) {
    return (mask & bit) != 0;
}

typedef enum {
    CT_INT = 0,
    CT_REAL = 1,
    CT_TEXT = 2,
    CT_BLOB = 3
} ColType;

#define MAX_TABLES 4
#define MAX_COLS 10

typedef struct {
    int exists;
    char name[32];
    int ncols;
    int base_ncols;
    char cols[MAX_COLS][24];
    ColType types[MAX_COLS];
    int without_rowid;
    int strict;
    int plain; /* plain INTEGER PRIMARY KEY table with no triggers/FKs */
    int comp_pk;
    int pk_count;
    int next_id;
    int has_max_rowid;
} GenTable;

typedef struct {
    Rng rng;
    uint64_t feat;
    GenTable tables[MAX_TABLES];
    int ntables;
    int has_tlog;
    int has_view;
    int view_tbl;
    int in_txn;
    int sp_depth;
    int idx_seq;
    int trig_seq;
    int col_seq;
    int fk_on;
} GenState;

static uint8_t g_overflow_blob[OVERFLOW_LEN];
static char g_overflow_hex[OVERFLOW_LEN * 2 + 4];

static void init_overflow_buffers(void) {
    static const char HEX[] = "0123456789abcdef";
    g_overflow_hex[0] = 'X';
    g_overflow_hex[1] = '\'';
    for (size_t i = 0; i < OVERFLOW_LEN; i++) {
        uint8_t b = (uint8_t)((i * 37u + 13u) & 0xffu);
        g_overflow_blob[i] = b;
        g_overflow_hex[2 + i * 2] = HEX[b >> 4];
        g_overflow_hex[2 + i * 2 + 1] = HEX[b & 0xf];
    }
    g_overflow_hex[2 + OVERFLOW_LEN * 2] = '\'';
    g_overflow_hex[3 + OVERFLOW_LEN * 2] = '\0';
}

static void emit_adv_literal(GenState *g, ColType hint, int strict, StrBuf *sb) {
    Rng *r = &g->rng;
    /* In strict mode, stay within matching type (or NULL) most of the time, occasionally mismatch */
    ColType pick = hint;
    if (!strict && rng_pct(r, 30)) {
        pick = (ColType)rng_u32(r, 4);
    } else if (strict && rng_pct(r, 8)) {
        pick = (ColType)rng_u32(r, 4);
    }
    if (rng_pct(r, 14)) {
        sb_puts(sb, "NULL");
        return;
    }
    switch (pick) {
        case CT_INT: {
            if (rng_pct(r, 60)) {
                sb_put_i64(sb, (int64_t)rng_u32(r, 16) - 2);
                return;
            }
            static const char *const INTS[] = {
                "0", "1", "-1", "127", "128", "32767", "32768",
                "-9223372036854775808", "9223372036854775807",
                "9007199254740993", "-128", "-32768", "65535"
            };
            sb_puts(sb, INTS[rng_u32(r, (uint32_t)(sizeof(INTS) / sizeof(INTS[0])))]);
            break;
        }
        case CT_REAL: {
            static const char *const REALS[] = {
                "0.0", "-0.0", "1.0", "-1.0", "1.5", "-2.25",
                "9007199254740992.0", "1e20", "-1e-10", "3.5"
            };
            sb_puts(sb, REALS[rng_u32(r, (uint32_t)(sizeof(REALS) / sizeof(REALS[0])))]);
            break;
        }
        case CT_TEXT: {
            static const char *const TXTS[] = {
                "''", "'0'", "'-0'", "'12'", "'12abc'",
                "'abc'", "'ABC'", "'abc   '", "'a'", "'b'", "'z'",
                "'\xc3\xa9'", "'\xc3\x89'", "'hello'"
            };
            sb_puts(sb, TXTS[rng_u32(r, (uint32_t)(sizeof(TXTS) / sizeof(TXTS[0])))]);
            break;
        }
        case CT_BLOB: {
            if (has_f(g->feat, F_OVERFLOW) && rng_pct(r, 12)) {
                sb_puts(sb, g_overflow_hex);
                return;
            }
            static const char *const BLOBS[] = {
                "X''", "X'00'", "X'0102'", "X'deadbeef'", "X'ff'", "X'610062'"
            };
            sb_puts(sb, BLOBS[rng_u32(r, (uint32_t)(sizeof(BLOBS) / sizeof(BLOBS[0])))]);
            break;
        }
    }
}

static Param make_adv_param(GenState *g, ColType hint, int strict, int allow_embedded_nul) {
    Rng *r = &g->rng;
    Param p;
    memset(&p, 0, sizeof(p));
    ColType pick = hint;
    if (!strict && rng_pct(r, 25)) pick = (ColType)rng_u32(r, 4);
    else if (strict && rng_pct(r, 5)) pick = (ColType)rng_u32(r, 4);
    if (rng_pct(r, 12)) {
        p.kind = PK_NULL;
        return p;
    }
    switch (pick) {
        case CT_INT: {
            p.kind = PK_INT;
            if (rng_pct(r, 65)) {
                p.iv = (int64_t)rng_u32(r, 18) - 2;
            } else {
                static const int64_t IVS[] = {
                    0, 1, -1, 127, 128, 32767, 32768,
                    INT64_MIN, INT64_MAX, 9007199254740993LL
                };
                p.iv = IVS[rng_u32(r, (uint32_t)(sizeof(IVS) / sizeof(IVS[0])))];
            }
            break;
        }
        case CT_REAL: {
            p.kind = PK_REAL;
            static const double DVS[] = {
                0.0, -0.0, 1.0, -1.0, 1.5, 9007199254740992.0, -0.5, 42.0
            };
            p.dv = DVS[rng_u32(r, (uint32_t)(sizeof(DVS) / sizeof(DVS[0])))];
            break;
        }
        case CT_TEXT: {
            p.kind = PK_TEXT;
            if (allow_embedded_nul && rng_pct(r, 15)) {
                static const char nul_s[] = "a\0b";
                p.bytes = (uint8_t *)xmemdup(nul_s, 3);
                p.len = 3;
                break;
            }
            static const char *const TS[] = {
                "", "0", "-0", "12", "12abc", "abc", "ABC", "abc   ", "\xc3\xa9"
            };
            const char *s = TS[rng_u32(r, (uint32_t)(sizeof(TS) / sizeof(TS[0])))];
            p.len = strlen(s);
            p.bytes = p.len ? (uint8_t *)xmemdup(s, p.len) : NULL;
            break;
        }
        case CT_BLOB: {
            p.kind = PK_BLOB;
            if (has_f(g->feat, F_OVERFLOW) && rng_pct(r, 12)) {
                p.bytes = (uint8_t *)xmemdup(g_overflow_blob, OVERFLOW_LEN);
                p.len = OVERFLOW_LEN;
                break;
            }
            static const uint8_t b1[] = { 0x00 };
            static const uint8_t b2[] = { 0xde, 0xad, 0xbe, 0xef };
            static const uint8_t b3[] = { 0x61, 0x00, 0x62 };
            uint32_t w = rng_u32(r, 4);
            if (w == 0) { p.bytes = NULL; p.len = 0; }
            else if (w == 1) { p.bytes = (uint8_t *)xmemdup(b1, 1); p.len = 1; }
            else if (w == 2) { p.bytes = (uint8_t *)xmemdup(b2, 4); p.len = 4; }
            else { p.bytes = (uint8_t *)xmemdup(b3, 3); p.len = 3; }
            break;
        }
    }
    return p;
}

static void emit_pk_order(const GenTable *t, StrBuf *sb) {
    if (t->comp_pk && t->pk_count >= 2) {
        sb_puts(sb, t->cols[0]);
        sb_puts(sb, " ASC, ");
        sb_puts(sb, t->cols[1]);
        sb_puts(sb, " ASC");
    } else {
        sb_puts(sb, t->cols[0]);
        sb_puts(sb, " ASC");
    }
}

static void emit_col_list(const GenTable *t, int max_c, StrBuf *sb) {
    int n = t->ncols < max_c ? t->ncols : max_c;
    for (int i = 0; i < n; i++) {
        if (i > 0) sb_puts(sb, ", ");
        sb_puts(sb, t->cols[i]);
    }
}

static void emit_pred_cols(GenState *g, const GenTable *t, int depth, int ncols, StrBuf *sb) {
    Rng *r = &g->rng;
    if (depth > 0 && rng_pct(r, 35)) {
        uint32_t op = rng_u32(r, 3);
        if (op == 0) {
            sb_puts(sb, "("); emit_pred_cols(g, t, depth - 1, ncols, sb);
            sb_puts(sb, " AND "); emit_pred_cols(g, t, depth - 1, ncols, sb); sb_putc(sb, ')');
        } else if (op == 1) {
            sb_puts(sb, "("); emit_pred_cols(g, t, depth - 1, ncols, sb);
            sb_puts(sb, " OR "); emit_pred_cols(g, t, depth - 1, ncols, sb); sb_putc(sb, ')');
        } else {
            sb_puts(sb, "(NOT ("); emit_pred_cols(g, t, depth - 1, ncols, sb); sb_puts(sb, "))");
        }
        return;
    }
    int ci = (int)rng_u32(r, (uint32_t)ncols);
    uint32_t kind = rng_u32(r, 8);
    if (kind <= 3) {
        static const char *const OPS[] = { "=", "!=", "<", "<=", ">", ">=", "IS", "IS NOT" };
        sb_puts(sb, t->cols[ci]);
        if (has_f(g->feat, F_COLLATE) && t->types[ci] == CT_TEXT && rng_pct(r, 35)) {
            sb_puts(sb, rng_pct(r, 50) ? " COLLATE NOCASE" : " COLLATE RTRIM");
        }
        sb_putc(sb, ' ');
        sb_puts(sb, OPS[rng_u32(r, 8)]);
        sb_putc(sb, ' ');
        emit_adv_literal(g, t->types[ci], t->strict, sb);
    } else if (kind == 4) {
        sb_puts(sb, t->cols[ci]);
        sb_puts(sb, rng_pct(r, 50) ? " IS NULL" : " IS NOT NULL");
    } else if (kind == 5) {
        sb_puts(sb, t->cols[ci]);
        sb_puts(sb, rng_pct(r, 20) ? " NOT BETWEEN " : " BETWEEN ");
        emit_adv_literal(g, t->types[ci], t->strict, sb);
        sb_puts(sb, " AND ");
        emit_adv_literal(g, t->types[ci], t->strict, sb);
    } else if (kind == 6) {
        sb_puts(sb, t->cols[ci]);
        sb_puts(sb, rng_pct(r, 25) ? " NOT IN (" : " IN (");
        int n = 1 + (int)rng_u32(r, 3);
        for (int i = 0; i < n; i++) {
            if (i > 0) sb_puts(sb, ", ");
            emit_adv_literal(g, t->types[ci], t->strict, sb);
        }
        sb_putc(sb, ')');
    } else {
        /* Compare two columns */
        int cj = (int)rng_u32(r, (uint32_t)ncols);
        static const char *const OPS[] = { "=", "<", "<=", ">", "!=" };
        sb_puts(sb, t->cols[ci]);
        sb_putc(sb, ' ');
        sb_puts(sb, OPS[rng_u32(r, 5)]);
        sb_putc(sb, ' ');
        sb_puts(sb, t->cols[cj]);
    }
}

static void emit_pred(GenState *g, const GenTable *t, int depth, StrBuf *sb) {
    emit_pred_cols(g, t, depth, t->ncols, sb);
}

static const char *conflict_clause(GenState *g) {
    if (!has_f(g->feat, F_CONFLICT) || rng_pct(&g->rng, 55)) return "";
    static const char *const CS[] = { " OR ABORT", " OR IGNORE", " OR REPLACE", " OR ROLLBACK" };
    return CS[rng_u32(&g->rng, 4)];
}

static void add_initial_schema(GenState *g, Trace *tr) {
    Rng *r = &g->rng;
    uint64_t f = g->feat;

    if (has_f(f, F_PS1024)) {
        trace_push_sql(tr, "PRAGMA page_size = 1024", 0);
    } else {
        trace_push_sql(tr, "PRAGMA page_size = 4096", 0);
    }
    if (tr->wal_mode) {
        trace_push_sql(tr, "PRAGMA journal_mode = WAL", 0);
        if (rng_pct(r, 60)) trace_push_sql(tr, "PRAGMA wal_autocheckpoint = 0", 0);
    } else {
        trace_push_sql(tr, "PRAGMA journal_mode = DELETE", 0);
    }
    if (has_f(f, F_FK)) {
        trace_push_sql(tr, "PRAGMA foreign_keys = ON", SF_FK_ON);
        g->fk_on = 1;
    }

    /* t0: always a plain rowid table so FastSelect/FastPoint/FastAgg/FastTopK/FastDml hit often */
    {
        GenTable *t = &g->tables[g->ntables++];
        memset(t, 0, sizeof(*t));
        t->exists = 1;
        strcpy(t->name, "t0");
        t->plain = 1;
        t->pk_count = 1;
        t->next_id = 1;
        const char *names[] = { "id", "k", "v", "r", "s", "b" };
        ColType tys[] = { CT_INT, CT_INT, CT_INT, CT_REAL, CT_TEXT, CT_BLOB };
        t->ncols = 6;
        t->base_ncols = 6;
        for (int i = 0; i < 6; i++) {
            strcpy(t->cols[i], names[i]);
            t->types[i] = tys[i];
        }
        trace_push_sql(tr,
            "CREATE TABLE t0(id INTEGER PRIMARY KEY, k INTEGER, v INTEGER, r REAL, s TEXT, b BLOB)", 0);
    }

    /* t1: exercises WITHOUT ROWID, STRICT, composite PK, COLLATE, DEFAULT, UNIQUE, NOT NULL, CHECK */
    int t1_idx = -1;
    if (rng_pct(r, 85)) {
        t1_idx = g->ntables++;
        GenTable *t = &g->tables[t1_idx];
        memset(t, 0, sizeof(*t));
        t->exists = 1;
        strcpy(t->name, "t1");
        t->without_rowid = has_f(f, F_WITHOUT_ROWID) && rng_pct(r, 50);
        t->strict = has_f(f, F_STRICT) && rng_pct(r, 50);
        t->comp_pk = (has_f(f, F_COMP_PK) && rng_pct(r, 50)) || (t->without_rowid && rng_pct(r, 50));
        t->pk_count = t->comp_pk ? 2 : 1;
        t->next_id = 1;
        const char *names[] = { "id", "k", "v", "r", "s", "b" };
        ColType tys[] = { CT_INT, CT_INT, CT_INT, CT_REAL, CT_TEXT, CT_BLOB };
        t->ncols = 6;
        t->base_ncols = 6;
        for (int i = 0; i < 6; i++) {
            strcpy(t->cols[i], names[i]);
            t->types[i] = tys[i];
        }

        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "CREATE TABLE t1(");
        if (t->comp_pk) {
            sb_puts(&sb, "id INT NOT NULL, k INT NOT NULL");
        } else {
            sb_puts(&sb, t->without_rowid ? "id INTEGER PRIMARY KEY NOT NULL, k INT"
                                          : "id INTEGER PRIMARY KEY, k INT");
            if (has_f(f, F_CONSTRAINTS) && rng_pct(r, 40)) sb_puts(&sb, " NOT NULL");
            if (has_f(f, F_DEFAULT) && rng_pct(r, 50)) sb_puts(&sb, " DEFAULT 0");
        }
        sb_puts(&sb, ", v INT");
        if (has_f(f, F_DEFAULT) && rng_pct(r, 50)) sb_puts(&sb, " DEFAULT 7");
        if (has_f(f, F_CONSTRAINTS) && rng_pct(r, 40)) sb_puts(&sb, " UNIQUE");
        if (has_f(f, F_CONSTRAINTS) && rng_pct(r, 35)) sb_puts(&sb, " CHECK(v IS NULL OR v >= -1000000000000)");
        sb_puts(&sb, ", r REAL");
        if (has_f(f, F_DEFAULT) && rng_pct(r, 40)) sb_puts(&sb, " DEFAULT 1.5");
        sb_puts(&sb, ", s TEXT");
        if (has_f(f, F_COLLATE) && rng_pct(r, 65)) {
            sb_puts(&sb, rng_pct(r, 50) ? " COLLATE NOCASE" : " COLLATE RTRIM");
        }
        if (has_f(f, F_DEFAULT) && rng_pct(r, 40)) sb_puts(&sb, " DEFAULT 'abc'");
        sb_puts(&sb, ", b BLOB");
        if (has_f(f, F_DEFAULT) && rng_pct(r, 30)) sb_puts(&sb, " DEFAULT X''");
        if (t->comp_pk) sb_puts(&sb, ", PRIMARY KEY(id, k)");
        sb_putc(&sb, ')');
        if (t->without_rowid && t->strict) sb_puts(&sb, " WITHOUT ROWID, STRICT");
        else if (t->without_rowid) sb_puts(&sb, " WITHOUT ROWID");
        else if (t->strict) sb_puts(&sb, " STRICT");
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);

        /* Optional secondary indexes on t1 (and sometimes t0) */
        if (has_f(f, F_DESC_IDX) && rng_pct(r, 70)) {
            trace_push_sql(tr, "CREATE INDEX idx_t1_v ON t1(v DESC, id ASC)", 0);
            g->idx_seq++;
        }
        if (has_f(f, F_COLLATE) && rng_pct(r, 55)) {
            trace_push_sql(tr, rng_pct(r, 50)
                ? "CREATE INDEX idx_t1_s ON t1(s COLLATE NOCASE)"
                : "CREATE INDEX idx_t1_s ON t1(s COLLATE RTRIM DESC)", 0);
            g->idx_seq++;
        }
        if (has_f(f, F_PARTIAL_IDX) && rng_pct(r, 65)) {
            trace_push_sql(tr, "CREATE INDEX idx_t1_pk ON t1(k) WHERE k IS NOT NULL", 0);
            g->idx_seq++;
        }
    }

    /* t2: FK child referencing t1 (or a separate parent tp so t0 remains trigger/FK-free!) */
    if (has_f(f, F_FK) && rng_pct(r, 65)) {
        trace_push_sql(tr, "CREATE TABLE tp(id INTEGER PRIMARY KEY, val INT)", 0);
        GenTable *t = &g->tables[g->ntables++];
        memset(t, 0, sizeof(*t));
        t->exists = 1;
        strcpy(t->name, "tc");
        t->ncols = 3;
        t->base_ncols = 3;
        t->pk_count = 1;
        t->next_id = 1;
        strcpy(t->cols[0], "id"); t->types[0] = CT_INT;
        strcpy(t->cols[1], "pid"); t->types[1] = CT_INT;
        strcpy(t->cols[2], "v"); t->types[2] = CT_INT;
        static const char *const ACTS[] = { "CASCADE", "SET NULL", "RESTRICT" };
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "CREATE TABLE tc(id INTEGER PRIMARY KEY, pid INTEGER REFERENCES tp(id) ON DELETE ");
        sb_puts(&sb, ACTS[rng_u32(r, 3)]);
        sb_puts(&sb, " ON UPDATE ");
        sb_puts(&sb, ACTS[rng_u32(r, 3)]);
        sb_puts(&sb, ", v INTEGER)");
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        /* Seed parent rows */
        trace_push_sql(tr, "INSERT INTO tp VALUES(1, 10), (2, 20), (3, 30), (4, 40)", SF_IS_DML);
    }

    /* Optional trigger on t1 (never on t0 so FastDml stays enabled on t0) */
    if (has_f(f, F_TRIGGER) && t1_idx >= 0 && g->tables[t1_idx].exists && rng_pct(r, 55)) {
        trace_push_sql(tr, "CREATE TABLE tlog(id INTEGER PRIMARY KEY, x INT)", 0);
        g->has_tlog = 1;
        const char *when = rng_pct(r, 50) ? "BEFORE" : "AFTER";
        uint32_t ev = rng_u32(r, 3);
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "CREATE TRIGGER trg1 ");
        sb_puts(&sb, when);
        if (ev == 0) {
            sb_puts(&sb, " INSERT ON t1 BEGIN INSERT INTO tlog(x) VALUES(NEW.v); END");
        } else if (ev == 1) {
            sb_puts(&sb, " UPDATE ON t1 BEGIN INSERT INTO tlog(x) VALUES(NEW.v); END");
        } else {
            sb_puts(&sb, " DELETE ON t1 BEGIN INSERT INTO tlog(x) VALUES(OLD.v); END");
        }
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        g->trig_seq++;
    }

    /* Optional view (only t0 and t1 have column k; tc has id, pid, v) */
    if (has_f(f, F_VIEW) && rng_pct(r, 60)) {
        int ti = (t1_idx >= 0 && g->tables[t1_idx].exists && rng_pct(r, 50)) ? t1_idx : 0;
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "CREATE VIEW v0 AS SELECT id, k, v FROM ");
        sb_puts(&sb, g->tables[ti].name);
        sb_puts(&sb, " WHERE v IS NOT NULL");
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        g->has_view = 1;
        g->view_tbl = ti;
    }

    /* Seed a few initial rows into t0 (using bound inserts inside BEGIN if F_BOUND to exercise FastInsert!) */
    int seed_rows = 4 + (int)rng_u32(r, 6);
    int use_tx = rng_pct(r, 65);
    if (use_tx) trace_push_sql(tr, "BEGIN", SF_IS_BEGIN);
    for (int i = 0; i < seed_rows; i++) {
        GenTable *t = &g->tables[0];
        if (has_f(f, F_BOUND) && rng_pct(r, 65)) {
            Stmt st;
            memset(&st, 0, sizeof(st));
            st.kind = ST_NORMAL;
            st.flags = SF_IS_DML | (i > 0 ? SF_REUSE : 0);
            st.sql = xstrdup("INSERT INTO t0(id, k, v, s) VALUES(?1, ?2, ?3, ?4)");
            st.nparams = 4;
            st.params[0].kind = PK_INT; st.params[0].iv = t->next_id++;
            st.params[1] = make_adv_param(g, CT_INT, 0, 0);
            st.params[2] = make_adv_param(g, CT_INT, 0, 0);
            st.params[3] = make_adv_param(g, CT_TEXT, 0, 0);
            trace_push(tr, st);
        } else {
            StrBuf sb;
            sb_init(&sb);
            sb_puts(&sb, "INSERT INTO t0 VALUES(");
            sb_put_i64(&sb, t->next_id++);
            for (int c = 1; c < t->ncols; c++) {
                sb_puts(&sb, ", ");
                emit_adv_literal(g, t->types[c], 0, &sb);
            }
            sb_putc(&sb, ')');
            char *sql = sb_take(&sb);
            trace_push_sql(tr, sql, SF_IS_DML);
            free(sql);
        }
    }
    if (use_tx) trace_push_sql(tr, "COMMIT", SF_IS_END_TX);
}

static GenTable *pick_table(GenState *g, int prefer_plain) {
    if (prefer_plain && rng_pct(&g->rng, 65)) return &g->tables[0];
    int tries = 0;
    while (tries < 8) {
        int i = (int)rng_u32(&g->rng, (uint32_t)g->ntables);
        if (g->tables[i].exists) return &g->tables[i];
        tries++;
    }
    return &g->tables[0];
}

static void gen_insert(GenState *g, Trace *tr) {
    Rng *r = &g->rng;
    GenTable *t = pick_table(g, 1);

    /* Plain bound fast insert on t0 */
    if (t->plain && t->ncols == 6 && has_f(g->feat, F_BOUND) && rng_pct(r, 40)) {
        Stmt st;
        memset(&st, 0, sizeof(st));
        st.kind = ST_NORMAL;
        st.flags = SF_IS_DML | SF_REUSE;
        st.sql = xstrdup("INSERT INTO t0(id, k, v, s) VALUES(?1, ?2, ?3, ?4)");
        st.nparams = 4;
        if (rng_pct(r, 60)) {
            st.params[0].kind = PK_INT;
            st.params[0].iv = t->next_id++;
        } else {
            st.params[0] = make_adv_param(g, CT_INT, 0, 0);
            if (st.params[0].kind == PK_INT && st.params[0].iv == INT64_MAX) {
                t->has_max_rowid = 1;
            } else if (t->has_max_rowid && st.params[0].kind == PK_NULL) {
                st.params[0].kind = PK_INT;
                st.params[0].iv = t->next_id++;
            }
        }
        st.params[1] = make_adv_param(g, CT_INT, 0, 0);
        st.params[2] = make_adv_param(g, CT_INT, 0, 0);
        st.params[3] = make_adv_param(g, CT_TEXT, 0, 0);
        trace_push(tr, st);
        return;
    }

    StrBuf sb;
    sb_init(&sb);
    sb_puts(&sb, "INSERT");
    int do_upsert = has_f(g->feat, F_UPSERT) && !t->comp_pk && rng_pct(r, 25);
    if (!do_upsert) sb_puts(&sb, conflict_clause(g));
    sb_puts(&sb, " INTO ");
    sb_puts(&sb, t->name);
    sb_puts(&sb, " VALUES(");
    int nrows = rng_pct(r, 25) ? 2 : 1;
    for (int row = 0; row < nrows; row++) {
        if (row > 0) sb_puts(&sb, "), (");
        for (int c = 0; c < t->ncols; c++) {
            if (c > 0) sb_puts(&sb, ", ");
            if (c == 0 && rng_pct(r, 50)) {
                sb_put_i64(&sb, t->next_id++);
            } else if (c == 0 && rng_pct(r, 35) && t->next_id > 1) {
                sb_put_i64(&sb, 1 + (int64_t)rng_u32(r, (uint32_t)t->next_id));
            } else if (strcmp(t->name, "tc") == 0 && c == 1 && rng_pct(r, 70)) {
                sb_put_i64(&sb, 1 + (int64_t)rng_u32(r, 4));
            } else {
                size_t before = sb.len;
                emit_adv_literal(g, t->types[c], t->strict, &sb);
                if (c == 0 && !t->comp_pk && !t->without_rowid && sb.data) {
                    const char *tok = sb.data + before;
                    if (strcmp(tok, "9223372036854775807") == 0) {
                        t->has_max_rowid = 1;
                    } else if (t->has_max_rowid && strcmp(tok, "NULL") == 0) {
                        /* Avoid SQLite's documented random-rowid fallback after INT64_MAX. */
                        sb.len = before;
                        sb.data[before] = '\0';
                        sb_put_i64(&sb, t->next_id++);
                    }
                }
            }
        }
    }
    sb_putc(&sb, ')');
    if (do_upsert) {
        sb_puts(&sb, " ON CONFLICT(id) ");
        if (rng_pct(r, 45)) {
            sb_puts(&sb, "DO NOTHING");
        } else {
            sb_puts(&sb, "DO UPDATE SET v = excluded.v");
        }
    }
    if (has_f(g->feat, F_RETURNING) && rng_pct(r, 20)) {
        sb_puts(&sb, " RETURNING id, v");
    }
    char *sql = sb_take(&sb);
    trace_push_sql(tr, sql, SF_IS_DML);
    free(sql);
}

static void gen_update(GenState *g, Trace *tr) {
    Rng *r = &g->rng;
    GenTable *t = pick_table(g, 1);

    /* Fast bound point UPDATE on t0 */
    if (t->plain && has_f(g->feat, F_BOUND) && rng_pct(r, 35)) {
        Stmt st;
        memset(&st, 0, sizeof(st));
        st.kind = ST_NORMAL;
        st.flags = SF_IS_DML | SF_REUSE;
        st.sql = xstrdup(rng_pct(r, 50)
            ? "UPDATE t0 SET v = ?1 WHERE id = ?2"
            : "UPDATE t0 SET k = ?1, v = ?2 WHERE id = ?3");
        if (strstr(st.sql, "?3")) {
            st.nparams = 3;
            st.params[0] = make_adv_param(g, CT_INT, 0, 0);
            st.params[1] = make_adv_param(g, CT_INT, 0, 0);
            st.params[2].kind = PK_INT;
            st.params[2].iv = 1 + (int64_t)rng_u32(r, (uint32_t)(t->next_id + 2));
        } else {
            st.nparams = 2;
            st.params[0] = make_adv_param(g, CT_INT, 0, 0);
            st.params[1].kind = PK_INT;
            st.params[1].iv = 1 + (int64_t)rng_u32(r, (uint32_t)(t->next_id + 2));
        }
        trace_push(tr, st);
        return;
    }

    StrBuf sb;
    sb_init(&sb);
    sb_puts(&sb, "UPDATE");
    sb_puts(&sb, conflict_clause(g));
    sb_putc(&sb, ' ');
    sb_puts(&sb, t->name);
    sb_puts(&sb, " SET ");
    if (rng_pct(r, 40)) {
        /* Exercises FastUpdateScan / try_bound_update_scan */
        sb_puts(&sb, "v = ");
        if (rng_pct(r, 50)) {
            sb_puts(&sb, "CASE WHEN v BETWEEN -1000000 AND 1000000 THEN v + 1 ELSE v END");
        } else {
            emit_adv_literal(g, CT_INT, t->strict, &sb);
        }
        sb_puts(&sb, " WHERE ");
        emit_pred(g, t, 1, &sb);
    } else {
        int ci = 1 + (int)rng_u32(r, (uint32_t)(t->ncols - 1));
        sb_puts(&sb, t->cols[ci]);
        sb_puts(&sb, " = ");
        emit_adv_literal(g, t->types[ci], t->strict, &sb);
        if (rng_pct(r, 40) && t->ncols > 2) {
            sb_puts(&sb, " WHERE id = ");
            sb_put_i64(&sb, 1 + (int64_t)rng_u32(r, (uint32_t)(t->next_id + 2)));
        } else if (rng_pct(r, 75)) {
            sb_puts(&sb, " WHERE ");
            emit_pred(g, t, 1, &sb);
        }
    }
    if (has_f(g->feat, F_RETURNING) && rng_pct(r, 18)) {
        sb_puts(&sb, " RETURNING id, v");
    }
    char *sql = sb_take(&sb);
    trace_push_sql(tr, sql, SF_IS_DML);
    free(sql);
}

static void gen_delete(GenState *g, Trace *tr) {
    Rng *r = &g->rng;
    GenTable *t = pick_table(g, 1);

    /* Fast bound point DELETE on t0 */
    if (t->plain && has_f(g->feat, F_BOUND) && rng_pct(r, 35)) {
        Stmt st;
        memset(&st, 0, sizeof(st));
        st.kind = ST_NORMAL;
        st.flags = SF_IS_DML | SF_REUSE;
        st.sql = xstrdup("DELETE FROM t0 WHERE id = ?1");
        st.nparams = 1;
        if (rng_pct(r, 70)) {
            st.params[0].kind = PK_INT;
            st.params[0].iv = 1 + (int64_t)rng_u32(r, (uint32_t)(t->next_id + 2));
        } else {
            st.params[0] = make_adv_param(g, CT_INT, 0, 0);
        }
        trace_push(tr, st);
        return;
    }

    /* Occasionally delete from FK parent tp */
    if (g->fk_on && rng_pct(r, 15)) {
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "DELETE FROM tp WHERE id = ");
        sb_put_i64(&sb, 1 + (int64_t)rng_u32(r, 4));
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, SF_IS_DML);
        free(sql);
        return;
    }

    StrBuf sb;
    sb_init(&sb);
    sb_puts(&sb, "DELETE FROM ");
    sb_puts(&sb, t->name);
    if (rng_pct(r, 50)) {
        sb_puts(&sb, " WHERE id = ");
        sb_put_i64(&sb, 1 + (int64_t)rng_u32(r, (uint32_t)(t->next_id + 2)));
    } else if (rng_pct(r, 85)) {
        sb_puts(&sb, " WHERE ");
        emit_pred(g, t, 1, &sb);
    }
    if (has_f(g->feat, F_RETURNING) && rng_pct(r, 18)) {
        sb_puts(&sb, " RETURNING id");
    }
    char *sql = sb_take(&sb);
    trace_push_sql(tr, sql, SF_IS_DML);
    free(sql);
}

typedef struct {
    int has_part;
    int has_ord;
    int ord_count;
    int unique_ord;
    int ord_ci;
    int has_frame;
} WinSpecInfo;

static int pick_win_col(GenState *g, const GenTable *t, int prefer_non_pk) {
    Rng *r = &g->rng;
    if (prefer_non_pk && t->ncols > 1 && rng_pct(r, 80)) {
        return 1 + (int)rng_u32(r, (uint32_t)(t->ncols - 1));
    }
    return (int)rng_u32(r, (uint32_t)t->ncols);
}

static int pick_win_ord_col(GenState *g, const GenTable *t, int prefer_numeric) {
    Rng *r = &g->rng;
    if (prefer_numeric && t->ncols > 1 && rng_pct(r, 75)) {
        int cands[MAX_COLS];
        int nc = 0;
        for (int i = 1; i < t->ncols; i++) {
            if (t->types[i] == CT_INT || t->types[i] == CT_REAL) cands[nc++] = i;
        }
        if (nc > 0) return cands[rng_u32(r, (uint32_t)nc)];
    }
    return pick_win_col(g, t, 1);
}

static void emit_win_offset(GenState *g, StrBuf *sb) {
    static const int64_t OFFS[] = { 0, 1, 2, 5, 10 };
    sb_put_i64(sb, OFFS[rng_u32(&g->rng, (uint32_t)(sizeof(OFFS) / sizeof(OFFS[0])))]);
}

static void emit_win_bound(GenState *g, int kind, StrBuf *sb) {
    /* 0: UNBOUNDED PRECEDING, 1: N PRECEDING, 2: CURRENT ROW, 3: N FOLLOWING, 4: UNBOUNDED FOLLOWING */
    if (kind == 0) sb_puts(sb, "UNBOUNDED PRECEDING");
    else if (kind == 1) { emit_win_offset(g, sb); sb_puts(sb, " PRECEDING"); }
    else if (kind == 2) sb_puts(sb, "CURRENT ROW");
    else if (kind == 3) { emit_win_offset(g, sb); sb_puts(sb, " FOLLOWING"); }
    else sb_puts(sb, "UNBOUNDED FOLLOWING");
}

static void emit_win_frame(GenState *g, int allow_rows, int allow_range_off, StrBuf *sb) {
    Rng *r = &g->rng;
    int unit = allow_rows ? (int)rng_u32(r, 3) : (1 + (int)rng_u32(r, 2));
    if (unit == 0) sb_puts(sb, "ROWS ");
    else if (unit == 1) sb_puts(sb, "RANGE ");
    else sb_puts(sb, "GROUPS ");

    int use_between = rng_pct(r, 65);
    if (unit == 1 && !allow_range_off) {
        if (!use_between) {
            emit_win_bound(g, rng_pct(r, 50) ? 0 : 2, sb);
        } else {
            static const int PAIRS[4][2] = { { 0, 2 }, { 0, 4 }, { 2, 2 }, { 2, 4 } };
            uint32_t pi = rng_u32(r, 4);
            sb_puts(sb, "BETWEEN ");
            emit_win_bound(g, PAIRS[pi][0], sb);
            sb_puts(sb, " AND ");
            emit_win_bound(g, PAIRS[pi][1], sb);
        }
    } else if (!use_between) {
        emit_win_bound(g, (int)rng_u32(r, 3), sb);
    } else {
        int s = (int)rng_u32(r, 4);
        int elo = s < 1 ? 1 : s;
        int e = elo + (int)rng_u32(r, (uint32_t)(5 - elo));
        sb_puts(sb, "BETWEEN ");
        emit_win_bound(g, s, sb);
        sb_puts(sb, " AND ");
        emit_win_bound(g, e, sb);
    }

    if (rng_pct(r, 55)) {
        static const char *const EXCL[4] = {
            " EXCLUDE NO OTHERS",
            " EXCLUDE CURRENT ROW",
            " EXCLUDE GROUP",
            " EXCLUDE TIES"
        };
        sb_puts(sb, EXCL[rng_u32(r, 4)]);
    }
}

static void emit_win_part(GenState *g, const GenTable *t, StrBuf *sb) {
    Rng *r = &g->rng;
    int c1 = pick_win_col(g, t, 1);
    sb_puts(sb, "PARTITION BY ");
    sb_puts(sb, t->cols[c1]);
    if (has_f(g->feat, F_COLLATE) && t->types[c1] == CT_TEXT && rng_pct(r, 40)) {
        sb_puts(sb, " COLLATE NOCASE");
    }
    if (t->ncols >= 2 && rng_pct(r, 30)) {
        int c2 = pick_win_col(g, t, 1);
        if (c2 == c1) c2 = (c1 + 1) % t->ncols;
        sb_puts(sb, ", ");
        sb_puts(sb, t->cols[c2]);
        if (has_f(g->feat, F_COLLATE) && t->types[c2] == CT_TEXT && rng_pct(r, 40)) {
            sb_puts(sb, " COLLATE NOCASE");
        }
    }
}

static void emit_win_ord(GenState *g, const GenTable *t, int want_unique,
                         int want_single_for_range, WinSpecInfo *info, StrBuf *sb) {
    Rng *r = &g->rng;
    int ci = (want_unique && want_single_for_range && !t->comp_pk)
                 ? 0
                 : pick_win_ord_col(g, t, want_single_for_range && !want_unique);
    int single_pk = (ci == 0 && !t->comp_pk);
    sb_puts(sb, "ORDER BY ");
    sb_puts(sb, t->cols[ci]);
    if (has_f(g->feat, F_COLLATE) && t->types[ci] == CT_TEXT && rng_pct(r, 45)) {
        sb_puts(sb, " COLLATE NOCASE");
    }
    sb_puts(sb, rng_pct(r, 50) ? " DESC" : " ASC");
    if (rng_pct(r, 45)) {
        sb_puts(sb, rng_pct(r, 50) ? " NULLS FIRST" : " NULLS LAST");
    }
    if (want_unique && !single_pk) {
        sb_puts(sb, ", ");
        emit_pk_order(t, sb);
        info->ord_count = 1 + t->pk_count;
        info->unique_ord = 1;
    } else {
        info->ord_count = 1;
        info->unique_ord = single_pk ? 1 : 0;
    }
    info->has_ord = 1;
    info->ord_ci = ci;
}

static void emit_window_spec(GenState *g, const GenTable *t, int want_part, int want_ord,
                             int want_unique, int want_frame, const char *base_name,
                             const WinSpecInfo *base_info, WinSpecInfo *out, StrBuf *sb) {
    Rng *r = &g->rng;
    int sep = 0;
    memset(out, 0, sizeof(*out));
    out->ord_ci = -1;
    if (base_name && base_info) {
        *out = *base_info;
        sb_puts(sb, base_name);
        sep = 1;
        want_part = 0;
        if (base_info->has_ord) want_ord = 0;
    }
    if (want_part) {
        if (sep) sb_putc(sb, ' ');
        emit_win_part(g, t, sb);
        out->has_part = 1;
        sep = 1;
    }
    if (want_ord) {
        if (sep) sb_putc(sb, ' ');
        int want_single = want_frame && rng_pct(r, 35) && (!want_unique || !t->comp_pk);
        emit_win_ord(g, t, want_unique, want_single, out, sb);
        sep = 1;
    }
    if (want_frame) {
        if (sep) sb_putc(sb, ' ');
        emit_win_frame(g, out->unique_ord, out->ord_count == 1, sb);
        out->has_frame = 1;
    }
}

static void pick_win_shape(GenState *g, int *want_part, int *want_ord,
                           int *want_unique, int *want_frame) {
    Rng *r = &g->rng;
    uint32_t k = rng_u32(r, 100);
    if (k < 12) {
        *want_part = 0; *want_ord = 0; *want_unique = 0; *want_frame = 0;
    } else if (k < 24) {
        *want_part = 1; *want_ord = 0; *want_unique = 0; *want_frame = rng_pct(r, 25);
    } else {
        *want_part = rng_pct(r, 60);
        *want_ord = 1;
        *want_unique = rng_pct(r, 65);
        *want_frame = rng_pct(r, 60);
    }
}

static void emit_win_fn_call(GenState *g, const GenTable *t, const WinSpecInfo *info,
                             int *has_float, StrBuf *sb) {
    Rng *r = &g->rng;
    int fn = 0;
    if (info->unique_ord) {
        fn = (info->has_frame && rng_pct(r, 70)) ? (8 + (int)rng_u32(r, 10)) : (int)rng_u32(r, 18);
    } else {
        /* Restrict tied/unordered specs to peer-order-invariant functions so ref mode cannot flake. */
        int allow_ord_num = info->has_ord && info->ord_count == 1 && info->ord_ci >= 0 &&
                            t->types[info->ord_ci] != CT_TEXT && t->types[info->ord_ci] != CT_BLOB;
        if (info->has_frame && rng_pct(r, 75)) {
            static const int F_ALL[5] = { 11, 12, 13, 14, 17 };
            fn = F_ALL[rng_u32(r, allow_ord_num ? 5u : 2u)];
        } else {
            static const int P_ALL[9] = { 1, 2, 3, 4, 11, 12, 13, 14, 17 };
            fn = P_ALL[rng_u32(r, allow_ord_num ? 9u : 6u)];
        }
    }

    switch (fn) {
        case 0: sb_puts(sb, "row_number()"); break;
        case 1: sb_puts(sb, "rank()"); break;
        case 2: sb_puts(sb, "dense_rank()"); break;
        case 3: sb_puts(sb, "percent_rank()"); *has_float = 1; break;
        case 4: sb_puts(sb, "cume_dist()"); *has_float = 1; break;
        case 5:
            sb_puts(sb, "ntile(");
            sb_put_i64(sb, 1 + (int64_t)rng_u32(r, 5));
            sb_putc(sb, ')');
            break;
        case 6:
        case 7: {
            int ci = pick_win_col(g, t, 1);
            uint32_t arity = 1 + rng_u32(r, 3);
            sb_puts(sb, fn == 6 ? "lag(" : "lead(");
            sb_puts(sb, t->cols[ci]);
            if (arity >= 2) {
                sb_puts(sb, ", ");
                sb_put_i64(sb, (int64_t)rng_u32(r, 4));
            }
            if (arity == 3) {
                uint32_t dk = rng_u32(r, 5);
                sb_puts(sb, ", ");
                if (dk == 0) sb_puts(sb, "NULL");
                else if (dk == 1) sb_puts(sb, "-1");
                else if (dk == 2) sb_puts(sb, "0");
                else if (dk == 3) sb_puts(sb, "'none'");
                else sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            }
            sb_putc(sb, ')');
            break;
        }
        case 8:
            sb_puts(sb, "first_value(");
            sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            sb_putc(sb, ')');
            break;
        case 9:
            sb_puts(sb, "last_value(");
            sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            sb_putc(sb, ')');
            break;
        case 10:
            sb_puts(sb, "nth_value(");
            sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            sb_puts(sb, ", ");
            sb_put_i64(sb, 1 + (int64_t)rng_u32(r, 4));
            sb_putc(sb, ')');
            break;
        case 11: sb_puts(sb, "count(*)"); break;
        case 12:
            sb_puts(sb, "count(");
            sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            sb_putc(sb, ')');
            break;
        case 13:
        case 14:
        case 17: {
            int ci = info->unique_ord ? pick_win_col(g, t, 1) : info->ord_ci;
            sb_puts(sb, fn == 13 ? "sum(" : (fn == 14 ? "total(" : "avg("));
            sb_puts(sb, t->cols[ci]);
            sb_putc(sb, ')');
            *has_float = 1;
            break;
        }
        case 15:
            sb_puts(sb, "min(");
            sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            sb_putc(sb, ')');
            break;
        default:
            sb_puts(sb, "max(");
            sb_puts(sb, t->cols[pick_win_col(g, t, 1)]);
            sb_putc(sb, ')');
            break;
    }

    if (fn >= 11 && rng_pct(r, 40)) {
        sb_puts(sb, " FILTER (WHERE ");
        emit_pred(g, t, 0, sb);
        sb_putc(sb, ')');
    }
}

static void emit_inline_win_item(GenState *g, const GenTable *t, int alias_idx,
                                 int *has_float, StrBuf *sb) {
    int wp = 0, wo = 0, wu = 0, wf = 0;
    WinSpecInfo info;
    StrBuf spec;
    char alias[16];
    sb_init(&spec);
    pick_win_shape(g, &wp, &wo, &wu, &wf);
    emit_window_spec(g, t, wp, wo, wu, wf, NULL, NULL, &info, &spec);
    sb_puts(sb, ", ");
    emit_win_fn_call(g, t, &info, has_float, sb);
    sb_puts(sb, " OVER (");
    if (spec.data) sb_puts(sb, spec.data);
    snprintf(alias, sizeof(alias), ") AS _w%d", alias_idx);
    sb_puts(sb, alias);
    sb_free(&spec);
}

static void emit_named_win_item(GenState *g, const GenTable *t, const char *wname,
                                const WinSpecInfo *info, int alias_idx,
                                int *has_float, StrBuf *sb) {
    char alias[24];
    sb_puts(sb, ", ");
    emit_win_fn_call(g, t, info, has_float, sb);
    snprintf(alias, sizeof(alias), " OVER %s AS _w%d", wname, alias_idx);
    sb_puts(sb, alias);
}

static void gen_window_select(GenState *g, Trace *tr, const GenTable *t) {
    Rng *r = &g->rng;
    StrBuf sb, w1_sb, w2_sb;
    WinSpecInfo i1, i2;
    int flt = 0;
    int mode = (int)rng_u32(r, 100);
    int nwin = mode < 55 ? 0 : (mode < 78 ? 1 : 2);

    sb_init(&sb);
    sb_init(&w1_sb);
    sb_init(&w2_sb);
    memset(&i1, 0, sizeof(i1));
    memset(&i2, 0, sizeof(i2));

    if (nwin == 1) {
        int wp = 0, wo = 0, wu = 0, wf = 0;
        pick_win_shape(g, &wp, &wo, &wu, &wf);
        emit_window_spec(g, t, wp, wo, wu, wf, NULL, NULL, &i1, &w1_sb);
    } else if (nwin == 2) {
        if (rng_pct(r, 60)) {
            emit_window_spec(g, t, 1, 0, 0, 0, NULL, NULL, &i1, &w1_sb);
            emit_window_spec(g, t, 0, 1, rng_pct(r, 65), rng_pct(r, 60), "w1", &i1, &i2, &w2_sb);
        } else {
            int wu = rng_pct(r, 65);
            emit_window_spec(g, t, rng_pct(r, 60), 1, wu, 0, NULL, NULL, &i1, &w1_sb);
            emit_window_spec(g, t, 0, 0, i1.unique_ord, 1, "w1", &i1, &i2, &w2_sb);
        }
    }

    sb_puts(&sb, "SELECT ");
    sb_puts(&sb, t->cols[0]);
    if (t->comp_pk && t->pk_count >= 2) {
        sb_puts(&sb, ", ");
        sb_puts(&sb, t->cols[1]);
    }

    if (nwin == 0) {
        int nexpr = 1 + (int)rng_u32(r, 3);
        for (int i = 0; i < nexpr; i++) emit_inline_win_item(g, t, i, &flt, &sb);
    } else if (nwin == 1) {
        int ai = 0;
        emit_named_win_item(g, t, "w1", &i1, ai++, &flt, &sb);
        if (rng_pct(r, 60)) emit_named_win_item(g, t, "w1", &i1, ai++, &flt, &sb);
        if (rng_pct(r, 35)) emit_inline_win_item(g, t, ai++, &flt, &sb);
    } else {
        /* Reference both w1 and w2 directly so no WINDOW definition is unused. */
        emit_named_win_item(g, t, "w1", &i1, 0, &flt, &sb);
        emit_named_win_item(g, t, "w2", &i2, 1, &flt, &sb);
        if (rng_pct(r, 45)) {
            if (rng_pct(r, 30)) emit_named_win_item(g, t, "w1", &i1, 2, &flt, &sb);
            else emit_named_win_item(g, t, "w2", &i2, 2, &flt, &sb);
        }
    }

    sb_puts(&sb, " FROM ");
    sb_puts(&sb, t->name);
    if (rng_pct(r, 45)) {
        sb_puts(&sb, " WHERE ");
        emit_pred(g, t, 0, &sb);
    }
    if (nwin >= 1) {
        sb_puts(&sb, " WINDOW w1 AS (");
        if (w1_sb.data) sb_puts(&sb, w1_sb.data);
        sb_putc(&sb, ')');
        if (nwin == 2) {
            sb_puts(&sb, ", w2 AS (");
            if (w2_sb.data) sb_puts(&sb, w2_sb.data);
            sb_putc(&sb, ')');
        }
    }

    sb_puts(&sb, " ORDER BY ");
    if (rng_pct(r, 40)) {
        if (!flt && rng_pct(r, 35)) {
            sb_puts(&sb, "_w0");
        } else {
            sb_puts(&sb, t->cols[pick_win_col(g, t, 1)]);
        }
        sb_puts(&sb, rng_pct(r, 50) ? " DESC" : " ASC");
        if (rng_pct(r, 40)) {
            sb_puts(&sb, rng_pct(r, 50) ? " NULLS FIRST" : " NULLS LAST");
        }
        sb_puts(&sb, ", ");
    }
    emit_pk_order(t, &sb);

    if (rng_pct(r, 35)) {
        sb_puts(&sb, " LIMIT ");
        sb_put_i64(&sb, (int64_t)rng_u32(r, 7));
        if (rng_pct(r, 45)) {
            sb_puts(&sb, " OFFSET ");
            sb_put_i64(&sb, (int64_t)rng_u32(r, 4));
        }
    }

    char *sql = sb_take(&sb);
    trace_push_sql(tr, sql, SF_ORDERED | (flt ? SF_FLOAT_ARITH : 0));
    free(sql);
    sb_free(&w1_sb);
    sb_free(&w2_sb);
}

static void gen_select(GenState *g, Trace *tr) {
    Rng *r = &g->rng;
    uint64_t f = g->feat;
    GenTable *t = pick_table(g, 1);
    uint32_t pick = rng_u32(r, 16);

    /* 0..1: FastSelect / FastPoint bound point read on t0 (also hits try_step_resident!) */
    if (pick <= 1 && t->plain && has_f(f, F_BOUND)) {
        Stmt st;
        memset(&st, 0, sizeof(st));
        st.kind = ST_NORMAL;
        st.flags = SF_REUSE;
        uint32_t shape = rng_u32(r, 5);
        if (shape == 0) st.sql = xstrdup("SELECT ?1");
        else if (shape == 1) st.sql = xstrdup("SELECT v FROM t0 WHERE id = ?1");
        else if (shape == 2) st.sql = xstrdup("SELECT s FROM t0 WHERE id = ?1");
        else if (shape == 3) st.sql = xstrdup("SELECT id, k, v, s FROM t0 WHERE id = ?1");
        else st.sql = xstrdup("SELECT id, v, r, b FROM t0 WHERE ?1 = id");
        st.nparams = 1;
        if (shape == 0) {
            st.params[0] = make_adv_param(g, CT_TEXT, 0, 1);
        } else if (rng_pct(r, 65)) {
            st.params[0].kind = PK_INT;
            st.params[0].iv = 1 + (int64_t)rng_u32(r, (uint32_t)(t->next_id + 3));
        } else {
            st.params[0] = make_adv_param(g, CT_INT, 0, 0);
        }
        trace_push(tr, st);
        return;
    }

    /* 2: FastRange scan */
    if (pick == 2) {
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "SELECT ");
        emit_col_list(t, 4, &sb);
        sb_puts(&sb, " FROM ");
        sb_puts(&sb, t->name);
        if (rng_pct(r, 40)) {
            sb_puts(&sb, " WHERE id BETWEEN 1 AND 8");
        }
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        return;
    }

    /* 3: FastCountStar / count(*) */
    if (pick == 3) {
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "SELECT count(*) FROM ");
        sb_puts(&sb, t->name);
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        return;
    }

    /* 4..5: FastAgg / group_scan / GROUP BY / HAVING / FILTER */
    if (pick <= 5 && has_f(f, F_AGG)) {
        StrBuf sb;
        sb_init(&sb);
        int grouped = rng_pct(r, 55) && t->ncols >= 3;
        int flt = 0;
        if (grouped) {
            sb_puts(&sb, "SELECT k, count(*), count(v), sum(v), min(v), max(v)");
            if (rng_pct(r, 35)) { sb_puts(&sb, ", avg(v)"); flt = 1; }
            if (rng_pct(r, 25)) sb_puts(&sb, ", count(*) FILTER (WHERE v IS NOT NULL)");
            sb_puts(&sb, " FROM ");
            sb_puts(&sb, t->name);
            if (rng_pct(r, 45)) { sb_puts(&sb, " WHERE "); emit_pred(g, t, 1, &sb); }
            sb_puts(&sb, " GROUP BY k");
            if (rng_pct(r, 30)) sb_puts(&sb, " HAVING count(*) >= 1");
            sb_puts(&sb, " ORDER BY k ASC");
            char *sql = sb_take(&sb);
            trace_push_sql(tr, sql, SF_ORDERED | (flt ? SF_FLOAT_ARITH : 0));
            free(sql);
        } else {
            sb_puts(&sb, "SELECT count(*), count(v), min(v), max(v)");
            if (rng_pct(r, 40)) { sb_puts(&sb, ", sum(v)"); }
            if (rng_pct(r, 30)) { sb_puts(&sb, ", avg(r)"); flt = 1; }
            if (rng_pct(r, 25)) sb_puts(&sb, ", count(v) FILTER (WHERE k > 0)");
            sb_puts(&sb, " FROM ");
            sb_puts(&sb, t->name);
            if (rng_pct(r, 50)) { sb_puts(&sb, " WHERE "); emit_pred(g, t, 1, &sb); }
            char *sql = sb_take(&sb);
            trace_push_sql(tr, sql, flt ? SF_FLOAT_ARITH : 0);
            free(sql);
        }
        return;
    }

    /* 6..7: FastTopK (ORDER BY ... NULLS FIRST/LAST LIMIT ... OFFSET ...) with tie-breaker */
    if (pick <= 7 && has_f(f, F_TOPK)) {
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "SELECT id, k, v FROM ");
        sb_puts(&sb, t->name);
        if (rng_pct(r, 45)) { sb_puts(&sb, " WHERE "); emit_pred(g, t, 1, &sb); }
        int ci = (int)rng_u32(r, (uint32_t)(t->ncols < 4 ? t->ncols : 4));
        sb_puts(&sb, " ORDER BY ");
        sb_puts(&sb, t->cols[ci]);
        sb_puts(&sb, rng_pct(r, 50) ? " DESC" : " ASC");
        if (rng_pct(r, 45)) {
            sb_puts(&sb, rng_pct(r, 50) ? " NULLS FIRST" : " NULLS LAST");
        }
        sb_puts(&sb, ", ");
        emit_pk_order(t, &sb);
        sb_puts(&sb, " LIMIT ");
        sb_put_i64(&sb, 1 + (int64_t)rng_u32(r, 5));
        if (rng_pct(r, 45)) {
            sb_puts(&sb, " OFFSET ");
            sb_put_i64(&sb, (int64_t)rng_u32(r, 3));
        }
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, SF_ORDERED);
        free(sql);
        return;
    }

    /* 8: View */
    if (pick == 8 && g->has_view) {
        trace_push_sql(tr, "SELECT id, k, v FROM v0 ORDER BY id ASC, k ASC", 0);
        return;
    }

    /* 9: Non-recursive CTE */
    if (pick == 9 && has_f(f, F_CTE)) {
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "WITH c(a, b) AS (SELECT id, v FROM ");
        sb_puts(&sb, t->name);
        sb_puts(&sb, " WHERE ");
        emit_pred(g, t, 0, &sb);
        sb_puts(&sb, ") SELECT a, b FROM c ORDER BY a ASC, b ASC");
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        return;
    }

    /* 10: Compound (UNION / UNION ALL / INTERSECT / EXCEPT) */
    if (pick == 10 && has_f(f, F_COMPOUND)) {
        static const char *const OPS[] = { "UNION", "UNION ALL", "INTERSECT", "EXCEPT" };
        StrBuf sb;
        sb_init(&sb);
        sb_puts(&sb, "SELECT id, v FROM ");
        sb_puts(&sb, t->name);
        sb_puts(&sb, " WHERE k >= 0 ");
        sb_puts(&sb, OPS[rng_u32(r, 4)]);
        sb_puts(&sb, " SELECT id, v FROM ");
        sb_puts(&sb, t->name);
        sb_puts(&sb, " WHERE v IS NOT NULL");
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        return;
    }

    /* 11: Subquery (IN / EXISTS / scalar) */
    if (pick == 11 && has_f(f, F_SUBQUERY)) {
        GenTable *t2 = pick_table(g, 0);
        StrBuf sb;
        sb_init(&sb);
        uint32_t sk = rng_u32(r, 3);
        if (sk == 0) {
            sb_puts(&sb, "SELECT id, v FROM ");
            sb_puts(&sb, t->name);
            sb_puts(&sb, " WHERE v IN (SELECT v FROM ");
            sb_puts(&sb, t2->name);
            sb_puts(&sb, ")");
        } else if (sk == 1) {
            sb_puts(&sb, "SELECT id, v FROM ");
            sb_puts(&sb, t->name);
            sb_puts(&sb, " AS o WHERE EXISTS (SELECT 1 FROM ");
            sb_puts(&sb, t2->name);
            sb_puts(&sb, " AS i WHERE i.id = o.id)");
        } else {
            sb_puts(&sb, "SELECT id, (SELECT max(v) FROM ");
            sb_puts(&sb, t2->name);
            sb_puts(&sb, ") FROM ");
            sb_puts(&sb, t->name);
        }
        char *sql = sb_take(&sb);
        trace_push_sql(tr, sql, 0);
        free(sql);
        return;
    }

    /* 12..13: Window functions (OVER / WINDOW / frames / EXCLUDE) */
    if ((pick == 12 || pick == 13) && has_f(f, F_WINDOW)) {
        gen_window_select(g, tr, t);
        return;
    }

    /* 14..15: General filtered SELECT */
    StrBuf sb;
    sb_init(&sb);
    sb_puts(&sb, rng_pct(r, 20) ? "SELECT DISTINCT " : "SELECT ");
    emit_col_list(t, t->ncols, &sb);
    sb_puts(&sb, " FROM ");
    sb_puts(&sb, t->name);
    if (rng_pct(r, 80)) {
        sb_puts(&sb, " WHERE ");
        emit_pred(g, t, 1, &sb);
    }
    char *sql = sb_take(&sb);
    trace_push_sql(tr, sql, 0);
    free(sql);
}

static void gen_tlp_stmt(GenState *g, Trace *tr) {
    GenTable *t = pick_table(g, 0);
    StrBuf cols, pred, base, part;
    sb_init(&cols); sb_init(&pred); sb_init(&base); sb_init(&part);
    int bc = t->base_ncols > 0 ? t->base_ncols : t->ncols;
    int n = 1 + (int)rng_u32(&g->rng, (uint32_t)(bc < 4 ? bc : 4));
    emit_col_list(t, n, &cols);
    emit_pred_cols(g, t, 1, bc, &pred);

    sb_puts(&base, "SELECT "); sb_puts(&base, cols.data);
    sb_puts(&base, " FROM "); sb_puts(&base, t->name);

    sb_puts(&part, "SELECT "); sb_puts(&part, cols.data);
    sb_puts(&part, " FROM "); sb_puts(&part, t->name);
    sb_puts(&part, " WHERE ("); sb_puts(&part, pred.data); sb_puts(&part, ") UNION ALL ");
    sb_puts(&part, "SELECT "); sb_puts(&part, cols.data);
    sb_puts(&part, " FROM "); sb_puts(&part, t->name);
    sb_puts(&part, " WHERE NOT ("); sb_puts(&part, pred.data); sb_puts(&part, ") UNION ALL ");
    sb_puts(&part, "SELECT "); sb_puts(&part, cols.data);
    sb_puts(&part, " FROM "); sb_puts(&part, t->name);
    sb_puts(&part, " WHERE ("); sb_puts(&part, pred.data); sb_puts(&part, ") IS NULL");

    Stmt st;
    memset(&st, 0, sizeof(st));
    st.kind = ST_TLP;
    st.sql = sb_take(&base);
    st.tlp_sql = sb_take(&part);
    trace_push(tr, st);

    sb_free(&cols); sb_free(&pred);
}

static void gen_txn_or_ddl(GenState *g, Trace *tr) {
    Rng *r = &g->rng;
    uint64_t f = g->feat;

    if (has_f(f, F_TXN) && rng_pct(r, 70)) {
        if (!g->in_txn && g->sp_depth == 0) {
            if (rng_pct(r, 65)) {
                trace_push_sql(tr, "BEGIN", SF_IS_BEGIN);
                g->in_txn = 1;
            } else {
                trace_push_sql(tr, "SAVEPOINT sp1", SF_IS_SAVEPOINT);
                g->sp_depth = 1;
            }
        } else if (g->sp_depth > 0 && rng_pct(r, 60)) {
            uint32_t act = rng_u32(r, 3);
            if (act == 0) {
                trace_push_sql(tr, g->sp_depth == 1 ? "ROLLBACK TO sp1" : "ROLLBACK TO sp2", 0);
            } else if (act == 1) {
                trace_push_sql(tr, g->sp_depth == 1 ? "RELEASE sp1" : "RELEASE sp2", SF_IS_REL_SP);
                g->sp_depth--;
            } else if (g->sp_depth == 1) {
                trace_push_sql(tr, "SAVEPOINT sp2", SF_IS_SAVEPOINT);
                g->sp_depth = 2;
            }
        } else if (g->in_txn) {
            if (rng_pct(r, 30) && g->sp_depth == 0) {
                trace_push_sql(tr, "SAVEPOINT sp1", SF_IS_SAVEPOINT);
                g->sp_depth = 1;
            } else if (rng_pct(r, 65)) {
                trace_push_sql(tr, "COMMIT", SF_IS_END_TX);
                g->in_txn = 0;
                g->sp_depth = 0;
            } else {
                trace_push_sql(tr, "ROLLBACK", SF_IS_END_TX);
                g->in_txn = 0;
                g->sp_depth = 0;
            }
        }
        return;
    }

    if (has_f(f, F_ALTER) && !g->in_txn && g->sp_depth == 0 && g->ntables >= 2 && g->tables[1].exists) {
        GenTable *t = &g->tables[1];
        if (t->ncols < MAX_COLS && rng_pct(r, 60)) {
            char cname[24];
            snprintf(cname, sizeof(cname), "c%d", ++g->col_seq);
            StrBuf sb;
            sb_init(&sb);
            sb_puts(&sb, "ALTER TABLE ");
            sb_puts(&sb, t->name);
            sb_puts(&sb, " ADD COLUMN ");
            sb_puts(&sb, cname);
            sb_puts(&sb, " INT");
            if (has_f(f, F_DEFAULT) && rng_pct(r, 50)) sb_puts(&sb, " DEFAULT 42");
            char *sql = sb_take(&sb);
            trace_push_sql(tr, sql, 0);
            free(sql);
            strcpy(t->cols[t->ncols], cname);
            t->types[t->ncols] = CT_INT;
            t->ncols++;
            return;
        }
        if (strcmp(t->name, "t1") == 0 && !g->has_view && g->trig_seq == 0 && rng_pct(r, 40)) {
            trace_push_sql(tr, "ALTER TABLE t1 RENAME TO t1r", 0);
            strcpy(t->name, "t1r");
            return;
        }
    }

    gen_select(g, tr);
}

static void generate_trace(uint64_t seed, size_t steps, int emit_tlp, Trace *tr) {
    GenState g;
    memset(&g, 0, sizeof(g));
    rng_seed(&g.rng, seed);

    /* Swarm-masked feature selection (~50% per bit, always enable a few core bits frequently) */
    uint64_t feat = 0;
    for (int b = 0; b <= 26; b++) {
        if (rng_pct(&g.rng, 55)) feat |= (1ULL << b);
    }
    /* Keep F_BOUND, F_AGG, F_TOPK, F_WINDOW on most seeds */
    if (rng_pct(&g.rng, 70)) feat |= F_BOUND;
    if (rng_pct(&g.rng, 60)) feat |= F_AGG | F_TOPK;
    if (rng_pct(&g.rng, 60)) feat |= F_WINDOW;
    int wal = has_f(feat, F_WAL) && rng_pct(&g.rng, 45);
    int file_backed = wal || (has_f(feat, F_FILE) && rng_pct(&g.rng, 35));
    g.feat = feat;

    trace_init(tr, seed, feat, file_backed, wal);
    add_initial_schema(&g, tr);

    for (size_t s = 0; s < steps; s++) {
        if (emit_tlp && rng_pct(&g.rng, 18)) {
            gen_tlp_stmt(&g, tr);
            continue;
        }
        uint32_t w = rng_u32(&g.rng, 100);
        if (w < 26) gen_insert(&g, tr);
        else if (w < 42) gen_update(&g, tr);
        else if (w < 54) gen_delete(&g, tr);
        else if (w < 86) gen_select(&g, tr);
        else gen_txn_or_ddl(&g, tr);
    }

    /* Close any open transaction so integrity_check runs on committed state */
    while (g.sp_depth > 0) {
        trace_push_sql(tr, g.sp_depth == 1 ? "RELEASE sp1" : "RELEASE sp2", SF_IS_REL_SP);
        g.sp_depth--;
    }
    if (g.in_txn) {
        trace_push_sql(tr, "COMMIT", SF_IS_END_TX);
        g.in_txn = 0;
    }
}

/* ---------------- 2-level deterministic ddmin shrinker ---------------- */

typedef struct {
    const SqliteApi *bs;
    const SqliteApi *ref;
    OracleKind oracle;
    MismatchClass target_cls;
    size_t probes;
    size_t max_probes;
} ShrinkCtx;

static int test_mask(ShrinkCtx *ctx, const Trace *cur, const uint8_t *keep, Failure *last_fail) {
    if (ctx->probes >= ctx->max_probes) return 0;
    ctx->probes++;
    Trace sub;
    trace_init(&sub, cur->seed, cur->features, cur->file_backed, cur->wal_mode);
    for (size_t i = 0; i < cur->len; i++) {
        if (keep[i]) trace_push(&sub, stmt_clone(&cur->items[i]));
    }
    Failure f;
    int rc = run_oracle(ctx->oracle, ctx->bs, ctx->ref, &sub, NULL, &f);
    trace_free(&sub);
    if (rc != 0 && f.oracle == ctx->oracle && f.cls == ctx->target_cls) {
        if (last_fail) *last_fail = f;
        return 1;
    }
    return 0;
}

static void apply_mask(Trace *cur, const uint8_t *keep) {
    size_t w = 0;
    for (size_t i = 0; i < cur->len; i++) {
        if (keep[i]) {
            if (w != i) cur->items[w] = cur->items[i];
            w++;
        } else {
            stmt_free(&cur->items[i]);
        }
    }
    cur->len = w;
}

static int try_replace_sql(ShrinkCtx *ctx, Trace *cur, size_t idx, const char *new_sql, Failure *last_fail) {
    if (ctx->probes >= ctx->max_probes) return 0;
    char *old = cur->items[idx].sql;
    if (strcmp(old, new_sql) == 0) return 0;
    ctx->probes++;
    cur->items[idx].sql = xstrdup(new_sql);
    Failure f;
    int rc = run_oracle(ctx->oracle, ctx->bs, ctx->ref, cur, NULL, &f);
    if (rc != 0 && f.oracle == ctx->oracle && f.cls == ctx->target_cls) {
        free(old);
        if (last_fail) *last_fail = f;
        return 1;
    }
    free(cur->items[idx].sql);
    cur->items[idx].sql = old;
    return 0;
}

static void shrink_trace(const SqliteApi *bs, const SqliteApi *ref, const Trace *orig,
                         const Failure *init_fail, Trace *out, Failure *out_fail, size_t *out_probes) {
    trace_init(out, orig->seed, orig->features, orig->file_backed, orig->wal_mode);
    /* Trim statements strictly past the failing step (unless failure happened during dump/integrity) */
    size_t limit = orig->len;
    if (init_fail->step_idx < orig->len) limit = init_fail->step_idx + 1;
    for (size_t i = 0; i < limit; i++) trace_push(out, stmt_clone(&orig->items[i]));
    *out_fail = *init_fail;

    ShrinkCtx ctx;
    ctx.bs = bs;
    ctx.ref = ref;
    ctx.oracle = init_fail->oracle;
    ctx.target_cls = init_fail->cls;
    ctx.probes = 0;
    ctx.max_probes = 600;

    /* Verify trimmed prefix still reproduces; if not, keep full trace */
    {
        Failure f;
        int rc = run_oracle(ctx.oracle, bs, ref, out, NULL, &f);
        ctx.probes++;
        if (rc == 0 || f.oracle != ctx.oracle || f.cls != ctx.target_cls) {
            trace_free(out);
            trace_init(out, orig->seed, orig->features, orig->file_backed, orig->wal_mode);
            for (size_t i = 0; i < orig->len; i++) trace_push(out, stmt_clone(&orig->items[i]));
        } else {
            *out_fail = f;
        }
    }

    uint8_t *keep = (uint8_t *)xmalloc(out->len ? out->len : 1);

    /* Level 1: Zeller ddmin chunk deletion */
    size_t n = 2;
    while (out->len >= 2 && ctx.probes < ctx.max_probes) {
        int reduced = 0;
        size_t chunk = (out->len + n - 1) / n;

        /* Try keeping a single chunk when n > 2 */
        if (n > 2) {
            for (size_t i = 0; i < n && ctx.probes < ctx.max_probes; i++) {
                size_t lo = i * chunk;
                size_t hi = lo + chunk;
                if (lo >= out->len) break;
                if (hi > out->len) hi = out->len;
                memset(keep, 0, out->len);
                memset(keep + lo, 1, hi - lo);
                if (test_mask(&ctx, out, keep, out_fail)) {
                    apply_mask(out, keep);
                    n = 2;
                    reduced = 1;
                    break;
                }
            }
        }
        if (reduced) continue;

        /* Try deleting each chunk (keep complement) */
        for (size_t i = 0; i < n && ctx.probes < ctx.max_probes; i++) {
            size_t lo = i * chunk;
            size_t hi = lo + chunk;
            if (lo >= out->len) break;
            if (hi > out->len) hi = out->len;
            if (hi - lo == out->len) continue;
            memset(keep, 1, out->len);
            memset(keep + lo, 0, hi - lo);
            if (test_mask(&ctx, out, keep, out_fail)) {
                apply_mask(out, keep);
                n = (n > 2) ? (n - 1) : 2;
                reduced = 1;
                break;
            }
        }
        if (reduced) continue;
        if (n >= out->len) break;
        n = (n * 2 < out->len) ? (n * 2) : out->len;
    }

    /* Level 2a: 1-minimal single-statement + paired BEGIN/COMMIT or SAVEPOINT/RELEASE removal */
    int changed = 1;
    while (changed && ctx.probes < ctx.max_probes && out->len > 1) {
        changed = 0;
        for (size_t idx = out->len; idx > 0 && ctx.probes < ctx.max_probes; idx--) {
            size_t i = idx - 1;
            memset(keep, 1, out->len);
            keep[i] = 0;
            if (test_mask(&ctx, out, keep, out_fail)) {
                apply_mask(out, keep);
                changed = 1;
                break;
            }
            /* Paired BEGIN..COMMIT or SAVEPOINT..RELEASE */
            if ((out->items[i].flags & SF_IS_BEGIN) != 0) {
                for (size_t j = i + 1; j < out->len; j++) {
                    if ((out->items[j].flags & SF_IS_BEGIN) != 0) break;
                    if ((out->items[j].flags & SF_IS_END_TX) != 0) {
                        memset(keep, 1, out->len);
                        keep[i] = 0;
                        keep[j] = 0;
                        if (test_mask(&ctx, out, keep, out_fail)) {
                            apply_mask(out, keep);
                            changed = 1;
                        }
                        break;
                    }
                }
                if (changed) break;
            }
            if ((out->items[i].flags & SF_IS_SAVEPOINT) != 0) {
                int sp_depth = 1;
                for (size_t j = i + 1; j < out->len; j++) {
                    if ((out->items[j].flags & SF_IS_SAVEPOINT) != 0) sp_depth++;
                    else if ((out->items[j].flags & SF_IS_REL_SP) != 0) {
                        sp_depth--;
                        if (sp_depth == 0) {
                            memset(keep, 1, out->len);
                            keep[i] = 0;
                            keep[j] = 0;
                            if (test_mask(&ctx, out, keep, out_fail)) {
                                apply_mask(out, keep);
                                changed = 1;
                            }
                            break;
                        }
                    }
                }
                if (changed) break;
            }
        }
    }

    /* Level 2b: Clause/blob simplification on surviving statements */
    static const char *const STRIP_TOKENS[] = {
        " NULLS FIRST", " NULLS LAST", " DESC", " COLLATE NOCASE", " COLLATE RTRIM",
        " OR ABORT", " OR IGNORE", " OR REPLACE", " OR ROLLBACK", " DISTINCT"
    };
    for (size_t i = 0; i < out->len && ctx.probes < ctx.max_probes; i++) {
        if (out->items[i].kind != ST_NORMAL) continue;
        /* Try shortening 5 KiB overflow hex literal */
        char *hit = strstr(out->items[i].sql, g_overflow_hex);
        if (hit) {
            StrBuf sb;
            sb_init(&sb);
            sb_putn(&sb, out->items[i].sql, (size_t)(hit - out->items[i].sql));
            sb_puts(&sb, "X'deadbeef'");
            sb_puts(&sb, hit + strlen(g_overflow_hex));
            (void)try_replace_sql(&ctx, out, i, sb.data, out_fail);
            sb_free(&sb);
        }
        /* Try stripping optional SQL clauses */
        for (size_t t = 0; t < sizeof(STRIP_TOKENS) / sizeof(STRIP_TOKENS[0]); t++) {
            char *p = strstr(out->items[i].sql, STRIP_TOKENS[t]);
            if (!p) continue;
            StrBuf sb;
            sb_init(&sb);
            sb_putn(&sb, out->items[i].sql, (size_t)(p - out->items[i].sql));
            sb_puts(&sb, p + strlen(STRIP_TOKENS[t]));
            (void)try_replace_sql(&ctx, out, i, sb.data, out_fail);
            sb_free(&sb);
        }
        /* Also try shrinking overflow bound blob param */
        for (uint8_t k = 0; k < out->items[i].nparams && ctx.probes < ctx.max_probes; k++) {
            Param *pm = &out->items[i].params[k];
            if (pm->kind == PK_BLOB && pm->len > 16) {
                uint8_t *oldb = pm->bytes;
                size_t oldl = pm->len;
                pm->bytes = (uint8_t *)xmemdup(oldb, 4);
                pm->len = 4;
                Failure f;
                ctx.probes++;
                int rc = run_oracle(ctx.oracle, bs, ref, out, NULL, &f);
                if (rc != 0 && f.oracle == ctx.oracle && f.cls == ctx.target_cls) {
                    free(oldb);
                    *out_fail = f;
                } else {
                    free(pm->bytes);
                    pm->bytes = oldb;
                    pm->len = oldl;
                }
            }
        }
    }

    free(keep);
    if (out_probes) *out_probes = ctx.probes;
}

/* ---------------- Reproducer output ---------------- */

static int mkdir_p(const char *dir) {
    if (!dir || !*dir) return -1;
    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof(tmp), "%s", dir);
    if (n < 0 || (size_t)n >= sizeof(tmp)) return -1;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static void write_repro(FILE *fp, const Trace *orig, const Trace *shrunk,
                        const Failure *fail, size_t probes) {
    fprintf(fp, "-- diff_fuzz reproducer\n");
    fprintf(fp, "-- seed: %" PRIu64 " features: 0x%07" PRIx64 " file_backed: %d wal: %d\n",
            orig->seed, orig->features, orig->file_backed, orig->wal_mode);
    fprintf(fp, "-- signature: %s:%s\n", oracle_name(fail->oracle), mismatch_name(fail->cls));
    fprintf(fp, "-- shrunk: %zu -> %zu statements (%zu ddmin probes)\n",
            orig->len, shrunk->len, probes);
    fprintf(fp, "-- failing_step: %zu\n", fail->step_idx);
    fprintf(fp, "-- diff: %s\n", fail->detail);
    for (size_t i = 0; i < shrunk->len; i++) {
        const Stmt *st = &shrunk->items[i];
        if (st->nparams > 0) {
            StrBuf sb;
            sb_init(&sb);
            sb_puts(&sb, "-- bind");
            for (uint8_t k = 0; k < st->nparams; k++) {
                char tag[16];
                snprintf(tag, sizeof(tag), " ?%u=", (unsigned)(k + 1));
                sb_puts(&sb, tag);
                fmt_param(&st->params[k], &sb);
            }
            fprintf(fp, "%s\n", sb.data);
            sb_free(&sb);
        }
        if (st->kind == ST_TLP) {
            fprintf(fp, "-- TLP base:\n%s;\n", st->sql);
            fprintf(fp, "-- TLP partition:\n%s;\n", st->tlp_sql);
        } else {
            fprintf(fp, "%s;\n", st->sql);
        }
    }
}

/* ---------------- Built-in --selftest-mutate ---------------- */

static int run_selftest(const SqliteApi *bs, const char *repro_dir) {
    Trace tr;
    trace_init(&tr, 12345, F_AGG, 0, 0);
    trace_push_sql(&tr, "CREATE TABLE t(id INTEGER PRIMARY KEY, v INT)", 0);
    trace_push_sql(&tr, "CREATE TABLE noise(a INTEGER PRIMARY KEY, b TEXT)", 0);
    for (int i = 1; i <= 20; i++) {
        char buf[128];
        snprintf(buf, sizeof(buf), "INSERT INTO noise VALUES(%d, 'n%d')", i, i);
        trace_push_sql(&tr, buf, SF_IS_DML);
        snprintf(buf, sizeof(buf), "INSERT INTO t VALUES(%d, %d)", i, i * 10);
        trace_push_sql(&tr, buf, SF_IS_DML);
    }
    trace_push_sql(&tr, "INSERT INTO t VALUES(99, 42)", SF_IS_DML);
    trace_push_sql(&tr, "UPDATE noise SET b = 'x' WHERE a = 5", SF_IS_DML);
    trace_push_sql(&tr, "SELECT count(*) FROM noise", 0);
    trace_push_sql(&tr, "SELECT count(*) FROM t WHERE id = 99 /*mut*/", 0);
    trace_push_sql(&tr, "DELETE FROM noise WHERE a = 1", SF_IS_DML);
    trace_push_sql(&tr, "SELECT sum(v) FROM t", 0);
    /* Total = 2 + 40 + 6 = 48 statements */

    /* 1. Without mutation, must pass */
    g_selftest_mutate = 0;
    Failure clean_fail;
    if (run_fast_oracle(bs, &tr, NULL, &clean_fail) != 0) {
        fprintf(stderr, "selftest-mutate: FAIL (unmutated trace diverged: %s:%s %s)\n",
                oracle_name(clean_fail.oracle), mismatch_name(clean_fail.cls), clean_fail.detail);
        trace_free(&tr);
        return 1;
    }

    /* 2. With mutation, must catch and shrink to <= 6 statements */
    g_selftest_mutate = 1;
    Failure f;
    if (run_fast_oracle(bs, &tr, NULL, &f) == 0) {
        fprintf(stderr, "selftest-mutate: FAIL (missed injected mutation)\n");
        trace_free(&tr);
        return 1;
    }

    Trace shrunk;
    Failure sf;
    size_t probes = 0;
    shrink_trace(bs, NULL, &tr, &f, &shrunk, &sf, &probes);

    if (repro_dir && *repro_dir) {
        char path[PATH_MAX];
        int pn = snprintf(path, sizeof(path), "%s/selftest-%s-%s.sql",
                          repro_dir, oracle_name(sf.oracle), mismatch_name(sf.cls));
        if (mkdir_p(repro_dir) != 0 || pn < 0 || (size_t)pn >= sizeof(path)) {
            fprintf(stderr, "diff_fuzz: warning: could not prepare repro path in %s\n", repro_dir);
        } else {
            FILE *fp = fopen(path, "w");
            if (fp) {
                write_repro(fp, &tr, &shrunk, &sf, probes);
                fclose(fp);
            } else {
                fprintf(stderr, "diff_fuzz: warning: fopen(%s): %s\n", path, strerror(errno));
            }
        }
    }

    int ok = (shrunk.len <= 6 && sf.oracle == f.oracle && sf.cls == f.cls);
    printf("selftest-mutate: %s (orig=%zu shrunk=%zu probes=%zu sig=%s:%s)\n",
           ok ? "PASS" : "FAIL", tr.len, shrunk.len, probes,
           oracle_name(sf.oracle), mismatch_name(sf.cls));
    if (!ok) {
        write_repro(stderr, &tr, &shrunk, &sf, probes);
    }
    trace_free(&shrunk);
    trace_free(&tr);
    g_selftest_mutate = 0;
    return ok ? 0 : 1;
}

/* ---------------- CLI & main ---------------- */

typedef enum {
    MODE_ALL = 0,
    MODE_FAST = 1,
    MODE_REF = 2,
    MODE_TLP = 3
} RunMode;

static void usage(FILE *fp) {
    fprintf(fp,
        "Usage: diff_fuzz --bsqlite PATH [options]\n"
        "  --bsqlite PATH       Path to bsqlite libsqlite3 shared library (required)\n"
        "  --ref PATH           Path to stock libsqlite3 shared library (optional)\n"
        "  --mode M             Oracle mode: all|fast|ref|tlp (default: all)\n"
        "  --seeds N            Number of seeds to run (default: 100)\n"
        "  --steps N            Statements per seed (default: 50)\n"
        "  --seed U64           Starting PRNG seed (default: 1)\n"
        "  --max-failures N     Stop after N failures (default: 20)\n"
        "  --repro-dir DIR      Directory to write shrunk .sql reproducers\n"
        "  --selftest-mutate    Verify detector + ddmin shrinker on injected mutation\n"
        "  --verbose            Print extra progress information\n");
}

static uint64_t parse_u64(const char *s, const char *flag) {
    if (!s || !*s) {
        fprintf(stderr, "diff_fuzz: invalid integer for %s: %s\n", flag, s ? s : "");
        exit(2);
    }
    const char *p = s;
    while (isspace((unsigned char)*p)) p++;
    if (!*p || *p == '-') {
        fprintf(stderr, "diff_fuzz: invalid integer for %s: %s\n", flag, s);
        exit(2);
    }
    char *end = NULL;
    errno = 0;
    int base = (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) ? 16 : 10;
    unsigned long long v = strtoull(p, &end, base);
    if (errno != 0 || !end || end == p || *end != '\0') {
        fprintf(stderr, "diff_fuzz: invalid integer for %s: %s\n", flag, s);
        exit(2);
    }
    return (uint64_t)v;
}

static void record_failure(const SqliteApi *bs, const SqliteApi *ref, const Trace *tr,
                           const Failure *f, const char *repro_dir, int verbose, Stats *stats) {
    Trace shrunk;
    Failure sf;
    size_t probes = 0;
    shrink_trace(bs, ref, tr, f, &shrunk, &sf, &probes);
    stats->failures++;

    printf("FAIL #%" PRIu64 " seed=%" PRIu64 " sig=%s:%s shrunk=%zu->%zu diff=%s\n",
           stats->failures, tr->seed, oracle_name(sf.oracle), mismatch_name(sf.cls),
           tr->len, shrunk.len, sf.detail);
    if (verbose || shrunk.len <= 12) {
        write_repro(stdout, tr, &shrunk, &sf, probes);
    }
    if (repro_dir && *repro_dir) {
        char path[PATH_MAX];
        int pn = snprintf(path, sizeof(path), "%s/%s-%s-seed%" PRIu64 ".sql",
                          repro_dir, oracle_name(sf.oracle), mismatch_name(sf.cls), tr->seed);
        if (mkdir_p(repro_dir) != 0 || pn < 0 || (size_t)pn >= sizeof(path)) {
            fprintf(stderr, "diff_fuzz: warning: could not prepare repro path in %s\n", repro_dir);
        } else {
            FILE *fp = fopen(path, "w");
            if (fp) {
                write_repro(fp, tr, &shrunk, &sf, probes);
                fclose(fp);
            } else {
                fprintf(stderr, "diff_fuzz: warning: fopen(%s): %s\n", path, strerror(errno));
            }
        }
    }
    fflush(stdout);
    trace_free(&shrunk);
}

int main(int argc, char **argv) {
    const char *bs_path = NULL;
    const char *ref_path = NULL;
    const char *repro_dir = NULL;
    RunMode mode = MODE_ALL;
    uint64_t seeds = 100;
    uint64_t steps = 50;
    uint64_t start_seed = 1;
    uint64_t max_failures = 20;
    int selftest = 0;
    int verbose = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--bsqlite") == 0 && i + 1 < argc) bs_path = argv[++i];
        else if (strcmp(a, "--ref") == 0 && i + 1 < argc) ref_path = argv[++i];
        else if (strcmp(a, "--repro-dir") == 0 && i + 1 < argc) repro_dir = argv[++i];
        else if (strcmp(a, "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "all") == 0) mode = MODE_ALL;
            else if (strcmp(m, "fast") == 0) mode = MODE_FAST;
            else if (strcmp(m, "ref") == 0) mode = MODE_REF;
            else if (strcmp(m, "tlp") == 0) mode = MODE_TLP;
            else {
                fprintf(stderr, "diff_fuzz: unknown mode: %s\n", m);
                return 2;
            }
        }
        else if (strcmp(a, "--seeds") == 0 && i + 1 < argc) seeds = parse_u64(argv[++i], a);
        else if (strcmp(a, "--steps") == 0 && i + 1 < argc) steps = parse_u64(argv[++i], a);
        else if (strcmp(a, "--seed") == 0 && i + 1 < argc) start_seed = parse_u64(argv[++i], a);
        else if (strcmp(a, "--max-failures") == 0 && i + 1 < argc) max_failures = parse_u64(argv[++i], a);
        else if (strcmp(a, "--selftest-mutate") == 0) selftest = 1;
        else if (strcmp(a, "--verbose") == 0) verbose = 1;
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { usage(stdout); return 0; }
        else {
            fprintf(stderr, "diff_fuzz: unknown or incomplete option: %s\n", a);
            usage(stderr);
            return 2;
        }
    }

    if (!bs_path) {
        fprintf(stderr, "diff_fuzz: --bsqlite PATH is required\n");
        usage(stderr);
        return 2;
    }
    if (mode == MODE_REF && !ref_path) {
        fprintf(stderr, "diff_fuzz: --mode ref requires --ref PATH\n");
        return 2;
    }
    if (seeds == 0) {
        fprintf(stderr, "diff_fuzz: --seeds must be at least 1\n");
        return 2;
    }
    if (steps == 0) {
        fprintf(stderr, "diff_fuzz: --steps must be at least 1\n");
        return 2;
    }
    if (max_failures == 0) {
        fprintf(stderr, "diff_fuzz: --max-failures must be at least 1\n");
        return 2;
    }

    init_overflow_buffers();

    SqliteApi bs, ref;
    char err[256];
    if (load_sqlite_api(bs_path, &bs, err, sizeof(err)) != 0) {
        fprintf(stderr, "diff_fuzz: failed to load bsqlite: %s\n", err);
        return 2;
    }
    int have_ref = 0;
    if (ref_path) {
        if (load_sqlite_api(ref_path, &ref, err, sizeof(err)) != 0) {
            fprintf(stderr, "diff_fuzz: failed to load ref: %s\n", err);
            return 2;
        }
        have_ref = 1;
    }

    if (verbose) {
        printf("diff_fuzz: bsqlite=%s (%s)", bs_path, bs.libversion ? bs.libversion() : "?");
        if (have_ref) printf(" ref=%s (%s)", ref_path, ref.libversion ? ref.libversion() : "?");
        printf("\n");
    }

    if (selftest) {
        return run_selftest(&bs, repro_dir);
    }

    Stats stats;
    memset(&stats, 0, sizeof(stats));
    uint64_t t0 = now_ns();
    int do_fast = (mode == MODE_ALL || mode == MODE_FAST);
    int do_ref = (have_ref && (mode == MODE_ALL || mode == MODE_REF));
    int do_tlp = (mode == MODE_ALL || mode == MODE_TLP);

    for (uint64_t s = 0; s < seeds && stats.failures < max_failures; s++) {
        uint64_t cur_seed = start_seed + s;
        Trace tr;
        generate_trace(cur_seed, (size_t)steps, do_tlp, &tr);
        stats.seeds++;

        Failure f;
        if (do_fast && stats.failures < max_failures) {
            if (run_fast_oracle(&bs, &tr, &stats, &f) != 0) {
                record_failure(&bs, NULL, &tr, &f, repro_dir, verbose, &stats);
            }
        }
        if (do_ref && stats.failures < max_failures) {
            if (run_ref_oracle(&bs, &ref, &tr, &stats, &f) != 0) {
                record_failure(&bs, &ref, &tr, &f, repro_dir, verbose, &stats);
            }
        }
        if (do_tlp && stats.failures < max_failures) {
            if (run_tlp_oracle(&bs, &tr, &stats, &f) != 0) {
                record_failure(&bs, NULL, &tr, &f, repro_dir, verbose, &stats);
            }
        }
        trace_free(&tr);
    }

    uint64_t elapsed_ns = now_ns() - t0;
    double elapsed_ms = (double)elapsed_ns / 1e6;
    double sps = elapsed_ns > 0 ? ((double)stats.stmts * 1e9 / (double)elapsed_ns) : 0.0;
    printf("diff_fuzz: seeds=%" PRIu64 " stmts=%" PRIu64 " fast_checks=%" PRIu64
           " ref_checks=%" PRIu64 " tlp_checks=%" PRIu64 " integrity_checks=%" PRIu64
           " skips=%" PRIu64 " failures=%" PRIu64 " elapsed_ms=%.1f stmts_per_sec=%.0f\n",
           stats.seeds, stats.stmts, stats.fast_checks, stats.ref_checks,
           stats.tlp_checks, stats.integrity_checks, stats.skips, stats.failures,
           elapsed_ms, sps);

    return stats.failures > 0 ? 1 : 0;
}
