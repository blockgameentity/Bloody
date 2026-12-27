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
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* ---------------- RFC 1321 MD5 ---------------- */

typedef struct {
    uint32_t state[4];
    uint64_t bits;
    unsigned char buf[64];
} Md5Ctx;

static const uint32_t MD5_K[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu,
    0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
    0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
    0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
    0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
    0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u,
    0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u,
    0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
    0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
};

static const unsigned MD5_S[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
};

static uint32_t rd_le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void wr_le32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xffu);
    p[1] = (unsigned char)((v >> 8) & 0xffu);
    p[2] = (unsigned char)((v >> 16) & 0xffu);
    p[3] = (unsigned char)((v >> 24) & 0xffu);
}

static void md5_transform(uint32_t st[4], const unsigned char blk[64]) {
    uint32_t m[16], a = st[0], b = st[1], c = st[2], d = st[3];
    for (unsigned i = 0; i < 16; i++) m[i] = rd_le32(blk + i * 4);
    for (unsigned i = 0; i < 64; i++) {
        uint32_t f, g;
        if (i < 16)      { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
        else if (i < 48) { f = b ^ c ^ d;          g = (3 * i + 5) & 15; }
        else             { f = c ^ (b | ~d);       g = (7 * i) & 15; }
        uint32_t tmp = a + f + MD5_K[i] + m[g];
        a = d;
        d = c;
        c = b;
        b += (tmp << MD5_S[i]) | (tmp >> (32 - MD5_S[i]));
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
}

static void md5_init(Md5Ctx *ctx) {
    ctx->state[0] = 0x67452301u;
    ctx->state[1] = 0xefcdab89u;
    ctx->state[2] = 0x98badcfeu;
    ctx->state[3] = 0x10325476u;
    ctx->bits = 0;
}

static void md5_update(Md5Ctx *ctx, const void *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    size_t idx = (size_t)((ctx->bits >> 3) & 63u);
    ctx->bits += (uint64_t)len << 3;
    size_t part = 64 - idx;
    size_t i = 0;
    if (len >= part) {
        memcpy(ctx->buf + idx, p, part);
        md5_transform(ctx->state, ctx->buf);
        for (i = part; i + 64 <= len; i += 64) md5_transform(ctx->state, p + i);
        idx = 0;
    }
    if (i < len) memcpy(ctx->buf + idx, p + i, len - i);
}

static void md5_final_hex(Md5Ctx *ctx, char out[33]) {
    static const char HEX[] = "0123456789abcdef";
    unsigned char bits_le[8];
    wr_le32(bits_le, (uint32_t)(ctx->bits & 0xffffffffu));
    wr_le32(bits_le + 4, (uint32_t)(ctx->bits >> 32));
    size_t idx = (size_t)((ctx->bits >> 3) & 63u);
    size_t pad_len = (idx < 56) ? (56 - idx) : (120 - idx);
    unsigned char pad[64];
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    md5_update(ctx, pad, pad_len);
    md5_update(ctx, bits_le, 8);
    unsigned char digest[16];
    for (unsigned i = 0; i < 4; i++) wr_le32(digest + i * 4, ctx->state[i]);
    for (unsigned i = 0; i < 16; i++) {
        out[i * 2]     = HEX[digest[i] >> 4];
        out[i * 2 + 1] = HEX[digest[i] & 0xfu];
    }
    out[32] = '\0';
}

/* ---------------- Dynamic SQLite3 C ABI ---------------- */

enum {
    SQLITE_OK = 0,
    SQLITE_INTERNAL = 2,
    SQLITE_NULL = 5,
    SQLITE_ROW = 100,
    SQLITE_DONE = 101
};

typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;

typedef struct {
    void *handle;
    const char *(*libversion)(void);
    int (*open)(const char *, sqlite3 **);
    int (*close)(sqlite3 *);
    int (*prepare_v2)(sqlite3 *, const char *, int, sqlite3_stmt **, const char **);
    int (*step)(sqlite3_stmt *);
    int (*finalize)(sqlite3_stmt *);
    int (*column_count)(sqlite3_stmt *);
    int (*column_type)(sqlite3_stmt *, int);
    int (*column_int)(sqlite3_stmt *, int);
    int64_t (*column_int64)(sqlite3_stmt *, int);
    double (*column_double)(sqlite3_stmt *, int);
    const unsigned char *(*column_text)(sqlite3_stmt *, int);
    const char *(*errmsg)(sqlite3 *);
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
    api->handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!api->handle) {
        snprintf(err, err_cap, "dlopen(%s): %s", path, dlerror());
        return -1;
    }
#define REQ(field, name) \
    if (load_sym(api->handle, name, &api->field, sizeof(api->field), 1, err, err_cap) != 0) return -1
#define OPT(field, name) \
    (void)load_sym(api->handle, name, &api->field, sizeof(api->field), 0, err, err_cap)
    OPT(libversion, "sqlite3_libversion");
    REQ(open, "sqlite3_open");
    REQ(close, "sqlite3_close");
    REQ(prepare_v2, "sqlite3_prepare_v2");
    REQ(step, "sqlite3_step");
    REQ(finalize, "sqlite3_finalize");
    REQ(column_count, "sqlite3_column_count");
    REQ(column_type, "sqlite3_column_type");
    OPT(column_int, "sqlite3_column_int");
    OPT(column_int64, "sqlite3_column_int64");
    REQ(column_double, "sqlite3_column_double");
    REQ(column_text, "sqlite3_column_text");
    REQ(errmsg, "sqlite3_errmsg");
#undef REQ
#undef OPT
    if (!api->column_int && !api->column_int64) {
        snprintf(err, err_cap, "missing both sqlite3_column_int and sqlite3_column_int64");
        return -1;
    }
    return 0;
}

/* ---------------- Helpers & containers ---------------- */

static void die_oom(void) {
    fprintf(stderr, "slt_runner: out of memory\n");
    _exit(2);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die_oom();
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) die_oom();
    return q;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void copy_trunc(char *dst, size_t cap, const char *src) {
    if (cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n < cap) {
        memcpy(dst, src, n + 1);
    } else if (cap > 3) {
        memcpy(dst, src, cap - 4);
        memcpy(dst + cap - 4, "...", 4);
    } else {
        dst[0] = '\0';
    }
}

typedef struct {
    char **items;
    size_t len, cap;
} StrList;

static void strlist_push(StrList *l, char *s) {
    if (l->len == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 64;
        l->items = xrealloc(l->items, l->cap * sizeof(l->items[0]));
    }
    l->items[l->len++] = s;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int ends_with_test(const char *name) {
    size_t n = strlen(name);
    return n > 5 && strcmp(name + n - 5, ".test") == 0;
}

static int collect_tests(const char *path, StrList *out, int is_root) {
    struct stat st;
    if (stat(path, &st) != 0) {
        fprintf(stderr, "slt_runner: cannot stat %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (S_ISREG(st.st_mode)) {
        if (is_root || ends_with_test(path)) strlist_push(out, xstrdup(path));
        return 0;
    }
    if (!S_ISDIR(st.st_mode)) return 0;
    DIR *d = opendir(path);
    if (!d) {
        fprintf(stderr, "slt_runner: cannot open dir %s: %s\n", path, strerror(errno));
        return -1;
    }
    size_t plen = strlen(path);
    while (plen > 1 && path[plen - 1] == '/') plen--;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        size_t nlen = strlen(de->d_name);
        char *child = xmalloc(plen + 1 + nlen + 1);
        memcpy(child, path, plen);
        child[plen] = '/';
        memcpy(child + plen + 1, de->d_name, nlen + 1);
        int rc = collect_tests(child, out, 0);
        free(child);
        if (rc != 0) { closedir(d); return -1; }
    }
    closedir(d);
    return 0;
}

typedef struct {
    char *key;
    char hash[33];
} LabelEntry;

typedef struct {
    LabelEntry *slots;
    size_t cap, len;
} LabelMap;

static uint64_t fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ull;
    for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ull; }
    return h;
}

static void label_grow(LabelMap *m) {
    size_t ncap = m->cap ? m->cap * 2 : 2048;
    LabelEntry *ns = calloc(ncap, sizeof(LabelEntry));
    if (!ns) die_oom();
    for (size_t i = 0; i < m->cap; i++) {
        if (!m->slots[i].key) continue;
        size_t idx = (size_t)(fnv1a(m->slots[i].key) & (ncap - 1));
        while (ns[idx].key) idx = (idx + 1) & (ncap - 1);
        ns[idx] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = ncap;
}

static const char *label_get(const LabelMap *m, const char *key) {
    if (!m->cap) return NULL;
    size_t idx = (size_t)(fnv1a(key) & (m->cap - 1));
    while (m->slots[idx].key) {
        if (strcmp(m->slots[idx].key, key) == 0) return m->slots[idx].hash;
        idx = (idx + 1) & (m->cap - 1);
    }
    return NULL;
}

/* Returns NULL if inserted or matched; otherwise returns previously recorded hash. */
static const char *label_put(LabelMap *m, const char *key, const char hash[33]) {
    if ((m->len + 1) * 2 >= m->cap) label_grow(m);
    size_t idx = (size_t)(fnv1a(key) & (m->cap - 1));
    while (m->slots[idx].key) {
        if (strcmp(m->slots[idx].key, key) == 0) {
            return strcmp(m->slots[idx].hash, hash) == 0 ? NULL : m->slots[idx].hash;
        }
        idx = (idx + 1) & (m->cap - 1);
    }
    m->slots[idx].key = xstrdup(key);
    memcpy(m->slots[idx].hash, hash, 33);
    m->len++;
    return NULL;
}

static void label_free(LabelMap *m) {
    for (size_t i = 0; i < m->cap; i++) free(m->slots[i].key);
    free(m->slots);
}

typedef struct {
    char *arena;
    size_t arena_len, arena_cap;
    size_t *offs;
    size_t nvals, offs_cap;
    char **ptrs;
    size_t ptrs_cap;
} ResBuf;

static void res_push_bytes(ResBuf *r, const char *s, size_t n) {
    if (r->arena_len + n + 1 > r->arena_cap) {
        size_t nc = r->arena_cap ? r->arena_cap * 2 : 4096;
        while (nc < r->arena_len + n + 1) nc *= 2;
        r->arena = xrealloc(r->arena, nc);
        r->arena_cap = nc;
    }
    if (r->nvals == r->offs_cap) {
        r->offs_cap = r->offs_cap ? r->offs_cap * 2 : 256;
        r->offs = xrealloc(r->offs, r->offs_cap * sizeof(size_t));
    }
    r->offs[r->nvals++] = r->arena_len;
    memcpy(r->arena + r->arena_len, s, n);
    r->arena[r->arena_len + n] = '\0';
    r->arena_len += n + 1;
}

static void res_push_text(ResBuf *r, const char *s) {
    if (!s || !s[0]) { res_push_bytes(r, "(empty)", 7); return; }
    size_t n = strlen(s);
    size_t start = r->arena_len;
    res_push_bytes(r, s, n);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)r->arena[start + i];
        if (c < 0x20u || c >= 0x7fu) r->arena[start + i] = '@';
    }
}

static void res_materialize(ResBuf *r) {
    if (r->nvals > r->ptrs_cap) {
        size_t nc = r->ptrs_cap ? r->ptrs_cap * 2 : 256;
        while (nc < r->nvals) nc *= 2;
        r->ptrs = xrealloc(r->ptrs, nc * sizeof(char *));
        r->ptrs_cap = nc;
    }
    for (size_t i = 0; i < r->nvals; i++) r->ptrs[i] = r->arena + r->offs[i];
}

static void res_free(ResBuf *r) {
    free(r->arena); free(r->offs); free(r->ptrs);
}

typedef struct {
    char *data;
    size_t len, cap;
} SqlBuf;

static void sql_append_line(SqlBuf *b, const char *line, size_t n) {
    size_t add = (b->len ? 1 : 0) + n;
    if (b->len + add + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 1024;
        while (nc < b->len + add + 1) nc *= 2;
        b->data = xrealloc(b->data, nc);
        b->cap = nc;
    }
    if (b->len) b->data[b->len++] = '\n';
    memcpy(b->data + b->len, line, n);
    b->len += n;
    b->data[b->len] = '\0';
}

typedef struct {
    const char **lines;
    size_t len, cap;
} ExpLines;

static void exp_push(ExpLines *e, const char *s) {
    if (e->len == e->cap) {
        e->cap = e->cap ? e->cap * 2 : 64;
        e->lines = xrealloc(e->lines, e->cap * sizeof(const char *));
    }
    e->lines[e->len++] = s;
}

static int g_sort_cols = 1;
static int row_compare(const void *pa, const void *pb) {
    const char *const *a = (const char *const *)pa;
    const char *const *b = (const char *const *)pb;
    for (int i = 0; i < g_sort_cols; i++) {
        int c = strcmp(a[i], b[i]);
        if (c != 0) return c;
    }
    return 0;
}

/* ---------------- Buckets & shared worker state ---------------- */

typedef enum {
    B_WRONG_RESULT = 0,
    B_WRONG_ERROR,
    B_TRAP_OR_CRASH,
    B_TIMEOUT
} FailBucket;

static const char *bucket_name(int b) {
    switch (b) {
        case B_WRONG_RESULT:  return "WRONG_RESULT";
        case B_WRONG_ERROR:   return "WRONG_ERROR";
        case B_TRAP_OR_CRASH: return "TRAP_OR_CRASH";
        case B_TIMEOUT:       return "TIMEOUT";
        default:              return "UNKNOWN";
    }
}

typedef struct {
    char file[512];
    int line;
    int bucket;
    int errcode;
    char sql[512];
    char expected[512];
    char actual[512];
    char errmsg[256];
} Failure;

typedef struct {
    uint64_t pass;
    uint64_t unsupported_feature;
    uint64_t cascade_skip;
    uint64_t wrong_result;
    uint64_t wrong_error;
    uint64_t trap_or_crash;
    uint64_t timeout;
    volatile sig_atomic_t in_exec;
    int cur_line;
    char cur_sql[512];
    size_t nfail;
    size_t fail_cap;
    Failure fails[];
} WorkerState;

static void record_failure(WorkerState *st, const char *file, int line, int bucket,
                           const char *sql, const char *expected, const char *actual,
                           int errcode, const char *errmsg) {
    if (st->nfail >= st->fail_cap) return;
    Failure *f = &st->fails[st->nfail++];
    copy_trunc(f->file, sizeof(f->file), file);
    f->line = line;
    f->bucket = bucket;
    f->errcode = errcode;
    copy_trunc(f->sql, sizeof(f->sql), sql);
    copy_trunc(f->expected, sizeof(f->expected), expected);
    copy_trunc(f->actual, sizeof(f->actual), actual);
    copy_trunc(f->errmsg, sizeof(f->errmsg), errmsg);
}

static int is_unsupported_msg(const char *msg) {
    if (!msg || !msg[0]) return 0;
    if (strstr(msg, "unsupported SQLite feature") != NULL) return 1;
    if (strncmp(msg, "bsqlite: ", 9) == 0 && strstr(msg, "not supported") != NULL) return 1;
    return 0;
}

static void preview_lines(char *dst, size_t cap, const char *const *lines, size_t n) {
    if (cap == 0) return;
    if (n == 0) { copy_trunc(dst, cap, "(0 values)"); return; }
    size_t pos = 0;
    for (size_t i = 0; i < n && pos + 8 < cap; i++) {
        if (i > 0) dst[pos++] = '\n';
        size_t l = strlen(lines[i]);
        if (pos + l >= cap - 1) {
            size_t take = cap - pos - 4;
            if (take < cap) {
                memcpy(dst + pos, lines[i], take);
                memcpy(dst + pos + take, "...", 4);
                return;
            }
        }
        memcpy(dst + pos, lines[i], l);
        pos += l;
    }
    dst[pos] = '\0';
}

/* ---------------- Script scanner ---------------- */

typedef struct {
    char *buf;
    size_t end, cur, next, len;
    char *line;
    int lineno, start_line;
    int started;
    char tok[4][256];
} Script;

static int next_line(Script *s) {
    for (;;) {
        if (s->next >= s->end) {
            s->cur = s->end;
            s->line = s->buf + s->end;
            s->len = 0;
            return 0;
        }
        s->cur = s->next;
        s->lineno++;
        s->line = s->buf + s->cur;
        size_t i = s->cur;
        while (i < s->end && s->buf[i] != '\n') i++;
        s->buf[i] = '\0';
        s->len = i - s->cur;
        s->next = (i < s->end) ? (i + 1) : s->end;
        if (s->len > 0 && s->buf[s->cur + s->len - 1] == '\r') {
            s->len--;
            s->buf[s->cur + s->len] = '\0';
        }
        size_t j = s->len;
        while (j > 0 && isspace((unsigned char)s->line[j - 1])) j--;
        if (j == 0) { s->line[0] = '\0'; s->len = 0; }
        if (s->line[0] != '#') return 1;
    }
}

static int next_is_blank(const Script *s) {
    size_t i = s->next;
    if (i >= s->end) return 1;
    while (i < s->end && isspace((unsigned char)s->buf[i])) {
        if (s->buf[i] == '\n') return 1;
        i++;
    }
    return 0;
}

static int find_next_record(Script *s) {
    if (s->started) {
        while (s->line[0] && s->cur < s->end) next_line(s);
    } else {
        s->started = 1;
        next_line(s);
    }
    while (s->line[0] == '\0' && s->cur < s->end) next_line(s);
    return s->cur < s->end && s->line[0] != '\0';
}

static void tokenize_line(Script *s) {
    for (int i = 0; i < 4; i++) s->tok[i][0] = '\0';
    s->start_line = s->lineno;
    size_t j = 0;
    for (int i = 0; i < 4 && j < s->len; i++) {
        while (j < s->len && isspace((unsigned char)s->line[j])) j++;
        size_t st = j;
        while (j < s->len && !isspace((unsigned char)s->line[j])) j++;
        size_t n = j - st;
        if (n >= sizeof(s->tok[0])) n = sizeof(s->tok[0]) - 1;
        memcpy(s->tok[i], s->line + st, n);
        s->tok[i][n] = '\0';
        if (j < s->len) j++;
    }
}

static int parse_hash_line(const char *line, char hex[33]) {
    char *end = NULL;
    if (!isdigit((unsigned char)line[0])) return 0;
    (void)strtoull(line, &end, 10);
    static const char PFX[] = " values hashing to ";
    if (strncmp(end, PFX, sizeof(PFX) - 1) != 0) return 0;
    const char *h = end + sizeof(PFX) - 1;
    for (int i = 0; i < 32; i++) {
        unsigned char c = (unsigned char)h[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    if (h[32] != '\0') return 0;
    memcpy(hex, h, 33);
    return 1;
}

static void parse_conditions(Script *s, const char *engine, int *out_skip,
                             int *out_forbidden, int *out_cond_line) {
    int skip = 0;
    int forbidden = 0;
    int cond_line = s->start_line;
    while (strcmp(s->tok[0], "skipif") == 0 || strcmp(s->tok[0], "onlyif") == 0) {
        if (strcasecmp(s->tok[1], "bsqlite") == 0) {
            forbidden = 1;
            cond_line = s->lineno;
        }
        int match = strcasecmp(s->tok[1], engine) == 0;
        if (s->tok[0][0] == 's') { if (match) skip = 1; }
        else                     { if (!match) skip = 1; }
        if (!next_line(s)) { s->tok[0][0] = '\0'; break; }
        tokenize_line(s);
    }
    *out_skip = skip;
    *out_forbidden = forbidden;
    *out_cond_line = cond_line;
}

static void count_remaining_cascade(Script *s, const char *path, const char *engine,
                                    WorkerState *st) {
    while (find_next_record(s)) {
        tokenize_line(s);
        int skip = 0, forbidden = 0, cond_line = s->start_line;
        parse_conditions(s, engine, &skip, &forbidden, &cond_line);
        if (forbidden) {
            st->wrong_error++;
            record_failure(st, path, cond_line, B_WRONG_ERROR, "onlyif/skipif bsqlite",
                           "no bsqlite-specific skipif/onlyif", "forbidden directive", -1,
                           "forbidden onlyif/skipif targeting bsqlite");
            continue;
        }
        if (skip) continue;
        if (strcmp(s->tok[0], "halt") == 0) break;
        if (strcmp(s->tok[0], "statement") == 0 || strcmp(s->tok[0], "query") == 0) {
            st->cascade_skip++;
        }
    }
}

/* ---------------- SQL execution ---------------- */

static int exec_statement(const SqliteApi *api, sqlite3 *db, const char *sql,
                          int *out_rc, char *err, size_t err_cap) {
    const char *p = sql;
    err[0] = '\0';
    while (*p) {
        const char *tail = NULL;
        sqlite3_stmt *stmt = NULL;
        int rc = api->prepare_v2(db, p, -1, &stmt, &tail);
        if (rc != SQLITE_OK) {
            *out_rc = rc;
            copy_trunc(err, err_cap, api->errmsg(db));
            if (stmt) api->finalize(stmt);
            return -1;
        }
        if (stmt) {
            for (;;) {
                rc = api->step(stmt);
                if (rc == SQLITE_ROW) continue;
                if (rc == SQLITE_DONE) break;
                copy_trunc(err, err_cap, api->errmsg(db));
                (void)api->finalize(stmt);
                *out_rc = rc;
                return -1;
            }
            rc = api->finalize(stmt);
            if (rc != SQLITE_OK) {
                copy_trunc(err, err_cap, api->errmsg(db));
                *out_rc = rc;
                return -1;
            }
        }
        if (!tail || tail == p) break;
        p = tail;
    }
    *out_rc = SQLITE_OK;
    return 0;
}

static size_t format_real_sqlite(char *buf, size_t cap, double d) {
    if (d != d) return (size_t)snprintf(buf, cap, "NaN");
    if (d - d != 0.0) return (size_t)snprintf(buf, cap, d < 0 ? "-Inf" : "Inf");
    if (d == 0.0) d = 0.0;
    if (d >= 1e16 || d <= -1e16) {
        /* Match sqlite3_snprintf("%.3f", d): 16 significant digits, zero-padded. */
        char sci[64];
        int neg = d < 0.0;
        snprintf(sci, sizeof(sci), "%.15e", neg ? -d : d);
        char *ep = strchr(sci, 'e');
        if (ep) {
            int exp = atoi(ep + 1);
            char digs[20];
            size_t nd = 0;
            for (const char *p = sci; p < ep && nd < 16; p++) {
                if (*p >= '0' && *p <= '9') digs[nd++] = *p;
            }
            size_t pos = 0;
            if (neg && pos + 1 < cap) buf[pos++] = '-';
            for (int i = 0; i <= exp && pos + 5 < cap; i++) {
                buf[pos++] = ((size_t)i < nd) ? digs[i] : '0';
            }
            if (pos + 4 < cap) { memcpy(buf + pos, ".000", 5); pos += 4; }
            else buf[pos] = '\0';
            return pos;
        }
    }
    int n = snprintf(buf, cap, "%.3f", d);
    return n > 0 ? (size_t)n : 0;
}

static int exec_query(const SqliteApi *api, sqlite3 *db, const char *sql, const char *types,
                      ResBuf *res, int *out_rc, int *out_ncols, char *err, size_t err_cap) {
    sqlite3_stmt *stmt = NULL;
    err[0] = '\0';
    res->arena_len = 0;
    res->nvals = 0;
    int rc = api->prepare_v2(db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) {
        *out_rc = rc;
        copy_trunc(err, err_cap, api->errmsg(db));
        if (stmt) api->finalize(stmt);
        return -1;
    }
    if (!stmt) {
        *out_rc = SQLITE_OK;
        *out_ncols = 0;
        return 1;
    }
    int ncols = api->column_count(stmt);
    *out_ncols = ncols;
    int ntypes = (int)strlen(types);
    if (ncols != ntypes) {
        api->finalize(stmt);
        *out_rc = SQLITE_OK;
        return 1;
    }
    char nbuf[384];
    for (;;) {
        rc = api->step(stmt);
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) {
            copy_trunc(err, err_cap, api->errmsg(db));
            (void)api->finalize(stmt);
            *out_rc = rc;
            return -1;
        }
        for (int i = 0; i < ntypes; i++) {
            if (api->column_type(stmt, i) == SQLITE_NULL) {
                res_push_bytes(res, "NULL", 4);
            } else if (types[i] == 'T') {
                const char *t = (const char *)api->column_text(stmt, i);
                res_push_text(res, t);
            } else if (types[i] == 'I') {
                int v = api->column_int ? api->column_int(stmt, i)
                                        : (int)api->column_int64(stmt, i);
                int n = snprintf(nbuf, sizeof(nbuf), "%d", v);
                res_push_bytes(res, nbuf, n > 0 ? (size_t)n : 0);
            } else {
                size_t n = format_real_sqlite(nbuf, sizeof(nbuf), api->column_double(stmt, i));
                res_push_bytes(res, nbuf, n);
            }
        }
    }
    rc = api->finalize(stmt);
    if (rc != SQLITE_OK) {
        copy_trunc(err, err_cap, api->errmsg(db));
        *out_rc = rc;
        return -1;
    }
    *out_rc = SQLITE_OK;
    return 0;
}

typedef struct {
    const char *lib_path;
    const char *engine;
    unsigned timeout_sec;
    int allow_unsupported;
    size_t jobs;
    size_t max_failures;
    const char *json_path;
} Config;

static void run_file_worker(const Config *cfg, const char *path, WorkerState *st) {
    signal(SIGALRM, SIG_DFL);
    SqliteApi api;
    char err[256];
    if (load_sqlite_api(cfg->lib_path, &api, err, sizeof(err)) != 0) {
        st->trap_or_crash++;
        record_failure(st, path, 0, B_TRAP_OR_CRASH, "", "dlopen ok", "dlopen failed", -1, err);
        return;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        st->wrong_error++;
        record_failure(st, path, 0, B_WRONG_ERROR, "", "readable file", strerror(errno), errno,
                       strerror(errno));
        return;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); _exit(3); }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); _exit(3); }
    rewind(fp);
    char *buf = xmalloc((size_t)sz + 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); free(buf); _exit(3); }
    buf[sz] = '\0';
    fclose(fp);

    sqlite3 *db = NULL;
    st->cur_line = 0;
    copy_trunc(st->cur_sql, sizeof(st->cur_sql), "sqlite3_open(:memory:)");
    st->in_exec = 1;
    alarm(cfg->timeout_sec);
    int orc = api.open(":memory:", &db);
    alarm(0);
    st->in_exec = 0;
    if (orc != SQLITE_OK || !db) {
        st->trap_or_crash++;
        record_failure(st, path, 0, B_TRAP_OR_CRASH, "sqlite3_open(:memory:)", "SQLITE_OK",
                       "open failed", orc, db ? api.errmsg(db) : "open returned NULL");
        if (db) api.close(db);
        free(buf);
        return;
    }

    Script s;
    memset(&s, 0, sizeof(s));
    s.buf = buf;
    s.end = (size_t)sz;
    s.line = buf;

    LabelMap labels = {0};
    ResBuf res = {0};
    SqlBuf sql = {0};
    ExpLines exp = {0};
    int hash_threshold = 8;

    while (find_next_record(&s)) {
        tokenize_line(&s);
        int skip = 0;
        int forbidden = 0;
        int cond_line = s.start_line;
        parse_conditions(&s, cfg->engine, &skip, &forbidden, &cond_line);
        if (forbidden) {
            st->wrong_error++;
            record_failure(st, path, cond_line, B_WRONG_ERROR, "onlyif/skipif bsqlite",
                           "no bsqlite-specific skipif/onlyif", "forbidden directive", -1,
                           "forbidden onlyif/skipif targeting bsqlite");
            continue;
        }
        if (skip) {
            if (strcmp(s.tok[0], "query") == 0 && s.tok[3][0] != '\0') {
                char label[256];
                copy_trunc(label, sizeof(label), s.tok[3]);
                int rec_line = s.start_line;
                while (!next_is_blank(&s) && next_line(&s) && strcmp(s.line, "----") != 0) {}
                if (strcmp(s.line, "----") == 0 && next_line(&s) && s.line[0] != '\0') {
                    char hex[33];
                    if (!parse_hash_line(s.line, hex)) {
                        Md5Ctx mc;
                        md5_init(&mc);
                        do {
                            md5_update(&mc, s.line, strlen(s.line));
                            md5_update(&mc, "\n", 1);
                        } while (next_line(&s) && s.line[0] != '\0');
                        md5_final_hex(&mc, hex);
                    }
                    const char *prev = label_put(&labels, label, hex);
                    if (prev) {
                        st->wrong_result++;
                        record_failure(st, path, rec_line, B_WRONG_RESULT, label, prev, hex, 0,
                                       "skipped labeled query disagrees with prior hash");
                    }
                }
            }
            continue;
        }
        if (strcmp(s.tok[0], "hash-threshold") == 0) {
            hash_threshold = atoi(s.tok[1]);
        } else if (strcmp(s.tok[0], "halt") == 0) {
            break;
        } else if (strcmp(s.tok[0], "statement") == 0) {
            int expect_ok = strcmp(s.tok[1], "ok") == 0;
            int expect_err = strcmp(s.tok[1], "error") == 0;
            int rec_line = s.start_line;
            sql.len = 0;
            if (sql.data) sql.data[0] = '\0';
            while (next_line(&s) && s.line[0] != '\0') sql_append_line(&sql, s.line, s.len);
            const char *q = sql.data ? sql.data : "";
            if (!expect_ok && !expect_err) {
                st->wrong_error++;
                record_failure(st, path, rec_line, B_WRONG_ERROR, q, "ok|error", s.tok[1], -1,
                               "invalid statement modifier");
                continue;
            }
            st->cur_line = rec_line;
            copy_trunc(st->cur_sql, sizeof(st->cur_sql), q);
            st->in_exec = 1;
            alarm(cfg->timeout_sec);
            int rc = SQLITE_OK;
            int failed = exec_statement(&api, db, q, &rc, err, sizeof(err));
            alarm(0);
            st->in_exec = 0;
            if (!failed) {
                if (expect_ok) {
                    st->pass++;
                } else {
                    st->wrong_error++;
                    record_failure(st, path, rec_line, B_WRONG_ERROR, q, "error", "ok", 0,
                                   "statement succeeded when error expected");
                }
            } else if ((rc & 0xff) == SQLITE_INTERNAL) {
                st->trap_or_crash++;
                record_failure(st, path, rec_line, B_TRAP_OR_CRASH, q,
                               expect_ok ? "ok" : "non-internal error", "SQLITE_INTERNAL", rc, err);
            } else if (cfg->allow_unsupported && is_unsupported_msg(err)) {
                st->unsupported_feature++;
                if (expect_ok) {
                    count_remaining_cascade(&s, path, cfg->engine, st);
                    break;
                }
            } else if (expect_err) {
                st->pass++;
            } else {
                st->wrong_error++;
                record_failure(st, path, rec_line, B_WRONG_ERROR, q, "ok", "error", rc, err);
            }
        } else if (strcmp(s.tok[0], "query") == 0) {
            char types[256], sort_mode[64], label[256];
            copy_trunc(types, sizeof(types), s.tok[1]);
            copy_trunc(sort_mode, sizeof(sort_mode), s.tok[2]);
            copy_trunc(label, sizeof(label), s.tok[3]);
            int rec_line = s.start_line;
            int bad_type = (types[0] == '\0');
            for (size_t i = 0; types[i]; i++) {
                if (types[i] != 'I' && types[i] != 'R' && types[i] != 'T') bad_type = 1;
            }
            sql.len = 0;
            if (sql.data) sql.data[0] = '\0';
            while (!next_is_blank(&s) && next_line(&s) && s.line[0] != '\0' &&
                   strcmp(s.line, "----") != 0) {
                sql_append_line(&sql, s.line, s.len);
            }
            exp.len = 0;
            if (strcmp(s.line, "----") == 0) {
                while (next_line(&s) && s.line[0] != '\0') exp_push(&exp, s.line);
            }
            const char *q = sql.data ? sql.data : "";
            if (bad_type) {
                st->wrong_error++;
                record_failure(st, path, rec_line, B_WRONG_ERROR, q, "TIR*", types, -1,
                               "invalid query type string");
                continue;
            }
            st->cur_line = rec_line;
            copy_trunc(st->cur_sql, sizeof(st->cur_sql), q);
            st->in_exec = 1;
            alarm(cfg->timeout_sec);
            int rc = SQLITE_OK, ncols = 0;
            int qrc = exec_query(&api, db, q, types, &res, &rc, &ncols, err, sizeof(err));
            alarm(0);
            st->in_exec = 0;
            if (qrc < 0) {
                if ((rc & 0xff) == SQLITE_INTERNAL) {
                    st->trap_or_crash++;
                    record_failure(st, path, rec_line, B_TRAP_OR_CRASH, q, "query ok",
                                   "SQLITE_INTERNAL", rc, err);
                } else if (cfg->allow_unsupported && is_unsupported_msg(err)) {
                    st->unsupported_feature++;
                } else {
                    st->wrong_error++;
                    record_failure(st, path, rec_line, B_WRONG_ERROR, q, "query ok", "error", rc,
                                   err);
                }
                continue;
            }
            if (qrc > 0) {
                char eb[64], ab[64];
                snprintf(eb, sizeof(eb), "%zu columns", strlen(types));
                snprintf(ab, sizeof(ab), "%d columns", ncols);
                st->wrong_result++;
                record_failure(st, path, rec_line, B_WRONG_RESULT, q, eb, ab, 0,
                               "column count mismatch");
                continue;
            }
            int sort_kind = 0;
            if (strcmp(sort_mode, "rowsort") == 0) sort_kind = 1;
            else if (strcmp(sort_mode, "valuesort") == 0) sort_kind = 2;
            else if (sort_mode[0] != '\0' && strcmp(sort_mode, "nosort") != 0) {
                st->wrong_error++;
                record_failure(st, path, rec_line, B_WRONG_ERROR, q,
                               "nosort|rowsort|valuesort", sort_mode, -1,
                               "unknown sort mode");
                continue;
            }
            res_materialize(&res);
            if (res.nvals > 0 && sort_kind != 0) {
                g_sort_cols = (sort_kind == 1) ? (int)strlen(types) : 1;
                qsort(res.ptrs, res.nvals / (size_t)g_sort_cols,
                      sizeof(char *) * (size_t)g_sort_cols, row_compare);
            }
            int hash_mode = (hash_threshold > 0 && res.nvals > (size_t)hash_threshold);
            char md5_hex[33] = {0};
            char hash_line[96] = {0};
            if (hash_mode || label[0] != '\0') {
                Md5Ctx mc;
                md5_init(&mc);
                for (size_t i = 0; i < res.nvals; i++) {
                    md5_update(&mc, res.ptrs[i], strlen(res.ptrs[i]));
                    md5_update(&mc, "\n", 1);
                }
                md5_final_hex(&mc, md5_hex);
                snprintf(hash_line, sizeof(hash_line), "%zu values hashing to %s",
                         res.nvals, md5_hex);
            }
            if (exp.len == 0 && label[0] != '\0') {
                const char *prev = label_get(&labels, label);
                if (prev) {
                    if (strcmp(md5_hex, prev) != 0) {
                        st->wrong_result++;
                        record_failure(st, path, rec_line, B_WRONG_RESULT, q, prev, md5_hex, 0,
                                       "result disagrees with recorded label");
                    } else {
                        st->pass++;
                    }
                    continue;
                }
            }
            int ok = 1;
            char exp_prev[512], act_prev[512];
            if (hash_mode) {
                if (exp.len != 1 || strcmp(exp.lines[0], hash_line) != 0) {
                    ok = 0;
                    copy_trunc(exp_prev, sizeof(exp_prev), exp.len ? exp.lines[0] : "(0 values)");
                    copy_trunc(act_prev, sizeof(act_prev), hash_line);
                }
            } else {
                if (exp.len != res.nvals) {
                    ok = 0;
                } else {
                    for (size_t i = 0; i < exp.len; i++) {
                        if (strcmp(exp.lines[i], res.ptrs[i]) != 0) { ok = 0; break; }
                    }
                }
                if (!ok) {
                    preview_lines(exp_prev, sizeof(exp_prev), exp.lines, exp.len);
                    preview_lines(act_prev, sizeof(act_prev),
                                  (const char *const *)res.ptrs, res.nvals);
                }
            }
            if (!ok) {
                st->wrong_result++;
                record_failure(st, path, rec_line, B_WRONG_RESULT, q, exp_prev, act_prev, 0,
                               "query result mismatch");
                continue;
            }
            if (label[0] != '\0') {
                const char *prev = label_put(&labels, label, md5_hex);
                if (prev) {
                    st->wrong_result++;
                    record_failure(st, path, rec_line, B_WRONG_RESULT, q, prev, md5_hex, 0,
                                   "labeled query disagrees with prior hash");
                    continue;
                }
            }
            st->pass++;
        } else {
            st->wrong_error++;
            record_failure(st, path, s.start_line, B_WRONG_ERROR, s.line, "valid directive",
                           s.tok[0], -1, "unknown record type");
            break;
        }
    }

    st->in_exec = 0;
    alarm(cfg->timeout_sec);
    (void)api.close(db);
    alarm(0);
    label_free(&labels);
    res_free(&res);
    free(sql.data);
    free(exp.lines);
    free(buf);
}

/* ---------------- Probe & JSON output ---------------- */

typedef struct {
    int ok;
    char version[128];
    char err[256];
} ProbeResult;

static int probe_library(const char *lib_path, char *ver, size_t ver_cap) {
    ProbeResult *pr = mmap(NULL, sizeof(*pr), PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (pr == MAP_FAILED) { perror("mmap"); return -1; }
    memset(pr, 0, sizeof(*pr));
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); munmap(pr, sizeof(*pr)); return -1; }
    if (pid == 0) {
        SqliteApi api;
        if (load_sqlite_api(lib_path, &api, pr->err, sizeof(pr->err)) != 0) _exit(1);
        const char *v = api.libversion ? api.libversion() : "unknown";
        copy_trunc(pr->version, sizeof(pr->version), v ? v : "unknown");
        pr->ok = 1;
        _exit(0);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    pr->version[sizeof(pr->version) - 1] = '\0';
    pr->err[sizeof(pr->err) - 1] = '\0';
    int ok = WIFEXITED(status) && WEXITSTATUS(status) == 0 && pr->ok;
    if (!ok) {
        fprintf(stderr, "slt_runner: failed to load %s: %s\n", lib_path,
                pr->err[0] ? pr->err : "probe process terminated");
    } else {
        copy_trunc(ver, ver_cap, pr->version);
    }
    munmap(pr, sizeof(*pr));
    return ok ? 0 : -1;
}

static void json_write_str(FILE *fp, const char *s) {
    fputc('"', fp);
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        unsigned char c = *p++;
        switch (c) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp);  break;
            case '\f': fputs("\\f", fp);  break;
            case '\n': fputs("\\n", fp);  break;
            case '\r': fputs("\\r", fp);  break;
            case '\t': fputs("\\t", fp);  break;
            default:
                if (c < 0x20u || c == 0x7fu) {
                    fprintf(fp, "\\u%04x", (unsigned)c);
                } else if (c < 0x80u) {
                    fputc((int)c, fp);
                } else if (c >= 0xc2u && c <= 0xdfu && (p[0] & 0xc0u) == 0x80u) {
                    fputc((int)c, fp); fputc((int)*p++, fp);
                } else if (((c == 0xe0u && p[0] >= 0xa0u && p[0] <= 0xbfu) ||
                            (((c >= 0xe1u && c <= 0xecu) || (c >= 0xeeu && c <= 0xefu)) &&
                             (p[0] & 0xc0u) == 0x80u) ||
                            (c == 0xedu && p[0] >= 0x80u && p[0] <= 0x9fu)) &&
                           (p[1] & 0xc0u) == 0x80u) {
                    fputc((int)c, fp); fputc((int)*p++, fp); fputc((int)*p++, fp);
                } else if (((c == 0xf0u && p[0] >= 0x90u && p[0] <= 0xbfu) ||
                            (c >= 0xf1u && c <= 0xf3u && (p[0] & 0xc0u) == 0x80u) ||
                            (c == 0xf4u && p[0] >= 0x80u && p[0] <= 0x8fu)) &&
                           (p[1] & 0xc0u) == 0x80u && (p[2] & 0xc0u) == 0x80u) {
                    fputc((int)c, fp); fputc((int)*p++, fp);
                    fputc((int)*p++, fp); fputc((int)*p++, fp);
                } else {
                    fprintf(fp, "\\u%04x", (unsigned)c);
                }
                break;
        }
    }
    fputc('"', fp);
}

static int cmp_failure(const void *a, const void *b) {
    const Failure *fa = (const Failure *)a;
    const Failure *fb = (const Failure *)b;
    int c = strcmp(fa->file, fb->file);
    if (c != 0) return c;
    return (fa->line > fb->line) - (fa->line < fb->line);
}

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

static void usage(void) {
    fprintf(stderr,
        "Usage: slt_runner [options] <file-or-dir>...\n"
        "  --lib PATH            Path to libsqlite3 shared library (default: libsqlite3.so.0)\n"
        "  --engine NAME         Engine name for onlyif/skipif (default: sqlite)\n"
        "  --jobs N              Parallel worker processes (default: online CPUs)\n"
        "  --timeout SEC         Per-statement/query alarm timeout in seconds (default: 5)\n"
        "  --allow-unsupported   Bucket explicit unsupported-feature errors separately\n"
        "  --json PATH           Write JSON report to PATH\n"
        "  --max-failures N      Maximum failure entries kept (default: 50)\n");
}

static int parse_u64(const char *s, uint64_t *out) {
    if (!s || !isdigit((unsigned char)s[0])) return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

int main(int argc, char **argv) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    Config cfg = {
        .lib_path = "libsqlite3.so.0",
        .engine = "sqlite",
        .timeout_sec = 5,
        .allow_unsupported = 0,
        .jobs = (ncpu > 0) ? (size_t)ncpu : 1,
        .max_failures = 50,
        .json_path = NULL,
    };

    StrList files = {0};
    int end_opts = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!end_opts && strcmp(a, "--") == 0) { end_opts = 1; continue; }
        if (!end_opts && a[0] == '-' && a[1] != '\0') {
            uint64_t v = 0;
            if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { usage(); return 0; }
            else if (strcmp(a, "--lib") == 0 && i + 1 < argc) cfg.lib_path = argv[++i];
            else if (strcmp(a, "--engine") == 0 && i + 1 < argc) {
                cfg.engine = argv[++i];
                if (strcasecmp(cfg.engine, "bsqlite") == 0) {
                    fprintf(stderr, "slt_runner: --engine bsqlite is forbidden (use sqlite)\n");
                    return 1;
                }
            }
            else if (strcmp(a, "--json") == 0 && i + 1 < argc) cfg.json_path = argv[++i];
            else if (strcmp(a, "--allow-unsupported") == 0) cfg.allow_unsupported = 1;
            else if (strcmp(a, "--jobs") == 0 && i + 1 < argc &&
                     parse_u64(argv[i + 1], &v) == 0 && v >= 1 && v <= 1024) {
                cfg.jobs = (size_t)v; i++;
            } else if (strcmp(a, "--timeout") == 0 && i + 1 < argc &&
                       parse_u64(argv[i + 1], &v) == 0 && v >= 1 && v <= 86400) {
                cfg.timeout_sec = (unsigned)v; i++;
            } else if (strcmp(a, "--max-failures") == 0 && i + 1 < argc &&
                       parse_u64(argv[i + 1], &v) == 0 && v <= 100000) {
                cfg.max_failures = (size_t)v; i++;
            } else {
                fprintf(stderr, "slt_runner: invalid option: %s\n", a);
                usage();
                return 1;
            }
        } else {
            if (collect_tests(a, &files, 1) != 0) return 1;
        }
    }
    if (files.len == 0) {
        fprintf(stderr, "slt_runner: no .test files specified or found\n");
        usage();
        return 1;
    }
    qsort(files.items, files.len, sizeof(char *), cmp_str_ptr);

    char libver[128] = "unknown";
    if (probe_library(cfg.lib_path, libver, sizeof(libver)) != 0) return 1;

    size_t nslots = cfg.jobs < files.len ? cfg.jobs : files.len;
    size_t slot_cap = cfg.max_failures < 4096 ? cfg.max_failures : 4096;
    size_t slot_bytes = sizeof(WorkerState) + slot_cap * sizeof(Failure);
    WorkerState **slots = xmalloc(nslots * sizeof(*slots));
    pid_t *pids = calloc(nslots, sizeof(pid_t));
    size_t *slot_file = calloc(nslots, sizeof(size_t));
    if (!pids || !slot_file) die_oom();
    for (size_t i = 0; i < nslots; i++) {
        slots[i] = mmap(NULL, slot_bytes, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (slots[i] == MAP_FAILED) { perror("mmap"); return 1; }
    }

    uint64_t t_total = 0, t_pass = 0, t_unsup = 0, t_casc = 0;
    uint64_t t_wres = 0, t_werr = 0, t_trap = 0, t_to = 0;
    Failure *all_fails = cfg.max_failures ? xmalloc(cfg.max_failures * sizeof(Failure)) : NULL;
    size_t all_nfail = 0;

    uint64_t t0 = now_ms();
    size_t next_idx = 0, active = 0;
    while (next_idx < files.len || active > 0) {
        while (next_idx < files.len && active < nslots) {
            size_t si = 0;
            while (pids[si] != 0) si++;
            memset(slots[si], 0, slot_bytes);
            slots[si]->fail_cap = slot_cap;
            slot_file[si] = next_idx;
            fflush(NULL);
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 1; }
            if (pid == 0) {
                run_file_worker(&cfg, files.items[next_idx], slots[si]);
                _exit(0);
            }
            pids[si] = pid;
            active++;
            next_idx++;
        }
        int status = 0;
        pid_t done = waitpid(-1, &status, 0);
        if (done < 0) {
            if (errno == EINTR) continue;
            perror("waitpid");
            return 1;
        }
        size_t si = 0;
        while (si < nslots && pids[si] != done) si++;
        if (si == nslots) continue;
        pids[si] = 0;
        active--;

        WorkerState *st = slots[si];
        const char *fpath = files.items[slot_file[si]];
        st->fail_cap = slot_cap;
        if (st->nfail > slot_cap) st->nfail = slot_cap;
        st->cur_sql[sizeof(st->cur_sql) - 1] = '\0';
        if (WIFSIGNALED(status)) {
            int sig = WTERMSIG(status);
            int b = (sig == SIGALRM) ? B_TIMEOUT : B_TRAP_OR_CRASH;
            const char *where = st->in_exec ? "during SQL" : "outside SQL";
            char msg[128];
            if (sig == SIGALRM)
                snprintf(msg, sizeof(msg), "timed out after %us (SIGALRM, %s)",
                         cfg.timeout_sec, where);
            else
                snprintf(msg, sizeof(msg), "terminated by signal %d (%s)", sig, where);
            if (b == B_TIMEOUT) st->timeout++;
            else st->trap_or_crash++;
            record_failure(st, fpath, st->cur_line, b, st->cur_sql, "completed", msg, -sig, msg);
        } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            char msg[128];
            snprintf(msg, sizeof(msg), "worker exited with status %d", code);
            st->trap_or_crash++;
            record_failure(st, fpath, st->cur_line, B_TRAP_OR_CRASH, st->cur_sql, "exit 0",
                           msg, code, msg);
        }
        t_pass  += st->pass;
        t_unsup += st->unsupported_feature;
        t_casc  += st->cascade_skip;
        t_wres  += st->wrong_result;
        t_werr  += st->wrong_error;
        t_trap  += st->trap_or_crash;
        t_to    += st->timeout;
        size_t nfail = st->nfail <= slot_cap ? st->nfail : slot_cap;
        for (size_t k = 0; k < nfail && all_nfail < cfg.max_failures; k++) {
            Failure f = st->fails[k];
            f.file[sizeof(f.file) - 1] = '\0';
            f.sql[sizeof(f.sql) - 1] = '\0';
            f.expected[sizeof(f.expected) - 1] = '\0';
            f.actual[sizeof(f.actual) - 1] = '\0';
            f.errmsg[sizeof(f.errmsg) - 1] = '\0';
            all_fails[all_nfail++] = f;
        }
    }
    uint64_t elapsed = now_ms() - t0;
    if (all_nfail > 1) qsort(all_fails, all_nfail, sizeof(Failure), cmp_failure);

    t_total = t_pass + t_unsup + t_casc + t_wres + t_werr + t_trap + t_to;
    uint64_t supported = t_total - t_unsup - t_casc;
    uint64_t bugs = t_wres + t_werr + t_trap + t_to;
    double raw_pct = t_total ? (100.0 * (double)t_pass / (double)t_total) : 0.0;
    double sup_pct = supported ? (100.0 * (double)t_pass / (double)supported) : 0.0;

    printf("sqllogictest summary (%s, sqlite %s)\n", cfg.lib_path, libver);
    printf("  files               : %zu\n", files.len);
    printf("  total               : %" PRIu64 "\n", t_total);
    printf("  pass                : %" PRIu64 "\n", t_pass);
    printf("  unsupported_feature : %" PRIu64 "\n", t_unsup);
    printf("  cascade_skip        : %" PRIu64 "\n", t_casc);
    printf("  wrong_result        : %" PRIu64 "\n", t_wres);
    printf("  wrong_error         : %" PRIu64 "\n", t_werr);
    printf("  trap_or_crash       : %" PRIu64 "\n", t_trap);
    printf("  timeout             : %" PRIu64 "\n", t_to);
    printf("  raw_pass_pct        : %.4f%%\n", raw_pct);
    printf("  supported_pass_pct  : %.4f%%\n", sup_pct);
    printf("  known_bug_count     : %" PRIu64 "\n", bugs);
    printf("  elapsed_ms          : %" PRIu64 "\n", elapsed);

    for (size_t i = 0; i < all_nfail && i < 10; i++) {
        const Failure *f = &all_fails[i];
        printf("  FAIL [%s] %s:%d rc=%d %s\n", bucket_name(f->bucket), f->file, f->line,
               f->errcode, f->errmsg);
    }

    if (cfg.json_path) {
        FILE *jf = fopen(cfg.json_path, "wb");
        if (!jf) {
            fprintf(stderr, "slt_runner: cannot write %s: %s\n", cfg.json_path, strerror(errno));
            return 1;
        }
        fputs("{\n  \"library\": ", jf); json_write_str(jf, cfg.lib_path);
        fputs(",\n  \"libversion\": ", jf); json_write_str(jf, libver);
        fprintf(jf, ",\n  \"files\": %zu", files.len);
        fprintf(jf, ",\n  \"total\": %" PRIu64, t_total);
        fprintf(jf, ",\n  \"pass\": %" PRIu64, t_pass);
        fprintf(jf, ",\n  \"unsupported_feature\": %" PRIu64, t_unsup);
        fprintf(jf, ",\n  \"cascade_skip\": %" PRIu64, t_casc);
        fprintf(jf, ",\n  \"wrong_result\": %" PRIu64, t_wres);
        fprintf(jf, ",\n  \"wrong_error\": %" PRIu64, t_werr);
        fprintf(jf, ",\n  \"trap_or_crash\": %" PRIu64, t_trap);
        fprintf(jf, ",\n  \"timeout\": %" PRIu64, t_to);
        fprintf(jf, ",\n  \"raw_pass_pct\": %.6f", raw_pct);
        fprintf(jf, ",\n  \"supported_pass_pct\": %.6f", sup_pct);
        fprintf(jf, ",\n  \"known_bug_count\": %" PRIu64, bugs);
        fprintf(jf, ",\n  \"elapsed_ms\": %" PRIu64, elapsed);
        fputs(",\n  \"failures\": [", jf);
        for (size_t i = 0; i < all_nfail; i++) {
            const Failure *f = &all_fails[i];
            fputs(i ? ",\n    {" : "\n    {", jf);
            fputs("\"file\": ", jf); json_write_str(jf, f->file);
            fprintf(jf, ", \"line\": %d, \"bucket\": ", f->line);
            json_write_str(jf, bucket_name(f->bucket));
            fputs(", \"sql\": ", jf); json_write_str(jf, f->sql);
            fputs(", \"expected\": ", jf); json_write_str(jf, f->expected);
            fputs(", \"actual\": ", jf); json_write_str(jf, f->actual);
            fprintf(jf, ", \"errcode\": %d, \"errmsg\": ", f->errcode);
            json_write_str(jf, f->errmsg);
            fputc('}', jf);
        }
        fputs(all_nfail ? "\n  ]\n}\n" : "]\n}\n", jf);
        if (fclose(jf) != 0) { perror("fclose"); return 1; }
    }

    for (size_t i = 0; i < nslots; i++) munmap(slots[i], slot_bytes);
    free(slots); free(pids); free(slot_file); free(all_fails);
    for (size_t i = 0; i < files.len; i++) free(files.items[i]);
    free(files.items);
    return bugs == 0 ? 0 : 1;
}
