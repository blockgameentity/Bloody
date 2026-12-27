#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;
typedef int64_t sqlite3_int64;

#define SQLITE_OK             0
#define SQLITE_NOMEM          7
#define SQLITE_ROW            100
#define SQLITE_DONE           101
#define SQLITE_NULL           5
#define SQLITE_OPEN_READONLY  0x00000001
#define SQLITE_OPEN_READWRITE 0x00000002
#define SQLITE_OPEN_CREATE    0x00000004
#define SQLITE_TRANSIENT      ((void (*)(void *))-1)

#define MAX_LINE  4096u
#define MAX_FRAME (64u * 1024u * 1024u)
#define MAX_OUT   (256u * 1024u * 1024u)
#define MAX_BINDS 65536u

typedef struct {
    int (*open_v2)(const char *, sqlite3 **, int, const char *);
    int (*close_v2)(sqlite3 *);
    int (*prepare_v2)(sqlite3 *, const char *, int, sqlite3_stmt **, const char **);
    int (*step)(sqlite3_stmt *);
    int (*finalize)(sqlite3_stmt *);
    int (*column_count)(sqlite3_stmt *);
    int (*column_type)(sqlite3_stmt *, int);
    const unsigned char *(*column_text)(sqlite3_stmt *, int);
    int (*column_bytes)(sqlite3_stmt *, int);
    const char *(*column_name)(sqlite3_stmt *, int);
    int (*bind_null)(sqlite3_stmt *, int);
    int (*bind_text)(sqlite3_stmt *, int, const char *, int, void (*)(void *));
    int (*bind_int64)(sqlite3_stmt *, int, sqlite3_int64);
    int (*bind_double)(sqlite3_stmt *, int, double);
    int (*bind_parameter_count)(sqlite3_stmt *);
    const char *(*bind_parameter_name)(sqlite3_stmt *, int);
    int (*errcode)(sqlite3 *);
    const char *(*errmsg)(sqlite3 *);
    int (*changes)(sqlite3 *);
    int (*total_changes)(sqlite3 *);
    sqlite3_int64 (*last_insert_rowid)(sqlite3 *);
    const char *(*libversion)(void);
    const char *(*sourceid)(void);
} SqliteApi;

typedef struct {
    char *id;
    sqlite3 *db;
} DbSlot;

typedef struct {
    DbSlot *items;
    size_t len;
    size_t cap;
} DbTable;

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} Buf;

typedef struct {
    char kind;
    char *name;
    char *val;
    size_t val_len;
} BindParam;

static SqliteApi g_api;
static DbTable g_dbs;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(void *) == sizeof(int (*)(void)), "POSIX function pointer size");
#endif

static int has_nul(const char *s, size_t len) {
    return len > 0 && memchr(s, '\0', len) != NULL;
}

static int load_sym(void *dl, const char *name, void *dst) {
    (void)dlerror();
    void *sym = dlsym(dl, name);
    const char *err = dlerror();
    if (err != NULL || sym == NULL) {
        fprintf(stderr, "sql_bridge: missing symbol %s: %s\n", name, err ? err : "null");
        return -1;
    }
    memcpy(dst, &sym, sizeof(sym));
    return 0;
}

static int load_api(void *dl) {
#define LOAD(field, sym) do { if (load_sym(dl, #sym, &g_api.field) != 0) return -1; } while (0)
    LOAD(open_v2, sqlite3_open_v2);
    LOAD(close_v2, sqlite3_close_v2);
    LOAD(prepare_v2, sqlite3_prepare_v2);
    LOAD(step, sqlite3_step);
    LOAD(finalize, sqlite3_finalize);
    LOAD(column_count, sqlite3_column_count);
    LOAD(column_type, sqlite3_column_type);
    LOAD(column_text, sqlite3_column_text);
    LOAD(column_bytes, sqlite3_column_bytes);
    LOAD(column_name, sqlite3_column_name);
    LOAD(bind_null, sqlite3_bind_null);
    LOAD(bind_text, sqlite3_bind_text);
    LOAD(bind_int64, sqlite3_bind_int64);
    LOAD(bind_double, sqlite3_bind_double);
    LOAD(bind_parameter_count, sqlite3_bind_parameter_count);
    LOAD(bind_parameter_name, sqlite3_bind_parameter_name);
    LOAD(errcode, sqlite3_errcode);
    LOAD(errmsg, sqlite3_errmsg);
    LOAD(changes, sqlite3_changes);
    LOAD(total_changes, sqlite3_total_changes);
    LOAD(last_insert_rowid, sqlite3_last_insert_rowid);
    LOAD(libversion, sqlite3_libversion);
    LOAD(sourceid, sqlite3_sourceid);
#undef LOAD
    return 0;
}

static void buf_free(Buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static int buf_reserve(Buf *b, size_t extra) {
    if (extra > MAX_OUT || b->len > MAX_OUT - extra) return -1;
    size_t need = b->len + extra;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 4096u;
    while (ncap < need) {
        if (ncap > MAX_OUT / 2u) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    char *p = realloc(b->data, ncap);
    if (!p) return -1;
    b->data = p;
    b->cap = ncap;
    return 0;
}

static int buf_append(Buf *b, const void *src, size_t n) {
    if (n == 0) return 0;
    if (buf_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int buf_append_blob(Buf *b, const char *data, size_t n) {
    char hdr[32];
    int hlen = snprintf(hdr, sizeof(hdr), "%zu\n", n);
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) return -1;
    if (buf_append(b, hdr, (size_t)hlen) != 0) return -1;
    if (n > 0 && buf_append(b, data, n) != 0) return -1;
    return buf_append(b, "\n", 1);
}

static int buf_append_line(Buf *b, const char *s) {
    size_t n = strlen(s);
    if (buf_append(b, s, n) != 0) return -1;
    return buf_append(b, "\n", 1);
}

/* Returns 1 on line read, 0 on clean EOF at start, -1 on error/overflow. */
static int read_line(char *buf, size_t cap) {
    size_t n = 0;
    for (;;) {
        int ch = fgetc(stdin);
        if (ch == EOF) {
            if (ferror(stdin)) return -1;
            return (n == 0) ? 0 : -1;
        }
        if (ch == '\0') return -1;
        if (ch == '\n') {
            buf[n] = '\0';
            return 1;
        }
        if (n + 1 >= cap) return -1;
        buf[n++] = (char)ch;
    }
}

static int parse_u64(const char *s, uint64_t *out) {
    if (!s || s[0] < '0' || s[0] > '9') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int read_blob(char **out_data, size_t *out_len) {
    char line[64];
    *out_data = NULL;
    *out_len = 0;
    if (read_line(line, sizeof(line)) != 1) return -1;
    uint64_t len64 = 0;
    if (parse_u64(line, &len64) != 0 || len64 > MAX_FRAME) return -1;
    size_t len = (size_t)len64;
    char *data = malloc(len + 1u);
    if (!data) return -1;
    if (len > 0 && fread(data, 1, len, stdin) != len) {
        free(data);
        return -1;
    }
    int nl = fgetc(stdin);
    if (nl != '\n') {
        free(data);
        return -1;
    }
    data[len] = '\0';
    *out_data = data;
    *out_len = len;
    return 0;
}

static int write_all(const void *data, size_t n) {
    if (n == 0) return 0;
    return (fwrite(data, 1, n, stdout) == n) ? 0 : -1;
}

static int write_blob(const char *data, size_t n) {
    char hdr[32];
    int hlen = snprintf(hdr, sizeof(hdr), "%zu\n", n);
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) return -1;
    if (write_all(hdr, (size_t)hlen) != 0) return -1;
    if (n > 0 && write_all(data, n) != 0) return -1;
    return write_all("\n", 1);
}

static int write_err(int code, const char *msg) {
    if (!msg) msg = "error";
    if (fprintf(stdout, "ERR %d\n", code) < 0) return -1;
    if (write_blob(msg, strlen(msg)) != 0) return -1;
    return fflush(stdout) == 0 ? 0 : -1;
}

static int write_ok_line(const char *s) {
    if (fputs(s, stdout) == EOF || fputc('\n', stdout) == EOF) return -1;
    return fflush(stdout) == 0 ? 0 : -1;
}

static ssize_t db_find(const char *id) {
    for (size_t i = 0; i < g_dbs.len; i++) {
        if (strcmp(g_dbs.items[i].id, id) == 0) return (ssize_t)i;
    }
    return -1;
}

static void db_remove_at(size_t idx) {
    if (g_dbs.items[idx].db) {
        (void)g_api.close_v2(g_dbs.items[idx].db);
    }
    free(g_dbs.items[idx].id);
    if (idx + 1 < g_dbs.len) {
        g_dbs.items[idx] = g_dbs.items[g_dbs.len - 1];
    }
    g_dbs.len--;
}

static int db_set(const char *id, sqlite3 *db) {
    ssize_t idx = db_find(id);
    if (idx >= 0) {
        if (g_dbs.items[idx].db) (void)g_api.close_v2(g_dbs.items[idx].db);
        g_dbs.items[idx].db = db;
        return 0;
    }
    if (g_dbs.len == g_dbs.cap) {
        if (g_dbs.cap > SIZE_MAX / 2u / sizeof(DbSlot)) return -1;
        size_t ncap = g_dbs.cap ? g_dbs.cap * 2u : 8u;
        DbSlot *p = realloc(g_dbs.items, ncap * sizeof(*p));
        if (!p) return -1;
        g_dbs.items = p;
        g_dbs.cap = ncap;
    }
    size_t n = strlen(id);
    char *dup = malloc(n + 1u);
    if (!dup) return -1;
    memcpy(dup, id, n + 1u);
    g_dbs.items[g_dbs.len].id = dup;
    g_dbs.items[g_dbs.len].db = db;
    g_dbs.len++;
    return 0;
}

static void db_close_all(void) {
    for (size_t i = 0; i < g_dbs.len; i++) {
        if (g_dbs.items[i].db) (void)g_api.close_v2(g_dbs.items[i].db);
        free(g_dbs.items[i].id);
    }
    free(g_dbs.items);
    g_dbs.items = NULL;
    g_dbs.len = 0;
    g_dbs.cap = 0;
}

static int cmd_open(int flags) {
    char *id = NULL, *path = NULL;
    size_t id_len = 0, path_len = 0;
    if (read_blob(&id, &id_len) != 0 || read_blob(&path, &path_len) != 0 ||
        has_nul(id, id_len) || has_nul(path, path_len)) {
        free(id);
        free(path);
        return -1;
    }
    sqlite3 *db = NULL;
    int rc = g_api.open_v2(path, &db, flags, NULL);
    free(path);
    if (rc != SQLITE_OK) {
        const char *msg = db ? g_api.errmsg(db) : "open failed";
        int wrc = write_err(rc, msg);
        if (db) (void)g_api.close_v2(db);
        free(id);
        return wrc;
    }
    if (db_set(id, db) != 0) {
        (void)g_api.close_v2(db);
        free(id);
        return write_err(7, "out of memory");
    }
    free(id);
    return write_ok_line("OK");
}

static int cmd_close(void) {
    char *id = NULL;
    size_t id_len = 0;
    if (read_blob(&id, &id_len) != 0 || has_nul(id, id_len)) { free(id); return -1; }
    ssize_t idx = db_find(id);
    free(id);
    if (idx < 0) return write_err(1, "unknown database handle");
    db_remove_at((size_t)idx);
    return write_ok_line("OK");
}

static int bind_stmt(sqlite3_stmt *stmt, const BindParam *binds, size_t nbinds) {
    if (nbinds == 0) return SQLITE_OK;
    int np = g_api.bind_parameter_count(stmt);
    for (int p = 1; p <= np; p++) {
        const char *pname = g_api.bind_parameter_name(stmt, p);
        if (!pname) continue;
        const BindParam *hit = NULL;
        for (size_t i = 0; i < nbinds; i++) {
            if (strcmp(binds[i].name, pname) == 0 ||
                (pname[0] != '\0' && strcmp(binds[i].name, pname + 1) == 0)) {
                hit = &binds[i];
                break;
            }
        }
        if (!hit) continue;
        int rc = SQLITE_OK;
        if (hit->kind == 'N') {
            rc = g_api.bind_null(stmt, p);
        } else if (hit->kind == 'I') {
            errno = 0;
            char *end = NULL;
            int ws = (hit->val_len > 0 && isspace((unsigned char)hit->val[0]));
            long long iv = (!ws && hit->val_len > 0) ? strtoll(hit->val, &end, 10) : 0;
            if (!ws && hit->val_len > 0 && errno != ERANGE &&
                end != hit->val && (size_t)(end - hit->val) == hit->val_len) {
                rc = g_api.bind_int64(stmt, p, (sqlite3_int64)iv);
            } else {
                if (hit->val_len > (size_t)INT_MAX) return 18;
                rc = g_api.bind_text(stmt, p, hit->val, (int)hit->val_len, SQLITE_TRANSIENT);
            }
        } else if (hit->kind == 'D') {
            errno = 0;
            char *end = NULL;
            int ws = (hit->val_len > 0 && isspace((unsigned char)hit->val[0]));
            double dv = (!ws && hit->val_len > 0) ? strtod(hit->val, &end) : 0.0;
            if (!ws && hit->val_len > 0 && errno != ERANGE &&
                end != hit->val && (size_t)(end - hit->val) == hit->val_len) {
                rc = g_api.bind_double(stmt, p, dv);
            } else {
                if (hit->val_len > (size_t)INT_MAX) return 18;
                rc = g_api.bind_text(stmt, p, hit->val, (int)hit->val_len, SQLITE_TRANSIENT);
            }
        } else {
            if (hit->val_len > (size_t)INT_MAX) return 18;
            rc = g_api.bind_text(stmt, p, hit->val, (int)hit->val_len, SQLITE_TRANSIENT);
        }
        if (rc != SQLITE_OK) return rc;
    }
    return SQLITE_OK;
}

static void free_binds(BindParam *binds, size_t nbinds) {
    if (!binds) return;
    for (size_t i = 0; i < nbinds; i++) {
        free(binds[i].name);
        free(binds[i].val);
    }
    free(binds);
}

static int cmd_eval(int with_binds) {
    char line[128];
    if (read_line(line, sizeof(line)) != 1) return -1;
    unsigned long mode = 0;
    size_t nbinds = 0;
    if (with_binds) {
        char *sp = strchr(line, ' ');
        if (!sp) return -1;
        *sp = '\0';
        uint64_t m64 = 0, nb64 = 0;
        if (parse_u64(line, &m64) != 0 || parse_u64(sp + 1, &nb64) != 0) return -1;
        if (m64 > 1 || nb64 > MAX_BINDS) return -1;
        mode = (unsigned long)m64;
        nbinds = (size_t)nb64;
    } else {
        uint64_t m64 = 0;
        if (parse_u64(line, &m64) != 0 || m64 > 1) return -1;
        mode = (unsigned long)m64;
    }

    char *id = NULL, *null_str = NULL, *sql = NULL;
    size_t id_len = 0, null_len = 0, sql_len = 0;
    BindParam *binds = NULL;
    Buf out = {0};
    int ret = -1;

    if (read_blob(&id, &id_len) != 0 || read_blob(&null_str, &null_len) != 0 ||
        has_nul(id, id_len)) goto done;
    if (nbinds > 0) {
        binds = calloc(nbinds, sizeof(*binds));
        if (!binds) goto done;
        for (size_t i = 0; i < nbinds; i++) {
            char kline[16];
            size_t nlen = 0;
            if (read_line(kline, sizeof(kline)) != 1 || strlen(kline) != 1) goto done;
            char k = kline[0];
            if (k != 'N' && k != 'I' && k != 'D' && k != 'T') goto done;
            binds[i].kind = k;
            if (read_blob(&binds[i].name, &nlen) != 0 || has_nul(binds[i].name, nlen)) goto done;
            if (read_blob(&binds[i].val, &binds[i].val_len) != 0) goto done;
        }
    }
    if (read_blob(&sql, &sql_len) != 0) goto done;

    ssize_t idx = db_find(id);
    if (idx < 0) {
        ret = write_err(1, "unknown database handle");
        goto done;
    }
    sqlite3 *db = g_dbs.items[idx].db;
    size_t count = 0;

    const char *p = sql;
    const char *end = sql + sql_len;
    while (p < end) {
        sqlite3_stmt *stmt = NULL;
        const char *tail = NULL;
        int rem = ((size_t)(end - p) > (size_t)INT_MAX) ? INT_MAX : (int)(end - p);
        int rc = g_api.prepare_v2(db, p, rem, &stmt, &tail);
        if (rc != SQLITE_OK) {
            ret = write_err(rc, g_api.errmsg(db));
            goto done;
        }
        if (!tail || tail < p || tail > end) {
            if (stmt) (void)g_api.finalize(stmt);
            ret = write_err(1, "sqlite3_prepare_v2 returned invalid tail pointer");
            goto done;
        }
        if (!stmt) {
            if (tail == p) break;
            p = tail;
            continue;
        }
        rc = bind_stmt(stmt, binds, nbinds);
        if (rc != SQLITE_OK) {
            ret = write_err(rc, g_api.errmsg(db));
            (void)g_api.finalize(stmt);
            goto done;
        }
        int ncols = g_api.column_count(stmt);
        int oom = 0;
        while ((rc = g_api.step(stmt)) == SQLITE_ROW) {
            if (mode == 1) {
                char cl[32];
                snprintf(cl, sizeof(cl), "%d", ncols);
                if (buf_append_line(&out, cl) != 0) { oom = 1; break; }
                for (int c = 0; c < ncols; c++) {
                    const char *cn = g_api.column_name(stmt, c);
                    if (!cn) {
                        int ec = g_api.errcode(db);
                        if (ec == SQLITE_NOMEM ||
                            (ec != SQLITE_OK && ec != SQLITE_ROW && ec != SQLITE_DONE)) {
                            oom = 2;
                            break;
                        }
                        cn = "";
                    }
                    if (buf_append_blob(&out, cn, strlen(cn)) != 0) { oom = 1; break; }
                }
                if (oom) break;
                count++;
            }
            for (int c = 0; c < ncols; c++) {
                if (g_api.column_type(stmt, c) == SQLITE_NULL) {
                    if (buf_append_blob(&out, null_str, null_len) != 0) { oom = 1; break; }
                } else {
                    const unsigned char *txt = g_api.column_text(stmt, c);
                    int nbytes = 0;
                    if (!txt) {
                        int ec = g_api.errcode(db);
                        if (ec == SQLITE_NOMEM ||
                            (ec != SQLITE_OK && ec != SQLITE_ROW && ec != SQLITE_DONE)) {
                            oom = 2;
                            break;
                        }
                    } else {
                        nbytes = g_api.column_bytes(stmt, c);
                        if (nbytes < 0) nbytes = 0;
                    }
                    if (buf_append_blob(&out, txt ? (const char *)txt : "", (size_t)nbytes) != 0) {
                        oom = 1;
                        break;
                    }
                }
                if (mode == 0) count++;
            }
            if (oom) break;
        }
        if (oom == 2) {
            int ec = g_api.errcode(db);
            ret = write_err(ec != SQLITE_OK ? ec : SQLITE_NOMEM, g_api.errmsg(db));
            (void)g_api.finalize(stmt);
            goto done;
        }
        if (oom == 1) {
            (void)g_api.finalize(stmt);
            ret = write_err(SQLITE_NOMEM, "output buffer limit exceeded");
            goto done;
        }
        if (rc != SQLITE_DONE) {
            ret = write_err(rc, g_api.errmsg(db));
            (void)g_api.finalize(stmt);
            goto done;
        }
        int frc = g_api.finalize(stmt);
        if (frc != SQLITE_OK) {
            ret = write_err(frc, g_api.errmsg(db));
            goto done;
        }
        if (tail <= p) {
            ret = write_err(1, "sqlite3_prepare_v2 did not advance tail");
            goto done;
        }
        p = tail;
    }

    if (fprintf(stdout, "OK %zu\n", count) < 0 ||
        write_all(out.data, out.len) != 0 ||
        fflush(stdout) != 0) {
        ret = -1;
        goto done;
    }
    ret = 0;

done:
    buf_free(&out);
    free_binds(binds, nbinds);
    free(sql);
    free(null_str);
    free(id);
    return ret;
}

static int cmd_db_int(int which) {
    char *id = NULL;
    size_t id_len = 0;
    if (read_blob(&id, &id_len) != 0 || has_nul(id, id_len)) { free(id); return -1; }
    ssize_t idx = db_find(id);
    free(id);
    if (idx < 0) return write_err(1, "unknown database handle");
    sqlite3 *db = g_dbs.items[idx].db;
    int64_t val = 0;
    if (which == 0) val = g_api.changes(db);
    else if (which == 1) val = g_api.total_changes(db);
    else if (which == 2) val = g_api.last_insert_rowid(db);
    else val = g_api.errcode(db);
    char line[64];
    snprintf(line, sizeof(line), "OK %" PRId64, val);
    return write_ok_line(line);
}

static int cmd_errmsg(void) {
    char *id = NULL;
    size_t id_len = 0;
    if (read_blob(&id, &id_len) != 0 || has_nul(id, id_len)) { free(id); return -1; }
    ssize_t idx = db_find(id);
    free(id);
    if (idx < 0) return write_err(1, "unknown database handle");
    const char *msg = g_api.errmsg(g_dbs.items[idx].db);
    if (!msg) msg = "";
    if (fputs("OK\n", stdout) == EOF || write_blob(msg, strlen(msg)) != 0) return -1;
    return fflush(stdout) == 0 ? 0 : -1;
}

static int cmd_version(void) {
    const char *ver = g_api.libversion();
    const char *sid = g_api.sourceid();
    if (!ver) ver = "";
    if (!sid) sid = "";
    if (fputs("OK\n", stdout) == EOF ||
        write_blob(ver, strlen(ver)) != 0 ||
        write_blob(sid, strlen(sid)) != 0) {
        return -1;
    }
    return fflush(stdout) == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc != 2 || argv[1][0] == '\0') {
        fprintf(stderr, "usage: sql_bridge <libsqlite3_path>\n");
        return 2;
    }
    void *dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        const char *err = dlerror();
        fprintf(stderr, "sql_bridge: dlopen failed: %s\n", err ? err : "unknown error");
        return 1;
    }
    if (load_api(dl) != 0) {
        (void)dlclose(dl);
        return 1;
    }

    char cmd[MAX_LINE];
    int status = 0;
    for (;;) {
        int r = read_line(cmd, sizeof(cmd));
        if (r == 0) break;
        if (r < 0) { status = 1; break; }
        int rc = 0;
        if (strcmp(cmd, "VERSION") == 0) rc = cmd_version();
        else if (strcmp(cmd, "OPEN") == 0) rc = cmd_open(SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE);
        else if (strcmp(cmd, "OPEN_RO") == 0) rc = cmd_open(SQLITE_OPEN_READONLY);
        else if (strcmp(cmd, "CLOSE") == 0) rc = cmd_close();
        else if (strcmp(cmd, "EVAL") == 0) rc = cmd_eval(0);
        else if (strcmp(cmd, "EVAL_BIND") == 0) rc = cmd_eval(1);
        else if (strcmp(cmd, "CHANGES") == 0) rc = cmd_db_int(0);
        else if (strcmp(cmd, "TOTAL_CHANGES") == 0) rc = cmd_db_int(1);
        else if (strcmp(cmd, "LAST_ROWID") == 0) rc = cmd_db_int(2);
        else if (strcmp(cmd, "ERRCODE") == 0) rc = cmd_db_int(3);
        else if (strcmp(cmd, "ERRMSG") == 0) rc = cmd_errmsg();
        else if (strcmp(cmd, "QUIT") == 0) { (void)write_ok_line("OK"); break; }
        else {
            rc = write_err(1, "unknown command");
        }
        if (rc != 0) { status = 1; break; }
    }

    db_close_all();
    (void)dlclose(dl);
    return status;
}
