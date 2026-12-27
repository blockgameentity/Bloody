/*
 * tools/prof/prof_auto.c — LD_PRELOAD SIGPROF sampling profiler (Linux).
 *
 * Captures up to MAX_S instruction pointers from ITIMER_PROF signals. On exit,
 * stops the timer, restores SIGPROF to SIG_DFL, unsets LD_PRELOAD, and invokes
 * `nm -n` directly via pipe() + fork() + execlp() (no shell) to resolve text
 * symbols [tTwW] in the target object, falling back to dladdr() for shared
 * libraries and unsymbolized ranges.
 *
 * Environment variables:
 *   PROF_US   Sampling period in microseconds (default: 100, range: 10..1000000).
 *   PROF_TOP  Number of top symbols printed (default: 20, range: 1..200).
 *   PROF_OBJ  Substring matched against dlpi_name (default: main executable).
 *   PROF_BIN  Explicit binary path passed to nm (default: resolved /proc/self/exe,
 *             or the matched PROF_OBJ path when PROF_OBJ is set).
 *   PROF_OUT  Output file path (default: stderr).
 */
#if !defined(__linux__)
#error "prof_auto.c requires Linux"
#endif

#if !defined(__x86_64__) && !defined(__aarch64__)
#error "prof_auto.c supports only x86_64 and aarch64"
#endif

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

enum {
    MAX_S = 250000u,
    PROF_US_DEFAULT = 100,
    PROF_US_MIN = 10,
    PROF_US_MAX = 1000000,
    PROF_TOP_DEFAULT = 20,
    PROF_TOP_MIN = 1,
    PROF_TOP_MAX = 200
};

static _Atomic uintptr_t g_samples[MAX_S];
static _Atomic size_t g_n = 0;
static _Atomic int g_active = 0;
static _Atomic int g_in_handler = 0;
static long g_interval_us = PROF_US_DEFAULT;

static long parse_env_long(const char *name, long def, long lo, long hi) {
    const char *s = getenv(name);
    if (s == NULL || s[0] == '\0') {
        return def;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return def;
    }
    if (errno == ERANGE) {
        return v > 0 ? hi : lo;
    }
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static void prof_on_sig(int sig, siginfo_t *info, void *uctx) {
    (void)sig;
    (void)info;
    atomic_fetch_add_explicit(&g_in_handler, 1, memory_order_acq_rel);
    if (atomic_load_explicit(&g_active, memory_order_acquire)) {
        size_t idx = atomic_fetch_add_explicit(&g_n, 1, memory_order_relaxed);
        if (idx < MAX_S && uctx != NULL) {
            const ucontext_t *uc = (const ucontext_t *)uctx;
            uintptr_t pc = 0;
#if defined(__x86_64__)
            pc = (uintptr_t)uc->uc_mcontext.gregs[REG_RIP];
#elif defined(__aarch64__)
            pc = (uintptr_t)uc->uc_mcontext.pc;
#endif
            atomic_store_explicit(&g_samples[idx], pc, memory_order_relaxed);
        }
    }
    atomic_fetch_sub_explicit(&g_in_handler, 1, memory_order_release);
}

__attribute__((constructor)) static void prof_init(void) {
    g_interval_us = parse_env_long("PROF_US", PROF_US_DEFAULT, PROF_US_MIN, PROF_US_MAX);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = prof_on_sig;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPROF, &sa, NULL) != 0) {
        return;
    }

    atomic_store_explicit(&g_active, 1, memory_order_release);

    struct itimerval it;
    memset(&it, 0, sizeof(it));
    it.it_interval.tv_sec = g_interval_us / 1000000L;
    it.it_interval.tv_usec = g_interval_us % 1000000L;
    it.it_value = it.it_interval;
    if (setitimer(ITIMER_PROF, &it, NULL) != 0) {
        atomic_store_explicit(&g_active, 0, memory_order_release);
        struct sigaction dfl;
        memset(&dfl, 0, sizeof(dfl));
        dfl.sa_handler = SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        (void)sigaction(SIGPROF, &dfl, NULL);
    }
}

struct addr_range {
    uintptr_t lo;
    uintptr_t hi;
};

struct target_obj {
    const char *needle;
    int found;
    uintptr_t base;
    char *path;
    struct addr_range *ranges;
    size_t nranges;
    size_t cap;
};

static void target_obj_free(struct target_obj *obj) {
    free(obj->path);
    free(obj->ranges);
    obj->path = NULL;
    obj->ranges = NULL;
    obj->nranges = 0;
    obj->cap = 0;
}

static int find_obj_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    struct target_obj *obj = (struct target_obj *)data;
    const char *name = info->dlpi_name != NULL ? info->dlpi_name : "";
    int match = 0;
    if (obj->needle == NULL || obj->needle[0] == '\0') {
        match = (name[0] == '\0');
    } else {
        match = (name[0] != '\0' && strstr(name, obj->needle) != NULL);
    }
    if (!match) {
        return 0;
    }

    obj->found = 1;
    obj->base = (uintptr_t)info->dlpi_addr;
    if (name[0] != '\0') {
        size_t len = strlen(name);
        obj->path = (char *)malloc(len + 1);
        if (obj->path != NULL) {
            memcpy(obj->path, name, len + 1);
        }
    }

    for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD || (ph->p_flags & PF_X) == 0 || ph->p_memsz == 0) {
            continue;
        }
        uintptr_t lo = (uintptr_t)info->dlpi_addr + (uintptr_t)ph->p_vaddr;
        uintptr_t hi = lo + (uintptr_t)ph->p_memsz;
        if (hi < lo) {
            hi = UINTPTR_MAX;
        }
        if (obj->nranges == obj->cap) {
            size_t ncap = obj->cap == 0 ? 4 : obj->cap * 2;
            if (ncap < obj->cap || ncap > SIZE_MAX / sizeof(*obj->ranges)) {
                break;
            }
            struct addr_range *nr =
                (struct addr_range *)realloc(obj->ranges, ncap * sizeof(*obj->ranges));
            if (nr == NULL) {
                break;
            }
            obj->ranges = nr;
            obj->cap = ncap;
        }
        obj->ranges[obj->nranges].lo = lo;
        obj->ranges[obj->nranges].hi = hi;
        obj->nranges++;
    }
    return 1;
}

static int in_target_obj(const struct target_obj *obj, uintptr_t pc) {
    if (!obj->found) {
        return 0;
    }
    for (size_t i = 0; i < obj->nranges; i++) {
        if (pc >= obj->ranges[i].lo && pc < obj->ranges[i].hi) {
            return 1;
        }
    }
    return 0;
}

static char *readlink_self_exe(void) {
    size_t cap = 4096;
    for (;;) {
        char *buf = (char *)malloc(cap);
        if (buf == NULL) {
            return NULL;
        }
        ssize_t n = readlink("/proc/self/exe", buf, cap - 1);
        if (n < 0) {
            free(buf);
            return NULL;
        }
        if ((size_t)n < cap - 1) {
            buf[n] = '\0';
            return buf;
        }
        free(buf);
        if (cap > SIZE_MAX / 2 || cap >= (size_t)1024 * 1024) {
            return NULL;
        }
        cap *= 2;
    }
}

struct sym {
    uintptr_t addr;
    int prio;
    char *name;
};

struct sym_table {
    struct sym *items;
    size_t len;
    size_t cap;
};

static void sym_table_free(struct sym_table *st) {
    for (size_t i = 0; i < st->len; i++) {
        free(st->items[i].name);
    }
    free(st->items);
    st->items = NULL;
    st->len = 0;
    st->cap = 0;
}

static int sym_kind_prio(char kind) {
    switch (kind) {
        case 'T': return 4;
        case 't': return 3;
        case 'W': return 2;
        case 'w': return 1;
        default: return 0;
    }
}

static int cmp_sym(const void *a, const void *b) {
    const struct sym *sa = (const struct sym *)a;
    const struct sym *sb = (const struct sym *)b;
    if (sa->addr < sb->addr) return -1;
    if (sa->addr > sb->addr) return 1;
    if (sa->prio > sb->prio) return -1;
    if (sa->prio < sb->prio) return 1;
    return strcmp(sa->name, sb->name);
}

static void load_nm_symbols(const char *exe, struct sym_table *st) {
    if (exe == NULL || exe[0] == '\0') {
        return;
    }
    int pfd[2];
    if (pipe(pfd) != 0) {
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        (void)close(pfd[0]);
        (void)close(pfd[1]);
        return;
    }
    if (pid == 0) {
        (void)close(pfd[0]);
        if (pfd[1] != STDOUT_FILENO) {
            if (dup2(pfd[1], STDOUT_FILENO) < 0) {
                _exit(127);
            }
            (void)close(pfd[1]);
        }
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            if (devnull != STDERR_FILENO) {
                (void)dup2(devnull, STDERR_FILENO);
                (void)close(devnull);
            }
        } else {
            (void)close(STDERR_FILENO);
        }
        /* LD_PRELOAD is already unset in prof_fini before fork(). */
        execlp("nm", "nm", "-n", "--", exe, (char *)NULL);
        _exit(127);
    }

    (void)close(pfd[1]);
    FILE *fp = fdopen(pfd[0], "r");
    if (fp == NULL) {
        (void)close(pfd[0]);
        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        return;
    }

    char *line = NULL;
    size_t lcap = 0;
    ssize_t llen;
    while ((llen = getline(&line, &lcap, fp)) > 0) {
        while (llen > 0 && (line[llen - 1] == '\n' || line[llen - 1] == '\r')) {
            line[--llen] = '\0';
        }
        /* Undefined symbols begin with whitespace instead of an address. */
        if (llen == 0 || line[0] == ' ' || line[0] == '\t') {
            continue;
        }
        errno = 0;
        char *end = NULL;
        unsigned long long addr = strtoull(line, &end, 16);
        if (errno != 0 || end == line || (*end != ' ' && *end != '\t')) {
            continue;
        }
        char *p = end;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        int prio = sym_kind_prio(*p);
        if (prio == 0) {
            continue;
        }
        p++;
        if (*p != ' ' && *p != '\t') {
            continue;
        }
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (*p == '\0') {
            continue;
        }
        /* Skip AArch64 ELF mapping symbols ($x, $d, $v and suffixed forms). */
        if (p[0] == '$' && (p[1] == 'x' || p[1] == 'd' || p[1] == 'v') &&
            (p[2] == '\0' || p[2] == '.')) {
            continue;
        }

        size_t nlen = strlen(p);
        char *name = (char *)malloc(nlen + 1);
        if (name == NULL) {
            break;
        }
        memcpy(name, p, nlen + 1);

        if (st->len == st->cap) {
            size_t ncap = st->cap == 0 ? 256 : st->cap * 2;
            if (ncap < st->cap || ncap > SIZE_MAX / sizeof(*st->items)) {
                free(name);
                break;
            }
            struct sym *ni = (struct sym *)realloc(st->items, ncap * sizeof(*st->items));
            if (ni == NULL) {
                free(name);
                break;
            }
            st->items = ni;
            st->cap = ncap;
        }
        st->items[st->len].addr = (uintptr_t)addr;
        st->items[st->len].prio = prio;
        st->items[st->len].name = name;
        st->len++;
    }

    free(line);
    (void)fclose(fp);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (st->len > 1) {
        qsort(st->items, st->len, sizeof(*st->items), cmp_sym);
        size_t out = 0;
        for (size_t i = 0; i < st->len; i++) {
            if (out > 0 && st->items[out - 1].addr == st->items[i].addr) {
                free(st->items[i].name);
                continue;
            }
            st->items[out++] = st->items[i];
        }
        st->len = out;
    }
}

static const char *sym_lookup(const struct sym_table *st, uintptr_t rel) {
    if (st->len == 0 || rel < st->items[0].addr) {
        return NULL;
    }
    size_t lo = 0;
    size_t hi = st->len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (st->items[mid].addr <= rel) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return st->items[lo - 1].name;
}

static const char *path_base(const char *path) {
    const char *slash = strrchr(path, '/');
    return (slash != NULL && slash[1] != '\0') ? slash + 1 : path;
}

struct hit_entry {
    char *name;
    uint64_t hash;
    size_t count;
};

struct hit_map {
    struct hit_entry *slots;
    size_t cap;
    size_t len;
};

static uint64_t fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; p++) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

static void hit_map_free(struct hit_map *m) {
    for (size_t i = 0; i < m->cap; i++) {
        free(m->slots[i].name);
    }
    free(m->slots);
    m->slots = NULL;
    m->cap = 0;
    m->len = 0;
}

static int hit_map_grow(struct hit_map *m) {
    size_t ncap = m->cap == 0 ? 128 : m->cap * 2;
    if (ncap < m->cap || ncap > SIZE_MAX / sizeof(*m->slots)) {
        return 0;
    }
    struct hit_entry *ns = (struct hit_entry *)calloc(ncap, sizeof(*ns));
    if (ns == NULL) {
        return 0;
    }
    size_t mask = ncap - 1;
    for (size_t i = 0; i < m->cap; i++) {
        if (m->slots[i].name == NULL) {
            continue;
        }
        size_t pos = (size_t)(m->slots[i].hash & mask);
        while (ns[pos].name != NULL) {
            pos = (pos + 1) & mask;
        }
        ns[pos] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = ncap;
    return 1;
}

static int hit_map_add(struct hit_map *m, const char *name, size_t count) {
    if (m->cap == 0 || (m->len + 1) * 10 >= m->cap * 7) {
        if (!hit_map_grow(m)) {
            return 0;
        }
    }
    uint64_t h = fnv1a(name);
    size_t mask = m->cap - 1;
    size_t pos = (size_t)(h & mask);
    while (m->slots[pos].name != NULL) {
        if (m->slots[pos].hash == h && strcmp(m->slots[pos].name, name) == 0) {
            m->slots[pos].count += count;
            return 1;
        }
        pos = (pos + 1) & mask;
    }
    size_t nlen = strlen(name);
    char *dup = (char *)malloc(nlen + 1);
    if (dup == NULL) {
        return 0;
    }
    memcpy(dup, name, nlen + 1);
    m->slots[pos].name = dup;
    m->slots[pos].hash = h;
    m->slots[pos].count = count;
    m->len++;
    return 1;
}

static int cmp_uptr(const void *a, const void *b) {
    uintptr_t pa = *(const uintptr_t *)a;
    uintptr_t pb = *(const uintptr_t *)b;
    if (pa < pb) return -1;
    if (pa > pb) return 1;
    return 0;
}

struct ranked_hit {
    const char *name;
    size_t count;
};

static int cmp_ranked(const void *a, const void *b) {
    const struct ranked_hit *ra = (const struct ranked_hit *)a;
    const struct ranked_hit *rb = (const struct ranked_hit *)b;
    if (ra->count > rb->count) return -1;
    if (ra->count < rb->count) return 1;
    return strcmp(ra->name, rb->name);
}

static const char *resolve_pc(uintptr_t pc,
                              const struct target_obj *obj,
                              const struct sym_table *st,
                              char *scratch,
                              size_t scratch_cap) {
    if (in_target_obj(obj, pc) && pc >= obj->base) {
        const char *sym = sym_lookup(st, pc - obj->base);
        if (sym != NULL) {
            return sym;
        }
    }
    Dl_info dli;
    memset(&dli, 0, sizeof(dli));
    if (dladdr((void *)pc, &dli) != 0) {
        const char *base = (dli.dli_fname != NULL && dli.dli_fname[0] != '\0')
                               ? path_base(dli.dli_fname)
                               : NULL;
        if (dli.dli_sname != NULL && dli.dli_sname[0] != '\0') {
            if (base != NULL) {
                (void)snprintf(scratch, scratch_cap, "%s!%s", base, dli.dli_sname);
                return scratch;
            }
            return dli.dli_sname;
        }
        if (base != NULL) {
            (void)snprintf(scratch, scratch_cap, "[%s]", base);
            return scratch;
        }
    }
    (void)snprintf(scratch, scratch_cap, "[unknown]");
    return scratch;
}

__attribute__((destructor)) static void prof_fini(void) {
    /* Stop ITIMER_PROF, restore SIGPROF, and clear LD_PRELOAD before spawning nm. */
    atomic_store_explicit(&g_active, 0, memory_order_release);

    struct itimerval zero;
    memset(&zero, 0, sizeof(zero));
    (void)setitimer(ITIMER_PROF, &zero, NULL);

    struct sigaction dfl;
    memset(&dfl, 0, sizeof(dfl));
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    (void)sigaction(SIGPROF, &dfl, NULL);

    (void)unsetenv("LD_PRELOAD");

    for (int i = 0; i < 10000; i++) {
        if (atomic_load_explicit(&g_in_handler, memory_order_acquire) == 0) {
            break;
        }
        (void)sched_yield();
    }

    size_t top = (size_t)parse_env_long("PROF_TOP", PROF_TOP_DEFAULT, PROF_TOP_MIN, PROF_TOP_MAX);
    size_t total = atomic_load_explicit(&g_n, memory_order_acquire);
    size_t captured = total > MAX_S ? MAX_S : total;
    size_t dropped = total - captured;

    FILE *out = stderr;
    int close_out = 0;
    const char *out_path = getenv("PROF_OUT");
    if (out_path != NULL && out_path[0] != '\0') {
        FILE *opened = fopen(out_path, "w");
        if (opened != NULL) {
            out = opened;
            close_out = 1;
        } else {
            (void)fprintf(stderr, "prof_auto: cannot open %s: %s\n", out_path, strerror(errno));
        }
    }

    (void)fprintf(out, "PROF_TOTAL samples=%zu captured=%zu dropped=%zu interval_us=%ld top=%zu\n",
                  total, captured, dropped, g_interval_us, top);

    if (captured == 0) {
        if (close_out) {
            (void)fclose(out);
        }
        return;
    }

    uintptr_t *pcs = (uintptr_t *)malloc(captured * sizeof(*pcs));
    if (pcs == NULL) {
        (void)fprintf(out, "prof_auto: out of memory copying samples\n");
        if (close_out) {
            (void)fclose(out);
        }
        return;
    }
    for (size_t i = 0; i < captured; i++) {
        pcs[i] = atomic_load_explicit(&g_samples[i], memory_order_relaxed);
    }
    qsort(pcs, captured, sizeof(*pcs), cmp_uptr);

    struct target_obj obj;
    memset(&obj, 0, sizeof(obj));
    const char *prof_obj = getenv("PROF_OBJ");
    obj.needle = (prof_obj != NULL && prof_obj[0] != '\0') ? prof_obj : NULL;
    (void)dl_iterate_phdr(find_obj_cb, &obj);

    const char *prof_bin = getenv("PROF_BIN");
    char *self_exe = NULL;
    const char *nm_target = NULL;
    if (prof_bin != NULL && prof_bin[0] != '\0') {
        nm_target = prof_bin;
    } else if (obj.found && obj.path != NULL && obj.path[0] != '\0') {
        nm_target = obj.path;
    } else if (obj.found) {
        self_exe = readlink_self_exe();
        nm_target = self_exe;
    }

    struct sym_table syms;
    memset(&syms, 0, sizeof(syms));
    if (obj.found && nm_target != NULL) {
        load_nm_symbols(nm_target, &syms);
    } else if (obj.needle != NULL && !obj.found) {
        (void)fprintf(out, "prof_auto: PROF_OBJ=%s matched no loaded object; using dladdr\n",
                      obj.needle);
    }

    struct hit_map hits;
    memset(&hits, 0, sizeof(hits));
    char scratch[512];
    size_t i = 0;
    while (i < captured) {
        size_t j = i + 1;
        while (j < captured && pcs[j] == pcs[i]) {
            j++;
        }
        const char *label = resolve_pc(pcs[i], &obj, &syms, scratch, sizeof(scratch));
        if (!hit_map_add(&hits, label, j - i)) {
            break;
        }
        i = j;
    }

    if (hits.len > 0) {
        struct ranked_hit *ranked = (struct ranked_hit *)malloc(hits.len * sizeof(*ranked));
        if (ranked != NULL) {
            size_t n = 0;
            for (size_t k = 0; k < hits.cap; k++) {
                if (hits.slots[k].name != NULL) {
                    ranked[n].name = hits.slots[k].name;
                    ranked[n].count = hits.slots[k].count;
                    n++;
                }
            }
            qsort(ranked, n, sizeof(*ranked), cmp_ranked);
            size_t limit = n < top ? n : top;
            for (size_t k = 0; k < limit; k++) {
                double pct = (100.0 * (double)ranked[k].count) / (double)captured;
                (void)fprintf(out, "%6.2f%%  %8zu  %s\n", pct, ranked[k].count, ranked[k].name);
            }
            free(ranked);
        }
    }

    hit_map_free(&hits);
    sym_table_free(&syms);
    free(self_exe);
    target_obj_free(&obj);
    free(pcs);
    if (close_out) {
        (void)fclose(out);
    }
}
