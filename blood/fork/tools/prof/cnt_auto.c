/*
 * tools/prof/cnt_auto.c — LD_PRELOAD allocator and memory-op counter (Linux).
 *
 * Interposes malloc, calloc, realloc, free, memcpy, memmove and memset using
 * relaxed atomic counters. Lazy initialization is guarded by a single atomic
 * state holding 0 (uninitialized), the initializing thread's Linux TID, or -1
 * (ready, published with release/acquire). Recursive allocations triggered by
 * dlsym on the initializing thread come from a 1 MiB 16-byte-aligned static
 * bump buffer with an explicit 16-byte size header so later realloc calls can
 * copy the exact payload into a real allocation.
 *
 * Environment variables:
 *   CNT_OUT     Output file path (default: stderr).
 *   CNT_FORMAT  Set to "json" for a single-line JSON object; otherwise emits:
 *               CNT_TOTAL malloc=... calloc=... realloc=... free=... allocB=...
 *               memcpy=...(..B) memmove=...(..B) memset=...(..B)
 */
#if !defined(__linux__)
#error "cnt_auto.c requires Linux"
#endif

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef void *(*malloc_fn)(size_t);
typedef void *(*calloc_fn)(size_t, size_t);
typedef void *(*realloc_fn)(void *, size_t);
typedef void (*free_fn)(void *);
typedef void *(*memcpy_fn)(void *, const void *, size_t);
typedef void *(*memmove_fn)(void *, const void *, size_t);
typedef void *(*memset_fn)(void *, int, size_t);

static malloc_fn g_real_malloc;
static calloc_fn g_real_calloc;
static realloc_fn g_real_realloc;
static free_fn g_real_free;
static memcpy_fn g_real_memcpy;
static memmove_fn g_real_memmove;
static memset_fn g_real_memset;

/* 0 = uninitialized, >0 = initializing thread TID, -1 = initialized. */
static _Atomic int64_t g_init_state = 0;

static _Atomic uint64_t g_cnt_malloc = 0;
static _Atomic uint64_t g_cnt_calloc = 0;
static _Atomic uint64_t g_cnt_realloc = 0;
static _Atomic uint64_t g_cnt_free = 0;
static _Atomic uint64_t g_cnt_alloc_b = 0;
static _Atomic uint64_t g_cnt_memcpy = 0;
static _Atomic uint64_t g_cnt_memcpy_b = 0;
static _Atomic uint64_t g_cnt_memmove = 0;
static _Atomic uint64_t g_cnt_memmove_b = 0;
static _Atomic uint64_t g_cnt_memset = 0;
static _Atomic uint64_t g_cnt_memset_b = 0;

enum {
    BOOT_SIZE = 1024u * 1024u,
    BOOT_ALIGN = 16u,
    BOOT_HDR = 16u
};

_Static_assert(BOOT_HDR >= sizeof(size_t) && (BOOT_HDR % BOOT_ALIGN) == 0,
               "bootstrap header must hold size_t and preserve 16-byte alignment");

_Alignas(16) static unsigned char g_boot[BOOT_SIZE];
static _Atomic size_t g_boot_off = 0;

/* Volatile byte loops prevent -O2 from lowering bootstrap fallbacks back into
 * recursive calls to memcpy/memmove/memset. */
static void *boot_memcpy(void *dst, const void *src, size_t n) {
    volatile unsigned char *d = (volatile unsigned char *)dst;
    const volatile unsigned char *s = (const volatile unsigned char *)src;
    for (size_t i = 0; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

static void *boot_memmove(void *dst, const void *src, size_t n) {
    volatile unsigned char *d = (volatile unsigned char *)dst;
    const volatile unsigned char *s = (const volatile unsigned char *)src;
    if ((uintptr_t)d < (uintptr_t)s) {
        for (size_t i = 0; i < n; i++) {
            d[i] = s[i];
        }
    } else if ((uintptr_t)d > (uintptr_t)s) {
        for (size_t i = n; i > 0; i--) {
            d[i - 1] = s[i - 1];
        }
    }
    return dst;
}

static void *boot_memset(void *dst, int c, size_t n) {
    volatile unsigned char *d = (volatile unsigned char *)dst;
    unsigned char v = (unsigned char)c;
    for (size_t i = 0; i < n; i++) {
        d[i] = v;
    }
    return dst;
}

static int is_boot_ptr(const void *p) {
    uintptr_t up = (uintptr_t)p;
    uintptr_t lo = (uintptr_t)g_boot;
    uintptr_t hi = lo + (uintptr_t)BOOT_SIZE;
    return up >= lo && up < hi;
}

static size_t boot_ptr_size(const void *p) {
    uintptr_t up = (uintptr_t)p;
    uintptr_t lo = (uintptr_t)g_boot;
    uintptr_t hi = lo + (uintptr_t)BOOT_SIZE;
    if (up < lo + (uintptr_t)BOOT_HDR || up >= hi) {
        return 0;
    }
    size_t sz = 0;
    boot_memcpy(&sz, (const unsigned char *)p - BOOT_HDR, sizeof(sz));
    size_t avail = (size_t)(hi - up);
    return sz < avail ? sz : avail;
}

static void *boot_alloc(size_t size) {
    /* Reserve at least BOOT_ALIGN bytes when size == 0 so the returned pointer
     * stays strictly inside g_boot and never aliases the next header. */
    size_t eff = size == 0 ? BOOT_ALIGN : size;
    if (eff > SIZE_MAX - (BOOT_ALIGN - 1u) - BOOT_HDR) {
        errno = ENOMEM;
        return NULL;
    }
    size_t aligned = (eff + (BOOT_ALIGN - 1u)) & ~(size_t)(BOOT_ALIGN - 1u);
    size_t need = BOOT_HDR + aligned;
    if (need > BOOT_SIZE) {
        errno = ENOMEM;
        return NULL;
    }
    size_t off = atomic_load_explicit(&g_boot_off, memory_order_relaxed);
    for (;;) {
        if (off > BOOT_SIZE - need) {
            errno = ENOMEM;
            return NULL;
        }
        if (atomic_compare_exchange_weak_explicit(
                &g_boot_off, &off, off + need,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
    boot_memcpy(&g_boot[off], &size, sizeof(size));
    /* g_boot sits in zero-initialized BSS and is never reused, so calloc is
     * satisfied without explicitly clearing the payload. */
    return &g_boot[off + BOOT_HDR];
}

static int64_t current_tid(void) {
    long tid = syscall(SYS_gettid);
    return tid > 0 ? (int64_t)tid : 1;
}

#define RESOLVE_NEXT(dst, name)                               \
    do {                                                      \
        void *sym_ = dlsym(RTLD_NEXT, (name));                \
        boot_memcpy(&(dst), &sym_, sizeof(dst));              \
    } while (0)

/* Returns 1 when real_* pointers are initialized and safe to read, or 0 when
 * invoked recursively by the thread currently executing dlsym initialization. */
static int cnt_init_slow(void) {
    int64_t me = current_tid();
    for (;;) {
        int64_t st = atomic_load_explicit(&g_init_state, memory_order_acquire);
        if (st == -1) {
            return 1;
        }
        if (st == me) {
            return 0;
        }
        if (st == 0) {
            int64_t expected = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &g_init_state, &expected, me,
                    memory_order_acq_rel, memory_order_acquire)) {
                RESOLVE_NEXT(g_real_malloc, "malloc");
                RESOLVE_NEXT(g_real_calloc, "calloc");
                RESOLVE_NEXT(g_real_realloc, "realloc");
                RESOLVE_NEXT(g_real_free, "free");
                RESOLVE_NEXT(g_real_memcpy, "memcpy");
                RESOLVE_NEXT(g_real_memmove, "memmove");
                RESOLVE_NEXT(g_real_memset, "memset");
                atomic_store_explicit(&g_init_state, -1, memory_order_release);
                return 1;
            }
            continue;
        }
        (void)sched_yield();
    }
}

static inline int cnt_ready(void) {
    if (atomic_load_explicit(&g_init_state, memory_order_acquire) == -1) {
        return 1;
    }
    return cnt_init_slow();
}

void *malloc(size_t size) {
    if (!cnt_ready() || !g_real_malloc) {
        return boot_alloc(size);
    }
    void *p = g_real_malloc(size);
    atomic_fetch_add_explicit(&g_cnt_malloc, 1, memory_order_relaxed);
    if (p) {
        atomic_fetch_add_explicit(&g_cnt_alloc_b, (uint64_t)size, memory_order_relaxed);
    }
    return p;
}

void *calloc(size_t a, size_t b) {
    if (a != 0 && b > SIZE_MAX / a) {
        errno = ENOMEM;
        return NULL;
    }
    size_t total = a * b;
    if (!cnt_ready() || !g_real_calloc) {
        return boot_alloc(total);
    }
    void *p = g_real_calloc(a, b);
    atomic_fetch_add_explicit(&g_cnt_calloc, 1, memory_order_relaxed);
    if (p) {
        atomic_fetch_add_explicit(&g_cnt_alloc_b, (uint64_t)total, memory_order_relaxed);
    }
    return p;
}

void *realloc(void *ptr, size_t size) {
    if (ptr && is_boot_ptr(ptr)) {
        size_t old_size = boot_ptr_size(ptr);
        if (!cnt_ready() || !g_real_malloc) {
            if (size == 0) {
                return NULL;
            }
            if (size <= old_size) {
                return ptr;
            }
            void *np = boot_alloc(size);
            if (!np) {
                return NULL;
            }
            if (old_size > 0) {
                boot_memcpy(np, ptr, old_size);
            }
            return np;
        }
        atomic_fetch_add_explicit(&g_cnt_realloc, 1, memory_order_relaxed);
        if (size == 0) {
            return NULL;
        }
        void *np = g_real_malloc(size);
        if (!np) {
            return NULL;
        }
        size_t copy = old_size < size ? old_size : size;
        if (copy > 0) {
            if (g_real_memcpy) {
                g_real_memcpy(np, ptr, copy);
            } else {
                boot_memcpy(np, ptr, copy);
            }
        }
        atomic_fetch_add_explicit(&g_cnt_alloc_b, (uint64_t)size, memory_order_relaxed);
        return np;
    }
    if (!cnt_ready() || !g_real_realloc) {
        return ptr == NULL ? boot_alloc(size) : NULL;
    }
    void *p = g_real_realloc(ptr, size);
    atomic_fetch_add_explicit(&g_cnt_realloc, 1, memory_order_relaxed);
    if (p) {
        atomic_fetch_add_explicit(&g_cnt_alloc_b, (uint64_t)size, memory_order_relaxed);
    }
    return p;
}

void free(void *ptr) {
    if (!ptr || is_boot_ptr(ptr)) {
        return;
    }
    if (!cnt_ready() || !g_real_free) {
        return;
    }
    atomic_fetch_add_explicit(&g_cnt_free, 1, memory_order_relaxed);
    g_real_free(ptr);
}

void *memcpy(void *restrict dst, const void *restrict src, size_t n) {
    if (!cnt_ready() || !g_real_memcpy) {
        return boot_memcpy(dst, src, n);
    }
    atomic_fetch_add_explicit(&g_cnt_memcpy, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_cnt_memcpy_b, (uint64_t)n, memory_order_relaxed);
    return g_real_memcpy(dst, src, n);
}

void *memmove(void *dst, const void *src, size_t n) {
    if (!cnt_ready() || !g_real_memmove) {
        return boot_memmove(dst, src, n);
    }
    atomic_fetch_add_explicit(&g_cnt_memmove, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_cnt_memmove_b, (uint64_t)n, memory_order_relaxed);
    return g_real_memmove(dst, src, n);
}

void *memset(void *dst, int c, size_t n) {
    if (!cnt_ready() || !g_real_memset) {
        return boot_memset(dst, c, n);
    }
    atomic_fetch_add_explicit(&g_cnt_memset, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_cnt_memset_b, (uint64_t)n, memory_order_relaxed);
    return g_real_memset(dst, c, n);
}

struct fmt_buf {
    char *data;
    size_t len;
    size_t cap;
};

static void fb_putc(struct fmt_buf *fb, char c) {
    if (fb->len < fb->cap) {
        fb->data[fb->len++] = c;
    }
}

static void fb_puts(struct fmt_buf *fb, const char *s) {
    for (; *s != '\0'; s++) {
        fb_putc(fb, *s);
    }
}

static void fb_putu64(struct fmt_buf *fb, uint64_t v) {
    char tmp[24];
    size_t n = 0;
    do {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v != 0);
    while (n > 0) {
        fb_putc(fb, tmp[--n]);
    }
}

static void write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (w == 0) {
            break;
        }
        off += (size_t)w;
    }
}

__attribute__((destructor)) static void cnt_fini(void) {
    uint64_t n_malloc = atomic_load_explicit(&g_cnt_malloc, memory_order_relaxed);
    uint64_t n_calloc = atomic_load_explicit(&g_cnt_calloc, memory_order_relaxed);
    uint64_t n_realloc = atomic_load_explicit(&g_cnt_realloc, memory_order_relaxed);
    uint64_t n_free = atomic_load_explicit(&g_cnt_free, memory_order_relaxed);
    uint64_t n_alloc_b = atomic_load_explicit(&g_cnt_alloc_b, memory_order_relaxed);
    uint64_t n_memcpy = atomic_load_explicit(&g_cnt_memcpy, memory_order_relaxed);
    uint64_t n_memcpy_b = atomic_load_explicit(&g_cnt_memcpy_b, memory_order_relaxed);
    uint64_t n_memmove = atomic_load_explicit(&g_cnt_memmove, memory_order_relaxed);
    uint64_t n_memmove_b = atomic_load_explicit(&g_cnt_memmove_b, memory_order_relaxed);
    uint64_t n_memset = atomic_load_explicit(&g_cnt_memset, memory_order_relaxed);
    uint64_t n_memset_b = atomic_load_explicit(&g_cnt_memset_b, memory_order_relaxed);

    const char *fmt = getenv("CNT_FORMAT");
    int is_json = (fmt != NULL &&
                   fmt[0] == 'j' && fmt[1] == 's' &&
                   fmt[2] == 'o' && fmt[3] == 'n' && fmt[4] == '\0');

    char buf[512];
    struct fmt_buf fb = { buf, 0, sizeof(buf) };

    if (is_json) {
        fb_puts(&fb, "{\"malloc\":");
        fb_putu64(&fb, n_malloc);
        fb_puts(&fb, ",\"calloc\":");
        fb_putu64(&fb, n_calloc);
        fb_puts(&fb, ",\"realloc\":");
        fb_putu64(&fb, n_realloc);
        fb_puts(&fb, ",\"free\":");
        fb_putu64(&fb, n_free);
        fb_puts(&fb, ",\"allocB\":");
        fb_putu64(&fb, n_alloc_b);
        fb_puts(&fb, ",\"memcpy\":");
        fb_putu64(&fb, n_memcpy);
        fb_puts(&fb, ",\"memcpyB\":");
        fb_putu64(&fb, n_memcpy_b);
        fb_puts(&fb, ",\"memmove\":");
        fb_putu64(&fb, n_memmove);
        fb_puts(&fb, ",\"memmoveB\":");
        fb_putu64(&fb, n_memmove_b);
        fb_puts(&fb, ",\"memset\":");
        fb_putu64(&fb, n_memset);
        fb_puts(&fb, ",\"memsetB\":");
        fb_putu64(&fb, n_memset_b);
        fb_puts(&fb, "}\n");
    } else {
        fb_puts(&fb, "CNT_TOTAL malloc=");
        fb_putu64(&fb, n_malloc);
        fb_puts(&fb, " calloc=");
        fb_putu64(&fb, n_calloc);
        fb_puts(&fb, " realloc=");
        fb_putu64(&fb, n_realloc);
        fb_puts(&fb, " free=");
        fb_putu64(&fb, n_free);
        fb_puts(&fb, " allocB=");
        fb_putu64(&fb, n_alloc_b);
        fb_puts(&fb, " memcpy=");
        fb_putu64(&fb, n_memcpy);
        fb_putc(&fb, '(');
        fb_putu64(&fb, n_memcpy_b);
        fb_puts(&fb, "B) memmove=");
        fb_putu64(&fb, n_memmove);
        fb_putc(&fb, '(');
        fb_putu64(&fb, n_memmove_b);
        fb_puts(&fb, "B) memset=");
        fb_putu64(&fb, n_memset);
        fb_putc(&fb, '(');
        fb_putu64(&fb, n_memset_b);
        fb_puts(&fb, "B)\n");
    }

    int fd = STDERR_FILENO;
    int close_fd = 0;
    const char *out = getenv("CNT_OUT");
    if (out != NULL && out[0] != '\0') {
        int opened = open(out, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (opened >= 0) {
            fd = opened;
            close_fd = 1;
        }
    }
    write_all(fd, fb.data, fb.len);
    if (close_fd) {
        (void)close(fd);
    }
}
