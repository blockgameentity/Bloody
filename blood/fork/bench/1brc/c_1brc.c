// Strong 8-core C11 + AVX2 + BMI2 entry for the One Billion Row Challenge (1BRC).
// Compiled with: clang -O3 -march=x86-64-v3 -flto -pthread c_1brc.c -lm -o c_1brc
#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define TABLE_BITS 14
#define TABLE_SIZE (1U << TABLE_BITS)
#define TABLE_MASK (TABLE_SIZE - 1U)
#define SEGMENT_BYTES (1ULL << 21)

typedef struct __attribute__((aligned(64))) {
    uint64_t w0;
    uint64_t w1;
    int64_t sum;
    uint64_t count;
    uint32_t key_off;
    uint32_t key_len;
    int32_t min;
    int32_t max;
    uint64_t tail_word;
    uint64_t pad;
} Entry;

typedef struct {
    Entry *slots;
    uint8_t *names;
    size_t names_len;
    size_t names_cap;
    uint32_t *used;
    size_t used_len;
    size_t used_cap;
} WorkerTable;

typedef struct {
    const uint8_t *data;
    size_t len;
    uint64_t num_segs;
    _Atomic uint64_t *next_seg;
    WorkerTable wt;
} WorkerArg;

typedef struct {
    const uint8_t *name;
    uint32_t name_len;
    int32_t min;
    int32_t max;
    int64_t sum;
    uint64_t count;
} StationRow;

static void wt_init(WorkerTable *wt) {
    if (posix_memalign((void **)&wt->slots, 64, TABLE_SIZE * sizeof(Entry)) != 0) abort();
    for (size_t i = 0; i < TABLE_SIZE; i++) {
        wt->slots[i] = (Entry){
            .w0 = 0, .w1 = 0, .sum = 0, .count = 0,
            .key_off = 0, .key_len = 0, .min = 9999, .max = -9999,
            .tail_word = 0, .pad = 0
        };
    }
    wt->names_cap = 65536;
    wt->names_len = 0;
    wt->names = (uint8_t *)malloc(wt->names_cap);
    wt->used_cap = 512;
    wt->used_len = 0;
    wt->used = (uint32_t *)malloc(wt->used_cap * sizeof(uint32_t));
}

static void wt_free(WorkerTable *wt) {
    free(wt->slots);
    free(wt->names);
    free(wt->used);
}

static inline uint32_t wt_push_name(WorkerTable *wt, const uint8_t *src, size_t len) {
    if (wt->names_len + len > wt->names_cap) {
        while (wt->names_len + len > wt->names_cap) wt->names_cap *= 2;
        wt->names = (uint8_t *)realloc(wt->names, wt->names_cap);
    }
    uint32_t off = (uint32_t)wt->names_len;
    memcpy(wt->names + off, src, len);
    wt->names_len += len;
    return off;
}

static inline void wt_push_used(WorkerTable *wt, uint32_t idx) {
    if (wt->used_len == wt->used_cap) {
        wt->used_cap *= 2;
        wt->used = (uint32_t *)realloc(wt->used, wt->used_cap * sizeof(uint32_t));
    }
    wt->used[wt->used_len++] = idx;
}

static inline uint64_t load_u64_unaligned(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t hash_words(uint64_t w0, uint64_t w1, uint64_t name_len) {
    uint64_t h = (w0 * 0x9e3779b97f4a7c15ULL)
               ^ (w1 * 0xbf58476d1ce4e5b9ULL)
               ^ name_len;
    return (h ^ (h >> 29) ^ (h >> 15)) & TABLE_MASK;
}

static inline void load_prefix_fast(const uint8_t *p, size_t name_len, uint64_t *out_w0, uint64_t *out_w1) {
    size_t n = name_len < 8 ? name_len : 8;
    size_t tail = name_len > 8 ? name_len - 8 : 0;
    size_t off = tail < 8 ? tail : 8;
    uint64_t mask = UINT64_MAX >> (((8 - n) << 3) & 63);
    *out_w0 = load_u64_unaligned(p) & mask;
    *out_w1 = load_u64_unaligned(p + off) & mask;
}

static void load_prefix_tail(const uint8_t *p, size_t name_len, uint64_t *out_w0, uint64_t *out_w1) {
    size_t n = name_len < 8 ? name_len : 8;
    size_t tail = name_len > 8 ? name_len - 8 : 0;
    size_t off = tail < 8 ? tail : 8;
    uint64_t w0 = 0, w1 = 0;
    for (size_t i = 0; i < n; i++) {
        w0 |= (uint64_t)p[i] << (i << 3);
        w1 |= (uint64_t)p[off + i] << (i << 3);
    }
    *out_w0 = w0;
    *out_w1 = w1;
}

static inline int32_t parse_temp_fast(uint64_t nw, size_t *out_adv) {
    uint64_t dec_pos = (uint64_t)__builtin_ctzll(~nw & 0x10101000ULL);
    uint64_t shift = 28 - dec_pos;
    uint64_t signed_u = 0ULL - (((~nw) >> 4) & 1ULL);
    uint64_t design_mask = ~(signed_u & 0xFFULL);
    uint64_t digits = ((nw & design_mask) << shift) & 0x0F000F0F00ULL;
    uint64_t abs_val = ((digits * 0x640A0001ULL) >> 32) & 0x3FFULL;
    uint64_t val_u = (abs_val ^ signed_u) - signed_u;
    *out_adv = (size_t)((dec_pos >> 3) + 4);
    return (int32_t)val_u;
}

static int32_t parse_temp_tail(const uint8_t *data, size_t from, size_t end, size_t *out_next) {
    size_t p = from;
    int neg = 0;
    if (p < end && data[p] == '-') { neg = 1; p++; }
    int32_t acc = 0;
    while (p < end) {
        uint8_t b = data[p++];
        if (b == '\n') break;
        if (b >= '0' && b <= '9') acc = acc * 10 + (int32_t)(b - '0');
    }
    *out_next = p;
    return neg ? -acc : acc;
}

static inline size_t snap_after_nl(const uint8_t *data, size_t len, size_t pos) {
    if (pos == 0) return 0;
    if (pos >= len) return len;
    const void *p = memchr(data + pos, '\n', len - pos);
    return p ? (size_t)((const uint8_t *)p - data) + 1 : len;
}

static inline uint64_t mask64_semi(const uint8_t *p) {
    const __m256i semi = _mm256_set1_epi8(';');
    __m256i v0 = _mm256_loadu_si256((const __m256i *)p);
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(p + 32));
    uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, semi));
    uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, semi));
    return (uint64_t)m0 | ((uint64_t)m1 << 32);
}

__attribute__((noinline))
static void record_slow(
    WorkerTable *wt,
    const uint8_t *row_ptr,
    size_t name_len,
    uint64_t w0,
    uint64_t w1,
    uint64_t start_idx,
    int32_t temp
) {
    uint64_t tail_word = name_len > 16 ? load_u64_unaligned(row_ptr + name_len - 8) : 0;
    uint32_t len32 = (uint32_t)name_len;
    uint64_t idx = start_idx & TABLE_MASK;
    for (;;) {
        Entry *e = &wt->slots[idx];
        if (e->key_len == len32 && e->w0 == w0 && e->w1 == w1) {
            if (name_len <= 16 ||
                (e->tail_word == tail_word &&
                 (name_len <= 24 || memcmp(wt->names + e->key_off + 16, row_ptr + 16, name_len - 24) == 0))) {
                if (temp < e->min) e->min = temp;
                if (temp > e->max) e->max = temp;
                e->sum += temp;
                e->count += 1;
                return;
            }
        } else if (e->key_len == 0) {
            uint32_t off = wt_push_name(wt, row_ptr, name_len);
            wt_push_used(wt, (uint32_t)idx);
            *e = (Entry){
                .w0 = w0, .w1 = w1, .sum = temp, .count = 1,
                .key_off = off, .key_len = len32, .min = temp, .max = temp,
                .tail_word = tail_word, .pad = 0
            };
            return;
        }
        idx = (idx + 1) & TABLE_MASK;
    }
}

static void scan_range(WorkerTable *wt, const uint8_t *data, size_t file_len, size_t start, size_t end) {
    size_t base = start;
    size_t row_start = start;
    while (base + 64 <= end && base + 80 <= file_len) {
        uint64_t semis = mask64_semi(data + base);
        while (semis != 0) {
            size_t semi_pos = base + (size_t)__builtin_ctzll(semis);
            semis &= semis - 1;
            size_t name_len = semi_pos - row_start;
            uint64_t w0, w1;
            load_prefix_fast(data + row_start, name_len, &w0, &w1);
            size_t adv;
            int32_t temp = parse_temp_fast(load_u64_unaligned(data + semi_pos + 1), &adv);
            uint64_t idx = hash_words(w0, w1, name_len);
            Entry *e = &wt->slots[idx];
            if (__builtin_expect(name_len <= 16 && e->key_len == (uint32_t)name_len && e->w0 == w0 && e->w1 == w1, 1)) {
                if (temp < e->min) e->min = temp;
                if (temp > e->max) e->max = temp;
                e->sum += temp;
                e->count += 1;
            } else {
                record_slow(wt, data + row_start, name_len, w0, w1, idx, temp);
            }
            row_start = semi_pos + adv;
        }
        base += 64;
    }

    while (row_start < end) {
        const void *sp = memchr(data + row_start, ';', end - row_start);
        if (!sp) break;
        size_t semi_pos = (size_t)((const uint8_t *)sp - data);
        size_t name_len = semi_pos - row_start;
        uint64_t w0, w1;
        if (row_start + 16 <= file_len) load_prefix_fast(data + row_start, name_len, &w0, &w1);
        else load_prefix_tail(data + row_start, name_len, &w0, &w1);
        size_t next_row;
        int32_t temp;
        if (semi_pos + 9 <= file_len) {
            size_t adv;
            temp = parse_temp_fast(load_u64_unaligned(data + semi_pos + 1), &adv);
            next_row = semi_pos + adv;
        } else {
            temp = parse_temp_tail(data, semi_pos + 1, end, &next_row);
        }
        uint64_t idx = hash_words(w0, w1, name_len);
        record_slow(wt, data + row_start, name_len, w0, w1, idx, temp);
        row_start = next_row;
    }
}

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    wt_init(&wa->wt);
    for (;;) {
        uint64_t seg = atomic_fetch_add_explicit(wa->next_seg, 1, memory_order_acq_rel);
        if (seg >= wa->num_segs) break;
        size_t nom_lo = (size_t)(seg * SEGMENT_BYTES);
        size_t nom_hi = nom_lo + SEGMENT_BYTES < wa->len ? nom_lo + SEGMENT_BYTES : wa->len;
        size_t lo = snap_after_nl(wa->data, wa->len, nom_lo);
        size_t hi = snap_after_nl(wa->data, wa->len, nom_hi);
        if (lo < hi) {
            scan_range(&wa->wt, wa->data, wa->len, lo, hi);
        }
    }
    return NULL;
}

static void merge_into(WorkerTable *dst, const Entry *src_e, const uint8_t *src_names) {
    size_t name_len = src_e->key_len;
    const uint8_t *src_ptr = src_names + src_e->key_off;
    uint64_t idx = hash_words(src_e->w0, src_e->w1, name_len);
    for (;;) {
        Entry *e = &dst->slots[idx];
        if (e->key_len == src_e->key_len && e->w0 == src_e->w0 && e->w1 == src_e->w1) {
            if (name_len <= 16 ||
                (e->tail_word == src_e->tail_word &&
                 (name_len <= 24 || memcmp(dst->names + e->key_off + 16, src_ptr + 16, name_len - 24) == 0))) {
                if (src_e->min < e->min) e->min = src_e->min;
                if (src_e->max > e->max) e->max = src_e->max;
                e->sum += src_e->sum;
                e->count += src_e->count;
                return;
            }
        } else if (e->key_len == 0) {
            uint32_t off = wt_push_name(dst, src_ptr, name_len);
            wt_push_used(dst, (uint32_t)idx);
            *e = *src_e;
            e->key_off = off;
            return;
        }
        idx = (idx + 1) & TABLE_MASK;
    }
}

static int cmp_station_row(const void *a, const void *b) {
    const StationRow *ra = (const StationRow *)a;
    const StationRow *rb = (const StationRow *)b;
    size_t m = ra->name_len < rb->name_len ? ra->name_len : rb->name_len;
    int c = memcmp(ra->name, rb->name, m);
    if (c != 0) return c;
    return (ra->name_len > rb->name_len) - (ra->name_len < rb->name_len);
}

static inline int64_t round_half_to_pos_inf(double x) {
    double t = trunc(x);
    double f = x - t;
    if (f >= 0.5) return (int64_t)t + 1;
    if (f < -0.5) return (int64_t)t - 1;
    return (int64_t)t;
}

static inline size_t append_tenths(char *dst, int64_t v) {
    size_t n = 0;
    if (v < 0) { dst[n++] = '-'; v = -v; }
    int64_t whole = v / 10;
    int64_t frac = v % 10;
    if (whole >= 100) {
        dst[n++] = (char)('0' + (whole / 100));
        dst[n++] = (char)('0' + ((whole / 10) % 10));
        dst[n++] = (char)('0' + (whole % 10));
    } else if (whole >= 10) {
        dst[n++] = (char)('0' + (whole / 10));
        dst[n++] = (char)('0' + (whole % 10));
    } else {
        dst[n++] = (char)('0' + whole);
    }
    dst[n++] = '.';
    dst[n++] = (char)('0' + frac);
    return n;
}

static void write_all_stdout(const char *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(STDOUT_FILENO, buf + done, len - done);
        if (w <= 0) break;
        done += (size_t)w;
    }
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "./measurements.txt";
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return 2; }
    size_t len = (size_t)st.st_size;
    if (len == 0) {
        close(fd);
        write_all_stdout("{}\n", 3);
        return 0;
    }
    const uint8_t *data = (const uint8_t *)mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) { perror("mmap"); return 2; }

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    size_t workers = ncpu > 0 ? (size_t)ncpu : 1;
    if (workers > 64) workers = 64;
    uint64_t num_segs = (len - 1) / SEGMENT_BYTES + 1;
    if (num_segs < workers) workers = (size_t)num_segs;

    _Atomic uint64_t next_seg = 0;
    WorkerArg *args = (WorkerArg *)calloc(workers, sizeof(WorkerArg));
    pthread_t *tids = (pthread_t *)calloc(workers, sizeof(pthread_t));
    for (size_t i = 0; i < workers; i++) {
        args[i].data = data;
        args[i].len = len;
        args[i].num_segs = num_segs;
        args[i].next_seg = &next_seg;
        if (i > 0) pthread_create(&tids[i], NULL, worker_fn, &args[i]);
    }
    worker_fn(&args[0]);
    for (size_t i = 1; i < workers; i++) {
        pthread_join(tids[i], NULL);
    }
    munmap((void *)data, len);

    for (size_t i = 1; i < workers; i++) {
        WorkerTable *src = &args[i].wt;
        for (size_t u = 0; u < src->used_len; u++) {
            merge_into(&args[0].wt, &src->slots[src->used[u]], src->names);
        }
        wt_free(src);
    }

    WorkerTable *acc = &args[0].wt;
    size_t n_unique = acc->used_len;
    StationRow *rows = (StationRow *)malloc(n_unique * sizeof(StationRow));
    for (size_t i = 0; i < n_unique; i++) {
        const Entry *e = &acc->slots[acc->used[i]];
        rows[i] = (StationRow){
            .name = acc->names + e->key_off,
            .name_len = e->key_len,
            .min = e->min, .max = e->max, .sum = e->sum, .count = e->count
        };
    }
    qsort(rows, n_unique, sizeof(StationRow), cmp_station_row);

    char *out = (char *)malloc(n_unique * 140 + 16);
    size_t pos = 0;
    out[pos++] = '{';
    for (size_t i = 0; i < n_unique; i++) {
        if (i > 0) { out[pos++] = ','; out[pos++] = ' '; }
        memcpy(out + pos, rows[i].name, rows[i].name_len);
        pos += rows[i].name_len;
        out[pos++] = '=';
        pos += append_tenths(out + pos, rows[i].min);
        out[pos++] = '/';
        double mean_unrounded = ((double)rows[i].sum / 10.0) / (double)rows[i].count;
        int64_t mean_tenths = round_half_to_pos_inf(mean_unrounded * 10.0);
        pos += append_tenths(out + pos, mean_tenths);
        out[pos++] = '/';
        pos += append_tenths(out + pos, rows[i].max);
    }
    out[pos++] = '}';
    out[pos++] = '\n';
    write_all_stdout(out, pos);

    free(out);
    free(rows);
    wt_free(acc);
    free(args);
    free(tids);
    return 0;
}