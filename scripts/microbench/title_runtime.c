// CPU-only micro-bench for docs/status/title-runtime-2026-12-21.md.
// gcc -O2 -mavx2 -o title_runtime title_runtime.c && nice -n 19 ./title_runtime
// 1. cost of one SIGILL round trip emulated in a handler (what every `clzero` loop of the title costs
//    on Linux), against the same zeroing with plain stores and with a collapsed single memset.
// 2. 32-byte descriptor reads (the title's +0x4d9efd0 copy loop shape) from a cacheable memfd view,
//    an anonymous mapping and a memfd view seen through a second alias, sequential and random.
#define _GNU_SOURCE
#include <immintrin.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

static void on_ill(int s, siginfo_t *i, void *c) {
    ucontext_t *uc = c;
    uc->uc_mcontext.gregs[REG_RIP] += 2; // ud2
    (void)s; (void)i;
}

static void on_ill_zero(int s, siginfo_t *i, void *c) {
    // Emulates `clzero; add rax,0x40; cmp rax,limit; jb` as the loader does: whole loop, one pass.
    ucontext_t *uc = c;
    uint64_t rax = uc->uc_mcontext.gregs[REG_RAX], lim = uc->uc_mcontext.gregs[REG_R10];
    memset((void *)rax, 0, lim - rax);
    uc->uc_mcontext.gregs[REG_RAX] = lim;
    uc->uc_mcontext.gregs[REG_RIP] += 2;
    (void)s; (void)i;
}

static void bench_signal(void) {
    stack_t ss = { .ss_sp = malloc(1 << 16), .ss_size = 1 << 16 };
    sigaltstack(&ss, NULL);
    struct sigaction sa = { .sa_sigaction = on_ill, .sa_flags = SA_SIGINFO | SA_ONSTACK };
    sigaction(SIGILL, &sa, NULL);
    const int n = 200000;
    // warm
    for (int i = 0; i < 1000; i++) __asm__ volatile("ud2");
    double t = now();
    for (int i = 0; i < n; i++) __asm__ volatile("ud2");
    printf("SIGILL round trip (handler skips ud2): %.0f ns each\n", (now() - t) / n);

    sa.sa_sigaction = on_ill_zero;
    sigaction(SIGILL, &sa, NULL);
    static char buf[1 << 16] __attribute__((aligned(64)));
    for (size_t bytes = 0xcc0; bytes <= 0x1b80; bytes += 0xec0) {
        t = now();
        for (int i = 0; i < n; i++) {
            uint64_t rax = (uint64_t)buf, lim = rax + bytes;
            __asm__ volatile("mov %0,%%rax\n mov %1,%%r10\n ud2" ::"r"(rax), "r"(lim) : "rax", "r10", "memory");
        }
        printf("SIGILL + memset of %zu B (collapsed clzero loop): %.0f ns each\n", bytes, (now() - t) / n);
    }
    // plain code for the same zeroing
    for (size_t bytes = 0xcc0; bytes <= 0x1b80; bytes += 0xec0) {
        t = now();
        for (int i = 0; i < n; i++) {
            uint64_t *p = (uint64_t *)buf, *e = (uint64_t *)(buf + bytes);
            for (; p < e; p += 8)
                __asm__ volatile("movq $0,(%0)\n movq $0,8(%0)\n movq $0,16(%0)\n movq $0,24(%0)\n"
                                 "movq $0,32(%0)\n movq $0,40(%0)\n movq $0,48(%0)\n movq $0,56(%0)" ::"r"(p) : "memory");
        }
        printf("plain 8-byte-store stub, %zu B: %.0f ns each\n", bytes, (now() - t) / n);
    }
    sa.sa_handler = SIG_DFL;
    sigaction(SIGILL, &sa, NULL);
}

static uint64_t rng = 88172645463325252ull;
static inline uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static double reads(volatile uint8_t *base, size_t size, int random, int cold, const char *name) {
    const size_t n = 4 << 20; // 32-byte reads
    size_t slots = size / 32;
    __m256i acc = _mm256_setzero_si256();
    if (cold) { // evict by touching 64 MiB elsewhere
        static char *junk; if (!junk) { junk = malloc(64 << 20); memset(junk, 1, 64 << 20); }
        for (size_t i = 0; i < (64 << 20); i += 64) junk[i]++;
    }
    double t = now();
    uint64_t idx = 0;
    for (size_t i = 0; i < n; i++) {
        idx = random ? xr() % slots : (idx + 1) % slots;
        acc = _mm256_xor_si256(acc, _mm256_loadu_si256((const __m256i *)(base + idx * 32)));
    }
    double ns = (now() - t) / n;
    printf("%-34s %s %s: %6.2f ns per 32 B read (%s)\n", name, random ? "random" : "seq   ", cold ? "cold" : "warm", ns,
           _mm256_testz_si256(acc, acc) ? "" : "");
    return ns;
}

static void bench_memory(void) {
    size_t size = 512u << 20;
    int fd = memfd_create("title", 0);
    ftruncate(fd, size);
    uint8_t *a = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    uint8_t *alias = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    uint8_t *anon = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *anon_thp = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(anon_thp, size, MADV_HUGEPAGE);
    memset(a, 1, size); memset(anon, 1, size); memset(anon_thp, 1, size);
    // a 38 MiB heap like the title's resource heap, and the whole 512 MiB
    size_t sizes[] = { 38u << 20, 512u << 20 };
    for (int s = 0; s < 2; s++) {
        printf("-- region %zu MiB\n", sizes[s] >> 20);
        for (int random = 0; random < 2; random++) {
            reads(a, sizes[s], random, 0, "memfd MAP_SHARED view (4K pages)");
            reads(alias, sizes[s], random, 0, "memfd 2nd alias view");
            reads(anon, sizes[s], random, 0, "anon 4K");
            reads(anon_thp, sizes[s], random, 0, "anon MADV_HUGEPAGE");
        }
    }
    // pointer chase like the descriptor lookup: table -> object -> descriptor (3 dependent loads)
    size_t slots = (256u << 20) / 8;
    uint64_t *chain = (uint64_t *)a;
    for (size_t i = 0; i < slots; i++) chain[i] = i;
    for (size_t i = slots - 1; i > 0; i--) { size_t j = xr() % i; uint64_t x = chain[i]; chain[i] = chain[j]; chain[j] = x; } // Sattolo: one cycle
    uint64_t *chain_anon = (uint64_t *)anon;
    memcpy(chain_anon, chain, slots * 8);
    const size_t n = 2 << 20;
    uint64_t p = 0;
    double t = now();
    for (size_t i = 0; i < n; i++) p = chain[p];
    printf("dependent chase over 256 MiB memfd: %.1f ns/hop (%lu)\n", (now() - t) / n, (unsigned long)p);
    t = now();
    for (size_t i = 0; i < n; i++) p = chain_anon[p];
    printf("dependent chase over 256 MiB anon : %.1f ns/hop (%lu)\n", (now() - t) / n, (unsigned long)p);
    uint64_t *chain_thp = (uint64_t *)anon_thp;
    memcpy(chain_thp, chain, slots * 8);
    t = now();
    for (size_t i = 0; i < n; i++) p = chain_thp[p];
    printf("dependent chase over 256 MiB anon MADV_HUGEPAGE: %.1f ns/hop (%lu)\n", (now() - t) / n, (unsigned long)p);
    // The WC point of comparison cannot be made without a device: an uncached read is ~100+ ns per line.
}

void bench_cores(void);
int main(void) {
    bench_signal();
    bench_memory();
    bench_cores();
    return 0;
}

// 3. A line another core just wrote (what the title's descriptor copy meets when our stamp threads
//    rewrote the record): dependent loads over 4096 lines written by thread A, read by thread B.
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#define LINES 4096
static volatile uint64_t sink;
static uint64_t (*lines)[8];
static atomic_int phase;
static int cpu_a, cpu_b;
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
static void *writer(void *arg) {
    (void)arg; pin(cpu_a);
    for (int round = 0; round < 200; round++) {
        while (atomic_load(&phase) != 2 * round) ;
        for (int i = 0; i < LINES; i++) lines[i][0] = (uint64_t)(((uint64_t)i * 1103515245u + 12345u + round * 2u) % LINES);
        atomic_store(&phase, 2 * round + 1);
    }
    return NULL;
}
static void bench_c2c(int a, int b, const char *name) {
    cpu_a = a; cpu_b = b;
    lines = aligned_alloc(64, LINES * 64);
    memset(lines, 0, LINES * 64);
    atomic_store(&phase, 0);
    pthread_t t; pthread_create(&t, NULL, writer, NULL);
    pin(b);
    double total = 0; long hops = 0, local_hops = 0; double local_total = 0;
    for (int round = 0; round < 200; round++) {
        while (atomic_load(&phase) != 2 * round + 1) ;
        uint64_t p = 0; double t0 = now();
        for (int i = 0; i < LINES; i++) p = lines[p][0] ^ (i & 0); // dependent where the value says so
        total += now() - t0; hops += LINES;
        t0 = now();
        for (int i = 0; i < LINES; i++) p = lines[p][0] ^ (i & 0); // now local (lines are shared, in our L1/L2)
        local_total += now() - t0; local_hops += LINES;
        sink = p;
        atomic_store(&phase, 2 * round + 2);
    }
    pthread_join(t, NULL);
    printf("%-26s first read of lines the other core wrote: %6.1f ns/line; read again: %5.1f ns/line\n", name, total / hops, local_total / local_hops);
    free(lines);
}
void bench_cores(void) {
    bench_c2c(0, 2, "P-core <- P-core (diff core)");
    bench_c2c(0, 1, "P-core <- own SMT sibling");
    bench_c2c(0, 20, "P-core <- E-core");
    bench_c2c(20, 0, "E-core <- P-core");
}
