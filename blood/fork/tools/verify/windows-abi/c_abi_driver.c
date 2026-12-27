/*
 * Native Windows C11 ABI verification driver (`c_abi_driver.c`).
 *
 * Compiled on Windows x64 with:
 *   clang -std=c11 -Wall -Wextra -Werror --target=x86_64-pc-windows-msvc \
 *         -I <header-dir> c_abi_driver.c win_m1_dll.lib -o c_abi_driver.exe
 *
 * Proves:
 *  1. `_Bool` (`zeroext i1`), `i8`, `i16`, `i32`, `i64`, `f32`, `f64` round-trips,
 *     including negative `i8`/`i16` values passed with deliberate garbage upper bits
 *     in x64 registers, plus 7-arg mixed Win64 stack spill.
 *  2. `@repr(C)` structs of size 1, 2, 4, 8 B (Win64 GPR) AND 3, 5, 12, 16, 24 B
 *     (Win64 indirect `ptr` param + hidden `sret` return), plus `mut` & nullable `Option`.
 *  3. `CFn<F>` + `@c_fn` + `@c_symbol` callback vtable passing scalars and 16B/24B
 *     aggregates across C <-> Blood, plus C `CFn` & nullable `Option<CFn>` round-trips.
 *  4. Concurrent calls into the CDylib from both the main thread AND multiple Win32
 *     `CreateThread` worker threads (proving `_DllMainCRTStartup` + `_tls_used` TLS
 *     initialization and per-thread Blood runtime/arena/slab isolation).
 *  5. `--trigger-ffi-trap`: a refused export records the bounds trap and returns zero.
 *     A subsequent valid call on the same thread succeeds and clears the record.
 */

#include "win_m1_dll.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

_Static_assert(sizeof(win_m1_dll_S1) == 1, "S1 must be 1 byte");
_Static_assert(sizeof(win_m1_dll_S2) == 2, "S2 must be 2 bytes");
_Static_assert(sizeof(win_m1_dll_S3) == 3, "S3 must be 3 bytes");
_Static_assert(sizeof(win_m1_dll_S4) == 4, "S4 must be 4 bytes");
_Static_assert(sizeof(win_m1_dll_S5) == 5, "S5 must be 5 bytes");
_Static_assert(sizeof(win_m1_dll_S8) == 8, "S8 must be 8 bytes");
_Static_assert(sizeof(win_m1_dll_S12) == 12, "S12 must be 12 bytes");
_Static_assert(sizeof(win_m1_dll_S16) == 16, "S16 must be 16 bytes");
_Static_assert(sizeof(win_m1_dll_S24) == 24, "S24 must be 24 bytes");
_Static_assert(sizeof(win_m1_dll_CallbackVTable) == 40, "CallbackVTable must be 40 bytes");

static int g_failures = 0;

static void check(bool cond, const char *name, const char *detail) {
    if (cond) {
        printf("[PASS] %s: %s\n", name, detail);
    } else {
        g_failures++;
        printf("[FAIL] %s: %s\n", name, detail);
        fprintf(stderr, "[FAIL] %s: %s\n", name, detail);
    }
}

static bool f32_near(float a, float b) {
    return fabsf(a - b) < 1e-5f;
}

static bool f64_near(double a, double b) {
    return fabs(a - b) < 1e-12;
}

/* Host C callbacks round-tripped through Blood as `CFn<F>` / `Option<CFn<F>>`. */
static int64_t c_host_cb(int32_t x, double y) {
    return (int64_t)x * 100 + (int64_t)y;
}

static int32_t c_opt_cb(int32_t x) {
    return x * 7 + 1;
}

/* Reference computation matching `win_m1_thread_work(seed, count)` in `dll/src/abi.blood`. */
static uint64_t expected_thread_work(uint64_t seed, uint64_t count) {
    uint64_t n = count > 4096u ? 4096u : count;
    uint64_t arena_sum = 0;
    for (uint64_t i = 0; i < 256u; i++) {
        arena_sum += (i + seed) & 0xFFu;
    }
    uint64_t map_len = n < 64u ? n : 64u;
    uint64_t total = arena_sum + map_len;
    for (uint64_t i = 0; i < n; i++) {
        total += (i + seed) * 3u + 1u;
    }
    return total;
}

static void prove_scalars(void) {
    /* _Bool round-trip + verify returned register low byte is strictly 0 or 1. */
    bool b0 = win_m1_bool_invert(false);
    bool b1 = win_m1_bool_invert(true);
    typedef uint64_t (*raw_bool_fn)(uint64_t);
    volatile raw_bool_fn raw_inv = (raw_bool_fn)(void (*)(void))win_m1_bool_invert;
    uint64_t r0 = raw_inv(0ULL);
    uint64_t r1 = raw_inv(1ULL);
    check(b0 == true && b1 == false && (r0 & 0xFFULL) == 1ULL && (r1 & 0xFFULL) == 0ULL,
          "scalars.bool", "true/false invert + zeroext i1 clean");

    /* Normal negative & boundary i8/i16/i32/i64/f32/f64 round-trips. */
    bool basic_ok =
        win_m1_i8_widen((int8_t)-1) == -1 &&
        win_m1_i8_widen((int8_t)-42) == -42 &&
        win_m1_i8_widen((int8_t)-128) == -128 &&
        win_m1_i8_widen((int8_t)127) == 127 &&
        win_m1_i8_roundtrip((int8_t)-41) == (int8_t)-42 &&
        win_m1_i16_widen((int16_t)-1) == -1 &&
        win_m1_i16_widen((int16_t)-12345) == -12345 &&
        win_m1_i16_widen((int16_t)-32768) == -32768 &&
        win_m1_i16_widen((int16_t)32767) == 32767 &&
        win_m1_i16_roundtrip((int16_t)-100) == (int16_t)-97 &&
        win_m1_i32_roundtrip(-1000, 500) == -3500 &&
        win_m1_i64_roundtrip(0x0123456789ABCDEFLL, 42LL) ==
            ((0x0123456789ABCDEFLL ^ 0x123456789ABCDEF0LL) + 42LL) &&
        f32_near(win_m1_f32_roundtrip(-3.25f, 1.5f), -6.625f) &&
        f64_near(win_m1_f64_roundtrip(-120.0, 2.5), -32.5);
    check(basic_ok, "scalars.basic", "i8/i16/i32/i64/f32/f64 round-trips");

    /*
     * Dirty upper register bits test: on Win64/x64, callers are NOT required to sign-extend
     * the upper 56/48 bits of RCX when passing `int8_t` / `int16_t`. Passing garbage in bits
     * [63:8] / [63:16] via an indirect cast proves Blood's `@export` wrapper properly extracts
     * and sign-extends only the low 8 / 16 bits.
     */
    typedef int64_t (*dirty_widen_fn)(uint64_t);
    volatile dirty_widen_fn dirty_i8 = (dirty_widen_fn)(void (*)(void))win_m1_i8_widen;
    volatile dirty_widen_fn dirty_i16 = (dirty_widen_fn)(void (*)(void))win_m1_i16_widen;
    int64_t d_i8_neg = dirty_i8(0xDEADBEEFCAFE00D6ULL);   /* low 8 bits 0xD6 == (int8_t)-42 */
    int64_t d_i8_pos = dirty_i8(0xFFFFFFFFFFFF007FULL);   /* low 8 bits 0x7F == (int8_t)+127 */
    int64_t d_i16_neg = dirty_i16(0xDEADBEEFCAFACFC7ULL); /* low 16 bits 0xCFC7 == (int16_t)-12345 */
    int64_t d_i16_pos = dirty_i16(0xFFFFFFFFFFFF1234ULL); /* low 16 bits 0x1234 == (int16_t)+4660 */
    check(d_i8_neg == -42 && d_i8_pos == 127 && d_i16_neg == -12345 && d_i16_pos == 4660,
          "scalars.dirty_upper_bits", "negative/positive i8+i16 ignore garbage upper bits");

    /* 7-argument mixed int/float call crossing Win64 4-register home slots + stack spill. */
    int64_t m_true = win_m1_mixed_scalars(true, (int8_t)-5, (int16_t)-20, -30, 400LL, 12.0f, 34.0);
    int64_t m_false = win_m1_mixed_scalars(false, (int8_t)5, (int16_t)20, 30, -400LL, -12.0f, -34.0);
    int64_t want_true = 1000000LL - 5LL - 200LL - 3000LL + 400LL + 12LL + 34LL;
    int64_t want_false = -1000000LL + 5LL + 200LL + 3000LL - 400LL - 12LL - 34LL;
    check(m_true == want_true && m_false == want_false,
          "scalars.mixed_7args", "4-reg home + stack spill args 5..7");
}

static void prove_aggregates(void) {
    /* 1, 2, 4, 8-byte @repr(C) structs (Win64 GPR). */
    win_m1_dll_S1 r1 = win_m1_s1_rt((win_m1_dll_S1){ .a = 0x5Au });
    win_m1_dll_S2 r2 = win_m1_s2_rt((win_m1_dll_S2){ .a = 10u, .b = -19 });
    win_m1_dll_S4 r4 = win_m1_s4_rt((win_m1_dll_S4){ .a = 300u, .b = -50 });
    win_m1_dll_S8 r8 = win_m1_s8_rt((win_m1_dll_S8){ .a = -42, .b = 3.5f });
    bool gpr_ok =
        r1.a == 0xFFu &&
        r2.a == 11u && r2.b == 19 &&
        r4.a == 310u && r4.b == -57 &&
        r8.a == 58 && f32_near(r8.b, -7.0f);
    check(gpr_ok, "aggregates.gpr_1_2_4_8", "S1/S2/S4/S8 by-value GPR round-trips");

    /* 3, 5, 12, 16, 24-byte @repr(C) structs (Win64 indirect ptr + hidden sret return). */
    win_m1_dll_S3 r3 = win_m1_s3_rt((win_m1_dll_S3){ .a = 11u, .b = 22u, .c = 33u });
    win_m1_dll_S5 r5 = win_m1_s5_rt((win_m1_dll_S5){ .a = 1u, .b = 2u, .c = 0xF0u, .d = 4u, .e = 5u });
    win_m1_dll_S12 r12 = win_m1_s12_rt((win_m1_dll_S12){ .a = 100, .b = 37, .c = 2.5f });
    win_m1_dll_S16 r16 = win_m1_s16_rt((win_m1_dll_S16){ .a = -20LL, .b = 10.0 });
    win_m1_dll_S24 r24 = win_m1_s24_rt((win_m1_dll_S24){
        .a = 500LL, .b = -1.5, .c = 77, .d = 0x12345678u
    });
    bool sret_ok =
        r3.a == 33u && r3.b == 24u && r3.c == 11u &&
        r5.a == 5u && r5.b == 5u && r5.c == 0xFFu && r5.d == 4u && r5.e == 1u &&
        r12.a == 137 && r12.b == 63 && f32_near(r12.c, 3.75f) &&
        r16.a == -53LL && f64_near(r16.b, 7.5) &&
        r24.a == 1500LL && f64_near(r24.b, -6.0) && r24.c == -77 && r24.d == 0xEDCB5678u;
    check(sret_ok, "aggregates.indirect_sret_3_5_12_16_24",
          "S3/S5/S12/S16/S24 indirect ptr + sret round-trips");

    /* Mut out-param + nullable Option<S16> (both NULL and non-NULL). */
    win_m1_dll_S16 dst = { .a = 10LL, .b = 1.5 };
    win_m1_dll_S16 delta = { .a = 32LL, .b = 2.25 };
    bool m_none = win_m1_s16_mutate(&dst, NULL);
    bool m_some = win_m1_s16_mutate(&dst, &delta);
    check(!m_none && m_some && dst.a == 42LL && f64_near(dst.b, 3.75),
          "aggregates.mut_and_option", "S16 mut out-param + NULL/Some Option");
}

static void prove_callbacks(void) {
    win_m1_dll_CallbackVTable vt_none =
        win_m1_fill_vtable(c_host_cb, NULL);
    win_m1_dll_CallbackVTable vt_some =
        win_m1_fill_vtable(c_host_cb, c_opt_cb);

    bool ptrs_ok =
        vt_none.cb_scalar != NULL && vt_none.cb_s16 != NULL && vt_none.cb_s24 != NULL &&
        vt_none.echoed_c_cb == c_host_cb && !vt_none.had_opt_cb &&
        vt_some.echoed_c_cb == c_host_cb && vt_some.had_opt_cb;

    typedef int64_t (*cb_scalar_fn)(int32_t, int8_t, int16_t, double, bool);
    typedef win_m1_dll_S16 (*cb_s16_fn)(win_m1_dll_S16, int32_t);
    typedef win_m1_dll_S24 (*cb_s24_fn)(win_m1_dll_S24, int64_t);
    typedef int64_t (*host_cb_fn)(int32_t, double);

    cb_scalar_fn f_scalar = (cb_scalar_fn)vt_some.cb_scalar;
    cb_s16_fn f_s16 = (cb_s16_fn)vt_some.cb_s16;
    cb_s24_fn f_s24 = (cb_s24_fn)vt_some.cb_s24;
    host_cb_fn f_echo = (host_cb_fn)vt_some.echoed_c_cb;

    int64_t s_pos = f_scalar(5, (int8_t)-3, (int16_t)20, 7.0, true);
    int64_t s_neg = f_scalar(5, (int8_t)-3, (int16_t)20, 7.0, false);
    /* base = 5000 - 30 + 20 + 7 = 4997 */
    win_m1_dll_S16 a16 = f_s16((win_m1_dll_S16){ .a = 100LL, .b = 3.5 }, 11);
    win_m1_dll_S24 a24 = f_s24((win_m1_dll_S24){ .a = 50LL, .b = 2.0, .c = -10, .d = 0xF0u }, 8LL);
    int64_t echo_res = f_echo(42, 7.0);

    bool calls_ok =
        s_pos == 4998LL && s_neg == -4997LL &&
        a16.a == 111LL && f64_near(a16.b, 18.0) &&
        a24.a == 42LL && f64_near(a24.b, 2.5) && a24.c == -3 && a24.d == 0xAAu &&
        echo_res == 4207LL;
    check(ptrs_ok && calls_ok, "callbacks.cfn_vtable",
          "CFn round-trip + @c_fn scalar/S16/S24 callbacks");
}

typedef struct WorkerArg {
    uint64_t seed;
    uint64_t count;
    bool ok;
} WorkerArg;

static bool run_worker_body(uint64_t seed, uint64_t count) {
    uint64_t got = win_m1_thread_work(seed, count);
    uint64_t want = expected_thread_work(seed, count);
    if (got != want) return false;

    /* Also verify aggregate & CFn calls on the worker thread. */
    win_m1_dll_S16 s16 = win_m1_s16_rt((win_m1_dll_S16){ .a = (int64_t)seed, .b = 4.0 });
    if (s16.a != (int64_t)seed * 3LL + 7LL || !f64_near(s16.b, 1.5)) return false;

    win_m1_dll_CallbackVTable vt = win_m1_fill_vtable(c_host_cb, NULL);
    return vt.cb_s24 != NULL && vt.echoed_c_cb == c_host_cb;
}

#ifdef _WIN32
static DWORD WINAPI win32_worker_entry(LPVOID param) {
    WorkerArg *arg = (WorkerArg *)param;
    arg->ok = run_worker_body(arg->seed, arg->count);
    return arg->ok ? 0u : 1u;
}
#else
static void *posix_worker_entry(void *param) {
    WorkerArg *arg = (WorkerArg *)param;
    arg->ok = run_worker_body(arg->seed, arg->count);
    return NULL;
}
#endif

static void prove_multithread(void) {
    bool main_ok = run_worker_body(1ULL, 512ULL);

    WorkerArg args[4] = {
        { .seed = 10ULL, .count = 600ULL, .ok = false },
        { .seed = 20ULL, .count = 700ULL, .ok = false },
        { .seed = 30ULL, .count = 800ULL, .ok = false },
        { .seed = 40ULL, .count = 900ULL, .ok = false },
    };

#ifdef _WIN32
    HANDLE threads[4];
    for (int i = 0; i < 4; i++) {
        threads[i] = CreateThread(NULL, 0, win32_worker_entry, &args[i], 0, NULL);
        if (threads[i] == NULL) {
            check(false, "multithread.create_thread", "CreateThread failed");
            return;
        }
    }
    DWORD wait_rc = WaitForMultipleObjects(4, threads, TRUE, 30000);
    for (int i = 0; i < 4; i++) {
        CloseHandle(threads[i]);
    }
    bool workers_ok = (wait_rc == WAIT_OBJECT_0);
#else
    pthread_t threads[4];
    for (int i = 0; i < 4; i++) {
        if (pthread_create(&threads[i], NULL, posix_worker_entry, &args[i]) != 0) {
            check(false, "multithread.pthread_create", "pthread_create failed");
            return;
        }
    }
    bool workers_ok = true;
    for (int i = 0; i < 4; i++) {
        if (pthread_join(threads[i], NULL) != 0) workers_ok = false;
    }
#endif

    for (int i = 0; i < 4; i++) {
        if (!args[i].ok) workers_ok = false;
    }
    check(main_ok && workers_ok, "multithread.tls_and_heap",
          "main thread + 4 worker threads (Vec/str/Map/Arena + ABI)");
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--trigger-ffi-trap") == 0) {
        uint64_t v = win_m1_trigger_trap(9ULL);
        const char *msg = blood_last_trap_msg();
        check(v == 0 && blood_cdylib_last_trap() == 1 && blood_last_trap_code() > 0 &&
                  msg != NULL && strstr(msg, "bounds_check") != NULL,
              "ffi.trap", "zero sentinel and a bounds-check record on the calling thread");

        /* The next export must work and clear the previous call's trap record. */
        v = win_m1_trigger_trap(1ULL);
        msg = blood_last_trap_msg();
        check(v == 22 && blood_cdylib_last_trap() == 0 && blood_last_trap_code() == 0 &&
                  msg != NULL && msg[0] == '\0',
              "ffi.recovery", "valid index returns 22 and clears the trap");
        if (g_failures != 0) return 1;
        puts("WIN_M1_FFI_TRAP_PASS");
        return 0;
    }

    prove_scalars();
    prove_aggregates();
    prove_callbacks();
    prove_multithread();

    if (g_failures == 0) {
        printf("WIN_M1_DLL_ALL_PASS\n");
        return 0;
    }
    printf("WIN_M1_DLL_FAILED=%d\n", g_failures);
    return 1;
}