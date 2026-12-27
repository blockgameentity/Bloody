#ifndef BSQLITE_FUZZ_COMMON_H
#define BSQLITE_FUZZ_COMMON_H

#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Exported by tools/bsqlite-trust/fuzz_pkg (built via build_fuzz.sh). */
extern int32_t bsqlite_fuzz_trap_probe(uint32_t index);
extern int32_t blood_cdylib_last_trap(void);
extern int32_t blood_last_trap_code(void);
extern const char *blood_last_trap_msg(void);

const char *__asan_default_options(void);

/*
 * Blood's cdylib export boundary parks its thread-local arena and bounded
 * scratch across calls, which LeakSanitizer reports as a constant exit-time
 * leak; disable leak checks while keeping aborts and signal handling explicit.
 * ASAN_OPTIONS still overrides these defaults. Include this header in a single
 * C translation unit per linked binary so this definition stays unique.
 */
const char *__asan_default_options(void) {
    return "detect_leaks=0:abort_on_error=1:handle_segv=1";
}

/*
 * A Blood trap crosses the @export boundary as status 0 (BSQLITE_TRAP). A trap
 * is a bug in bsqlite or the harness, never an input outcome: report the trap
 * text and raise SIGILL (falling back to __builtin_trap() if SIGILL returns)
 * so libFuzzer saves a crash artifact on both x86_64 and aarch64.
 */
static inline void fail_on_trap(int32_t rc) {
    if (rc == 0 || blood_cdylib_last_trap()) {
        fprintf(stderr, "BLOOD TRAP %d: %s\n", blood_last_trap_code(), blood_last_trap_msg());
        fflush(stderr);
        raise(SIGILL);
        __builtin_trap();
    }
}

static inline void run_trap_selftest_if_set(const char *env_name) {
    const char *probe = getenv(env_name);
    if (probe != NULL && probe[0] == '1') {
        fail_on_trap(bsqlite_fuzz_trap_probe(2u));
        fprintf(stderr, "trap selftest failed: trap probe returned without trapping\n");
        abort();
    }
}

#endif
