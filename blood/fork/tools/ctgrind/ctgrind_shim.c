/* Test-only Valgrind ctgrind shim; never linked into `blood` or release archives.
 * Required because Valgrind's Memcheck client-request markers are C inline-asm macros. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <valgrind/memcheck.h>

#define CTGRIND_NOINLINE __attribute__((noinline))

CTGRIND_NOINLINE void blood_ctgrind_poison(void *p, size_t n) {
    if (p != NULL && n > 0) (void)VALGRIND_MAKE_MEM_UNDEFINED(p, n);
    __asm__ volatile("" : : "r"(p), "r"(n) : "memory");
}

CTGRIND_NOINLINE void blood_ctgrind_unpoison(void *p, size_t n) {
    __asm__ volatile("" : : "r"(p), "r"(n) : "memory");
    if (p != NULL && n > 0) (void)VALGRIND_MAKE_MEM_DEFINED(p, n);
}

CTGRIND_NOINLINE bool blood_ctgrind_unpoison_bool(bool v) {
    (void)VALGRIND_MAKE_MEM_DEFINED(&v, sizeof(v));
    __asm__ volatile("" : "+m"(v) : : "memory");
    return v;
}

CTGRIND_NOINLINE uint64_t blood_ctgrind_unpoison_u64(uint64_t v) {
    (void)VALGRIND_MAKE_MEM_DEFINED(&v, sizeof(v));
    __asm__ volatile("" : "+m"(v) : : "memory");
    return v;
}

CTGRIND_NOINLINE uint32_t blood_ctgrind_running(void) {
#ifdef BLOOD_CTGRIND_RELRO_PAD
    /* When LLD places two contiguous RW PT_LOAD segments with zero .relro_padding on a 4 KiB
     * page boundary, Valgrind 3.22 skips loading the binary's symtab/DWARF (all frames print as
     * `???`). Keeping one 16-byte relocated object shifts the first RW segment off
     * the page boundary so LLD emits non-empty .relro_padding without altering Blood codegen. */
    static void (*const pad[2])(void *, size_t) = { blood_ctgrind_poison, NULL };
    __asm__ volatile("" : : "r"(pad));
#endif
    return (uint32_t)RUNNING_ON_VALGRIND;
}
