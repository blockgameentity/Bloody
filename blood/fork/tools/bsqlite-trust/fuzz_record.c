#include "fuzz_common.h"

extern int32_t bsqlite_fuzz_decode_record(const uint8_t *bytes_ptr, size_t bytes_len);
extern int32_t bsqlite_fuzz_decode_page(const uint8_t *bytes_ptr, size_t bytes_len, uint32_t page_size);

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    run_trap_selftest_if_set("FUZZ_RECORD_TRAP_SELFTEST");
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fail_on_trap(bsqlite_fuzz_decode_record(data, size));

    uint32_t page_size = 0u;
    if (size >= 2u) {
        uint32_t raw = ((uint32_t)data[0] << 8) | (uint32_t)data[1];
        page_size = 512u << (raw & 7u);
    }
    fail_on_trap(bsqlite_fuzz_decode_page(data, size, page_size));
    fail_on_trap(bsqlite_fuzz_decode_page(data, size, 0u));
    return 0;
}
