#include "fuzz_common.h"

extern int32_t bsqlite_fuzz_sql(const uint8_t *bytes_ptr, size_t bytes_len);

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    run_trap_selftest_if_set("FUZZ_SQL_TRAP_SELFTEST");
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fail_on_trap(bsqlite_fuzz_sql(data, size));
    return 0;
}
