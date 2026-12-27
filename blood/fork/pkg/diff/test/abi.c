#include <blood_diff.h>
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "ABI check failed at line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(void) {
    const uint8_t base[] = "one\ntwo\n", edit[] = "one\nthree\n";
    const uint8_t label[] = "file";
    uint8_t retained[512], once[512];

    CHECK(blood_diff_abi_version() == 1);
    const uint64_t h = blood_differ_new(base, sizeof base - 1);
    CHECK(h != 0);

    int64_t n = blood_differ_lines(h, edit, sizeof edit - 1, 0, NULL, 0);
    CHECK(n > 16 && n <= (int64_t)sizeof retained);
    CHECK(blood_differ_lines(h, edit, sizeof edit - 1, 0, retained, sizeof retained) == n);
    CHECK(blood_diff_lines(base, sizeof base - 1, edit, sizeof edit - 1, once, sizeof once) == n);
    CHECK(memcmp(retained, once, (size_t)n) == 0);

    // The last two little-endian fields of the header count additions and deletions.
    const uint8_t changed[8] = {1, 0, 0, 0, 1, 0, 0, 0};
    CHECK(memcmp(retained + 8, changed, sizeof changed) == 0);
    n = blood_differ_unified(h, edit, sizeof edit - 1,
        label, sizeof label - 1, label, sizeof label - 1, 3, 0, once, sizeof once - 1);
    CHECK(n > 0 && n < (int64_t)sizeof once);
    once[n] = 0;
    CHECK(strstr((const char *)once, "-two\n+three\n") != NULL);

    const uint8_t unchanged[8] = {0};
    CHECK(blood_differ_lines(h, base, sizeof base - 1, 0, retained, sizeof retained) >= 16);
    CHECK(memcmp(retained + 8, unchanged, sizeof unchanged) == 0);
    blood_differ_free(h);
    puts("C11: ABI 1, one-shot/retained match, unified patch and second revision OK");
    return 0;
}
