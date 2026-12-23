// Between the title's calling convention (Microsoft x64) and Blood's, which on Linux is always
// System V. One function a direction and a signature: Clang writes the register moves, the shadow
// space and the saves of the registers only one side keeps (rdi, rsi, xmm6 to xmm15).
#include <stddef.h>
#include <stdint.h>

#define WIN64 __attribute__((ms_abi))

// A trap in Blood makes the call answer 0, which is success to the title (S_OK, RPC_S_OK).
// Every function whose 0 means success goes through this, which answers `failure` instead.
int32_t blood_last_trap_code(void);
static inline int32_t or_trap(int32_t result, int32_t failure) {
    return __builtin_expect(result == 0 && blood_last_trap_code() != 0, 0) ? failure : result;
}
#define RPC_S_INTERNAL_ERROR 1766
#define E_UNEXPECTED ((int32_t)0x8000FFFF)

// The title calls Blood.
int32_t victory_blood_uuid_from_a(const char *text, void *uuid);
WIN64 int32_t victory_blood64_UuidFromStringA(const char *text, void *uuid) {
    return or_trap(victory_blood_uuid_from_a(text, uuid), RPC_S_INTERNAL_ERROR);
}

int32_t victory_blood_uuid_from_w(const uint16_t *text, void *uuid);
WIN64 int32_t victory_blood64_UuidFromStringW(const uint16_t *text, void *uuid) {
    return or_trap(victory_blood_uuid_from_w(text, uuid), RPC_S_INTERNAL_ERROR);
}

double victory_blood_nine(uint32_t, double, int8_t, float, uint64_t, double, uint16_t, float, int64_t);
WIN64 double victory_blood64_nine(uint32_t a, double b, int8_t c, float d, uint64_t e, double f, uint16_t g, float h,
                                  int64_t i) {
    return victory_blood_nine(a, b, c, d, e, f, g, h, i);
}

uint64_t victory_blood_add(uint64_t a, uint64_t b);
WIN64 uint64_t victory_blood64_add(uint64_t a, uint64_t b) { return victory_blood_add(a, b); }

uint64_t victory_blood_each(uint64_t visit, uint64_t context, uint32_t count);
WIN64 uint64_t victory_blood64_each(uint64_t visit, uint64_t context, uint32_t count) {
    return victory_blood_each(visit, context, count);
}

int32_t victory_blood_item(const uint32_t *items, size_t count, uint32_t index, uint32_t *out);
WIN64 int32_t victory_blood64_item(const uint32_t *items, uint32_t count, uint32_t index, uint32_t *out) {
    return or_trap(victory_blood_item(items, count, index, out), E_UNEXPECTED);
}

// Blood calls the title.
uint64_t victory_blood_guest_visit(uint64_t visit, uint64_t context, uint32_t index, double half) {
    return ((WIN64 uint64_t(*)(uint64_t, uint32_t, double))visit)(context, index, half);
}
