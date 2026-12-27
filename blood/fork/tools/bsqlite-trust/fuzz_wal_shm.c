#include "fuzz_common.h"

#include <string.h>

extern int32_t bsqlite_fuzz_wal(const uint8_t *bytes_ptr, size_t bytes_len);
extern size_t LLVMFuzzerMutate(uint8_t *data, size_t size, size_t max_size);

static int g_wal_no_fix = 0;
static int g_wal_env_checked = 0;

static void init_wal_env(void) {
    if (g_wal_env_checked) {
        return;
    }
    g_wal_env_checked = 1;
    const char *v = getenv("FUZZ_WAL_NO_FIX");
    if (v != NULL && v[0] == '1') {
        g_wal_no_fix = 1;
    }
}

static inline uint32_t load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void store_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

/* SQLite cumulative WAL checksum over complete 8-byte word pairs. */
static void wal_cksum_step(const uint8_t *data, size_t len, uint32_t *s1, uint32_t *s2, int big_endian) {
    uint32_t a = *s1;
    uint32_t b = *s2;
    size_t i = 0;
    if (big_endian) {
        for (; len - i >= 8u; i += 8u) {
            a += load_be32(data + i) + b;
            b += load_be32(data + i + 4u) + a;
        }
    } else {
        for (; len - i >= 8u; i += 8u) {
            a += load_le32(data + i) + b;
            b += load_le32(data + i + 4u) + a;
        }
    }
    *s1 = a;
    *s2 = b;
}

#define FUZZ_MAX_WAL_BYTES 262144u

/*
 * Repair WAL header magic (LE/BE), format version, power-of-2 page size
 * (512..65536), header cumulative checksum, frame salt copies, and chained
 * frame checksums so mutations penetrate past header/frame checksum gates.
 * Skip inputs outside [32, FUZZ_MAX_WAL_BYTES] (which fuzz_wal skips without
 * scanning) and leave 1/16 of mutations untouched so invalid-header and
 * bad-checksum paths still execute. Set FUZZ_WAL_NO_FIX=1 to disable repairs.
 */
size_t LLVMFuzzerCustomMutator(uint8_t *data, size_t size, size_t max_size, unsigned int seed) {
    if (max_size == 0u || data == NULL) {
        return 0u;
    }
    if (size > max_size) {
        size = max_size;
    }
    init_wal_env();
    size_t n = LLVMFuzzerMutate(data, size, max_size);
    if (n > max_size) {
        n = max_size;
    }
    if (g_wal_no_fix || n < 32u || n > FUZZ_MAX_WAL_BYTES || (seed & 15u) == 15u) {
        return n;
    }

    int big_endian = (data[3] & 1u) != 0u;
    store_be32(data + 0u, big_endian ? 0x377f0683u : 0x377f0682u);
    store_be32(data + 4u, 3007000u);

    /* Preserve an existing valid power-of-2 page size (512..65536); otherwise
     * pick one from bits outside seed's skip/clamp masks. Every valid size is a
     * multiple of 256, so data[11] is always 0x00 once stored and cannot carry
     * the chosen exponent across mutations. */
    uint32_t page_size = load_be32(data + 8u);
    if (page_size < 512u || page_size > 65536u || (page_size & (page_size - 1u)) != 0u) {
        page_size = 512u << ((seed >> 4) & 7u);
    }
    if (n >= 32u + 24u + 512u) {
        while (page_size > 512u && (size_t)(32u + 24u + page_size) > n) {
            page_size >>= 1;
        }
    }
    store_be32(data + 8u, page_size);

    uint32_t s1 = 0u;
    uint32_t s2 = 0u;
    wal_cksum_step(data, 24u, &s1, &s2, big_endian);
    store_be32(data + 24u, s1);
    store_be32(data + 28u, s2);

    size_t stride = 24u + (size_t)page_size;
    size_t nframes = (n - 32u) / stride;
    uint32_t lock_page = 0x40000000u / page_size + 1u;
    int clamp_ids = (seed & 3u) != 0u;
    uint32_t max_pg = (nframes > 250u) ? 256u : (uint32_t)(nframes + 4u);

    for (size_t i = 0; i < nframes; i++) {
        uint8_t *frame = data + 32u + i * stride;
        uint32_t pgno = load_be32(frame + 0u);
        if (clamp_ids) {
            pgno = 1u + (pgno % max_pg);
        }
        if (pgno == 0u || pgno > 0xfffffffeu || pgno == lock_page) {
            pgno = 1u;
        }
        store_be32(frame + 0u, pgno);

        uint32_t db_size = load_be32(frame + 4u);
        if (clamp_ids && db_size != 0u) {
            db_size = 1u + (db_size % max_pg);
        }
        if (db_size > 0xfffffffeu) {
            db_size = 0xfffffffeu;
        }
        store_be32(frame + 4u, db_size);

        memcpy(frame + 8u, data + 16u, 8u);
        wal_cksum_step(frame, 8u, &s1, &s2, big_endian);
        wal_cksum_step(frame + 24u, (size_t)page_size, &s1, &s2, big_endian);
        store_be32(frame + 16u, s1);
        store_be32(frame + 20u, s2);
    }

    return n;
}

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    init_wal_env();
    run_trap_selftest_if_set("FUZZ_WAL_SHM_TRAP_SELFTEST");
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fail_on_trap(bsqlite_fuzz_wal(data, size));
    return 0;
}
