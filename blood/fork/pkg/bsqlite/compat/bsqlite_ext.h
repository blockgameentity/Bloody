#ifndef BSQLITE_EXT_H
#define BSQLITE_EXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Extended open flags matching SQLite public values plus high-bit Blood flags.
 * Use the generated blood_sqlite.h definition when available. */
#ifndef BSQLITE_OPEN_READONLY
#define BSQLITE_OPEN_READONLY   1u
#endif
#define BSQLITE_OPEN_READWRITE  0x00000002u
#define BSQLITE_OPEN_CREATE     0x00000004u
#define BSQLITE_OPEN_MEMORY     0x00000080u
#define BSQLITE_OPEN_NOFOLLOW   0x01000000u
#define BSQLITE_OPEN_REAL_CLOCK 0x10000000u
#define BSQLITE_OPEN_TEMP       0x20000000u

/* Additional primary bsqlite status codes (negative SQLite codes). */
#define BSQLITE_READONLY        (-8)
#define BSQLITE_CANTOPEN        (-14)

/* Transaction states reported by bsqlite_db_state. */
#define BSQLITE_TXN_NONE        0u
#define BSQLITE_TXN_READ        1u
#define BSQLITE_TXN_WRITE       2u

/* Standard SQLite extended result codes reported by bsqlite_errinfo. */
#define BSQLITE_BUSY_SNAPSHOT         517
#define BSQLITE_CONSTRAINT_CHECK      275
#define BSQLITE_CONSTRAINT_FOREIGNKEY 787
#define BSQLITE_CONSTRAINT_NOTNULL    1299
#define BSQLITE_CONSTRAINT_PRIMARYKEY 1555
#define BSQLITE_CONSTRAINT_TRIGGER    1811
#define BSQLITE_CONSTRAINT_UNIQUE     2067
#define BSQLITE_CONSTRAINT_ROWID      2579
#define BSQLITE_CONSTRAINT_DATATYPE   3091

extern int32_t bsqlite_open_v2(const uint8_t *path_ptr, size_t path_len, uint32_t flags, uint64_t *db, uint8_t *err_out_ptr, size_t err_out_len, uint64_t *err_len);
extern int32_t bsqlite_set_clock_ns(uint64_t db, int64_t wall_ns, int32_t zone_offset_s);
extern int32_t bsqlite_set_real_clock(uint64_t db, uint32_t enabled);
extern int32_t bsqlite_prepare_next(uint64_t db, const uint8_t *sql_ptr, size_t sql_len, uint64_t *stmt, uint64_t *tail, uint32_t *is_empty);
extern int32_t bsqlite_column_fetch(uint64_t stmt, uint32_t column, uint32_t as_text, uint32_t *kind, uint8_t *out_ptr, size_t out_len, uint64_t *needed);
extern int32_t bsqlite_column_decltype(uint64_t stmt, uint32_t column, uint8_t *out_ptr, size_t out_len, uint64_t *needed);
extern int32_t bsqlite_stmt_info(uint64_t stmt, uint32_t *readonly, uint32_t *busy, uint32_t *col_count, uint32_t *param_count);
extern int32_t bsqlite_stmt_sql(uint64_t stmt, uint8_t *out_ptr, size_t out_len, uint64_t *needed);
extern int32_t bsqlite_db_state(uint64_t db, int64_t *changes, int64_t *total, int64_t *rowid, uint32_t *txn_state);
extern int32_t bsqlite_get_autocommit(uint64_t db, uint32_t *autocommit);
extern int32_t bsqlite_errinfo(uint64_t handle, int32_t *primary, int32_t *extended, int32_t *err_offset, uint8_t *out_ptr, size_t out_len, uint64_t *needed);
extern int32_t bsqlite_bind_parameter_name(uint64_t stmt, uint32_t index, uint8_t *out_ptr, size_t out_len, uint64_t *needed);
extern int32_t bsqlite_bind_parameter_index(uint64_t stmt, const uint8_t *name_ptr, size_t name_len, uint32_t *index);
extern int32_t bsqlite_export_db(uint64_t db, uint8_t *out_ptr, size_t out_len, uint64_t *needed);

#ifdef __cplusplus
}
#endif

#endif /* BSQLITE_EXT_H */
