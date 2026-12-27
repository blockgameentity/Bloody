/* Standalone public C/C++ header for the bsqlite drop-in libsqlite3 ABI shim.
 *
 * Declares the exact 194 sqlite3_* functions exported by pkg/bsqlite/compat along
 * with the standard SQLite ABI typedefs and SQLITE_* constants.
 */
#ifndef SQLITE3_H
#define SQLITE3_H

#ifdef __cplusplus
extern "C" {
#endif

#ifndef SQLITE_EXTERN
#define SQLITE_EXTERN extern
#endif
#ifndef SQLITE_API
#define SQLITE_API
#endif
#ifndef SQLITE_CDECL
#define SQLITE_CDECL
#endif
#ifndef SQLITE_APICALL
#define SQLITE_APICALL
#endif
#ifndef SQLITE_STDCALL
#define SQLITE_STDCALL SQLITE_APICALL
#endif
#ifndef SQLITE_CALLBACK
#define SQLITE_CALLBACK
#endif
#ifndef SQLITE_SYSAPI
#define SQLITE_SYSAPI
#endif
#ifndef SQLITE_DEPRECATED
#define SQLITE_DEPRECATED
#endif
#ifndef SQLITE_EXPERIMENTAL
#define SQLITE_EXPERIMENTAL
#endif

/* Version identity (single source for sqlite3_shim.c, build.sh, and run_drivers.sh). */
#define SQLITE_VERSION        "3.55.0"
#define SQLITE_VERSION_NUMBER 3055000
#define SQLITE_SOURCE_ID      "bsqlite-compat 3.55.0"

/* 64-bit integer types matching SQLite's ABI (long long on LP64/LLP64/ILP32). */
#ifdef SQLITE_INT64_TYPE
typedef SQLITE_INT64_TYPE sqlite_int64;
#ifdef SQLITE_UINT64_TYPE
typedef SQLITE_UINT64_TYPE sqlite_uint64;
#else
typedef unsigned SQLITE_INT64_TYPE sqlite_uint64;
#endif
#elif defined(_MSC_VER) || defined(__BORLANDC__)
typedef __int64 sqlite_int64;
typedef unsigned __int64 sqlite_uint64;
#elif (defined(__GNUC__) || defined(__clang__)) && \
      ((defined(__cplusplus) && __cplusplus < 201103L) || \
       (!defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 199901L)))
__extension__ typedef long long int sqlite_int64;
__extension__ typedef unsigned long long int sqlite_uint64;
#else
typedef long long int sqlite_int64;
typedef unsigned long long int sqlite_uint64;
#endif
typedef sqlite_int64 sqlite3_int64;
typedef sqlite_uint64 sqlite3_uint64;

/* Opaque handle and callback typedefs. */
typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;
typedef struct sqlite3_value sqlite3_value;
typedef struct sqlite3_context sqlite3_context;
typedef struct sqlite3_backup sqlite3_backup;
typedef struct sqlite3_blob sqlite3_blob;
typedef struct sqlite3_mutex sqlite3_mutex;
typedef struct sqlite3_vfs sqlite3_vfs;
typedef struct sqlite3_file sqlite3_file;
typedef struct sqlite3_io_methods sqlite3_io_methods;
typedef struct sqlite3_module sqlite3_module;
typedef struct sqlite3_vtab sqlite3_vtab;
typedef struct sqlite3_vtab_cursor sqlite3_vtab_cursor;
typedef struct sqlite3_index_info sqlite3_index_info;
typedef struct sqlite3_pcache sqlite3_pcache;
typedef struct sqlite3_pcache_page sqlite3_pcache_page;
typedef struct sqlite3_pcache_methods sqlite3_pcache_methods;
typedef struct sqlite3_pcache_methods2 sqlite3_pcache_methods2;
typedef struct sqlite3_snapshot sqlite3_snapshot;
typedef struct sqlite3_str sqlite3_str;
typedef struct sqlite3_session sqlite3_session;
typedef struct sqlite3_changeset_iter sqlite3_changeset_iter;
typedef struct sqlite3_changegroup sqlite3_changegroup;
typedef struct sqlite3_rebaser sqlite3_rebaser;
typedef struct sqlite3_mem_methods sqlite3_mem_methods;
typedef struct sqlite3_mutex_methods sqlite3_mutex_methods;
typedef struct sqlite3_api_routines sqlite3_api_routines;
typedef struct sqlite3_rtree_geometry sqlite3_rtree_geometry;
typedef struct sqlite3_rtree_query_info sqlite3_rtree_query_info;
typedef const char *sqlite3_filename;
typedef int (*sqlite3_callback)(void *, int, char **, char **);
typedef void (*sqlite3_destructor_type)(void *);
typedef void (*sqlite3_syscall_ptr)(void);

/* Primary result codes. */
#define SQLITE_OK           0
#define SQLITE_ERROR        1
#define SQLITE_INTERNAL     2
#define SQLITE_PERM         3
#define SQLITE_ABORT        4
#define SQLITE_BUSY         5
#define SQLITE_LOCKED       6
#define SQLITE_NOMEM        7
#define SQLITE_READONLY     8
#define SQLITE_INTERRUPT    9
#define SQLITE_IOERR       10
#define SQLITE_CORRUPT     11
#define SQLITE_NOTFOUND    12
#define SQLITE_FULL        13
#define SQLITE_CANTOPEN    14
#define SQLITE_PROTOCOL    15
#define SQLITE_EMPTY       16
#define SQLITE_SCHEMA      17
#define SQLITE_TOOBIG      18
#define SQLITE_CONSTRAINT  19
#define SQLITE_MISMATCH    20
#define SQLITE_MISUSE      21
#define SQLITE_NOLFS       22
#define SQLITE_AUTH        23
#define SQLITE_FORMAT      24
#define SQLITE_RANGE       25
#define SQLITE_NOTADB      26
#define SQLITE_NOTICE      27
#define SQLITE_WARNING     28
#define SQLITE_ROW        100
#define SQLITE_DONE       101

/* Extended result codes. */
#define SQLITE_ERROR_MISSING_COLLSEQ   (SQLITE_ERROR | (1 << 8))
#define SQLITE_ERROR_RETRY             (SQLITE_ERROR | (2 << 8))
#define SQLITE_ERROR_SNAPSHOT          (SQLITE_ERROR | (3 << 8))
#define SQLITE_IOERR_READ              (SQLITE_IOERR | (1 << 8))
#define SQLITE_IOERR_SHORT_READ        (SQLITE_IOERR | (2 << 8))
#define SQLITE_IOERR_WRITE             (SQLITE_IOERR | (3 << 8))
#define SQLITE_IOERR_FSYNC             (SQLITE_IOERR | (4 << 8))
#define SQLITE_IOERR_DIR_FSYNC         (SQLITE_IOERR | (5 << 8))
#define SQLITE_IOERR_TRUNCATE          (SQLITE_IOERR | (6 << 8))
#define SQLITE_IOERR_FSTAT             (SQLITE_IOERR | (7 << 8))
#define SQLITE_IOERR_UNLOCK            (SQLITE_IOERR | (8 << 8))
#define SQLITE_IOERR_RDLOCK            (SQLITE_IOERR | (9 << 8))
#define SQLITE_IOERR_DELETE            (SQLITE_IOERR | (10 << 8))
#define SQLITE_IOERR_BLOCKED           (SQLITE_IOERR | (11 << 8))
#define SQLITE_IOERR_NOMEM             (SQLITE_IOERR | (12 << 8))
#define SQLITE_IOERR_ACCESS            (SQLITE_IOERR | (13 << 8))
#define SQLITE_IOERR_CHECKRESERVEDLOCK (SQLITE_IOERR | (14 << 8))
#define SQLITE_IOERR_LOCK              (SQLITE_IOERR | (15 << 8))
#define SQLITE_IOERR_CLOSE             (SQLITE_IOERR | (16 << 8))
#define SQLITE_IOERR_DIR_CLOSE         (SQLITE_IOERR | (17 << 8))
#define SQLITE_IOERR_SHMOPEN           (SQLITE_IOERR | (18 << 8))
#define SQLITE_IOERR_SHMSIZE           (SQLITE_IOERR | (19 << 8))
#define SQLITE_IOERR_SHMLOCK           (SQLITE_IOERR | (20 << 8))
#define SQLITE_IOERR_SHMMAP            (SQLITE_IOERR | (21 << 8))
#define SQLITE_IOERR_SEEK              (SQLITE_IOERR | (22 << 8))
#define SQLITE_IOERR_DELETE_NOENT      (SQLITE_IOERR | (23 << 8))
#define SQLITE_IOERR_MMAP              (SQLITE_IOERR | (24 << 8))
#define SQLITE_IOERR_GETTEMPPATH       (SQLITE_IOERR | (25 << 8))
#define SQLITE_IOERR_CONVPATH          (SQLITE_IOERR | (26 << 8))
#define SQLITE_IOERR_VNODE             (SQLITE_IOERR | (27 << 8))
#define SQLITE_IOERR_AUTH              (SQLITE_IOERR | (28 << 8))
#define SQLITE_IOERR_BEGIN_ATOMIC      (SQLITE_IOERR | (29 << 8))
#define SQLITE_IOERR_COMMIT_ATOMIC     (SQLITE_IOERR | (30 << 8))
#define SQLITE_IOERR_ROLLBACK_ATOMIC   (SQLITE_IOERR | (31 << 8))
#define SQLITE_IOERR_DATA              (SQLITE_IOERR | (32 << 8))
#define SQLITE_IOERR_CORRUPTFS         (SQLITE_IOERR | (33 << 8))
#define SQLITE_IOERR_IN_PAGE           (SQLITE_IOERR | (34 << 8))
#define SQLITE_LOCKED_SHAREDCACHE      (SQLITE_LOCKED | (1 << 8))
#define SQLITE_LOCKED_VTAB             (SQLITE_LOCKED | (2 << 8))
#define SQLITE_BUSY_RECOVERY           (SQLITE_BUSY | (1 << 8))
#define SQLITE_BUSY_SNAPSHOT           (SQLITE_BUSY | (2 << 8))
#define SQLITE_BUSY_TIMEOUT            (SQLITE_BUSY | (3 << 8))
#define SQLITE_CANTOPEN_NOTEMPDIR      (SQLITE_CANTOPEN | (1 << 8))
#define SQLITE_CANTOPEN_ISDIR          (SQLITE_CANTOPEN | (2 << 8))
#define SQLITE_CANTOPEN_FULLPATH       (SQLITE_CANTOPEN | (3 << 8))
#define SQLITE_CANTOPEN_CONVPATH       (SQLITE_CANTOPEN | (4 << 8))
#define SQLITE_CANTOPEN_DIRTYWAL       (SQLITE_CANTOPEN | (5 << 8))
#define SQLITE_CANTOPEN_SYMLINK        (SQLITE_CANTOPEN | (6 << 8))
#define SQLITE_CORRUPT_VTAB            (SQLITE_CORRUPT | (1 << 8))
#define SQLITE_CORRUPT_SEQUENCE        (SQLITE_CORRUPT | (2 << 8))
#define SQLITE_CORRUPT_INDEX           (SQLITE_CORRUPT | (3 << 8))
#define SQLITE_READONLY_RECOVERY       (SQLITE_READONLY | (1 << 8))
#define SQLITE_READONLY_CANTLOCK       (SQLITE_READONLY | (2 << 8))
#define SQLITE_READONLY_ROLLBACK       (SQLITE_READONLY | (3 << 8))
#define SQLITE_READONLY_DBMOVED        (SQLITE_READONLY | (4 << 8))
#define SQLITE_READONLY_CANTINIT       (SQLITE_READONLY | (5 << 8))
#define SQLITE_READONLY_DIRECTORY      (SQLITE_READONLY | (6 << 8))
#define SQLITE_ABORT_ROLLBACK          (SQLITE_ABORT | (2 << 8))
#define SQLITE_CONSTRAINT_CHECK        (SQLITE_CONSTRAINT | (1 << 8))
#define SQLITE_CONSTRAINT_COMMITHOOK   (SQLITE_CONSTRAINT | (2 << 8))
#define SQLITE_CONSTRAINT_FOREIGNKEY   (SQLITE_CONSTRAINT | (3 << 8))
#define SQLITE_CONSTRAINT_FUNCTION     (SQLITE_CONSTRAINT | (4 << 8))
#define SQLITE_CONSTRAINT_NOTNULL      (SQLITE_CONSTRAINT | (5 << 8))
#define SQLITE_CONSTRAINT_PRIMARYKEY   (SQLITE_CONSTRAINT | (6 << 8))
#define SQLITE_CONSTRAINT_TRIGGER      (SQLITE_CONSTRAINT | (7 << 8))
#define SQLITE_CONSTRAINT_UNIQUE       (SQLITE_CONSTRAINT | (8 << 8))
#define SQLITE_CONSTRAINT_VTAB         (SQLITE_CONSTRAINT | (9 << 8))
#define SQLITE_CONSTRAINT_ROWID        (SQLITE_CONSTRAINT | (10 << 8))
#define SQLITE_CONSTRAINT_PINNED       (SQLITE_CONSTRAINT | (11 << 8))
#define SQLITE_CONSTRAINT_DATATYPE     (SQLITE_CONSTRAINT | (12 << 8))
#define SQLITE_NOTICE_RECOVER_WAL      (SQLITE_NOTICE | (1 << 8))
#define SQLITE_NOTICE_RECOVER_ROLLBACK (SQLITE_NOTICE | (2 << 8))
#define SQLITE_NOTICE_RBU              (SQLITE_NOTICE | (3 << 8))
#define SQLITE_WARNING_AUTOINDEX       (SQLITE_WARNING | (1 << 8))
#define SQLITE_AUTH_USER               (SQLITE_AUTH | (1 << 8))
#define SQLITE_OK_LOAD_PERMANENTLY     (SQLITE_OK | (1 << 8))
#define SQLITE_OK_SYMLINK              (SQLITE_OK | (2 << 8))

/* Flags for file open operations. */
#define SQLITE_OPEN_READONLY         0x00000001
#define SQLITE_OPEN_READWRITE        0x00000002
#define SQLITE_OPEN_CREATE           0x00000004
#define SQLITE_OPEN_DELETEONCLOSE    0x00000008
#define SQLITE_OPEN_EXCLUSIVE        0x00000010
#define SQLITE_OPEN_AUTOPROXY        0x00000020
#define SQLITE_OPEN_URI              0x00000040
#define SQLITE_OPEN_MEMORY           0x00000080
#define SQLITE_OPEN_MAIN_DB          0x00000100
#define SQLITE_OPEN_TEMP_DB          0x00000200
#define SQLITE_OPEN_TRANSIENT_DB     0x00000400
#define SQLITE_OPEN_MAIN_JOURNAL     0x00000800
#define SQLITE_OPEN_TEMP_JOURNAL     0x00001000
#define SQLITE_OPEN_SUBJOURNAL       0x00002000
#define SQLITE_OPEN_SUPER_JOURNAL    0x00004000
#define SQLITE_OPEN_MASTER_JOURNAL   0x00004000
#define SQLITE_OPEN_NOMUTEX          0x00008000
#define SQLITE_OPEN_FULLMUTEX        0x00010000
#define SQLITE_OPEN_SHAREDCACHE      0x00020000
#define SQLITE_OPEN_PRIVATECACHE     0x00040000
#define SQLITE_OPEN_WAL              0x00080000
#define SQLITE_OPEN_NOFOLLOW         0x01000000
#define SQLITE_OPEN_EXRESCODE        0x02000000

/* Device characteristics. */
#define SQLITE_IOCAP_ATOMIC                0x00000001
#define SQLITE_IOCAP_ATOMIC512             0x00000002
#define SQLITE_IOCAP_ATOMIC1K              0x00000004
#define SQLITE_IOCAP_ATOMIC2K              0x00000008
#define SQLITE_IOCAP_ATOMIC4K              0x00000010
#define SQLITE_IOCAP_ATOMIC8K              0x00000020
#define SQLITE_IOCAP_ATOMIC16K             0x00000040
#define SQLITE_IOCAP_ATOMIC32K             0x00000080
#define SQLITE_IOCAP_ATOMIC64K             0x00000100
#define SQLITE_IOCAP_SAFE_APPEND           0x00000200
#define SQLITE_IOCAP_SEQUENTIAL            0x00000400
#define SQLITE_IOCAP_UNDELETABLE_WHEN_OPEN 0x00000800
#define SQLITE_IOCAP_POWERSAFE_OVERWRITE   0x00001000
#define SQLITE_IOCAP_IMMUTABLE             0x00002000
#define SQLITE_IOCAP_BATCH_ATOMIC          0x00004000

/* File locking levels. */
#define SQLITE_LOCK_NONE      0
#define SQLITE_LOCK_SHARED    1
#define SQLITE_LOCK_RESERVED  2
#define SQLITE_LOCK_PENDING   3
#define SQLITE_LOCK_EXCLUSIVE 4

/* Synchronization type flags. */
#define SQLITE_SYNC_NORMAL   0x00002
#define SQLITE_SYNC_FULL     0x00003
#define SQLITE_SYNC_DATAONLY 0x00010

/* Standard file control opcodes. */
#define SQLITE_FCNTL_LOCKSTATE               1
#define SQLITE_FCNTL_GET_LOCKPROXYFILE       2
#define SQLITE_FCNTL_SET_LOCKPROXYFILE       3
#define SQLITE_FCNTL_LAST_ERRNO              4
#define SQLITE_FCNTL_SIZE_HINT               5
#define SQLITE_FCNTL_CHUNK_SIZE              6
#define SQLITE_FCNTL_FILE_POINTER            7
#define SQLITE_FCNTL_SYNC_OMITTED            8
#define SQLITE_FCNTL_WIN32_AV_RETRY          9
#define SQLITE_FCNTL_PERSIST_WAL            10
#define SQLITE_FCNTL_OVERWRITE              11
#define SQLITE_FCNTL_VFSNAME                12
#define SQLITE_FCNTL_POWERSAFE_OVERWRITE    13
#define SQLITE_FCNTL_PRAGMA                 14
#define SQLITE_FCNTL_BUSYHANDLER            15
#define SQLITE_FCNTL_TEMPFILENAME           16
#define SQLITE_FCNTL_MMAP_SIZE              18
#define SQLITE_FCNTL_TRACE                  19
#define SQLITE_FCNTL_HAS_MOVED              20
#define SQLITE_FCNTL_SYNC                   21
#define SQLITE_FCNTL_COMMIT_PHASETWO        22
#define SQLITE_FCNTL_WIN32_SET_HANDLE       23
#define SQLITE_FCNTL_WAL_BLOCK              24
#define SQLITE_FCNTL_ZIPVFS                 25
#define SQLITE_FCNTL_RBU                    26
#define SQLITE_FCNTL_VFS_POINTER            27
#define SQLITE_FCNTL_JOURNAL_POINTER        28
#define SQLITE_FCNTL_WIN32_GET_HANDLE       29
#define SQLITE_FCNTL_PDB                    30
#define SQLITE_FCNTL_BEGIN_ATOMIC_WRITE     31
#define SQLITE_FCNTL_COMMIT_ATOMIC_WRITE    32
#define SQLITE_FCNTL_ROLLBACK_ATOMIC_WRITE  33
#define SQLITE_FCNTL_LOCK_TIMEOUT           34
#define SQLITE_FCNTL_DATA_VERSION           35
#define SQLITE_FCNTL_SIZE_LIMIT             36
#define SQLITE_FCNTL_CKPT_DONE              37
#define SQLITE_FCNTL_RESERVE_BYTES          38
#define SQLITE_FCNTL_CKPT_START             39
#define SQLITE_FCNTL_EXTERNAL_READER        40
#define SQLITE_FCNTL_CKSM_FILE              41
#define SQLITE_FCNTL_RESET_CACHE            42
#define SQLITE_GET_LOCKPROXYFILE SQLITE_FCNTL_GET_LOCKPROXYFILE
#define SQLITE_SET_LOCKPROXYFILE SQLITE_FCNTL_SET_LOCKPROXYFILE
#define SQLITE_LAST_ERRNO        SQLITE_FCNTL_LAST_ERRNO

/* Flags for the xAccess VFS method. */
#define SQLITE_ACCESS_EXISTS    0
#define SQLITE_ACCESS_READWRITE 1
#define SQLITE_ACCESS_READ      2

/* Flags for the xShmLock VFS method. */
#define SQLITE_SHM_UNLOCK    1
#define SQLITE_SHM_LOCK      2
#define SQLITE_SHM_SHARED    4
#define SQLITE_SHM_EXCLUSIVE 8
#define SQLITE_SHM_NLOCK     8

/* Configuration options for sqlite3_config(). */
#define SQLITE_CONFIG_SINGLETHREAD         1
#define SQLITE_CONFIG_MULTITHREAD          2
#define SQLITE_CONFIG_SERIALIZED           3
#define SQLITE_CONFIG_MALLOC               4
#define SQLITE_CONFIG_GETMALLOC            5
#define SQLITE_CONFIG_SCRATCH              6
#define SQLITE_CONFIG_PAGECACHE            7
#define SQLITE_CONFIG_HEAP                 8
#define SQLITE_CONFIG_MEMSTATUS            9
#define SQLITE_CONFIG_MUTEX               10
#define SQLITE_CONFIG_GETMUTEX            11
#define SQLITE_CONFIG_LOOKASIDE           13
#define SQLITE_CONFIG_PCACHE              14
#define SQLITE_CONFIG_GETPCACHE           15
#define SQLITE_CONFIG_LOG                 16
#define SQLITE_CONFIG_URI                 17
#define SQLITE_CONFIG_PCACHE2             18
#define SQLITE_CONFIG_GETPCACHE2          19
#define SQLITE_CONFIG_COVERING_INDEX_SCAN 20
#define SQLITE_CONFIG_SQLLOG              21
#define SQLITE_CONFIG_MMAP_SIZE           22
#define SQLITE_CONFIG_WIN32_HEAPSIZE      23
#define SQLITE_CONFIG_PCACHE_HDRSZ        24
#define SQLITE_CONFIG_PMASZ               25
#define SQLITE_CONFIG_STMTJRNL_SPILL      26
#define SQLITE_CONFIG_SMALL_MALLOC        27
#define SQLITE_CONFIG_SORTERREF_SIZE      28
#define SQLITE_CONFIG_MEMDB_MAXSIZE       29

/* Database connection configuration options for sqlite3_db_config(). */
#define SQLITE_DBCONFIG_MAINDBNAME            1000
#define SQLITE_DBCONFIG_LOOKASIDE             1001
#define SQLITE_DBCONFIG_ENABLE_FKEY           1002
#define SQLITE_DBCONFIG_ENABLE_TRIGGER        1003
#define SQLITE_DBCONFIG_ENABLE_FTS3_TOKENIZER 1004
#define SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION 1005
#define SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE      1006
#define SQLITE_DBCONFIG_ENABLE_QPSG           1007
#define SQLITE_DBCONFIG_TRIGGER_EQP           1008
#define SQLITE_DBCONFIG_RESET_DATABASE        1009
#define SQLITE_DBCONFIG_DEFENSIVE             1010
#define SQLITE_DBCONFIG_WRITABLE_SCHEMA       1011
#define SQLITE_DBCONFIG_LEGACY_ALTER_TABLE    1012
#define SQLITE_DBCONFIG_DQS_DML               1013
#define SQLITE_DBCONFIG_DQS_DDL               1014
#define SQLITE_DBCONFIG_ENABLE_VIEW           1015
#define SQLITE_DBCONFIG_LEGACY_FILE_FORMAT    1016
#define SQLITE_DBCONFIG_TRUSTED_SCHEMA        1017
#define SQLITE_DBCONFIG_STMT_SCANSTATUS       1018
#define SQLITE_DBCONFIG_REVERSE_SCANORDER     1019
#define SQLITE_DBCONFIG_ENABLE_ATTACH_CREATE  1020
#define SQLITE_DBCONFIG_ENABLE_ATTACH_WRITE   1021
#define SQLITE_DBCONFIG_ENABLE_COMMENTS       1022
#define SQLITE_DBCONFIG_FP_DIGITS             1023
#define SQLITE_DBCONFIG_MAX                   1023

/* Authorizer return and action codes. */
#define SQLITE_DENY   1
#define SQLITE_IGNORE 2

#define SQLITE_COPY                 0
#define SQLITE_CREATE_INDEX         1
#define SQLITE_CREATE_TABLE         2
#define SQLITE_CREATE_TEMP_INDEX    3
#define SQLITE_CREATE_TEMP_TABLE    4
#define SQLITE_CREATE_TEMP_TRIGGER  5
#define SQLITE_CREATE_TEMP_VIEW     6
#define SQLITE_CREATE_TRIGGER       7
#define SQLITE_CREATE_VIEW          8
#define SQLITE_DELETE               9
#define SQLITE_DROP_INDEX          10
#define SQLITE_DROP_TABLE          11
#define SQLITE_DROP_TEMP_INDEX     12
#define SQLITE_DROP_TEMP_TABLE     13
#define SQLITE_DROP_TEMP_TRIGGER   14
#define SQLITE_DROP_TEMP_VIEW      15
#define SQLITE_DROP_TRIGGER        16
#define SQLITE_DROP_VIEW           17
#define SQLITE_INSERT              18
#define SQLITE_PRAGMA              19
#define SQLITE_READ                20
#define SQLITE_SELECT              21
#define SQLITE_TRANSACTION         22
#define SQLITE_UPDATE              23
#define SQLITE_ATTACH              24
#define SQLITE_DETACH              25
#define SQLITE_ALTER_TABLE         26
#define SQLITE_REINDEX             27
#define SQLITE_ANALYZE             28
#define SQLITE_CREATE_VTABLE       29
#define SQLITE_DROP_VTABLE         30
#define SQLITE_FUNCTION            31
#define SQLITE_SAVEPOINT           32
#define SQLITE_RECURSIVE           33

/* SQL trace event codes. */
#define SQLITE_TRACE_STMT    0x01
#define SQLITE_TRACE_PROFILE 0x02
#define SQLITE_TRACE_ROW     0x04
#define SQLITE_TRACE_CLOSE   0x08

/* Run-time limit categories. */
#define SQLITE_LIMIT_LENGTH              0
#define SQLITE_LIMIT_SQL_LENGTH          1
#define SQLITE_LIMIT_COLUMN              2
#define SQLITE_LIMIT_EXPR_DEPTH          3
#define SQLITE_LIMIT_COMPOUND_SELECT     4
#define SQLITE_LIMIT_VDBE_OP             5
#define SQLITE_LIMIT_FUNCTION_ARG        6
#define SQLITE_LIMIT_ATTACHED            7
#define SQLITE_LIMIT_LIKE_PATTERN_LENGTH 8
#define SQLITE_LIMIT_VARIABLE_NUMBER     9
#define SQLITE_LIMIT_TRIGGER_DEPTH       10
#define SQLITE_LIMIT_WORKER_THREADS      11

/* Prepare flags. */
#define SQLITE_PREPARE_PERSISTENT 0x01
#define SQLITE_PREPARE_NORMALIZE  0x02
#define SQLITE_PREPARE_NO_VTAB    0x04
#define SQLITE_PREPARE_DONT_LOG   0x10
#define SQLITE_PREPARE_FROM_DDL   0x20

/* Fundamental datatypes. */
#define SQLITE_INTEGER 1
#define SQLITE_FLOAT   2
#define SQLITE_TEXT    3
#define SQLITE3_TEXT   3
#define SQLITE_BLOB    4
#define SQLITE_NULL    5

/* Text encodings and function flags. */
#define SQLITE_UTF8          1
#define SQLITE_UTF16LE       2
#define SQLITE_UTF16BE       3
#define SQLITE_UTF16         4
#define SQLITE_ANY           5
#define SQLITE_UTF16_ALIGNED 8

#define SQLITE_DETERMINISTIC  0x000000800
#define SQLITE_DIRECTONLY     0x000080000
#define SQLITE_SUBTYPE        0x000100000
#define SQLITE_INNOCUOUS      0x000200000
#define SQLITE_RESULT_SUBTYPE 0x01000000

/* Special destructor behavior. */
#define SQLITE_STATIC    ((sqlite3_destructor_type)0)
#define SQLITE_TRANSIENT ((sqlite3_destructor_type)-1)

/* Transaction states returned by sqlite3_txn_state(). */
#define SQLITE_TXN_NONE  0
#define SQLITE_TXN_READ  1
#define SQLITE_TXN_WRITE 2

/* Virtual table scan flags and constraint operators. */
#define SQLITE_INDEX_SCAN_UNIQUE          1
#define SQLITE_INDEX_CONSTRAINT_EQ        2
#define SQLITE_INDEX_CONSTRAINT_GT        4
#define SQLITE_INDEX_CONSTRAINT_LE        8
#define SQLITE_INDEX_CONSTRAINT_LT        16
#define SQLITE_INDEX_CONSTRAINT_GE        32
#define SQLITE_INDEX_CONSTRAINT_MATCH     64
#define SQLITE_INDEX_CONSTRAINT_LIKE      65
#define SQLITE_INDEX_CONSTRAINT_GLOB      66
#define SQLITE_INDEX_CONSTRAINT_REGEXP    67
#define SQLITE_INDEX_CONSTRAINT_NE        68
#define SQLITE_INDEX_CONSTRAINT_ISNOT     69
#define SQLITE_INDEX_CONSTRAINT_ISNOTNULL 70
#define SQLITE_INDEX_CONSTRAINT_ISNULL    71
#define SQLITE_INDEX_CONSTRAINT_IS        72
#define SQLITE_INDEX_CONSTRAINT_LIMIT     73
#define SQLITE_INDEX_CONSTRAINT_OFFSET    74
#define SQLITE_INDEX_CONSTRAINT_FUNCTION  150

/* Mutex types. */
#define SQLITE_MUTEX_FAST          0
#define SQLITE_MUTEX_RECURSIVE     1
#define SQLITE_MUTEX_STATIC_MAIN   2
#define SQLITE_MUTEX_STATIC_MASTER 2
#define SQLITE_MUTEX_STATIC_MEM    3
#define SQLITE_MUTEX_STATIC_MEM2   4
#define SQLITE_MUTEX_STATIC_OPEN   4
#define SQLITE_MUTEX_STATIC_PRNG   5
#define SQLITE_MUTEX_STATIC_LRU    6
#define SQLITE_MUTEX_STATIC_LRU2   7
#define SQLITE_MUTEX_STATIC_PMEM   7
#define SQLITE_MUTEX_STATIC_APP1   8
#define SQLITE_MUTEX_STATIC_APP2   9
#define SQLITE_MUTEX_STATIC_APP3   10
#define SQLITE_MUTEX_STATIC_VFS1   11
#define SQLITE_MUTEX_STATIC_VFS2   12
#define SQLITE_MUTEX_STATIC_VFS3   13

/* Status parameters for sqlite3_status(). */
#define SQLITE_STATUS_MEMORY_USED        0
#define SQLITE_STATUS_PAGECACHE_USED     1
#define SQLITE_STATUS_PAGECACHE_OVERFLOW 2
#define SQLITE_STATUS_SCRATCH_USED       3
#define SQLITE_STATUS_SCRATCH_OVERFLOW   4
#define SQLITE_STATUS_MALLOC_SIZE        5
#define SQLITE_STATUS_PARSER_STACK       6
#define SQLITE_STATUS_PAGECACHE_SIZE     7
#define SQLITE_STATUS_SCRATCH_SIZE       8
#define SQLITE_STATUS_MALLOC_COUNT       9

/* Status parameters for sqlite3_db_status(). */
#define SQLITE_DBSTATUS_LOOKASIDE_USED      0
#define SQLITE_DBSTATUS_CACHE_USED          1
#define SQLITE_DBSTATUS_SCHEMA_USED         2
#define SQLITE_DBSTATUS_STMT_USED           3
#define SQLITE_DBSTATUS_LOOKASIDE_HIT       4
#define SQLITE_DBSTATUS_LOOKASIDE_MISS_SIZE 5
#define SQLITE_DBSTATUS_LOOKASIDE_MISS_FULL 6
#define SQLITE_DBSTATUS_CACHE_HIT           7
#define SQLITE_DBSTATUS_CACHE_MISS          8
#define SQLITE_DBSTATUS_CACHE_WRITE         9
#define SQLITE_DBSTATUS_DEFERRED_FKS        10
#define SQLITE_DBSTATUS_CACHE_USED_SHARED   11
#define SQLITE_DBSTATUS_CACHE_SPILL         12
#define SQLITE_DBSTATUS_TEMPBUF_SPILL       13
#define SQLITE_DBSTATUS_MAX                 13

/* Status parameters for sqlite3_stmt_status(). */
#define SQLITE_STMTSTATUS_FULLSCAN_STEP 1
#define SQLITE_STMTSTATUS_SORT          2
#define SQLITE_STMTSTATUS_AUTOINDEX     3
#define SQLITE_STMTSTATUS_VM_STEP       4
#define SQLITE_STMTSTATUS_REPREPARE     5
#define SQLITE_STMTSTATUS_RUN           6
#define SQLITE_STMTSTATUS_FILTER_MISS   7
#define SQLITE_STMTSTATUS_FILTER_HIT    8
#define SQLITE_STMTSTATUS_MEMUSED       99

/* Checkpoint operation parameters. */
#define SQLITE_CHECKPOINT_PASSIVE  0
#define SQLITE_CHECKPOINT_FULL     1
#define SQLITE_CHECKPOINT_RESTART  2
#define SQLITE_CHECKPOINT_TRUNCATE 3

/* Virtual table configuration options. */
#define SQLITE_VTAB_CONSTRAINT_SUPPORT 1
#define SQLITE_VTAB_INNOCUOUS          2
#define SQLITE_VTAB_DIRECTONLY         3
#define SQLITE_VTAB_USES_ALL_SCHEMAS   4

/* Conflict resolution modes. (SQLITE_IGNORE=2 and SQLITE_ABORT=4 defined above.) */
#define SQLITE_ROLLBACK 1
#define SQLITE_FAIL     3
#define SQLITE_REPLACE  5

/* Prepared statement scan status opcodes and flags. */
#define SQLITE_SCANSTAT_NLOOP    0
#define SQLITE_SCANSTAT_NVISIT   1
#define SQLITE_SCANSTAT_EST      2
#define SQLITE_SCANSTAT_NAME     3
#define SQLITE_SCANSTAT_EXPLAIN  4
#define SQLITE_SCANSTAT_SELECTID 5
#define SQLITE_SCANSTAT_PARENTID 6
#define SQLITE_SCANSTAT_NCYCLE   7
#define SQLITE_SCANSTAT_COMPLEX  0x0001

/* Flags for sqlite3_serialize() and sqlite3_deserialize(). */
#define SQLITE_SERIALIZE_NOCOPY        0x001
#define SQLITE_DESERIALIZE_FREEONCLOSE 1
#define SQLITE_DESERIALIZE_RESIZEABLE  2
#define SQLITE_DESERIALIZE_READONLY    4

/* Session extension constants. */
#define SQLITE_SESSION_OBJCONFIG_SIZE       1
#define SQLITE_SESSION_OBJCONFIG_ROWID      2
#define SQLITE_SESSION_CONFIG_STRMSIZE      1
#define SQLITE_CHANGESETSTART_INVERT        0x0002
#define SQLITE_CHANGESETAPPLY_NOSAVEPOINT   0x0001
#define SQLITE_CHANGESETAPPLY_INVERT        0x0002
#define SQLITE_CHANGESETAPPLY_IGNORENOOP    0x0004
#define SQLITE_CHANGESETAPPLY_FKNOACTION    0x0008
#define SQLITE_CHANGESET_DATA               1
#define SQLITE_CHANGESET_NOTFOUND           2
#define SQLITE_CHANGESET_CONFLICT           3
#define SQLITE_CHANGESET_CONSTRAINT         4
#define SQLITE_CHANGESET_FOREIGN_KEY        5
#define SQLITE_CHANGESET_OMIT               0
#define SQLITE_CHANGESET_REPLACE            1
#define SQLITE_CHANGESET_ABORT              2

/* Exported functions (194 symbols matching sqlite3.map and sqlite3.exp). */
SQLITE_API void *sqlite3_aggregate_context(sqlite3_context *ctx, int nBytes);
SQLITE_API int sqlite3_auto_extension(void (*xEntryPoint)(void));
SQLITE_API int sqlite3_backup_finish(sqlite3_backup *p);
SQLITE_API sqlite3_backup *sqlite3_backup_init(sqlite3 *pDest, const char *zDestName, sqlite3 *pSource, const char *zSourceName);
SQLITE_API int sqlite3_backup_pagecount(sqlite3_backup *p);
SQLITE_API int sqlite3_backup_remaining(sqlite3_backup *p);
SQLITE_API int sqlite3_backup_step(sqlite3_backup *p, int nPage);
SQLITE_API int sqlite3_bind_blob(sqlite3_stmt *stmt, int idx, const void *zData, int nBytes, sqlite3_destructor_type xDel);
SQLITE_API int sqlite3_bind_blob64(sqlite3_stmt *stmt, int idx, const void *zData, sqlite3_uint64 nBytes, sqlite3_destructor_type xDel);
SQLITE_API int sqlite3_bind_double(sqlite3_stmt *stmt, int idx, double val);
SQLITE_API int sqlite3_bind_int(sqlite3_stmt *stmt, int idx, int val);
SQLITE_API int sqlite3_bind_int64(sqlite3_stmt *stmt, int idx, sqlite3_int64 val);
SQLITE_API int sqlite3_bind_null(sqlite3_stmt *stmt, int idx);
SQLITE_API int sqlite3_bind_parameter_count(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_bind_parameter_index(sqlite3_stmt *stmt, const char *zName);
SQLITE_API const char *sqlite3_bind_parameter_name(sqlite3_stmt *stmt, int N);
SQLITE_API int sqlite3_bind_pointer(sqlite3_stmt *stmt, int idx, void *p, const char *zPType, void (*xDel)(void *));
SQLITE_API int sqlite3_bind_text(sqlite3_stmt *stmt, int idx, const char *zData, int nBytes, sqlite3_destructor_type xDel);
SQLITE_API int sqlite3_bind_text16(sqlite3_stmt *stmt, int idx, const void *zData, int nData, void (*xDel)(void *));
SQLITE_API int sqlite3_bind_text64(sqlite3_stmt *stmt, int idx, const char *zData, sqlite3_uint64 nBytes, sqlite3_destructor_type xDel, unsigned char encoding);
SQLITE_API int sqlite3_bind_zeroblob(sqlite3_stmt *stmt, int idx, int n);
SQLITE_API int sqlite3_bind_zeroblob64(sqlite3_stmt *stmt, int idx, sqlite3_uint64 n);
SQLITE_API int sqlite3_blob_bytes(sqlite3_blob *p);
SQLITE_API int sqlite3_blob_close(sqlite3_blob *p);
SQLITE_API int sqlite3_blob_open(sqlite3 *db, const char *zDb, const char *zTable, const char *zColumn, sqlite3_int64 iRow, int flags, sqlite3_blob **ppBlob);
SQLITE_API int sqlite3_blob_read(sqlite3_blob *p, void *Z, int N, int iOffset);
SQLITE_API int sqlite3_blob_reopen(sqlite3_blob *p, sqlite3_int64 iRow);
SQLITE_API int sqlite3_blob_write(sqlite3_blob *p, const void *z, int n, int iOffset);
SQLITE_API int sqlite3_busy_handler(sqlite3 *db, int (*xBusy)(void *, int), void *pArg);
SQLITE_API int sqlite3_busy_timeout(sqlite3 *db, int ms);
SQLITE_API int sqlite3_cancel_auto_extension(void (*xEntryPoint)(void));
SQLITE_API int sqlite3_changes(sqlite3 *db);
SQLITE_API sqlite3_int64 sqlite3_changes64(sqlite3 *db);
SQLITE_API int sqlite3_clear_bindings(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_close(sqlite3 *db);
SQLITE_API int sqlite3_close_v2(sqlite3 *db);
SQLITE_API int sqlite3_collation_needed(sqlite3 *db, void *pArg, void (*xColl)(void *, sqlite3 *, int, const char *));
SQLITE_API const void *sqlite3_column_blob(sqlite3_stmt *stmt, int iCol);
SQLITE_API int sqlite3_column_bytes(sqlite3_stmt *stmt, int iCol);
SQLITE_API int sqlite3_column_count(sqlite3_stmt *stmt);
SQLITE_API const char *sqlite3_column_database_name(sqlite3_stmt *stmt, int N);
SQLITE_API const char *sqlite3_column_decltype(sqlite3_stmt *stmt, int N);
SQLITE_API double sqlite3_column_double(sqlite3_stmt *stmt, int iCol);
SQLITE_API int sqlite3_column_int(sqlite3_stmt *stmt, int iCol);
SQLITE_API sqlite3_int64 sqlite3_column_int64(sqlite3_stmt *stmt, int iCol);
SQLITE_API const char *sqlite3_column_name(sqlite3_stmt *stmt, int N);
SQLITE_API const char *sqlite3_column_origin_name(sqlite3_stmt *stmt, int N);
SQLITE_API const char *sqlite3_column_table_name(sqlite3_stmt *stmt, int N);
SQLITE_API const unsigned char *sqlite3_column_text(sqlite3_stmt *stmt, int iCol);
SQLITE_API int sqlite3_column_type(sqlite3_stmt *stmt, int iCol);
SQLITE_API sqlite3_value *sqlite3_column_value(sqlite3_stmt *stmt, int iCol);
SQLITE_API void *sqlite3_commit_hook(sqlite3 *db, int (*xCallback)(void *), void *pArg);
SQLITE_API const char *sqlite3_compileoption_get(int N);
SQLITE_API int sqlite3_compileoption_used(const char *zOptName);
SQLITE_API int sqlite3_complete(const char *sql);
SQLITE_API int sqlite3_config(int op, ...);
SQLITE_API sqlite3 *sqlite3_context_db_handle(sqlite3_context *ctx);
SQLITE_API int sqlite3_create_collation(sqlite3 *db, const char *zName, int eTextRep, void *pArg, int (*xCompare)(void *, int, const void *, int, const void *));
SQLITE_API int sqlite3_create_collation16(sqlite3 *db, const void *zName, int eTextRep, void *pArg, int (*xCompare)(void *, int, const void *, int, const void *));
SQLITE_API int sqlite3_create_collation_v2(sqlite3 *db, const char *zName, int eTextRep, void *pArg, int (*xCompare)(void *, int, const void *, int, const void *), void (*xDestroy)(void *));
SQLITE_API int sqlite3_create_function(sqlite3 *db, const char *zFunctionName, int nArg, int eTextRep, void *pApp, void (*xFunc)(sqlite3_context *, int, sqlite3_value **), void (*xStep)(sqlite3_context *, int, sqlite3_value **), void (*xFinal)(sqlite3_context *));
SQLITE_API int sqlite3_create_function16(sqlite3 *db, const void *zFunctionName, int nArg, int eTextRep, void *pApp, void (*xFunc)(sqlite3_context *, int, sqlite3_value **), void (*xStep)(sqlite3_context *, int, sqlite3_value **), void (*xFinal)(sqlite3_context *));
SQLITE_API int sqlite3_create_function_v2(sqlite3 *db, const char *zFunctionName, int nArg, int eTextRep, void *pApp, void (*xFunc)(sqlite3_context *, int, sqlite3_value **), void (*xStep)(sqlite3_context *, int, sqlite3_value **), void (*xFinal)(sqlite3_context *), void (*xDestroy)(void *));
SQLITE_API int sqlite3_create_module(sqlite3 *db, const char *zName, const sqlite3_module *p, void *pClientData);
SQLITE_API int sqlite3_create_module_v2(sqlite3 *db, const char *zName, const sqlite3_module *p, void *pClientData, void (*xDestroy)(void *));
SQLITE_API int sqlite3_create_window_function(sqlite3 *db, const char *zFunctionName, int nArg, int eTextRep, void *pApp, void (*xStep)(sqlite3_context *, int, sqlite3_value **), void (*xFinal)(sqlite3_context *), void (*xValue)(sqlite3_context *), void (*xInverse)(sqlite3_context *, int, sqlite3_value **), void (*xDestroy)(void *));
SQLITE_API int sqlite3_data_count(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_db_cacheflush(sqlite3 *db);
SQLITE_API int sqlite3_db_config(sqlite3 *db, int op, ...);
SQLITE_API sqlite3_filename sqlite3_db_filename(sqlite3 *db, const char *zDbName);
SQLITE_API sqlite3 *sqlite3_db_handle(sqlite3_stmt *stmt);
SQLITE_API sqlite3_mutex *sqlite3_db_mutex(sqlite3 *db);
SQLITE_API const char *sqlite3_db_name(sqlite3 *db, int N);
SQLITE_API int sqlite3_db_readonly(sqlite3 *db, const char *zDbName);
SQLITE_API int sqlite3_db_release_memory(sqlite3 *db);
SQLITE_API int sqlite3_declare_vtab(sqlite3 *db, const char *zSQL);
SQLITE_API int sqlite3_deserialize(sqlite3 *db, const char *zSchema, unsigned char *pData, sqlite3_int64 szDb, sqlite3_int64 szBuf, unsigned mFlags);
SQLITE_API int sqlite3_enable_load_extension(sqlite3 *db, int onoff);
SQLITE_API int sqlite3_errcode(sqlite3 *db);
SQLITE_API const char *sqlite3_errmsg(sqlite3 *db);
SQLITE_API int sqlite3_error_offset(sqlite3 *db);
SQLITE_API const char *sqlite3_errstr(int rc);
SQLITE_API int sqlite3_exec(sqlite3 *db, const char *sql, sqlite3_callback xCallback, void *pArg, char **pzErrMsg);
SQLITE_API char *sqlite3_expanded_sql(sqlite3_stmt *pStmt);
SQLITE_API int sqlite3_extended_errcode(sqlite3 *db);
SQLITE_API int sqlite3_extended_result_codes(sqlite3 *db, int onoff);
SQLITE_API int sqlite3_file_control(sqlite3 *db, const char *zDbName, int op, void *pArg);
SQLITE_API int sqlite3_finalize(sqlite3_stmt *stmt);
SQLITE_API void sqlite3_free(void *p);
SQLITE_API void sqlite3_free_table(char **result);
SQLITE_API int sqlite3_get_autocommit(sqlite3 *db);
SQLITE_API void *sqlite3_get_auxdata(sqlite3_context *ctx, int N);
SQLITE_API void *sqlite3_get_clientdata(sqlite3 *db, const char *zName);
SQLITE_API int sqlite3_get_table(sqlite3 *db, const char *zSql, char ***pazResult, int *pnRow, int *pnColumn, char **pzErrmsg);
SQLITE_API int sqlite3_initialize(void);
SQLITE_API void sqlite3_interrupt(sqlite3 *db);
SQLITE_API int sqlite3_is_interrupted(sqlite3 *db);
SQLITE_API int sqlite3_keyword_check(const char *zName, int nName);
SQLITE_API int sqlite3_keyword_count(void);
SQLITE_API int sqlite3_keyword_name(int i, const char **pzName, int *pnName);
SQLITE_API sqlite3_int64 sqlite3_last_insert_rowid(sqlite3 *db);
SQLITE_API const char *sqlite3_libversion(void);
SQLITE_API int sqlite3_libversion_number(void);
SQLITE_API int sqlite3_limit(sqlite3 *db, int id, int newVal);
SQLITE_API int sqlite3_load_extension(sqlite3 *db, const char *zFile, const char *zProc, char **pzErrMsg);
SQLITE_API void sqlite3_log(int iErrCode, const char *zFormat, ...);
SQLITE_API void *sqlite3_malloc(int n);
SQLITE_API void *sqlite3_malloc64(sqlite3_uint64 n);
SQLITE_API sqlite3_int64 sqlite3_memory_highwater(int resetFlag);
SQLITE_API sqlite3_int64 sqlite3_memory_used(void);
SQLITE_API sqlite3_uint64 sqlite3_msize(void *p);
SQLITE_API sqlite3_mutex *sqlite3_mutex_alloc(int id);
SQLITE_API void sqlite3_mutex_enter(sqlite3_mutex *m);
SQLITE_API void sqlite3_mutex_free(sqlite3_mutex *m);
SQLITE_API void sqlite3_mutex_leave(sqlite3_mutex *m);
SQLITE_API int sqlite3_mutex_try(sqlite3_mutex *m);
SQLITE_API sqlite3_stmt *sqlite3_next_stmt(sqlite3 *pDb, sqlite3_stmt *pStmt);
SQLITE_API int sqlite3_open(const char *filename, sqlite3 **ppDb);
SQLITE_API int sqlite3_open_v2(const char *filename, sqlite3 **ppDb, int flags, const char *zVfs);
SQLITE_API int sqlite3_overload_function(sqlite3 *db, const char *zFuncName, int nArg);
SQLITE_API int sqlite3_prepare(sqlite3 *db, const char *zSql, int nByte, sqlite3_stmt **ppStmt, const char **pzTail);
SQLITE_API int sqlite3_prepare_v2(sqlite3 *db, const char *zSql, int nByte, sqlite3_stmt **ppStmt, const char **pzTail);
SQLITE_API int sqlite3_prepare_v3(sqlite3 *db, const char *zSql, int nByte, unsigned int prepFlags, sqlite3_stmt **ppStmt, const char **pzTail);
SQLITE_API void sqlite3_progress_handler(sqlite3 *db, int nOps, int (*xProgress)(void *), void *pArg);
SQLITE_API void *sqlite3_realloc(void *p, int n);
SQLITE_API void *sqlite3_realloc64(void *p, sqlite3_uint64 n);
SQLITE_API int sqlite3_release_memory(int n);
SQLITE_API int sqlite3_reset(sqlite3_stmt *stmt);
SQLITE_API void sqlite3_reset_auto_extension(void);
SQLITE_API void sqlite3_result_blob(sqlite3_context *ctx, const void *z, int n, void (*xDel)(void *));
SQLITE_API void sqlite3_result_blob64(sqlite3_context *ctx, const void *z, sqlite3_uint64 n, void (*xDel)(void *));
SQLITE_API void sqlite3_result_double(sqlite3_context *ctx, double r);
SQLITE_API void sqlite3_result_error(sqlite3_context *ctx, const char *z, int n);
SQLITE_API void sqlite3_result_error_code(sqlite3_context *ctx, int errcode);
SQLITE_API void sqlite3_result_error_nomem(sqlite3_context *ctx);
SQLITE_API void sqlite3_result_error_toobig(sqlite3_context *ctx);
SQLITE_API void sqlite3_result_int(sqlite3_context *ctx, int v);
SQLITE_API void sqlite3_result_int64(sqlite3_context *ctx, sqlite3_int64 v);
SQLITE_API void sqlite3_result_null(sqlite3_context *ctx);
SQLITE_API void sqlite3_result_pointer(sqlite3_context *ctx, void *p, const char *zPType, void (*xDel)(void *));
SQLITE_API void sqlite3_result_subtype(sqlite3_context *ctx, unsigned int s);
SQLITE_API void sqlite3_result_text(sqlite3_context *ctx, const char *z, int n, void (*xDel)(void *));
SQLITE_API void sqlite3_result_text64(sqlite3_context *ctx, const char *z, sqlite3_uint64 n, void (*xDel)(void *), unsigned char encoding);
SQLITE_API void sqlite3_result_value(sqlite3_context *ctx, sqlite3_value *v);
SQLITE_API void sqlite3_result_zeroblob(sqlite3_context *ctx, int n);
SQLITE_API int sqlite3_result_zeroblob64(sqlite3_context *ctx, sqlite3_uint64 n);
SQLITE_API void *sqlite3_rollback_hook(sqlite3 *db, void (*xCallback)(void *), void *pArg);
SQLITE_API unsigned char *sqlite3_serialize(sqlite3 *db, const char *zSchema, sqlite3_int64 *piSize, unsigned int mFlags);
SQLITE_API int sqlite3_set_authorizer(sqlite3 *db, int (*xAuth)(void *, int, const char *, const char *, const char *, const char *), void *pUserData);
SQLITE_API void sqlite3_set_auxdata(sqlite3_context *ctx, int N, void *pAux, void (*xDel)(void *));
SQLITE_API int sqlite3_set_clientdata(sqlite3 *db, const char *zName, void *pData, void (*xDestructor)(void *));
SQLITE_API int sqlite3_set_errmsg(sqlite3 *db, int errcode, const char *zErrMsg);
SQLITE_API int sqlite3_shutdown(void);
SQLITE_API int sqlite3_sleep(int ms);
SQLITE_API const char *sqlite3_sourceid(void);
SQLITE_API const char *sqlite3_sql(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_step(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_stmt_busy(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_stmt_isexplain(sqlite3_stmt *pStmt);
SQLITE_API int sqlite3_stmt_readonly(sqlite3_stmt *stmt);
SQLITE_API int sqlite3_stmt_status(sqlite3_stmt *stmt, int op, int resetFlg);
SQLITE_API int sqlite3_stricmp(const char *zLeft, const char *zRight);
SQLITE_API int sqlite3_strnicmp(const char *zLeft, const char *zRight, int N);
SQLITE_API int sqlite3_system_errno(sqlite3 *db);
SQLITE_API int sqlite3_table_column_metadata(sqlite3 *db, const char *zDbName, const char *zTableName, const char *zColumnName, const char **pzDataType, const char **pzCollSeq, int *pNotNull, int *pPrimaryKey, int *pAutoinc);
SQLITE_API int sqlite3_threadsafe(void);
SQLITE_API int sqlite3_total_changes(sqlite3 *db);
SQLITE_API sqlite3_int64 sqlite3_total_changes64(sqlite3 *db);
SQLITE_API void *sqlite3_trace(sqlite3 *db, void (*xTrace)(void *, const char *), void *pArg);
SQLITE_API int sqlite3_trace_v2(sqlite3 *db, unsigned uMask, int (*xCallback)(unsigned, void *, void *, void *), void *pCtx);
SQLITE_API int sqlite3_txn_state(sqlite3 *db, const char *zSchema);
SQLITE_API int sqlite3_unlock_notify(sqlite3 *pBlocked, void (*xNotify)(void **apArg, int nArg), void *pNotifyArg);
SQLITE_API void *sqlite3_update_hook(sqlite3 *db, void (*xCallback)(void *, int, const char *, const char *, sqlite3_int64), void *pArg);
SQLITE_API void *sqlite3_user_data(sqlite3_context *ctx);
SQLITE_API const void *sqlite3_value_blob(sqlite3_value *v);
SQLITE_API int sqlite3_value_bytes(sqlite3_value *v);
SQLITE_API int sqlite3_value_bytes16(sqlite3_value *v);
SQLITE_API double sqlite3_value_double(sqlite3_value *v);
SQLITE_API int sqlite3_value_frombind(sqlite3_value *v);
SQLITE_API int sqlite3_value_int(sqlite3_value *v);
SQLITE_API sqlite3_int64 sqlite3_value_int64(sqlite3_value *v);
SQLITE_API int sqlite3_value_nochange(sqlite3_value *v);
SQLITE_API int sqlite3_value_numeric_type(sqlite3_value *v);
SQLITE_API void *sqlite3_value_pointer(sqlite3_value *v, const char *zPType);
SQLITE_API unsigned int sqlite3_value_subtype(sqlite3_value *v);
SQLITE_API const unsigned char *sqlite3_value_text(sqlite3_value *v);
SQLITE_API int sqlite3_value_type(sqlite3_value *v);
SQLITE_API sqlite3_vfs *sqlite3_vfs_find(const char *zVfsName);
SQLITE_API int sqlite3_vfs_register(sqlite3_vfs *pVfs, int makeDflt);
SQLITE_API int sqlite3_vfs_unregister(sqlite3_vfs *pVfs);
SQLITE_API int sqlite3_wal_autocheckpoint(sqlite3 *db, int N);
SQLITE_API int sqlite3_wal_checkpoint(sqlite3 *db, const char *zDb);
SQLITE_API int sqlite3_wal_checkpoint_v2(sqlite3 *db, const char *zDb, int eMode, int *pnLog, int *pnCkpt);
SQLITE_API void *sqlite3_wal_hook(sqlite3 *db, int (*xCallback)(void *, sqlite3 *, const char *, int), void *pArg);

#ifdef __cplusplus
}
#endif

#endif /* SQLITE3_H */
