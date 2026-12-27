# watch

The recursive filesystem watcher behind a live file index, in pure Blood with **zero C files on
every OS**. Linux uses `inotify` + `epoll`, Windows uses `ReadDirectoryChangesExW` (with
automatic per-root fallback to `ReadDirectoryChangesW`) + a private IOCP, and macOS uses
`FSEvents` on a serial `dispatch` queue, all routed through `std/sys/pal/watch.blood` and
`std/sys/pal/watch/{linux,linux_guard,windows,darwin}.blood` under
`std.sys.Fs`.

## Architecture

- **`std/sys/pal/watch.blood` and `std/sys/pal/watch/{linux,linux_guard,windows,darwin}.blood`**:
  shared constants and types (including `LinuxWatch*` and `WinWatch*`) plus
  `LinuxInotifySys`/`WinWatchSys` extern services live in `std/sys/pal/watch.blood`, while the
  target-guarded primitives live in `linux.blood` + `linux_guard.blood` (Linux), `darwin.blood`
  (macOS, including `DarwinWatchRecord`/`DarwinWatchHandles`/`DarwinWatchCtx`/`DarwinWatchSys`),
  and `windows.blood` (Windows) — Linux (`inotify` + `epoll`), macOS
  (`CoreServices`/`CoreFoundation` resolved with `dlopen`/`dlsym`, so a shared library still
  links only `libSystem`: `FSEventStreamCreate`/`SetDispatchQueue`/`Start`/`FlushSync`/`Stop`/
  `Invalidate`/`Release`, `dispatch_queue_create`/`dispatch_sync_f`/`dispatch_release`,
  `CFStringCreateWithBytes`/`CFArrayCreate`/`CFRelease`, and the `FSEvents` callback called
  through `@indirect`), and Windows (`CreateIoCompletionPort`, `GetQueuedCompletionStatusEx`,
  `ReadDirectoryChangesExW`/`W`, `CancelIoEx`, `GetOverlappedResult`,
  `GetFinalPathNameByHandleW`, `CreateFileW`, `GetFileInformationByHandle`, `CloseHandle`,
  `GetLastError`) PAL plus 64B-aligned pinned `OVERLAPPED` + 63 KiB (`64512` B) notify cells
  (`std.rt.cell_alloc_aligned`).
- **`pkg/watch/darwin.blood`**: O(1) root attach (one `FSEvents` stream per root, so a subtree
  costs one subscription instead of a watch per directory), one pinned 4096-record ring per stream
  written by the framework's callback and drained on the calling thread (an ordinary 400–2000-file
  burst arrives whole), roots canonicalized with `F_GETPATH` on their own descriptor — the kernel
  reports the on-disk case and Unicode form (`MyDir` for `mydir`, the NFC APFS stores for an NFD
  spelling) and never the caller's spelling, which `Fs.resolve` keeps — ancestor-prefix
  `walk.Ignore` pruning, the two halves of a rename decided by `lstat`, and `@parcel/watcher` kind
  parity: `ItemCreated | ItemModified` (`0x19100`) is sticky on the first write to a file that
  existed before the stream started as well as on a file born while watching, so the entry's birth
  time against the stream's start decides create from update (a rename keeps its birth time, so the
  rename bit is read first). `RootChanged` reports the root once as an overflow and retires its
  stream, which `FSEvents` never fills again once the directory moves. Teardown is zero-UAF:
  `FSEventStreamStop` → `Invalidate` → `Release` per stream, one `dispatch_sync_f` no-op as a
  barrier, then the rings are freed and the queue released.
- **`pkg/watch/watch.blood`**: shared `Watch`, `Config`, monotonic non-reused `u32` root
  IDs, per-root `walk.Ignore`, last-event-wins `Coalescer`, overflow queue, deadline-exact
  `next_batch`, and backend dispatch.
- **`pkg/watch/linux.blood`** + **`pkg/watch/slab.blood`**: `DirSlab` directory table of 16-byte
  `DirRec` entries with an open-addressed `wd -> dir` index, an open-addressed `(parent, name) -> id`
  lookup table, and intrusive per-parent child lists for `O(|subtree|)` walks.
- **`pkg/watch/windows.blood`**: O(1) root attach (one kernel handle per root), pure
  `FILE_NOTIFY_EXTENDED_INFORMATION` / `FILE_NOTIFY_INFORMATION` parsers, UTF-16LE decoding with
  lone-surrogate replacement (`U+FFFD`), ancestor-prefix `walk.Ignore` pruning, parent-directory
  `MODIFIED` suppression, `:stream` ADS filtering, `STATUS_NOTIFY_ENUM_DIR` overflow recovery,
  root delete / silent root-rename handling, and zero-UAF `CancelIoEx` + IOCP drain teardown.
- **`pkg/watch/cabi/ffi.blood`** (nested `watch.cabi` package): OS-agnostic C11 `@export` wire ABI (`blood_watch_*`), providing `std.os.Libc`, `std.sys.SystemFs`, and `std.sys.Clock.Live` (with `std.os.Libc` used by
  `blood_watch_next` / `next_into`).

## API

```blood
let cfg: watch.Config = watch.Config.opencode()
let w: watch.Watch = watch.Watch.open(move cfg)?
defer watch.Watch.close(move w)
let _root: Option<u32> = w.attach("/repo")
let batch: Vec<watch.Event> = []
let over: Vec<watch.Overflow> = []
while true {
    let n: u64 = w.next_batch(mut batch, 1000)?
    let _ = w.take_overflow(mut over)
    for e in batch {
        // e.path, e.kind is Create | Update | Delete
    }
    batch.clear()
}
```

- `Watch` is `linear` and must be consumed on every path via `watch.Watch.close(move w)` (`needs { std.sys.Fs }`), so register `defer watch.Watch.close(move w)` immediately after `Watch.open`.
- `Watch.count()` reports live kernel watches (`DirSlab.count()` on Linux; live attached root
  handles on Windows; live `FSEvents` streams on macOS).
- `Watch.next_batch` enforces the caller deadline before spinning on pending coalesced events
  (returning `0` at deadline with pending events intact), performs one nonblocking pump when
  `wait_ms == 0`, and wakes immediately on overflow.

## Tests

```sh
blood check pkg/watch/ && blood lint pkg/watch/
BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 blood test pkg/watch/
sh pkg/watch/refusals/check.sh path/to/blood  # each fixture must be refused, outside the checkout
```

`refusals/` holds code `blood check` must refuse (unloaded here): reaching the PAL's private
`dlsym` wrapper or `DarwinWatchHandles` fields, forging or passing a raw `u64` for a
`DarwinWatchCtx` or `WinWatchCell`, and stopping or freeing a stream or cell without `std.sys.Fs`.

## C11 ABI

```c
uint32_t blood_watch_abi_version(void);
uint64_t blood_watch_open(const uint8_t *root_ptr, size_t root_len, uint32_t coalesce_ms,
                          const uint8_t *ignore_ptr, size_t ignore_len);  /* 0 on failure */
int64_t  blood_watch_next(uint64_t handle, uint32_t timeout_ms,
                          uint8_t *out_ptr, size_t out_len);  /* bytes written, -1 bad handle */
int32_t  blood_watch_count(uint64_t handle);  /* -1 for a handle that is not live */
void     blood_watch_close(uint64_t handle);  /* safe on 0 and on an already-closed handle */
```

Build as a shared library with:
`blood build pkg/watch/cabi --cdylib -o libbloodwatch.so --emit-header blood_watch.h`
(or `--target x86_64-pc-windows-msvc` for `blood_watch.dll`).