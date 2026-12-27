# Runtime and standard library defaults

> [!WARNING]
> **Blood's cryptography (`std.crypto` and BLAKE3 in `std.hash`) and TLS are early pre-alpha and unaudited. Do not use them in production.** Their APIs will change.

What Blood picks when you don't say, what each choice costs, and how to change it.

| Area | Default | What it costs | Change it |
|---|---|---|---|
| [Maps](#maps) | Fast hash, no random seed | Chosen keys can make lookups slow | `std.SecureMap` |
| [Memory](#memory) | Each thread keeps some freed memory | The process stays bigger after a burst | `BLOOD_RT_NOCACHE=1`, for debugging |
| [CPU](#cpu) | AVX2 on x86-64, Apple M1 on a Mac | The program won't start on older CPUs | `BLOOD_CPU=generic` |
| [macOS version](#macos-version) | 15.0 or newer | The program won't start on older systems | `MACOSX_DEPLOYMENT_TARGET=14.4` |
| [Budgets](#budgets) | Compile-time code stops at 50 million steps or 1 million allocations | A long computation is refused | `@budget` |
| [What a package may do](#what-a-package-may-do) | Fetched packages get no access or C calls | Grant access by hand | `Dep { caps, allow_ffi }`, `Grant` |
| [TLS](#tls) | TLS 1.3 only | No check for revoked certificates | Don't use it in production |
| [Standard library](#the-prebuilt-standard-library) | Compiled copy ships with `blood` | None (skips rebuilding `std`) | `BLOOD_STD_STORE` |

## Maps

`std.Map`, `std.Set` and `std.OrderedMap` hash with no random seed. That makes them fast, gives the same
order on every run, and lets them work at compile time. It also means someone who can choose the keys
can choose ones that collide, and make every lookup scan the map.

**Don't put untrusted keys in them.** Use `std.SecureMap<K, V>` (or `<T, ()>` for a set), which
uses SipHash-1-3 with a random key (`needs { std.sys.Random }`). In `caps: []` code, prefer
`std.BTreeMap`/`std.BTreeSet` over a fixed-key `with_key(key)` (tests and compile-time code only).

`pkg/http` never puts request headers in a map. It scans them in order and limits how many it accepts: 32
for HTTP/1.1, unless you raise `Config.max_headers`.

## Memory

Blood has no garbage collector and no hidden reference counts. Only types made for sharing, such as
`Shared`, `Channel` and `Sink`, count references. A `str` of up to 23 bytes needs no allocation.

A thread keeps small blocks it frees and reuses them:

- **Blocks up to 4 KiB** go on free lists that hold at most about 202 KiB per thread.
- **32- and 64-byte blocks** come from 16 KiB slabs. After a burst, an ordinary thread keeps up to a
  quarter of its peak, within 4 to 64 MiB. A pool worker keeps 512 KiB between batches and 128 KiB when
  idle.
- **Larger blocks** go straight to the system allocator, and a thread gives everything back when it exits.

Three switches help find memory bugs (keep the `BLOOD_RT_` prefix):

| Set | Effect |
|---|---|
| `BLOOD_RT_SCRUB=1` | Fills freed memory with `0xDD` and checks it before reuse |
| `BLOOD_RT_NOCACHE=1` | System allocator (`leaks`/Instruments; `--asan` implies it on Linux/macOS); 64-bit Linux KDF scratch >=128 KiB may still use `mmap` |
| `BLOOD_RT_GUARD=1` | Puts allocations next to guard pages |

## CPU

| Target | Builds for |
|---|---|
| x86-64 | `x86-64-v3`: AVX2, so Intel Haswell, AMD Zen or newer |
| Linux arm64 | `armv8.2-a` with dot product and LSE atomics |
| Windows arm64 | `armv8-a` with LSE atomics and crypto |
| Macs with Apple silicon, and Apple simulators | `apple-m1` |
| iPhone and other Apple devices | Clang's default for the device |
| WebAssembly | 128-bit SIMD, bulk memory, mutable globals, sign extension and saturating conversions |

Override with `BLOOD_CPU`:

- `BLOOD_CPU=generic` omits the optional CPU flag on every target, including `-msimd128` on WebAssembly
  (keeping the other four features above; SIMD lowers without `simd128`). `BLOOD_CPU=no-simd128` also
  passes `-mno-simd128` to LLVM.
- `BLOOD_CPU=x86-64-v4` names another CPU (enables AVX-512).
- Values starting with `-` (such as `-march=armv8-a+crypto`) pass straight to Clang.

Cross-architecture builds ignore `BLOOD_CPU`, except `generic` and WebAssembly features like `no-simd128`.

Some hashing and encryption code (such as SHA-256, AES-GCM and CRC-32) checks for CPU instructions at run
time and uses them if present. On x86-64, `BLOOD_CPU=-mno-sha`, `-mno-aes` or `-mno-pclmul` (and
`BLOOD_CPU=native` without SHA) drop the matching helpers and checks; because `-mno-*` replaces
`-march=x86-64-v3`, `-mno-sha` picks scalar SHA-256, while `native` on an AVX2 CPU without SHA uses direct
AVX2.

`blood test` runs unoptimized and `blood test --release` optimized; both share the CPU target without
reusing each other's results.

## macOS version

Programs built for macOS need 15.0 or newer. `MACOSX_DEPLOYMENT_TARGET` accepts `14.4`, `14.5.1` or `16`;
values below 14.4 or unreadable ones keep the default. Builds for iOS and other Apple systems ignore it.

## Budgets

`@budget(max_steps: .., max_heap_allocs: .., max_buffer_copies: ..)` limits a `fn` or `const` (not
`test`).

- **Compile time:** defaults above apply; caps are 500M steps and 10M allocations.
- **Run time:** going over traps with `step_budget_exceeded`, `heap_budget_exceeded` or
  `buffer_copy_budget_exceeded` on executed paths. `provide { std.mem.Arena }` memory is uncounted.
  Native `max_steps` skips `std` runtime, sync and task internals (not callbacks); the VM counts
  them.

Budgets can block inlining; wrap a small private `fn` instead of the hot function.

## What a package may do

To limit what a workspace package can `provide` or grant and its `main` can need, set `caps` in its
`package.blood`. Without it, there's no such limit. Callers can pass more: `needs { std.sys.Env }` works
with `caps: []`. Tests also get `test_caps`.

A package you fetch gets nothing until you grant it:

- **Direct dependency:** `Dep { caps: [...] }` is all it gets. Its own manifest can only ask for less.
- **Dependency of a dependency:** if it asks for access, the root manifest needs a `Grant` that names the
  chain, such as `Grant { via: ["http", "tls"], caps: [.Fs] }`. Only the root's grants count. A new chain or a wider
  request needs a new grant.
- **C code:** `allow_ffi: true` on the `Dep` or `Grant`. This runs **trusted native code** with all of
  your program's rights. It isn't a sandbox. `ffi.symbols` lists what the package links, so read it first.
- **C callbacks:** a fetched package may define `@export` or `@c_fn` functions only if you list each
  exact name in `allow_callbacks`.

`package.lock` pins every fetched package's contents. Blood verifies and reads fetched packages
directly from the read-only per-user package cache (`~/.cache/blood/v1/pkgs`,
`%LOCALAPPDATA%\blood\cache\v1\pkgs` on Windows) without copying them into the checkout, and
refuses any entry that does not match the lock.

### Using a dependency's C service

Your root package can `provide` a C service without an `ffi` block when a direct dependency owns the
service and you gave it `allow_ffi: true`. For example, `provide { ui.WindowHost }` for a desktop app.

The `provide` must be written in the body of the root `main` or a test. It doesn't work in a helper, a
closure or a forked task. It also doesn't cover:

- `std.os.Libc`, `std.Unsafe` or C functions the root declares itself
- a service marked `@indirect`
- `test_deps`, dependencies of dependencies, even with a `Grant`, or packages other than the root

Those need an `ffi` block.

## TLS

`pkg/tls` and `pkg/tls/io` implement TLS 1.3 and X.509 validation in Blood, with no outside TLS library.
They have no TLS 1.2 and don't check whether a certificate was revoked. They are unaudited: see
[`pkg/tls/README.md`](../pkg/tls/README.md) and the [security policy](../.github/SECURITY.md).

## The prebuilt standard library

`blood` ships with `std` already compiled and checked, in a `std-store` directory. Inside a checkout
of Blood itself, it builds from the checkout's `std/`. `BLOOD_STD_STORE=DIR` uses another copy, and fails if
it can't read it. `BLOOD_STD_STORE=0` loads none (no `std` fallback); unset it to restore.
