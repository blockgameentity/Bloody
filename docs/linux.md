# Native Linux runtime

Goal: `victory run <exe> --execute` on Linux as an ELF program, with no
Wine and no Windows DLL. The title's x86-64 code still runs unchanged in
our process; on Linux we also supply what the Windows loader, kernel and
system DLLs supply on Windows. The Windows build keeps working unchanged.

## What changes, and where

| On Windows | On Linux | Where |
|------------|----------|-------|
| `LoadLibraryExW` maps the prepared image | our PE mapper: `mmap`, relocations, protections | `victory-loader/src/linux/image.rs` |
| the TEB, static TLS (`gs:[0x58]`), last error | a TEB at each title thread's GS base (`wrgsbase`, else `arch_prctl(ARCH_SET_GS)`) | `victory-loader/src/linux/teb.rs` |
| `CreateThread` | guest threads: TEB, stack with guard page, TLS callbacks | `victory-loader/src/linux/thread.rs` |
| SEH: the kernel and `ntdll` dispatch faults through `.pdata` | signals to `EXCEPTION_RECORD` + `CONTEXT`, our own dispatcher and unwinder | `victory-loader/src/linux/seh.rs`, `signals.rs` |
| `VirtualAlloc` and friends | the region table over `mmap` (64 KiB granularity, `memfd` for physical pages) | `victory-loader/src/linux/vm.rs` |
| host pass-through (`HostPolicy`) | our implementation of each allowed DLL | `victory-hle/src/linux/<family>_<slice>.rs` |
| host D3D12 and DXGI | host D3D12 on Vulkan (see GPU below) | `victory-gpu` |
| Win32 window, XInput | a Linux window and gamepads | `victory-gpu` (window), `victory-hle` (input) |

`victory-loader::linux` is the platform (memory, threads, exceptions);
`victory-hle::linux` is the Win32 API surface built on it. `victory-hle`
depends on `victory-loader`, never the other way round.

## Rules

- **Calling convention.** Every function title code calls, and every
  title function we call, is `extern "win64"`. `extern "system"` is only
  for callbacks handed to a Windows host API; on Linux it is SysV.
- **Import resolution is unchanged.** `HostPolicy` still decides which
  DLLs pass through; on Linux, `host::imp::resolve` looks the import up in
  `victory-hle::linux` (`lookup`, `lookup_ordinal`). The modules in
  `victory-hle::modules` still win over it, and DLLs the title ships
  (`vcruntime140`, `msvcp140`, ...) are still mapped and run, not
  replaced.
- **Adding a function.** In `victory-hle/src/linux/<family>_<slice>.rs`
  (family: the real DLL name, lower case, without `.dll`): an
  `extern "win64"` function named like the export, listed with
  `hle_export!` in the file's `module()`, and that `module()` added to
  `linux::modules()`. A module's `dlls` lists the DLL and the API sets
  that forward to it (`kernel32.dll`, `kernelbase.dll`,
  `api-ms-win-core-synch-*`). An export by ordinal is named `#<n>`.
- **Guest types.** `DWORD`/`LONG`/`BOOL` are 32 bits, wide text is `u16`,
  `HANDLE` is pointer-sized. Never `c_long` or `wchar_t` (64 and 32 bits
  on Linux). Structures the title reads keep their Windows layout, with
  their size and field offsets checked by tests.
- **Errors.** Report through `victory_loader::linux::teb::set_last_error`
  with Windows error codes; NTSTATUS where the API returns one.
- **Paths.** The `victory-hle` file module rewrites console paths to host
  paths before the Linux layer sees them. The Linux layer takes a host
  path as Windows code spells it: `\` and `/` both separate, no drive
  letter means the current directory.
- **Shared state lives in one place.** One handle table (files, events,
  threads, all waitable through the same `WaitForMultipleObjects`), one
  region table, one TEB layout.
- **No Wine, no Windows DLL, no system DLL forwarding.** Where a Linux
  library already does the job (Vulkan, a D3D12-on-Vulkan library, an
  audio API), call it through its C API.
- **Unsafe code** keeps the repository's `// SAFETY:` comments.
- **Tests run without game data** (`cargo test --workspace` on Linux).
  Guest code under test is a PE we build: `tests/fixtures/hle-probe`
  (`x86_64-pc-windows-msvc`, linked with `lld-link` against an xwin SDK).
  Tests that need the game take `VICTORY_GAME_DIR` and skip when it is
  unset; they assert properties, never snapshots
  ([asset policy](asset-policy.md)).

## GPU

`victory-gpu` presents the console's D3D12.X to the host through
`victory-vulkan`: one host graphics API, Vulkan, talked to directly through
its loader. Console shaders become SPIR-V (`victory-spirv-emit`,
[docs/vulkan-backend.md](vulkan-backend.md), [docs/shaders.md](shaders.md));
there is no second emitter, and no D3D12-on-Vulkan library between the
title and the driver.

- **Device.** An adapter without dynamic rendering, descriptor indexing and
  buffer device addresses is refused with the name of the missing
  extension rather than run degraded, because those three are what the
  console's model needs (unbounded descriptor heaps, render passes declared
  per use, a title pointer usable as a GPU address).
- **Memory.** The console's model is Vulkan's: a GPU address is a CPU
  address. A heap's memory is `VkDeviceMemory` mapped for its life, and a
  buffer's device address is what a title's pointer reaches.
- **Presentation.** A native Wayland toplevel's `wl_display`/`wl_surface`
  become the `VkSurfaceKHR`; `victory_vulkan::Presenter` owns the swapchain
  and rebuilds it when the window changes size.
- **Window: `winit`** (decision 0006). A Wayland toplevel where there is a
  compositor and an X11 window where there is not, both with the library
  `dlopen`ed, and `HWND` on Windows from the same code. `victory-window`
  hands out `raw-window-handle` values; `victory_vulkan::surface` is the only
  place a `vkCreate*SurfaceKHR` is called, one per platform.
- **Input: `gilrs` and `device_query`** — gamepads with rumble, and a
  keyboard and mouse that need no focused window, which is what an HLE needs
  rather than a toolkit's event queue.
- **Validation.** `VICTORY_SPIRV_VAL` names `spirv-val` (SPIRV-Tools) for
  `victory translate --validate`; on `PATH` it is found without a variable,
  and a machine without it validates nothing rather than failing.
- **Write watching** (only what the title wrote since a copy is copied
  again; Windows: `GetWriteWatch` and a guard on views): the region table
  guards every 64 KiB block a copy took with `mprotect`
  (`victory-loader/src/linux/vm.rs` `guard`, `watch.rs`), and the
  signal handler takes the first write to one, from title code or ours,
  before anything else sees it. `VirtualQuery` and `VirtualProtect` never
  see the guard; a physical page shown at several addresses is guarded at
  all of them. The kernel does not fault into the handler (`read(2)` into
  a guarded block is `EFAULT`): code that lets it write title memory calls
  `victory_gpu::kernel_will_write` first (the file layer and UCRT reads,
  DirectStorage), and writes into the physical pool outside the views call
  `vm::pool_written`.
- **What mapping a title image saves (measured).** `cargo bench -p
  victory-loader --bench image`, on a 256 MiB image: `fs::read` 39.2 ms,
  `memmap2::Mmap` 2.9 us. The loader only reads the image, so the copy was
  pure loss; `load_file` maps now.
- **What write watching costs (measured).** `cargo bench -p victory-loader
  --bench watch`, on this machine: a plain write to an open block is 33 ns;
  a `mprotect` guard-and-open pair is 1.35 us; guarding 64 blocks in a
  batch is 792 ns per block, so guarding a 1 MiB copy costs 12.7 us; and a
  *taken* fault — the guarded write plus the handler's round trip — is
  2451 ns, **74x a plain write**. So the cost is not the guard, it is the
  number of faults: a copy whose blocks the title then writes heavily pays
  ~74x per first write per block. That is the number to watch in a
  profile against a real title, and the reason the guard is per 64 KiB
  block (16 faults per MiB) rather than per page (256).

Tests with a driver: `cargo test -p victory-vulkan -p victory-gpu`;
`VICTORY_TEST_WINDOW=1` also presents to a window, and a machine with no
Vulkan at all skips the device tests instead of failing them.

## Status

| Part | State |
|------|-------|
| Workspace builds and tests on Linux | done |
| Title-facing ABI is `win64` | done |
| PE mapper, TEB, guest threads, TLS, entry | done |
| SEH, signals, unwinding | done: dispatcher, unwinder, signals, `Rtl*`/`RaiseException`, crash report (`linux/seh.rs`) |
| kernel32: handles, waits, sync objects and locks, threads, TLS/FLS, thread pool, time, system, process | done (`victory-hle/src/linux/handles.rs`, `kernel32_*.rs`; SuspendThread uses `SIGRTMIN+6`) |
| Region table (`vm.rs`), kernel32 memory, heap, files at host level, text, locale | done: `kernel32_{memory,heap,file,io,path,text,locale}.rs`; overlapped I/O completes inside the call |
| UCRT | every import the title and its DLLs take (`ucrt_*.rs`); C locale only |
| GPU, window, input | device, command buffers, pipelines and the window on Vulkan and `winit`; pads and keyboard from `gilrs`/`device_query`; every vertex, pixel and mesh program of the title makes a pipeline; write watching |
| Audio, network (offline), crypto, COM and the other host DLLs | done: every import of these DLLs resolves. Sound through PulseAudio/PipeWire (`libpulse-simple`, loaded at run time): the game's Spatial Audio stream (`mmdevapi.rs`) and Bink's XAudio2 (`xaudio2.rs`); loopback-only Winsock, WinHTTP that cannot connect, Media Foundation without sources, an empty registry |
| xmem, virtual drives (`files`), persistent local storage | done: xmem on the region table (reservations inside the console's address limits, the physical pool, `alias` for the GPU's page mappings, `MEM_DECOMMIT` to unmap; no placeholders of ours, while the title's own take pages); `G:`/`T:`/storage drives rewritten to Linux folders, names found whatever their case; the title's own `msvcp140` reaches them through its imports |
| `victory-hle` modules lifecycle, xsystem, apu, dstorage | done: suspend on SIGINT/SIGTERM/SIGHUP (the window's owner raises SIGTERM when the user closes it), relaunch waits on a pidfd, the device type over the empty registry; dstorage reads through the Linux file layer and writes into physical pages |
| `net`, `media` | Windows only: on Linux `ws2_32`, `winhttp` and `mfplat` keep the same offline policy themselves |

## Nix

`flake.nix` provides the toolchain pinned in `rust-toolchain.toml` (1.98.1,
`rustfmt` + `clippy`) through `rust-overlay`, the run-time libraries above on
`LD_LIBRARY_PATH` (`vulkan-loader`, `libxkbcommon`, Wayland, X11/XCB, ALSA,
PulseAudio, OpenSSL, zlib, fontconfig/freetype, OpenGL), the shader and
D3D-on-Vulkan tools (`spirv-val`/`spirv-dis`/`spirv-as`, `glslang`,
`shaderc`, `vulkaninfo`) and clang/lld for the fixtures. Every optional
The shell is the build environment; the flake builds the binary with it:

```sh
nix develop                 # Linux dev shell (direnv: `.envrc` has `use flake`)
nix-shell                   # classic nix-shell, imports the same shell
nix build .#victory         # the release binary, `cargo build -p victory`
nix build .#default         # the dev environment as a package
nix flake check             # shells, packages and checks.tests (cargo test)
nix develop .#windows-cross # x86_64-pc-windows-msvc target installed
cargo xwin check --workspace --all-targets
```

`packages.<system>.victory` is a `buildRustPackage` over this checkout with
`cargoLock.lockFile = ./Cargo.lock`, `cargoBuildFlags = [ "-p" "victory" ]`
and `CARGO_BUILD_TARGET` unset: a native Linux build, in which
`CARGO_BUILD_TARGET` unset: a native Linux build. It needs no GPU and no
game data; the tests it does not run are in `nix develop`.
`checks.<system>.tests` compiles and runs `cargo test --workspace` in the
sandbox, one thread at a time in the debug profile: the release test binaries
and the parallel harness both fault in `victory-hle`'s UCRT stdio tests, which
install guest stdio state per thread. `xtask`'s `repository_passes_policy` is
skipped there (it shells out to `git ls-files`, and a store path has no
repository); CI runs it on a checkout. Nothing in the check needs a GPU: the
device tests skip on a machine with no Vulkan at all.

The default shell sets `LD_LIBRARY_PATH` (the libraries above). Nothing sets
a window-library variable any more: `winit` is built with `wayland-dlopen`
and `x11-dl`, so it opens whichever client library the session has.
`VK_ICD_FILENAMES` and
`VK_LAYER_PATH` are left to you; the shell only prints them. `cargo-xwin` is
packaged in this nixpkgs and sits in the `windows-cross` shell; where it is
not, that shell prints `cargo install cargo-xwin`.
