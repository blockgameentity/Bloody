# 0006 — `winit` for the window, not SDL3

- Status: accepted
- Date: 2026-11-29
- Relates to: decision 0005 (`ash` over vulkano), `docs/vulkan-backend.md`.

## Context

`victory-vulkan` presents through a `VkSurfaceKHR`, and today it can make
exactly one: `Device::wayland_surface` takes a `wl_display` and a `wl_surface`
as `u64`s and calls `vkCreateWaylandSurfaceKHR`. There is no Win32, Xlib or
XCB path, and nothing in the tree opens a window at all —
`crates/victory-input` reads gamepads (`gilrs`) and a keyboard and mouse
without a focused window (`device_query`), which is the shape an HLE needs,
so *input is already solved and is not a reason to take a toolkit*.

The two candidates disagree about what they are for:

- **SDL3** is a platform abstraction layer: window, GL/Vulkan context
  creation, input, audio, gamepads, all behind one C API. In this tree it was
  used as `libSDL3.so.0`, opened at run time, with ~20 function signatures
  mirrored by hand (`VIctory/crates/victory-gpu/src/linux.rs` in the
  reference checkout): no type checking, no compile-time proof the signatures
  match, and a system library that has to exist for a window to appear.
- **`winit`** is a window and event loop and nothing else. On Linux it is a
  Wayland client and an X11 client; on Windows it is `CreateWindowExW`. It
  hands back `wl_display`/`wl_surface`/`HWND`/`HINSTANCE` through
  `raw-window-handle` 0.6.

Our graphics stack is `ash` pinned to a master revision generated from the
Vulkan 1.4.352 headers, and the loader in the dev shell is 1.4. That matters
here only in that *nothing about the windowing choice touches the Vulkan
version*: `ash` binds the loader, the loader finds the ICD, and the window
library only ever produces a native handle. `winit` has no opinion about
Vulkan, which is the property we want — there is no second place that decides
which Vulkan revision or which surface extension is used.

## Decision

Use **`winit` 0.30** for the window and event loop, and **`ash-window`** for
turning its `raw-window-handle` handles into a `VkSurfaceKHR`.

- `winit` features: `wayland`, `x11`, `wayland-dlopen`, `x11-dl` — `dlopen`
  is spelled `x11-dl` in winit's own manifest, not `x11-dlopen`. The pair is
  deliberate and matches `docs/linux.md`'s rule that host libraries are
  opened at run time: the crate builds and its tests run on a machine with
  no X11 or Wayland development files.
- `ash-window` 0.13, because it is maintained by the same project as `ash`
  and creates the four surfaces (`wayland`, `xlib`, `xcb`, `win32`) that
  hand-writing four `vkCreate*Surface*` calls would otherwise duplicate. It
  is a thin wrapper over exactly the calls `device/create.rs` already makes
  for Wayland by hand.
- `Device::wayland_surface` stays: it is the path for a caller that already
  has native handles (a compositor embedding us, or a test harness), and it
  is what the `ash-window` path is checked against.
- SDL3 is dropped. It is currently only a hint in `flake.nix` (`SDL3` on
  `LD_LIBRARY_PATH`, `VICTORY_SDL3`), and once nothing opens a window through
  it there is nothing left for it to provide: gamepads are `gilrs`, keyboard
  and mouse are `device_query`, audio decoding is `victory-formats`, and the
  swapchain is ours.

## Consequences

- One windowing dependency on both hosts instead of one C library plus a
  hand-written binding layer.
- The Vulkan surface code becomes ordinary typed Rust on the Windows side
  too, which is the half of the port `docs/vulkan-backend.md` has not
  reached.
- An event loop that is ours means the frame pacing in `victory-gpu`
  (`frame`, the presenter's acquire/present) drives it rather than mixing
  with SDL's pump thread. The old SDL design needed a dedicated thread and a
  job queue to own SDL; that whole layer goes away.
- Cost: `winit` pulls a modest tree (`dpi`, `raw-window-handle`, `x11-dl`,
  `calloop`/`sctk` on Wayland). Decision 0005's rule — prefer a safe crate
  over a hand-written FFI layer — is what this follows.
