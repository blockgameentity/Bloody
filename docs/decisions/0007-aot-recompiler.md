# 0007 — AOT: no, and what the real answer is

- Status: rejected
- Date: 2026-11-29
- Relates to: decision 0004 (Vulkan first), `docs/shaders.md`.

## The proposal

Translate the whole title ahead of time — every call in the `.exe`, not on
first use — and emit a runnable ELF, so Victory becomes a *recompiler* and
the shipped program is a native binary with no JIT and no HLE in the loop.

## Why it is not taken

**1. The executable is not where the code is.** The `.exe` is a loader stub
over containers that are read at run time; `victory-shader`'s `walk` counts
*hundreds of thousands* of shader containers spread over hundreds of
gigabytes of the title's own data. "The entire .exe" is the smallest part of
the program. AOT means every one of those containers has to be visited and
translated before the first frame — which is what `cargo xtask shaders`
already does, and why it has a progress bar.

**2. You cannot know the code before it runs.** A title builds most of its
GPU work at run time: pipeline state objects, root signatures, descriptor
layouts and command lists are *values* computed by its own code. There is no
static list of "the D3D12 calls in the binary" to translate; `victory-gpu`
exists precisely because they arrive as calls with arguments. AOT can
translate the *shaders* (they are data) — which we do — but not the
recording, which is computed.

**3. Self-modifying and generated code is the point, not an edge case.**
The titles this runs execute generated code in writable-executable memory,
so the machinery that notices a write and re-translates is load-bearing
rather than an optimisation. An ELF cannot be patched by the program it is
running, and `victory-hle`'s write watching (`docs/architecture.md`) exists
because that happens constantly rather than occasionally.

**4. Legal and practical, the same reason as always.** Turning a title into
a distributable ELF is redistribution of a derived work; the repository's
first rule (`AGENTS.md`, `.gitignore`) is that nothing from the game is ever
committed and everything is built from files the user supplies at run time.
A produced ELF is exactly what that rule exists to prevent.

**5. Performance: the premise is wrong.** AOT would not help, because the
costs are not where it would act.

- Shader translation is *already* ahead of time (`victory-shaders`, cached by
  content hash, `cargo xtask shaders`, now with progress). What remains is a
  cache lookup per pipeline.
- What is left per pipeline is a cache lookup, and the cost that dominates a
  frame is CPU-side title code and the HLE boundary — neither of which a
  native ELF removes, because both are per frame.
- Being a native binary does not remove the GPU API boundary: draws, barriers
  and descriptor updates still have to be recorded per frame, because the
  values are per frame.

So AOT trades a solved problem (shader compilation, done once, cached) for
three unsolved ones (runtime-computed state, generated code, distribution).

## What is taken instead

- **Shaders ahead of time, per content hash** — done.
- **A first boot that says what it is doing** — done: `Progress` from the
  walk, a terminal bar, and a small window for a desktop with no terminal
  (decision 0006's `victory-window`).
- **The host API ported, not jumped to** — `victory-vulkan` is grown until
  each `ID3D12*` call in `victory-gpu`'s `host.rs` has a one-to-one target,
  and modules move behind the same object model. That is where the wins are,
  and they are wins of *correctness* first: the D3D12 layer cannot run on
  Linux at all.
