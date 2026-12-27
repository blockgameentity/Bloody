# blas.cblas

Thin native FFI bindings to LP64 CBLAS (`namespace blas.cblas`), providing `blas.cblas.Live` as a
native implementation of [`blas.Blas`](../) (`pkg/blas`).

## Native dependency setup

`pkg/blas/cblas/package.blood` bundles zero C sources and requires no C headers at compile time:

- **macOS:** links the system `Accelerate` framework (`frameworks: ["Accelerate"]`).
- **Linux:** links `-lopenblas` (`libs: ["openblas"]`, e.g. `libopenblas-dev` on Debian/Ubuntu,
  or point `LIBRARY_PATH` at a local LP64 `libopenblas.{a,so}`).
- **Windows and other targets:** not auto-linked by `package.blood` (no `windows` `Link` entry).
  On Windows, pair `LIB` for directories outside the package (or package-relative `lib_dirs` when
  vendored inside the package) with an explicit `ffi: Ffi { windows: Link { libs: ["..."] } }`
  entry in the root manifest matching your LP64 CBLAS import or static library basename without
  `.lib` (e.g. `openblas` for `openblas.lib`, or `libopenblas` if prefixed; Windows does not
  prepend `lib`), keeping the DLL on `PATH` if shared. Pure WebAssembly without a linked CBLAS
  archive is not supported; use `blas.Ref` instead.

Type-checking and linting do not invoke the linker and work without a native BLAS library
installed. Running `blood test` links and executes against the native CBLAS library:

```sh
# Type-check and lint without a native library:
blood check pkg/blas/cblas/
blood lint pkg/blas/cblas/

# Run parity tests (macOS uses system Accelerate automatically; Linux needs libopenblas):
blood test pkg/blas/cblas/cblas_tests.blood
```

If using a non-system OpenBLAS build on Linux, pass `LIBRARY_PATH=/path/to/lib` (and
`LD_LIBRARY_PATH=/path/to/lib` for a shared library).

## Using `pkg/blas/cblas` from another package

Downstream packages must opt into native FFI explicitly on their dependency edge:
`Dep { name: "blas.cblas", allow_ffi: true }`. On macOS and Linux, a non-external root package that
wires `provide { blas.cblas.Sys, blas.cblas.Live }` directly in its root `main` (matching
`pkg.entry`) or a root `test` body needs only that `allow_ffi: true` dependency edge and no
`ffi: Ffi {}` block. Avoid adding an unnecessary `ffi: Ffi {}` block in the direct-root case,
since it grants broader root FFI authority (such as the root's own FFI, `std.os.Libc`, and
eligibility for other root-only capabilities; see `docs/blood-defaults.md`) than the
`allow_ffi: true` dependency edge alone. On Windows, a root
`ffi: Ffi { windows: Link { libs: ["..."] } }` block is still needed to name the library
when linking through `package.blood` (no `symbols` list is needed when the root declares no foreign
symbols itself); because `ffi` presence is target-independent, adding it to a cross-platform
manifest grants that broader root FFI authority on all targets, not only Windows. That direct-dep
waiver does not cover plain helpers, nested closures or tasks, `test_deps`, transitive dependencies
(which may also need a root `Grant`), non-root or external packages, secondary `main`s, or
`@export`/`@c_fn` functions. Adding an `ffi` block still does not authorize a plain helper, `fn` /
non-`@inline` scoped closure, `par_map`/`par_for` worker, or `fiber_spawn` fiber to originate
`provide { blas.cblas.Sys }` (whereas `@inline` closures and `fork`/`all`/`race` or `Tasks.fork`
bodies directly inside a root entry inherit the root's `ffi` block). Declare `needs { blas.Blas }`
on helpers and provide both `blas.cblas.Sys` and `blas.cblas.Live` at the root outside the call,
scoped closure, or `fork`/`all`/`race` (`Tasks.fork`) task (`par_map`/`par_for` worker callbacks
cannot capture `blas.Blas` because `blas.Blas` is not `shareable`; use `needs { blas.cblas.Sys }`
only to forward `Sys`, since wiring `provide { blas.cblas.Live }` in a plain helper also requires
an authorized package `ffi` block, reached via `allow_ffi: true` or a root `Grant` for non-root
packages).

```blood
Package {
    name: "my_app"
    deps: [
        Dep { name: "blas" },
        Dep { name: "blas.cblas", allow_ffi: true },
    ]
}
```

```blood
provide { blas.cblas.Sys, blas.cblas.Live } {
    let a: [f64; 4] = [1.0, 2.0, 3.0, 4.0]
    let b: [f64; 4] = [5.0, 6.0, 7.0, 8.0]
    let c: [f64; 4] = [0.0; 4]
    blas.Blas.dgemm(.NoTrans, .NoTrans, 2, 2, 2, 1.0, a, 2, b, 2, 0.0, mut c, 2)?
}
```

## Trust boundaries and safety notes

- **Trusted native code (`allow_ffi: true`):** CBLAS runs as native C/Fortran code in the same
  process; Blood's capability system does not sandbox foreign libraries. `pkg/blas/cblas` declares
  `caps: []`, uses zero `std.Unsafe`, and restricts `ffi.symbols` to the exact 12 `cblas_*` entry
  points. All raw operations on `Sys` are `priv fn`.
- **LP64 ABI only (NOT ILP64):** `Sys` binds the standard 32-bit `int` CBLAS ABI (`cblas_*`
  without `$ILP64` / `64_` suffixes). Do **not** link an ILP64 (64-bit `int`) BLAS library under
  the un-suffixed symbol names. `Live` caps each individual argument (`n`, `m`, `k`, `inc*`,
  `ld*`), not computed element spans, at `2_147_483_647` (`i32.MAX`) before calling CBLAS (larger
  individual arguments fail closed with `blas.Error.DimensionOverflow`), so it requires a linked
  LP64 backend with 64-bit internal offset arithmetic.
- **Shared validation, zero-dimension, and `alpha` scaling safety:** `Live` checks `i32` bounds
  first, then reuses `blas.validate_*` from `pkg/blas` so stride, leading dimension, and
  buffer-length checks cannot drift from `blas.Ref`. Before crossing FFI:
  - When `n == 0` (Level 1), `m == 0 || n == 0` (Level 2/3), or `k == 0` (Level 3), `Live` handles
    any required `beta` scaling via `blas.scale_or_zero_*` and returns without calling CBLAS, so
    empty slice pointers are never passed across FFI.
  - When `alpha == 0.0`, `saxpy`/`daxpy` return early and `sgemv`/`dgemv`/`sgemm`/`dgemm` apply
    `beta` via `blas`'s shared `blas.scale_or_zero_*` helpers (matching `blas.Ref`, avoiding
    OpenBLAS `<= 0.3.34` `USE_SMALL_MATRIX_OPT` reading `A`/`B` and poisoning outputs with `NaN`,
    and avoiding Apple Accelerate writing `-0.0` for `alpha == 0.0, beta == -0.0`).
  - In `sscal`/`dscal`, `alpha == 1.0` returns early, and `alpha == 0.0` runs
    `x[i * incx] = alpha * x[i * incx]` directly in Blood so `0.0 * NaN` and `0.0 * ±Inf` remain
    `NaN` (matching `blas.Ref` and avoiding OpenBLAS `< 0.3.28` turning them into `0.0`).
  - In `snrm2`/`dnrm2`, `Live` delegates directly to CBLAS and falls back to `blas.Ref` only on the
    cold path where CBLAS returns `NaN`, so repeated `±Inf` elements without `NaN` return `+Inf`
    instead of `NaN` (avoiding OpenBLAS ARM/ARM64 `nrm2` `Inf / Inf` behavior while preserving
    `NaN` propagation).
- **Thread safety:** `Sys` is `shareable` under the assumption that the linked CBLAS library is a
  thread-safe build (for OpenBLAS, compiled with `USE_THREAD=1` or `USE_LOCKING=1`, as backends may
  share internal thread pools or scratch state), and Blood's borrowing rules guarantee shared
  read-only inputs and disjoint mutable outputs.
