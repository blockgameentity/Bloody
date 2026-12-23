# Blood trial

A test of [Blood](https://blood-lang.org) 0.0.19 (early pre-alpha) on three questions: a real kernel (texture detiling,
`victory_formats::texture::Layout::detile`, one thread), calls in the title's Windows convention, and compile time at 50,000 lines.

- `kernels/detile.blood`: the Rust walk ported as it is.
- `kernels/tuned.blood`: fixed-size copies in the XOR modes too. `crates/victory-blood/src/tuned.rs` is the same kernel in Rust.
- `kernels/win64.c`, `kernels/win64.blood`: functions the title could call, and a call back into the title.
- `scale/`: generates the same program in both languages and times it.
- `crates/victory-blood`: builds the Blood library (`build.rs`), calls it through the C ABI, checks it and times it.

```sh
sh install.sh --version 0.0.19      # from the Blood repository, into ~/.blood
scripts/shell cargo nextest run -p victory-blood
scripts/shell cargo bench -p victory-blood
```

`build.rs` needs Blood, so `cargo build --workspace` on this branch does too. `blood test` needs a Clang that finds libc:
on NixOS set `BLOOD_CC` to a wrapped one.

## Measured 2026-12-23 (i7-14700K, one core, the desktop busy at load 20-25)

Output: 2,490 subresources byte-equal to Rust (every mode, mip, array slice, 3D); a slice too short is refused, not read past.

GiB/s, fastest of 400 turns, the four taking turns, Rust built for x86-64-v3 as Blood is (round 1):

| texture | Rust now | Blood, same algorithm | Rust tuned | Blood tuned |
|---|---|---|---|---|
| bc7_2048_64kb_d | 16.3 | 12.6 | 16.1 | 16.6 |
| bc1_1024_64kb_s | 25.5 | 9.1 | 28.0 | 18.4 |
| rgba8_1024_4kb_s | 13.3 | 9.2 | 13.5 | 13.2 |
| rgba8_128_64kb_d | 18.5 | 7.9 | 20.7 | 14.4 |
| bc7_2048_64kb_d_x | 12.2 | 13.0 | 21.5 | 20.0 |
| bc7_2048_64kb_s_x | 6.0 | 8.1 | 20.2 | 14.1 |
| bc7_2048_64kb_r_x | 11.9 | 12.5 | 19.8 | 19.1 |
| bc1_2048_4kb_s_x | 6.1 | 9.0 | 20.7 | 16.1 |
| rgba8_1024_64kb_r_x | 6.1 | 9.0 | 18.6 | 15.3 |
| rgba16f_512_64kb_s_x | 5.8 | 8.5 | 19.4 | 14.9 |

- `Rust now` has a fixed-size path for the plain modes only; `Blood, same algorithm` has none, so the first four rows of those
  two columns are not a language comparison. The last two columns are.
- Tuned against tuned, Rust is level to 1.5x faster. The exception is `bc7_2048_64kb_d`, where Blood leads by 1-13 % in three
  of four rounds (most against Rust built for any x86-64). Why Blood trails was not profiled (its indices stay bounds-checked).
- The tuned walk is 1.6-3.4x `Rust now` in the XOR modes, in Rust.

Compile time of the tuned kernel after a one-line edit (Blood's package also holds the untuned one and its runtime):

| | check | release build |
|---|---|---|
| Blood | 50-86 ms | 360-530 ms |
| Rust (`rustc` alone) | 28-44 ms | 70-94 ms |

## Calls in the title's convention (Linux)

Blood has one C convention per target, so on Linux it cannot declare `extern "win64"`. `kernels/win64.c` is a Clang shim for each
signature, in both directions. It works (`crates/victory-blood/tests/win64.rs`): nine mixed arguments, Blood calling the title
calling Blood, the registers the title keeps (rbx, rdi, rsi, r12-r14, xmm6-xmm15), 16 threads with 64 KiB stacks and a GS base
of their own, and `UuidFromStringA`/`W` equal to Rust on 200,000 strings. Fastest of 300 turns, the same in three rounds:

| | Rust | Blood |
|---|---|---|
| empty call | 0.73 ns | 2.37 ns |
| one call back into the title | 0.73 ns | 1.50 ns |
| `UuidFromStringA` | 38 ns | 62 ns |

**A trap makes an export return 0, and 0 is success to the title (`S_OK`).** Two ways to meet it:
- An index out of range, an overflow: `or_trap` in `win64.c` asks `blood_last_trap_code()` and answers an error instead.
- NULL for a plain `std.ffi.Ptr` parameter traps before the function's first line, so its own `is_null()` check never runs
  (0.0.19, although the docs give `is_null()` for this). `Option<std.ffi.Ptr<T>>` takes NULL.

## Compile time at 50,000 lines (480 modules, one package / one crate)

`scale/gen.py 480 DIR`; both programs print the same number. Milliseconds, machine at load 30-50, so differences under
about 30 % mean nothing. Edits change one constant in one module; three edits.

| | cold | after an edit |
|---|---|---|
| Blood check | 2,310 | 140-310 |
| Rust check | 4,060 | 650-1,000 |
| Blood dev build | 5,400 | 780-1,190 |
| Rust dev build | 10,140 | 920-990 |
| Blood release build | 8,940 | 820-1,040 |
| Rust release build, incremental | not timed | 940-1,030 |
| Rust release build, Cargo's default (this project's setting) | 10,300 | 11,260-16,820 |

The last row's edits were `+ 1 - 1`, which does not matter there: that build compiles the whole crate each time.
The program runs in 44 ms (Blood) and 69 ms (Rust), but it is mostly hash maps and small strings: Rust's default map uses a slower,
attack-resistant hash and Blood's does not. Not a language comparison.

Generated code is regular: no macros, no dependencies, few generics.

Not tried: a Windows exception crossing Blood frames, inline assembly (Blood has none), Vulkan.
