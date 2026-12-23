# Blood trial

A test of [Blood](https://blood-lang.org) 0.0.19 (early pre-alpha) on one real kernel: texture detiling, the console's
tiled memory into linear rows (`victory_formats::texture::Layout::detile`, one thread).

- `detile/detile.blood`: the Rust walk ported as it is.
- `detile/tuned.blood`: fixed-size copies in the XOR modes too. `crates/victory-blood/src/tuned.rs` is the same kernel in Rust.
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

One small file: it says nothing about how either scales to a large project.

Not tried: threads, `extern "win64"` callbacks (Blood has one C convention per target), inline assembly, Vulkan.
