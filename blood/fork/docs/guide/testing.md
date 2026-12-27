# Testing and Verification

## Tests and assertions

```blood
test "greets" { assert greet("blood") == "hello, blood" }
test "rt" (seed: u64) { provide { std.sys.MemFs } { assert round_trip()? == "hi" } }
```

- Tests in `*_tests.blood` allow `provide` and `?`.
- Attributes: `@tag("slow")`, `@skip("why")`, `@timeout(ms: 500)`,
  `@target(os: "macos")` (or `linux`, `windows`, `wasm`).
- `(seed: u64)` runs seeds 0 to 7. `(seed: u64, mut t: std.Tape)` draws its input from `t`
  (`t.pick(100)`): it runs only in the VM, which prints a `--replay` token for a failure and
  tries to shrink a failed `assert`.
- `assert` uses the built-in check in tests or with `std.test.Asserts` via `needs` or lexical
  `provide`; otherwise it traps. `==` can show both values. `Asserts.check` calls its layer.
- Helpers: `std.test.assert_eq(label, got, want)`, `fail_msg(label)`.
- `dbg(expr)` returns the value and, except on Wasm or in `--release`, prints it
  to stderr. Deps use `std.Log`.

## Test layers

- `std.r#test.TempDir` (linear): `new()`, `with_prefix(p)`, `new_in(base, p)`,
  `t.path()`, `t.join(rel)`, `close(move t)`, `keep(move t) -> str`.
- `provide { std.sys.MemFs }` keeps `std.sys.Fs` in memory; an owned
  `std.r#test.MemFs.new()` has `write`, `read_text`, `list`, `remove_tree`.
- Fresh state per `provide`: `std.sys.Clock.Test`, `Env.Test`, `Stdio.Capture`, steered through
  `Clock.TestControl`, `Env.TestControl`, `Stdio.CaptureControl`. Stateless: `Clock.Fixed`,
  `Stdio.{Null,BrokenPipe,Full}`, `Random.Fixed`, `Fs.Empty`.

## `blood test` flags

| Flag | Effect |
|---|---|
| `TARGET...` | Non-test file runs sibling `*_tests.blood` + 1-hop callers; `--all-reaching` widens. |
| `-k TEXT`, `--list` | Name filter; list only. |
| `--tag A,B`, `--skip-tag A` | Tests tagged A or B (repeat `--tag` for both); all but A. |
| `--seeds START:COUNT`, `--seed S` | Sweep (`--seeds COUNT` = `0:COUNT`); not with `--fuzz`/`--replay`. |
| `--fuzz N\|Ns` | VM candidate (N) or timed (Ns) search. |
| `--replay TOKEN` | Replay a `bt1_` token. |
| `--engine vm\|native` | Tape parameters and fibers need `vm`. |
| `--dev`, `--release` | -O0 (default) or -O3, with `--guard` (rejects `--fuzz`) or one of `--asan`, `--tsan`, `--ubsan`. `--ubsan` checks only C and Objective-C; Blood checks its own arithmetic and bounds. |
| `--trace TEST\|TOKEN` | One VM case (seeded TEST: `--seed S`): verdict, frames, last 256 events. |
| `--show-output`, `--slowest N`, `--last`, `--failed`, `--update` | Output; N slowest; saved report; rerun failures; `--update` may alter sources. |

No matching test exits `2`.

## `pkg/verify`

```blood
test "zigzag" {
    verify.property(seed: 494, trials: 200) { mut t =>
        let bits = t.draw<u64>()
        zigzag_decode(zigzag_encode(bits)) == bits
    }
}
```

- `verify.property(seed:, trials:) { mut t => ... }` / `verify.check` run tape properties
  (shrinking, `replay:`, `regress:`); `verify.compare` shrinks differential failures.
  `t.draw<T>()`, `pick(n)`, `uint_span(lo, hi)`, `vec(max, elem)`.
- `Model<S, A>`: `init`, `actions`, `step` (`Option<S>`), `check`. Bind once:
  `let sp = verify.spec<M, S, A>(model)`; drivers `explore`, `liveness`,
  `conform` (`Sut<S, A>`) and `linearizable`, each also as `try_*`.
  `verify.simulate`/`simulate_with` need no model.
- The model drivers assert `.Proved` (`linearizable` with `replay` also takes `.Sampled`); `property`,
  `compare` and `sp.campaign` take either. `try_*`, `simulate` and `verify.campaign` assert nothing:
  call `proof.assert_ok()` or `explored.verdict.assert_proved()`. Mutation:
  `verify.breaks(mutant, proof, .{}).assert_caught()`, `verify.assert_all_break(checks)`.
- `Proof<A>`: `.Proved`, `.Bounded`, `.Sampled`, `.Violated`, `.Unknown`
  (inconclusive). CLI `--replay` needs an exact test root taking `(seed: u64)`.

See also: `blood guide std`, `blood map --sig 'verify.*'`.
