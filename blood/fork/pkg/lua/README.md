# lua

Pure-Blood, sandboxed Lua 5.1 interpreter (*early*). Zero capabilities (`caps: []`), zero external
dependencies beyond `std`, zero FFI, and zero `unsafe`.

## Example

```blood
namespace app

pub fn main() needs { std.sys.Stdio } fails { lua.Error, std.sys.IoError } {
    // One-shot evaluation (no custom Host required; optional custom Limits as second arg)
    let sum = lua.eval("return 2 + 3 * 4")?
    assert sum == .Num(14.0)

    // Reusable compiled chunk and persistent VM with custom limits
    let chunk = lua.compile("print('hi', x); x = x + 1; return x")?
    let vm = lua.Vm.with_limits(lua.Limits { max_steps: 100_000 })?
    vm.set_global("x", .Num(10.0))?
    assert vm.run(chunk)? == .Num(11.0)
    assert vm.run(chunk)? == .Num(12.0)
    let lines = vm.take_output()
    std.sys.Stdio.write_out(lines[0])?
}
```

### Hash-key randomization

Because `pkg/lua` is `caps: []` and cannot read OS randomness, `Vm.new()`, `Vm.with_limits()`, and
`eval()` use a deterministic default SipHash-1-3 key. Callers feeding untrusted table or string
keys should construct the VM with a random key for collision resistance:

```blood
let key = std.crypto.SipKey.random()?
let vm = lua.Vm.with_hash_key(key, lua.Limits { max_steps: 100_000 })?
```

`Vm.collect()` derives each new GC epoch key from the stored root key via SipHash-1-3 without
discarding host-supplied entropy. Per-probe step charging bounds CPU in both deterministic and
randomized modes.

### Host functions

Register named globals with `Vm.register_fn` and supply a `lua.Host` layer when calling
`*_with_host`. Errors built with `Error.host` propagate into Lua `pcall` / `xpcall` and surface as
`ErrorKind.Host` when uncaught; other supplied error kinds remain catchable and are preserved when
uncaught, except `ErrorKind.Limit`, which is not catchable and aborts execution.

```blood
priv layer Host.Double: lua.Host {
    fn call(name: str, args: [lua.Value]) -> Vec<lua.Value> fails { lua.Error } {
        if name == "double" && args.len() >= 1 {
            let .Some(n) = lua.Value.as_num(args[0]) else {
                fail lua.Error.host("number expected")
            }
            return [.Num(n * 2.0)]
        }
        fail lua.Error.host("unknown function '$name'")
    }
    fn print(_line: str) {}
}

let vm = lua.Vm.new()?
vm.register_fn("double")?
let out = provide { Host.Double } {
    vm.eval_with_host("return double(21)")?
}
assert out == .Num(42.0)
```

### Converting values

Lua strings are 8-bit clean. Borrow raw bytes with `Value.as_bytes_view` or decode an owned UTF-8
`str` with `Value.to_str`. Single-result entrypoints (`eval`, `Vm.run`, `Vm.call`, and their
`*_with_host` variants) only convert the first returned value and ignore discarded trailing
results; `Vm.run_all` and `Vm.run_all_with_host` convert every result.

## Supported subset

- Lua 5.1 core syntax and semantics: lexer (long brackets, binary-safe strings, shebang), parser,
  stack bytecode VM, SipHash-1-3 keyed interned strings and tables (with per-probe step charging,
  tombstone compaction on rehash, and GC-epoch rekeying), closures and sorted mutable upvalues,
  proper tail calls, varargs and multiple returns, metamethods (except `__gc` and `__mode`),
  `pcall`, and `xpcall`.
- Standard libraries: base (`type`, `tostring`, `tonumber`, `next`, `pairs`, `ipairs`, `select`,
  `unpack`, `rawget`, `rawset`, `rawequal`, `getmetatable`, `setmetatable`, `assert`, `error`,
  `pcall`, `xpcall`, `print`, `collectgarbage`), `table`, `string` (including `format`,
  linear-time KMP plain `find`, and Lua patterns with `%f[set]` frontier patterns), `math` (with
  bit-exact `fmod`, single-rounding `ldexp`, and deterministic `Vm.set_seed`), and `bit` (Lua
  BitOp).
- Sandboxing: bounded execution steps, call depth (plus a fixed hard cap of 64 on native re-entry
  frames such as nested `pcall` or metamethods), table count, and allocation-bounded tracked memory
  via `Limits`. `compile` runs with a fresh shared lex+parse `Budget`, and execution runs with a
  reset step counter (so `eval` enforces `Limits` per phase across compilation and execution,
  including stack peak pushes, call-frame peak storage, overlapping temporary buffers,
  open-upvalue capture scans, chunk-load/cache validation, and per-probe hash work).
  `ErrorKind.Limit` unwinds Lua state and cannot be swallowed by `pcall` or `xpcall` (including
  inside an `xpcall` message handler).

## Known gaps and Lua 5.1 differences

- Coroutines (`coroutine.*`), `setfenv` / `getfenv`, userdata, weak tables (`__mode`), and
  finalizers (`__gc`) are not implemented.
- `io`, `os`, `debug`, `package`, `dofile`, `loadfile`, `load`, and `loadstring` are intentionally
  omitted to keep the package `caps: []` and sandboxed.
- Memory is charged on allocation. Temporary buffers (`table.sort`, `table.concat`,
  `string.format`, `string.gsub`, `print`, plain `string.find`, call arg/result vectors, and
  per-frame varargs) are refunded on exit, and deleted table tombstones are compacted on rehash
  when enough slots are dead to shrink and release the backing `entries` allocation. Unreachable
  arenas are reclaimed when you call `Vm.collect()` between runs on a quiescent VM;
  `collectgarbage` is a no-op returning `0` while a script is running.
- `string.format` caps each specifier at 5 flags, 6 raw width digits (counting any `0` flags in
  the specifier) or 6 raw precision digits (including leading zeros), and a maximum width or
  precision of 100,000. For finite binary64 floats it computes up to 768 exact significant decimal
  digits (covering the 767-digit worst case across all finite IEEE-754 doubles, including
  subnormals) and zero-pads beyond that. `%s` calls `tostring` (matching Lua 5.2+ convenience) and
  `string.gsub` rejects a lone trailing `%` in replacement strings.
- `table.insert` and `table.remove` validate integer position bounds strictly (rather than writing
  to arbitrary indices). `error(msg, level)` ignores `level` and does not prepend file/line
  prefixes. `assert()` raises `bad argument #1 to 'assert' (value expected)`, `assert(false, nil)`
  defaults to `assertion failed!`, and `assert(false, obj)` forwards non-string error objects
  unchanged (rather than requiring a string as in Lua 5.1). Uncaught error messages (including
  host-provided `ErrorKind.Limit` messages) are decoded to valid UTF-8 truncated to at most 4 KiB
  (or `max_mem_bytes / 3`, floored at 128 bytes) without splitting multi-byte scalars.
