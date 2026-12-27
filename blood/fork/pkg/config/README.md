# config

Pure-Blood configuration core: `.env` and TOML parsing, provenance-tracked snapshots, deterministic layered merging, and secret-safe accumulated error reporting over `std.Redacted<T>` and [`pkg/toml`](../toml/). No FFI; the in-memory parsers and snapshot merging require no capabilities, while file and environment loaders on `Loader` / `load_*` declare `std.sys.Fs` and `std.sys.Env`.

## Snapshots

`Snapshot` offers borrowed zero-copy string lookup via `Snapshot.get_str(s, key) -> Option<view str>`, generic typed decoding via `Snapshot.get<T: Value>(s, key) -> Option<T>`, and required decoding via `Snapshot.require<T: Value>(s, key) -> T`. Absent keys return `None` from `get` and fail `Missing` from `require`; invalid present values fail with a redacted `InvalidValue` issue. A custom `Value` decoder that returns an empty `Error` is normalized to a redacted `InvalidValue` issue carrying the key and origin, matching `Snapshot.decode<C>`; non-empty custom errors propagate unchanged.

## Typed decode (`@derive(config.Config)`)

Annotate a struct with `@derive(config.Config)` and decode via `Snapshot.decode<C>(s)` or `Loader.decode<C>(move loader)`. `Snapshot.decode<C>(s)` evaluates every field in declaration order (checking required fields, optional fields, and present defaulted fields) and returns a single `config.Error` accumulating all missing and invalid field issues before constructing the struct, so field default initializers are not evaluated if decoding fails. `Loader.decode<C>(move loader)` accumulates prior source read/parse errors via `Loader.finish` (stopping before decode if any occurred), and otherwise accumulates all decode issues via the same pass; neither echoes invalid raw values, and if a custom `Value` decoder fails with an empty `config.Error`, the derived code appends a redacted `InvalidValue` issue carrying the active key and its origin.

- Fields support `@config.Config(key: "broker.port", env: "PORT")` (`env` is an alternate key already loaded into the `Snapshot`, not a direct `std.sys.Env` lookup — callers load it first, e.g. via `Loader.with_env_keys` / `load_env_keys`; checked before `key`, which defaults to the field name, and a present but invalid `env` value fails rather than falling back to `key`), standard field default initializers (e.g. `host: str = "127.0.0.1"`), and `Option<T>`.
- Built-in `Value` impls cover `str`, `bool`, `u16`, `u64`, `i64`, and `std.Redacted<str>`.

## Loader

Build a layered loader by chaining consuming `with_*` methods, for example `Loader.new().with_defaults(pairs).with_dotenv_str(text, ".env").with_toml_str(text, "app.toml").with_override_pairs(overrides)`. Available layers are `with_defaults`, `with_snapshot`, `with_dotenv_file(path, optional: bool = false)`, `with_dotenv_str`, `with_toml_file(path, optional: bool = false)`, `with_toml_str`, `with_env_keys`, `with_env_prefixed`, and `with_override_pairs`. File layers default `optional` to `false` (a missing file records a `Missing` issue) and accept a positional `true` argument (for example `with_dotenv_file(path, true)`) to skip absent files; the free functions `load_dotenv_file(path, optional: bool = false)` and `load_toml_file(path, optional: bool = false)` behave the same way. Later layers win on conflicting keys; a TOML array (including `[]`) replaces earlier indexed entries (`<key>.<index>` and `<key>.<index>.*`, where `<index>` is `0` or `[1-9][0-9]*`) instead of merging by index, while single-key layers overwrite only their exact keys. `Loader.finish(move loader)` returns the merged `Snapshot` or every accumulated issue, and `Loader.decode<C>(move loader)` finishes and decodes into `C`.

## Files

- `dotenv.blood`, `toml_source.blood` — `.env` and TOML source loaders
- `loader.blood`, `snapshot.blood` — layered merge and immutable snapshots
- `origin.blood`, `error.blood` — provenance tracking and error reporting
- `derive_config.blood` — `@derive(config.Config)`, `ConfigAttrs`, `Config`, and `Value` decoders
- `internal/derive.blood` — runtime helpers used by derived code (`new_err`, `req`, `opt`, `opt_if_present`, `finish_err`, `unwrap_req`, `apply_opt`)

## Tests

```sh
blood check pkg/config/
blood test pkg/config/
```
