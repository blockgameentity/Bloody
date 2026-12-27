# Blood style and naming

Status: normative

Single owner for Blood style, layout, and naming. See [`language.md`](../skills/blood/references/language.md) (syntax, ownership, idioms, layers), [`traps.md`](../skills/blood/references/traps.md) (refusals/traps), [`invariants.md`](invariants.md) (architecture, owners, PR checklist), [`blood-defaults.md`](blood-defaults.md) (defaults, trust boundaries), and [`guide/ui.md`](guide/ui.md) (live UI/TUI).

> *(target)* marks a locked direction not yet shipped everywhere. Call today's API until a migration lands; check live names with `blood map`.

## 1. Core principles and surface

Domain vocabulary is open (`Handshake`, `Glyph`, `Invoice`); operation vocabulary is closed.

1. **The path is the first word.** Write `csv.parse_row`, `sql.Error`, `tls.io.Handshake.client`; never repeat the namespace.
2. **The verb predicts ownership.** A dot call hides `mut`/`move` on its receiver, so the verb says whether it borrows, copies, mutates, or consumes ([exceptions](#lifecycle-and-resources)).
3. **The signature declares failure and effects.** `fails` and `needs` carry them; never add `_exn`, `_async`, `io_`, or generic `try_`.
4. **Name only the difference.** Give the default the shortest name (`Vec.remove` keeps order, `swap_remove` is O(1); `Map`/`Set.remove` swaps in O(1), `shift_remove` keeps order). Order extra modifiers per [Modifier word order](#modifier-word-order).
5. **Full words by default.** Spell out `width`, `height`, `foreground`, `background`, `padding`, `Context`, `Options`, `Config`, `capacity()` *(target)*, `Error`. Keep only ubiquitous short forms (`id`, `len`, `fd`, `url`, `gpu`, `svg`, `--json`). Never write `Opts`, `Cfg`, `Ctx`, `*Ctrl`, `*Err`, or public `_fast`.

### Surface and design rules

- **Canonical spellings:** write no trailing `;`, `s.len()`, `.Some(x)`, and `key: value` attributes. Four legacy forms (`namespace foo;`, `.len`, `Option.Some { value: x }`, `@target(os = "...")`) still parse for now; `@budget(max_steps = ...)` is rejected as `old_syntax`.
- **Patterns and `catch`:** use leading-dot variants in `match`, `is`, and `let ... else` when the type is known; match every variant of closed enums instead of `_ =>`. Omit `{ .. }` when binding zero fields in `match`, `is`, and nested patterns (`.Check | .Load`, `.Query { cmd: .Defs }`); keep `..` on partial matches (`.Note { score, .. }`). Consuming matches still refuse dropping `linear` payloads. `catch` arms must name the error type explicitly (`Error.NotFound`), never bare or leading-dot. `is` binds tighter than `??`: write `(a ?? .None) is .Some`.
- **Callables:** `A -> B` for borrowed, non-escaping callbacks (never store capturing closures); `fn(A) -> B` for capture-free code pointers; brace closures (`{ x => ... }`, `retry() { ... }`, `{ => ... }`).
- **Derive and table-drive:** prefer `@derive(Eq, Hash, Ord, Show, bind.Pack)` (`bind.Pack` is the one binary codec) and `@deriver(f)` with `quote { .. }`. Put data in `const` tables of `[T]` or `[T; N]`, not `Vec<T>`/`buf<T>` *(target: retire static `Vec`/`buf` constants once static `const` origins land; `str` literals stay unchanged)*. Keep byte codecs in `compiler/codec/`.
- **Illegal states unrepresentable:** prefer `@derive(Copy)` enums over `bool` mode params (not `-> bool` returns); keep `Copy` `<= 64` B on structs and enums. Store graphs in flat arenas (one `Vec` per node kind, no `Vec<Self>`, one `Ordinal` ID type per arena wrapping `priv raw: u32`, e.g. `TyId`, `LocalId`); back sentinel-excluding IDs with `std.NonZeroU64` or `std.NonMaxU32` so `Option<Id>` keeps its size. Use `blood.Hash` for digests (not `[u8; 32]`/hex), refined types for ranges (`std.text.Ascii`), opaque proof types (`Planned.of`), and `priv` fields with validating constructors (`Timebase.new`).
- **Data shape and bulk work:** use `Option<T>` over sentinels (`MAX`, `0`, `""`), rows over parallel `Vec`s, enum-indexed rows over positional keys, and records with defaulted `pub` fields for independent choices. Pass context down by value and facts up in returns (no mutable restore stacks). Prefer bulk/borrowing ops (`push_bytes`, `append_move`, `std.hash.blake3_derive_key`, `blood_core.digest` for compiler caches, `@derive(Ord)` + `sort_by`, `match move x`, `m.get_view_str`). Split big functions by arm family, not line caps.
- **Effects at the edges:** keep transforms pure and I/O behind services wired by `provide` at entry or test. All 16 `std.sys` host services declare explicit `default` layers with no implicit machine-layer fallback ([`entry_needs.blood`](../compiler/query/stage/entry_needs.blood)). Use closed failure sets and fail closed naming `Feature` (never `Feature.Other`) via `blood.check.gap(at, feature)`. Tests infer failure rows; `main` propagates with `?` unless a CLI needs custom diagnostics.
- **Thread-pinning:** `@interior_mut` stays in `std`/compiler (apps use `std.sync`). Thread-pinned types (neither `Portable` nor `Shareable`) embed `priv _pin: std.Pinned` today; *(target)* bare `@thread_pinned` on `struct`/`enum` (retires `std.Pinned` post-seed-bump; `@repr(transparent)` stays single-field; privileged `@crossing(...)` stays `std`/compiler-only, plus `opaque_shared` for FFI plain-scalar fields).
- **Inlining and budgets:** see [`guide/perf.md`](guide/perf.md) (`@inline(never)` keeps `align 64` without `cold`; `@intrinsic` allows `@inline`, refuses `@cold`/`@inline(never)`/`@target_feature`). Put runtime `@budget(max_heap_allocs: 0)`/`max_buffer_copies: 0` on a private test helper so production leaves stay inlinable.
- **Docs and tests:** write `///` only for contracts the signature omits (invariant, unit, range, ownership, ordering); `//` notes stay inside items across branch write-back. Write test titles as sentences (`test "a body edit keeps the sig hash"`), one `assert` per fact, real data, defaults before test literals.

### Tuned kernels

When a hand-tuned technique obscures an op (not SIMD or `@overflow(wrap)` alone), put three `//` lines above `namespace` (after any license):

```text
// Kernel: unescape_into uses SIMD to copy runs of non-quote bytes at once.
// Reference: pkg/csv/csv_tests.blood#ref_unescape
// Test: pkg/csv/csv_tests.blood#SIMD unescape_into matches scalar reference across short fields, lone quotes, and high bytes
```

`Reference` is `path#symbol` (may live in a test file); `Test` is the exact title comparing both on the same inputs. Verify the header survives store projection, which can drop comments above `namespace`.

## 2. Packages, folders, and visibility

| Item | Rule | Example |
|---|---|---|
| Library / child package | `snake_case`; child has its own `package.blood` | `noise/`, `tls/io/` -> `tls.io` |
| Plain subfolder | No `package.blood`; keeps parent `namespace` today *(target, locked: folder = namespace, `<pkg_root>/a/b/*.blood` -> `<pkg_ns>.a.b`)* | `tls/x509/` stays `tls` today *(target: `tls.x509`)* |
| Source / test file | `snake_case` (`foo.blood` facade beside `foo/` today; *target, locked:* 1-file sub-namespace is `foo/lib.blood`, no loose `foo.blood` sub-namespace); plural `*_tests.blood` in batch `"tests"` | `basis.blood`, `basis_tests.blood` |
| Apps and tools | `kebab-case` dir and package name | `apps/blood-loc` (`blood_loc.main`) |
| Types, variants / fns, fields / consts | `UpperCamel` / `snake_case` / `SCREAMING_SNAKE_CASE` | `Handshake`, `read_exact`, `MAX_DEPTH` |

- **Package nesting and boundaries:** nest dot-chained package names when they clarify call sites (`family.member`, or deeper such as `media.codec.*`). There is no hard cap on dots; because Blood has no imports, two segments are usually the sweet spot and extra dots should earn their keep. Keep each leaf its own `package.blood` at a capability, FFI, optional-dependency, architecture-wall, or format/codec/driver-family boundary (`ui.desktop`, `sql.pg`, `tls.io`, `http.tls`, `audio.sfx`) so rebuilds and privacy stay isolated across manifests. Avoid grab-bags (`util.*`, `misc.*`, `common.*`). Only app-facing libraries belong in `pkg/`; compiler-only packages (such as `blood_core`, planned move from `pkg/core`) belong under `compiler/`.
- **Package-name caveats:** each dot-separated segment must start with an ASCII letter or `_`, never a digit, and cannot be `_` or a Windows device name ([`pkg_name_fault`](../compiler/drive_core/workspace/pkg_name.blood)). Today [`bind.blood`](../compiler/ingest/bind.blood) rejects external-package namespace overlap in both directions (`local_taken_ns_match`): a fetched `foo` blocks a local `foo.bar`, and a fetched `foo.bar` blocks a local `foo` (siblings such as `video.av1` and `video.h264` with no root `video` package do not collide). `external_head_clash_match` also rejects a non-function declaration in another package whose bare name equals a fetched package's first segment.
- **Internal splits and breadth:** fold 3+ `x_*` files into plain `x/`; never add `util/`, `misc/`, `helpers/`, `common/`, or `foo/foo.blood`. There is no target limit on files per folder; split files for mixed concepts or merge hotspots, not line or file counts. Today CI's folder-shape check still warns at 41 to 60 non-test `.blood` files and fails above 60 until that cap is removed in a standalone change.
- **Folder = namespace *(target, locked)*:** each folder under a package root maps to one namespace (`<pkg_root>/a/b/*.blood` -> `<pkg_ns>.a.b`; never file = namespace, and no `pub use` re-exports yet). Keep public types and thin `pub` facades in the folder whose name callers type (`std.Vec` in `std/`, `tls.Cert` in `pkg/tls/`), give real sub-APIs real subfolders (`std.json`, `tls.io`), and put implementation helpers in subfolders or `internal/` as bare package-private code (one canonical name and folder per definition). Put a 1-file sub-namespace in `foo/lib.blood`. Avoid adding new mixed-namespace folders or multi-namespace files today; `blood rewrite` will migrate unambiguous moves and fail loudly on ambiguous ones.
- **`internal/` packages and `<pkg>.internal`:** these are distinct. Live today, manifest and lockfile `Dep` edges into a package under `internal/` or `<dir>/internal/*` are refused outside the owning repository or `<dir>` subtree ([`pkg_internal_refusal`](../compiler/drive_core/workspace/discover.blood)). Within one package, `pub` helpers shared across sibling child namespaces or for tooling (generated code, external fuzz) live in subtree-scoped `namespace <pkg>.internal` (`cli.internal`, `http.internal`; not a `std.internal` grab-bag) inside plain `internal/`, with no stability promise *(target, locked: compiler-enforced by package/manifest identity, no new keyword, blocking outside packages)*.

### Visibility

- **Live today:** bare items still parse as public. Write `pub` on exported items and exported `pub struct` fields, and `priv` on hidden items and fields; check callers before removing `priv`, as it can change lookup. Because `priv fn Type.method` is file-local today, share cross-file internal helpers inside one `namespace` as free `priv fn`s (or `pub fn Type.method` on a `priv` type when method syntax is needed).
- **Planned *(target, locked)*:** single visibility keyword `pub` (drop `priv`, no `private[pkg]`), with `@sealed` for sealed traits and services; mark true `pub` exports first, then flip in one release. Bare top-level items, including bare `fn Type.method`, become package-private (same `package.blood`, not file-local). Bare struct fields are sealed to their `(package, namespace)` folder for construction, writes, destructuring, and `mut`, with child-to-parent home access (`p.worker` and `p.cache` both have home access to `p`'s bare fields, while neither has home access to the other's, `p` has none to a child's, and outside packages have none). Plain reads stay package-wide, and `pub` fields on bare structs stay accessible within the package. `pub` in `<pkg>.internal` is scoped to the owning package subtree, and `std.rt` stays sealed by realm and exact [`privacy_at_home`](../compiler/resolve/privacy.blood).
- **Lookup and sealing** (details in [`language.md`](../skills/blood/references/language.md#visibility)): one owner per qualified name per package; `pub` names are globally unique. Siblings in `namespace p` call `priv fn helper` as `helper()`; qualified `p.helper()` prefers a cross-package `pub` export (else declaring-file only). `priv fn Box.secret` is file-local. `priv` field construction/writes/destructuring/`mut` stay in `p` or `p.Code` (not `p.Other`); plain reads stay in-package (vouched `std` and compiler share reads; built-in collections, structured concurrency, and linear sync cleanup require vouched `std`). `arena[id]` follows `id.raw` (use `Arena.at_view`/`set_at` for opaque `Ordinal` IDs). Dotted test titles stay in the file's lexical namespace ([`declared_binding`](../compiler/syntax/surface.blood)) and keep home access. A non-generated trait's own primary `@deriver` (every hop non-generated and in the trait's exact `(pkg, ns, realm)` home) may emit that trait's `priv fn` ops for outside types (companion, sibling-trait, and third-party derivers may not); those ops stay non-callable outside the trait's home.

### No file-scope prefixes

Never invent 2 to 4 letter prefixes (`osw_`, `osh_`, `ohx_`) to simulate file scope. Put operations on their type as methods (`EventHub.publish(hub, ev)`) and keep free functions short (`core.version()`). Today `namespace app.worker` cannot call `app`'s free `priv fn` and has no home access to `app`'s `priv` fields (plain reads still work) until package-private bare items and child-to-parent field access land, so keep internal splits in the parent `namespace` and use clearly named free `priv fn`s across sibling files (not 2 to 4 letter prefixes or dummy owner types) while `priv fn Type.method` remains file-local.

## 3. Types, errors, companions, and derives

Drop redundant prefixes, not exact nouns: `noise.Basis`, `tls.Error`, `csv.parse_row`, `tls.io.Handshake.client` (not `hs_client`), `image.Image` (not `image.Value`), `html.Html` + `raw_trusted` (not `SafeHtml`).

- **Errors:** `Error` for the main package contract (`sql.Error`), `Owner.Error` for one type, `FooError` for a secondary operation with no owner (`toml.EditError`); never `*Err` (`.Err` is only for `Result`). Variants name the condition (`.Closed`, `.Timeout`, `.InvalidHeader`, never `.ClosedError`). Use a flat `enum Error` when variants share no metadata; else `struct Error` starting with `kind: Error.Kind` plus applicable fields in order (`at`, `line`, `column`, `message`), unifying `ErrorKind` and codec `Fault` *(target)*. Raise `fails { Error }`; use `Result<T, E>` for stored outcomes or returning an unconsumed `move item: T` (`try_send`).

### Companion names

Name a declaration belonging to one type `Owner.Companion` (one dot per level), never concatenated (`OwnerError`, `ParticleSoAView`). Segment case shows structure: `http.Client.Request` is under `Client` in package `http`; `http.client.Request` is a child namespace or package.

- Applies to `struct`, `enum`, `layer`, companion `service` (`std.sys.Signals.TestControl`), and `trait` owners (live: `fn Trait.helper<I: Trait>`; *(target)* `{Trait}.Attrs`). E.g. `Tree.Iter<T>`, `Error.Kind`, `Query.Builder`.
- Refinements may carry constructor or helper fns (such as `std.NonMaxU32.new`), never companion types; functions never own companions; layers never own companion types (test/capture layers may carry helper fns like `std.sys.Signals.Test.inject`). Never invent a dummy owner type to group unrelated names.
- Package contracts (`sql.Error`, `csv.Options`, `http.Config`) and typed IDs (`TyId`, `ArgId`, `DefId`, `NodeId`) stay bare. Never reuse an owner's enum variant name (`Owner.Variant`), which shadows qualified lookup.
- **Generated companions:** `@deriver` outputs of kind `fn`, `struct`, `enum`, `layer`, and `impl` may use `{T}.Companion` (`const` stays single-segment; `service` is a valid target with `{op}`, not an output kind). Live: `sql.Table` -> `User.Cols`, `sql.Params` -> `PairParams.Slots`, `http.Api` -> `ApiTodos.Http.{Routes,Route,Url,App}` (derive target stays owner), `std.SoA` -> `Particle.SoA` (plus `.View`, `.Ref`, `.Iter`).

### Service layer names

Use dotted `Service.Impl` (both `UpperCamel`): `std.sys.Clock.Fixed`, `std.sys.Stdio.Null`, `std.sys.Dns.Memory`, `http.Client.Live`; wrappers use `S.Wrap`. Standard suffixes: `.Live` (real resources), `.Memory` (in-memory), `.None` (no-op default), `.Denied` (actively refuses, e.g. `std.sys.Caps.Denied`), `.TestControl` (test hook), `.Fixed`, `.Test`, `.Sim`, `.Null`, `.Empty`, `.Stub`, `.Retry`. Composite layers (`layer Name = { ... }`, like `std.sys.Host`) group layers; provide a single-service layer bare.

### Derive and attribute naming

`@derive` is the sole AST extension point (no inline macros; *(target, gated on spike)* lazy arguments use a `fn`-only, at-most-once `@lazy` param attribute, not `*_with` twins). Locked *(target)* for `@derive` and `service` DSLs (migrate without shims):

- **Tag casing:** `UpperCamel` for the derived trait (`@std.Json`, `@sql.Table`, `@cli.Command`, `@http.Api`, `@mcp.Api`) and format-only derives with no separate part (`@std.Name`, `@http.Query`). Lowercase `snake_case` for verb, member, and param tags (`@http.get`, `@http.header`, `@mcp.tool`, `@sql.column`, `@cli.arg`, `@config.key`).
- **Shared keys:** `name:` (first positional when unambiguous: `@sql.Table("users")`), `case:`/`field_case:` (`.CamelCase`, replacing `rename_all*`), `description:` (defaults to `///`, replacing `help`/`about`/`summary`), `alias:`, `skip`, bare bools, bare `@std.Default` on enum variants; keep `short:`/`long:` and `env:`.
- **Schemas and stacking:** schema structs are `{Trait}.Attrs` (replacing `<Trait>Attrs`/`std.json.Attrs`). Nest protocol derives under `{T}.{Protocol}.*` with emitted `struct {T}.{Protocol} {}` preserving `priv` (`Todos.Http.{App,Client,Routes,Route,Url,handle,contract}`, `Todos.Mcp.*`).

## 4. Operation vocabulary

### Ownership and conversion

| Form | Promise | Example |
|---|---|---|
| `as_*` / `as_*_mut` | Borrow -> view (O(1), no alloc, infallible) / `mut` view | `body.as_bytes()`, `buf.as_slice_mut()` *(target)* |
| `to_*` | Borrow -> owned value; may copy/allocate | `buf.to_str()?` |
| `into_*` | Move -> owned value; reuses storage | `buf.into_str()?` |
| `from_*` | Construct from typed inputs; may validate (`from_raw` pairs with `.raw()`, or `into_raw` by `move`; never `to_raw`) | `Packet.from_parts(h, body)` |
| `of_*` | Forbidden *(target)*; use `from_*` | `Color.from_rgb(r, g, b)` |
| `parse` / `format` | Text grammar <-> value | `csv.parse_row`, `date.format` |
| `decode` / `encode` | Encoded bytes <-> value (`pack`/`unpack` reserved for `bind.Pack`) | `image.decode`, `image.png.encode` |
| `clone` / `cloned` / `to_owned` | Exact-type copy / own inner view of `Option<view T>` or iter *(target)* / own a view | `xs.clone()`, `m.get(k).cloned()`, `part.to_owned()` |

Expose `as_*` alone when borrowing is free (chain `.to_owned()`); `to_*` only to copy, validate, or unescape (`Bytes`/`Vec<u8>.into_str()?` drops reserved storage on `""`). `to_*`/`into_*`/`from_*` may declare `fails` (no `try_from_*`); return `Result` to keep input on a failed consuming conversion. `_view`/`_cloned`/`_owned` are forbidden *(target)*; today `*_view` returns a borrowed view/`[T]` checked with `@budget(max_heap_allocs: 0)` in a test helper.

### Mutation, transformation, and removal

Imperatives mutate in place; participles return transformed values; `with_*` returns a configured `Self`. Never silently clone (today `let r = xs.clone()`, then `r.sort()`; *(target)* `xs.clone().sorted()`).

| In place (`mut self`) | Returns a value |
|---|---|
| `sort()`, `reverse()` | `sorted()` *(target)*, `reversed()` *(target)* |
| `trim()` *(target)*, `dedup()` | `trimmed()` *(target)*, `deduped()` *(target)* |
| `push(x)` / `append_move(move xs)` | `with_item(x)` on builder *(target)* / `concat(a, b)` |
| `set_timeout(t)` | `with_timeout(t)` |

- **Fluent `with_*` and getters:** `with_*` borrows on `Copy` types and takes `move` on owning types (`std.perf.BenchSample.with_hw(move s, hw)`). Prefer `..base` for one-field edits, plain records when simpler, and `mut` updates in loops (not `x = x.with_*`). Scoped calls (`kv.KvDb.with_tx`) and constructors (`Vec.with_capacity`) are not config steps. Getters are bare nouns (`timeout()`, not `get_timeout()`).
- **Removal and reset:** `take` (empties slot), `pop` (end element), `remove(k)` (keyed/indexed), `drain` (yields, keeps capacity), `clear` (drops contents, keeps capacity/config), `reset` (initial operational state), `wipe` (zeroes and consumes secret). Use `insert` for keyed/positional insertion; reserve `add` for arithmetic. Never silently discard linear elements.

### Lifecycle and resources

Every linear handle has a named acquisition and a consuming terminal op that discharges ownership even on failure (or returns the live handle).

| Kind | Acquire | Use / advance | Complete / release |
|---|---|---|---|
| Pure value | `new`, `empty`, `default`, `from_*` | methods | drop after last use |
| Builder / hasher / codec | `builder`, `new` | `set_*`, `with_*` / `feed`, `step` (`std.crypto`: `update`) | `finish` (`md.Out.finish`) |
| File, store / client conn | `open` / `connect` | `read`, `write`, `flush` / `send`, `recv` | `close`, `abort` / `close` |
| Server / component | `bind`, `listen` / `start` | `accept` / ops | `shutdown` / `stop`, `shutdown` |
| Lease, lock / secret | `acquire` / `generate`, `from_*` | borrowed / restricted | `release` / `wipe` |
| Transaction / cache | `begin` / `new` | `query`, `exec` / `get`, `insert`, `evict` | `commit`, `rollback` / `clear` |
| Iterator / cursor | `iter`, `iter_mut`, `into_iter` | `next(mut self) -> Option<T>` | drop after last use |
| `std.sync.Channel` | `new`, `unbounded` | `send`, `recv`, `try_send`, `try_recv`, `close` (borrow) | `release`, `close_drain`, `into_vec` (`move`) |
| `std.tasks.CancelSource` | `new`, `share` | `cancel` (idempotent borrow), `token` | `close(move s)` (no cancel) |
| `std.tasks.Task` | `fork { .. }` | `id`, `is_finished` | `join`, `join_ok`, `cancel` (`move`) |
| `std.sys.IoChild` | `std.sys.spawn_io` | `read_*`, `write_*`, `try_wait`, `wait_within` | `wait`, `close`, `close_exit`, `abort`, `detach` (`move`) |

- **Promises and live exceptions:** `new` does no hidden I/O; `empty` when distinct from `new`; `default` uses documented policy defaults; bare `of` builds a singleton set/flags (`std.Flags8.of`, `std.sys.Interest.of`, `std.sys.ReadySet.of`; use `from_bits`, not `from_bits_checked`). `flush` stays usable; `finish(move self) -> Out` consumes and returns the product; `close` gracefully ends an I/O handle (may fail, usually consumes); `shutdown` stops intake, drains, closes; `abort` abandons immediately; `cancel` requests interruption without waiting (`Task.cancel` needs a discardable result; scope exit waits); `release` tears down on the last handle (on `Channel`, use `close_drain`/`into_vec` for linear payloads). Non-consuming live exceptions: `csv.StreamReader.finish(mut r)` (marks EOF), `std.sync.Channel.close(ch)` (allows draining), `pool.Pool.close(mut p)` (returns idle/retired items while leases finish). Readers end with `expect_end(r)`; AEAD uses `seal`/`open`.

### Lookup, absence, and predicates

Routine absence is data; a broken requirement is failure; a broken invariant is a bug.

| Form | Result | Contract |
|---|---|---|
| `xs[i]` / `xs.at(i)` | View / `fails { OutOfBounds }` *(target)* | Unchecked (traps) / checked index |
| `m.get(k)` / `m.get_mut(k)` | `Option<view V>` *(target)* / optional `mut` view *(target)* | Key or ID lookup |
| `xs.find(p)` / `data.find_byte(b)` | `Option` *(target for `find_byte`)* | Search by predicate / byte |
| `slot.take()` / `m.remove(k)` | `Option<T>` / `Option<V>` | Extract owned value |
| `m.require(k)` / `opt.expect(msg)` | View `fails { NotFound }` *(target)* / value or trap *(target)* | Required lookup / invariant |
| `dns.lookup(name)` | Optional, may fail *(target)* | External resolution |

- **Live vs. *(target)*:** today `v[i]`/`a.at(id)` traps `bounds_check`, `m.get`/`v.get` fail `NotFound` and clone on hit, `get_view` returns `Option<view T>`, `get_cloned`/`Map.lookup` clone, `Arena.get` returns `Option<T>`. *(target)* Remove `Map.lookup`, make `get` (`Option<view T>` + `Option.cloned()`), `find`, and `pop` (`Option<T>`; today `Vec.pop` fails `NotFound`) return `Option`, add `require`, drop `_view`/`_cloned`/`_opt`. Search today: `Vec.find` returns `.None`, `std.text.find`/`Map.find` fail `NotFound`, `std.bytes.find`/`find_byte(from, to, x)` return end offset, `find_byte_opt(x)` returns `Option<u64>`, and `mask64` ([`std/bytes/ops.blood`](../std/bytes/ops.blood)) returns a bit mask (0 on miss).
- **Absence, `try_*`, `_strict`:** `_opt` is forbidden *(target)*; conditional setters skipping `.None` use `*_if_some`. No op-specific `_or`/`_or_else` (use `Option.unwrap_or`/`unwrap_or_else`, or `??` for `fails`). Reserve `try_*` in new APIs strictly for immediate attempts that never block, wait, or grow/allocate (`Mutex.try_with`, `Vec.try_push`; today unbounded `Channel.try_send`/`try_recv` may grow and `Vec.try_pop` returns `Option`); failed `try_send` preserves its payload; never `try_parse`. Use `_strict` for the fallible twin of a fail-closed default (never `try_*` or `_checked`; omit if no twin exists).
- **No new `.None` enum variants:** avoid `.None` on new `pub` or `priv` enums (collides with `Option.None` in leading-dot syntax); use `Option<T>` or a domain name (`Absent`, `Clamp`, `Hidden`). Service-layer `.None` is separate.
- **Predicates and sizes:** `contains(x)`, `has_*()`, `is_*()`, `is_empty()`, `len()` (O(1) elements), `count()` (computed/filtered), `size()` (bytes), `capacity()` (reserved slots; *(target)*, renames `cap()`).

### Modifier word order

`[try_] verb [_selector] [_object] [_representation] [_encoding] [_position] [_strategy] [_safety] [_mode]`

Omit unused slots (`into_` consumes receiver; `_into` writes caller sink). Slots: `try_` | `read`/`find`/`get`/`as`/`sort` | `first`/`last`/`next`/`all` | `header`/`byte`/`line` | `u32`/`str`/`bytes` | `le`/`be`/`utf8`/`hex` | `at`/`from`/`until`/`in` | `by`/`by_key`/`with` | `unchecked`/`raw` | `mut`/`into`. E.g. `read_u32_le_into`, `as_bytes_mut`, `get_header_unchecked_mut`, `try_read_u32_be_into`.

## 5. Nouns and suffixes

Choose by responsibility; prefix `Owner.` when owned by one type. Put ambient capabilities in `needs`, not `Context`. Write `service Fs`, not `FsService`.

| Noun | Meaning | Noun | Meaning |
|---|---|---|---|
| `Error` / `Fault` | Recoverable failure / broken invariant | `Reader` / `Writer` | Sequential input / output |
| `Issue` / `Warning` | Collected finding / nonfatal (`.Warning`) | `Decoder` / `Encoder` | Stateful bytes <-> values |
| `Options` | `@derive(Copy)` per-call defaulted choices | `Parser` / `Builder` | Stateful text / staged -> `finish()` |
| `Config` | Long-lived or stateful setup (`http.Config`) | `Cursor` / `Iter` / `Stream` | Position / local pull / effectful |
| `Spec` / `Params` | What to create / required input group | `Span` / `Range` / `Slice` | Coords / `lo..hi` / borrowed elems |
| `Context` / `State` | Request-scoped data / evolving data | `Id` / `Key` | Opaque (no math) / lookup token |
| `Handle` | Opaque resource token, usually linear | `Index` / `Offset` | 0-based elem / byte displacement |
| `Service` / `Layer` | Contract (`Clock`) / wiring (`Clock.Fixed`) | `Count` / `Kind` | Quantity / payload-free tag |

In new APIs, put defaults on `Options`/`Config` fields (no `pub const DEFAULT_*`); expose `pub const MAX_*` only for caller-visible hard rejection ceilings.

## 6. API, DSL, and CLI conventions

- **Sinks and cursors:** `*_into`, `pack`, `drain` put `mut out` **last**; in-place appenders/mutators (`push_*`, `write_*`, `put_*`, `pad_*`, `*_in_place`) put `mut out` **first**; fixed-slice writers advance `mut at: u64` in place.
- **Ranges and capacities:** half-open `(from, to)` (`std.Range { cur, end }`), compact `std.bytes.Span { off, len }` or `(at, len)`, inclusive `(lo, hi)`, `with_capacity`/`reserve`/`capacity()` *(target)*. Use ordinary `Vec` methods for linear values (the six `Vec.*_linear` wrappers are slated for removal).
- **`Duration` and units:** `std.time.Duration` is a full-range 8 B signed-ns `Copy` struct (16 B `Option<Duration>`, no `i64.MIN` sentinel). Use `Option<std.time.Duration>`, never `0` for disabled/infinite (literal `0` count caps like `.Some(0)` are fine). *(target)* Move to `@prelude` (`priv ns: i64`, no `std.Default`), trapping `nanos`..`hours` (`i64`), `checked_*`/`from_nanos_u64`/`from_seconds_f64` failing `std.Overflow`, `to_*` getters (`to_nanos`, `to_millis_ceil`, `to_seconds_f64`, `subsec_nanos`), affine `Instant`, `std.ByteSize`, and 12 homogeneous `Self` traits in `std.ops`.
- **Safety, C pointers, runtime checks:** no `Safe*` prefixes; `raw_trusted` is the escape hatch. `BLOOD_RT_{SCRUB,NOCACHE,GUARD,LOCKDEP}` stay env-selectable in `--release`. *(target)* Non-null `std.ffi.{Ptr,MutPtr,CFn}` (drop `.null()`/`.is_null()`; null-niched `Option<...>`, including `@repr(C)`).

### Build DSLs from ordinary functions

Put the builder first (receiver on a method, first arg on a helper), data/options next, content callback last. Only primitives and public `@inline` `body` forwarders keep manual `open_*`/`begin_*`/`end(move g)`; pair `open_*` with `defer v.end(move g)` (or `end_rich`/`end_memo`), and call `body(mut v)` directly, never in a nested closure (avoids `LoopMoveCapture`/`BlockExpand`). Live `pkg/ui` and `pkg/tui` usage lives in [`guide/ui.md`](guide/ui.md).

**Planned UI/TUI and native-core *(target)*:** share vocabulary, not engines: unkeyed `row`/`col`/`stack`/`grid` with flattened defaulted `Box` args (`width: .Hug, height: .Hug, align: .Stretch`), mandatory `key` on `scroll`/`list`, `*_keyed` plus `v.keyed`/`v.indexed` (no `Box.key`), `v.memo`, full field names (`width`, `height`, `padding`, `background`, `border`, `clip`, `Option<f32>` `max_width`/`max_height`, no `Style.with_*`/`Box.with_*`), split `Style`/`Text`/`Motion`/`Overlay`, headless `Appearance { Dark, Light }`, unified `draw(s, mut v)` and `on(mut s, move msg, mut cmds)`, and container modifiers targeting the enclosing open container. Native UI core, mobile, and `pkg/objc` follow the same rules: symmetric platform surfaces, `std.Flags*` over raw bitmasks, owner methods, no `Objc*` stutter, no trailing mode `bool`s.

### CLI apps and paths

Under `apps/*`, match folder, package, and binary names with `main` in `main.blood`; derive `cli.Command`, call `cli.report(move u)` for `cli.Usage`, and keep `--json` as the sole alias for `--format=json`. For `EPIPE`, call `std.sys.Process.ignore_sigpipe()` + `std.sys.Stdio.write_out_or_broken_pipe`; for a SIGPIPE exit, use `std.sys.ignore_sigpipe_scoped()` with `guard.reraise()` (broken pipe) or `guard.restore()`. Closed pipes are normal; report other I/O errors.

Keep raw argument bytes for path-taking commands (see [`apps/btoml/main.blood`](../apps/btoml/main.blood), [`apps/bdu/main.blood`](../apps/bdu/main.blood)):

1. Read `std.os.args_bytes()` in `main` and pass a slice to `exec_raw(raw: [std.bytes.Bytes])` for tests.
2. Parse derived commands (`@derive(cli.Command)`) with `cli.parse_bytes<T>(std.os.args_bytes())` or `cli.parse_versioned_bytes`, using `std.path.OsPath` options and `cli.RawOperand` positionals; on a hand-built `cli.Spec` call `cli.matches_bytes` with `cli.ArgOptions { raw_bytes: true }` or `cli.ArgOptions { raw_pair_value: true }`. Keep paths as `std.path.OsPath` through `std.sys.Fs` `_os` operations; text conversion can merge distinct filenames.
3. Test a non-UTF-8 name beside one containing U+FFFD.

## 7. Linting and enforcement

`RULE_META` ([`compiler/lint/types.blood`](../compiler/lint/types.blood)) owns all rule codes, tiers, and severities (never copy rule tables into Markdown); [`ask.blood`](../compiler/lint/ask.blood) caches per-def checks. Warnings gate; advice guides review. No formatting or size lints (`compiler/print/` owns formatting).

- **Config:** naming rules in [`compiler/lint/std_naming.blood`](../compiler/lint/std_naming.blood) skip `blood`/`blood.*` and today check public items in non-test `std/` and `pkg/`. Manifest-root `blood-lint.json` takes `{"lexicon": true}` (opts all non-test paths in; `multi_letter_generic` stays non-test `std/` with a `std.` prefix), `{"cache_keys": true}` (compiler cache keys), `{"affine": ["<decl>"]}` (qualified declarations skipped by `unmarked_copy`), and `{"allow": ["<rule>"]}`.
- **Autofix:** `blood lint --fix` edits only named targets (`FILE|DIR|PKG`, or whole tree when bare), validated in memory without touching unrelated dirty files. Rewrites stay explicit (`blood lint --fix`; `blood rewrite (--to VERSION | --pass NAME | RULES.blood)` on Linux/macOS), never silent on edit.
- **Governance *(target, locked)*:** default rules cover real bugs and obvious waste only; `lexicon` stays a 1-line opt-in (on here and in companion repos); shareable declarative rule packs come from pinned `package.blood` packages (no raw URLs or procedural plugins). The four shrinking `.tsv` ratchets (`dual-accept`, `folder-shape`, `std-silent-clone`, `symbol`) retire after shadow-testing a Git merge-tip diff on `(rule, definition, occurrence)` (`tools/docs-budget.tsv` stays), then hardcoded path gates and `Advice` retire.
