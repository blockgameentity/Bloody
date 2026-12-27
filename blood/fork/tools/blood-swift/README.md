# blood-swift

`blood_swift` turns a Blood package's real C ABI into a Swift 6 package: the compiler-emitted C
header, a `module.modulemap`, an idiomatic Swift wrapper, a SwiftPM manifest, and an XCFramework
built by Apple's own `xcodebuild`. Nothing in the generated API is hand-written per module: the
schema names the surface, the compiler's header proves the ABI, and the generator emits both.

This directory is an **opt-in workspace**, not a root-workspace member. The compiler resolves
`std` and `pkg/abi` from workspace members, so build the tool from a disposable checkout layout
that keeps `std` and `pkg/abi` beside it:

```sh
ROOT=/path/to/fresh/blood-checkout
WORK=$ROOT/target/apple-bindings/work/checkout
mkdir -p "$WORK/pkg" "$WORK/tools"
cp -R "$ROOT/std" "$WORK/std"
cp -R "$ROOT/pkg/abi" "$WORK/pkg/abi"
cp -R "$ROOT/tools/blood-swift" "$WORK/tools/blood-swift"
printf 'Workspace { members: ["std", "pkg/abi", "tools/blood-swift"] }\n' > "$WORK/workspace.blood"

BLOOD=/path/to/blood
$BLOOD --db $ROOT/target/db-apple load "$WORK"
$BLOOD --db $ROOT/target/db-apple build blood_swift.main --dev -o $ROOT/target/tool/blood_swift
```

A sealed std store (`blood build --std-store DIR`) can be passed later with
`BLOOD_STD_STORE` when one is already built; it is not required for this layout.

## What it owns

```
schema.binding       you write: the Swift surface and wire roles (one fact per line)
c_api.blood          you write: @export shims implementing the documented wire convention
compiler header      compiler writes: blood build … --cdylib|--staticlib --emit-header
blood_swift          checks every schema fact against that header, then emits:
  Sources/C<Module>/<Module>.h        the compiler header, byte for byte
  Sources/C<Module>/module.modulemap  module C<Module>
  Sources/<Module>/<Module>.swift     the Swift 6 wrapper
  Package.swift                       SwiftPM 6, binary target or development dylib
  Tests/<Module>Tests/                your checked-in Swift tests, copied in
  Artifacts/C<Module>.xcframework     after `package`
```

A schema supports stateful modules with strings, bytes, records, an enum, a tagged union, an
optional return, errors, and a shared handle. One generator serves different definitions, so a
second stateless module can share the same workflow.

## Commands

```sh
blood_swift validate --schema FILE.binding --header HEADER.h
blood_swift generate --schema FILE.binding --header HEADER.h --out DIR \
  --dylib /abs/libX.dylib [--tests DIR] [--platforms LIST]   # development: links the dylib in place
blood_swift generate … --release [--platforms LIST]          # release: Package.swift references Artifacts/CX.xcframework
blood_swift package --module X --out DIR --headers DIR/Sources/CX \
  --slice platform=/abs/libX-platform.a [--slice ...] \
  [--platforms LIST] [--allow-partial]
blood_swift derive --checkout DIR --package DIR --module X --out DIR \
  [--blood PATH] [--tests DIR] [--platforms LIST]
blood_swift targets [--platforms LIST]
```

`--platforms` is a comma-separated family list: `macos,ios,maccatalyst,tvos,watchos,visionos`,
`all`, or `default`. Absent means the validated default `macos,ios` (three slices). A family
selects its device and simulator slice where one exists; `maccatalyst` selects only the Catalyst
slice. Order does not matter: the table's order is used for `xcodebuild` and for `Package.swift`.
The parser refuses an unknown or duplicate family, an empty name, a missing value, and mixing
`all` or `default` with names. `targets` prints the table (all ten rows unless filtered) so the
exact labels, triples, LC platforms, floors, SDKs and XCFramework members are never guessed.

`package` requires every slice in the selection unless `--allow-partial` is passed, and refuses a
slice whose family is not selected rather than packaging it silently. For every slice it checks
that the file is exactly arm64 and carries the destination's exact Mach-O platform and minimum OS.
It also requires a module map with exactly one `header "<Module>.h"` line, refuses a stale
`BloodCDylib.h`, stages the new XCFramework, and only replaces the old product after `xcodebuild`
writes exactly the requested members, each carrying the validated header and module map under
`Headers/C<Module>/` and one `Info.plist` entry. A rejected slice leaves the previous XCFramework
byte-for-byte intact.

## Apple destination matrix

One table (`src/apple.blood`) is the only place these facts live; the deriver, packager,
Package.swift emitter and `targets` all read it. Only 64-bit arm64 user-space app families are
listed; no arm64_32, arm64e, kernel or DriverKit target is accepted.

| label | compiler triple (unversioned spelling) | short target | LC platform | floor | SDK | XCFramework member |
|---|---|---|---|---|---|---|
| `macos-arm64` | `arm64-apple-macos15.0` (`arm64-apple-macos`) | `macos-arm64` | 1 | 15.0 | `macosx` | `macos-arm64` |
| `ios-arm64` | `arm64-apple-ios17.4` (`arm64-apple-ios`) | `ios-arm64` | 2 | 17.4 | `iphoneos` | `ios-arm64` |
| `ios-arm64-simulator` | `arm64-apple-ios17.4-simulator` | `ios-sim-arm64` | 7 | 17.4 | `iphonesimulator` | `ios-arm64-simulator` |
| `maccatalyst-arm64` | `arm64-apple-ios17.4-macabi` | `maccatalyst-arm64` | 6 | 17.4 | `macosx` + iOSSupport | `ios-arm64-maccatalyst` |
| `tvos-arm64` | `arm64-apple-tvos17.4` (`arm64-apple-tvos`) | `tvos-arm64` | 3 | 17.4 | `appletvos` | `tvos-arm64` |
| `tvos-arm64-simulator` | `arm64-apple-tvos17.4-simulator` | `tvos-sim-arm64` | 8 | 17.4 | `appletvsimulator` | `tvos-arm64-simulator` |
| `watchos-arm64` | `arm64-apple-watchos26.0` (`arm64-apple-watchos`) | `watchos-arm64` | 4 | 26.0 | `watchos` | `watchos-arm64` |
| `watchos-arm64-simulator` | `arm64-apple-watchos10.4-simulator` | `watchos-sim-arm64` | 9 | 10.4 | `watchsimulator` | `watchos-arm64-simulator` |
| `visionos-arm64` | `arm64-apple-xros1.1` (`arm64-apple-xros`) | `visionos-arm64` | 11 | 1.1 | `xros` | `xros-arm64` |
| `visionos-arm64-simulator` | `arm64-apple-xros1.1-simulator` | `visionos-sim-arm64` | 12 | 1.1 | `xrsimulator` | `xros-arm64-simulator` |

The versioned triples are what `derive` passes to `blood build --target`; the compiler's triple
parser accepts the unversioned OS spelling too. The short names are the compiler's CLI aliases,
not `--slice` labels. The watchOS arm64 device target is `arm64-apple-watchos26.0`: this Xcode's
watchOS SDK stamps arm64 device builds at `minos 26.0`, so that is the only floor the table
advertises or accepts. The watchOS simulator slice keeps its distinct `minos 10.4` floor.
`Package.swift` has no device/simulator split, so it declares `.watchOS("26.0")` whenever the
watchOS family is selected; the two members are validated against their own floors.

Mac Catalyst is an iOS-family destination of its own with no `--simulator` variant: `--platforms
ios,maccatalyst` produces the iOS device, iOS simulator and `ios-arm64-maccatalyst` members, the
full iOS + Catalyst framework. SwiftPM declares `.macCatalyst("17.4")` for the Catalyst family, and
the member carries Mach-O platform 6.

`derive` checks every selected SDK with `xcrun --sdk <sdk> --show-sdk-path` before staging. If a
selected SDK is not installed, nothing is written and the diagnostic names the family, the SDK and
`--platforms`, for example:

```
blood_swift: line 0: the `appletvos` SDK is not available to xcrun: xcrun: error: missing DEVELOPER_DIR path: /nonexistent; install it in Xcode or drop its family from --platforms
```

## Derived mode: `@derive(abi.Swift)`

Write the public Blood surface once, with no `@repr`, no `.binding` file, and no `@export` shim:

```blood
@derive(Copy, Eq, abi.Swift)
pub struct Point { x: f64, y: f64 }

@derive(abi.Swift)
pub fn distance(a: Point, b: Point) -> f64 {
    let dx: f64 = a.x - b.x
    let dy: f64 = a.y - b.y
    (dx * dx + dy * dy).sqrt()
}
```

```sh
blood_swift derive --checkout /path/to/blood \
  --package /path/to/my_package \
  --module MyModule --out /path/to/blood/target/bloodswift/my_package \
  --blood /path/to/blood-dev
```

Name the package and module, never the symbols. `derive` asks the compiler for the package's
`Swift_for_*` methods, so every derived struct, fieldless enum and function in the package is
discovered from the typed facts; no `--type`, `--fn`, or namespace list is needed. A package must
use one namespace per binding module and at least one `@derive(abi.Swift)` function (types-only
packages are refused because `derive` builds a `--staticlib` XCFramework); root-level and custom
`src:` layouts and the root namespace are supported. `--package-name` (default: the
package directory's leaf) may be given when the manifest name differs; `--std` and `--abi` default
under `--checkout`; `--blood` defaults to `blood` on `PATH`. Repeated runs produce byte-identical
schema, shim, header, and Swift source.

The staged workspace holds `std`, `pkg/abi`, and the selected package, so a derived package may
depend on `abi` (and `std`); other workspace dependencies are not staged yet. The deriver emits
one line-oriented schema from the typed fact, so no source is parsed for declarations. Structs
are `record Name flat`, fieldless enums `enum Name u32 wire`, and functions carry their exact C
symbol and `via` Blood path. `derive` stages into a unique scratch directory under `--out` and
uses a fresh store under that directory. It writes the compiler header per selected destination,
refuses if any two slice headers differ, builds one arm64 static slice per destination, validates
the schema against that header before generating the Swift package, then reuses `generate` and
`package`. The user never writes a driver, a schema, a manifest, or a shim. The default remains the
validated three slices; `--platforms LIST` selects another subset or all ten.

Safety is part of the contract:

- The scratch directory is created exclusively, used only by this invocation, and removed when
  the run finishes; a failed install keeps it so the previous product can be recovered. `--work`
  is gone. Nothing in `--package`, `--std`, `--abi`, `--tests`, or an existing `--out` product is
  deleted by that cleanup.
- `--out`, `--package`, `--std`, `--abi`, and `--tests` are resolved through symlinks first, and
  nesting or aliasing between input and output is refused before anything is written.
- `generate` and `derive` build a complete product in scratch and move it into `--out` only after
  every step succeeds. A failed run leaves the previous valid package byte-for-byte intact; on
  success the old generated product is replaced and its scratch copy removed.

Supported today: fixed-width ints, `f32`/`f64`, `bool`, `void`, zero- and multi-argument
functions, plain and nested flat records as inputs and outputs, fieldless enums, and read-only
`str`/`[u8]` inputs. Refused with a field-level diagnostic: `Option`, generics, handles, linear
types, payload enums, `str`/`[u8]` returns, functions with `fails` or `needs`, refined fields or
parameters, and `move`/`inout` parameters. Flat records return only from infallible, non-optional
functions; a fallible or optional record return must be a `@repr(C)` record. A flat record's enum
field must be spelled `enum Name u32 wire`. The explicit schema mode below remains for those
shapes. A module that never throws still names its error type; the derived schema has no invented
error case.

### Multi-platform integration

`targets --platforms all` prints the exact labels and triples. `derive --platforms all` builds one
static slice per row, refuses if any two slice headers differ, and packages only the members named
in the table. To validate a new compiler target set:

1. Run `blood_swift targets --platforms all`; compare each triple, LC platform, floor and member
   with the compiler's output.
2. Run the derive command above with `--platforms all`; it must print
   `ok: … (10 slices: macos,ios,maccatalyst,tvos,watchos,visionos)`.
3. List the XCFramework members: `Info.plist` and exactly the ten member directories from the
   table. Build each destination with
   `swift build --triple <triple> --sdk "$(xcrun --sdk <sdk> --show-sdk-path)"`.

A compiler that stamps a different LC platform or floor is refused by `package` with the label and
expected value; the tool never rewrites a Mach-O header or relabels a slice.

## The binding schema

The schema is strict, line-oriented, and small. Blank lines and `#` comments are ignored; blocks
are indented two spaces.

```
module Notebook                 # Swift module and C module CNotebook
header notebook.h               # the compiler-emitted header name
symbols nb_                     # every export symbol starts here
types notebook_                 # every generated C type starts here
error NotebookError             # one closed error set per module
  1 empty_title
  2 duplicate_title
enum NoteKind u32               # fieldless enum: Swift raw-value enum
  text 0
  task 1
record NoteSummary              # flat @repr(C) record
  id u64
  kind NoteKind
tagged NoteVerdict u32          # @repr(C, u32) tagged union
  empty
  short words u64
handle NotebookDb shared        # owning std.hot shared handle
fn open(title string) -> handle NotebookDb throws NotebookError as nb_db_open
fn close(db handle NotebookDb) as nb_db_close
fn find(db handle NotebookDb, query string) -> option NoteSummary throws NotebookError as nb_db_find
```

Every `fn` names its exact C symbol with `as`. The header check compares that symbol's return type,
parameter order, and parameter types; every record field's order/name/type; every enum constant and
value; every tagged tag/body/member; every size and alignment static assert; and the five embedding
runtime declarations (`blood_thread_enter`, `blood_thread_leave`, `blood_last_trap_code`,
`blood_last_trap_msg`, `blood_cdylib_last_trap`). Any other `extern` declaration is refused.

The schema parser also refuses names that cannot become a safe Swift API: Swift keywords, the
reserved `__blood` prefix used by generated locals, reserved types (`String`, `Data`, scalar names,
…), duplicate Swift spellings after snake-to-camel folding,
an `…Async` twin colliding with another function, handle members reserving `close`/`isClosed`/
`raw`/`init`/`deinit`, error cases colliding with generated cases, and enum raw values outside the
declared repr.

## Wire convention (the c_api.blood side)

- Fallible export: `int32_t symbol(inputs…, outputs…, uint8_t *err, size_t err_cap)`.
  `0` is success and a positive schema tag is failure; the err buffer holds a NUL-terminated UTF-8
  message truncated to `err_cap - 1` bytes.
- Infallible export: returns a scalar, `bool`, enum tag, record by value, tagged value by value, or
  `void`; a string/bytes result is always fallible.
- `string` in: `(const uint8_t *ptr, size_t len)`; `bytes` in likewise. Length is explicit, so
  embedded NUL is ordinary data. The wrapper passes a non-null pointer even for an empty value.
- `string`/`bytes` out: `(uint8_t *out, size_t cap, uint64_t *written)`; `written` is the exact
  untruncated length and at most `cap` bytes are written. Read-only queries are retry-safe.
- `option T` out: `bool *present` then T's out parameters; `nil` in Swift.
- A handle is a `uint64_t` minted by `std.hot.try_box_new_shared`; Swift wraps it in a final class
  that closes once through the idempotent `try_box_into_inner` export. `deinit` is the backstop.
- Fallible shims catch every domain failure themselves; an `@export` cannot carry `fails`.

## Swift wrapper guarantees

- Exact scalar widths; enums decode through `init?(rawValue:)`; an unknown tag throws
  `.protocolViolation` instead of producing an invalid value.
- Records and tagged unions are value types (`Equatable, Sendable`); Swift never exposes a C union.
- Strings decode strictly: invalid UTF-8 throws. Embedded NUL survives.
- Error and trap messages are read with a bounded scan (never `String(cString:)`), decoded strictly,
  and fall back to a fixed message if a native writer violates UTF-8.
- Output buffers are capped at 64 MiB, allocated for the exact written length, and checked:
  a second answer larger than the buffer is a protocol violation, never an out-of-bounds read.
- Every C call polls `blood_cdylib_last_trap()` on the same thread before any zero sentinel is
  decoded. A throwing wrapper throws `.trapped(code:message:)`; a non-throwing one (an infallible
  free function, `close()`, `deinit`) has no error channel, so it stops with `fatalError` instead of
  returning the sentinel.
- Each handle owns an `NSLock` around every synchronous call and `close()`. Concurrent Swift Tasks
  serialize safely; `close()` is idempotent, `deinit` is the backstop, and use after close throws
  `.closed`. A call already inside the lock finishes before close reaches the native box.
- Throwing methods have an `…Async` twin that runs on a private concurrent `DispatchQueue` (never a
  cooperative-pool thread), checks cancellation before and after, and copies results back.
- An internal `_rawHandleForTesting` accessor lets tests call the C ABI directly and prove the
  native handle is gone after close/deinit; it is not public API.

## Static libraries and XCFrameworks

```sh
cd /path/to/my_package
ROOT=/path/to/checkout
BLOOD=/path/to/blood
BLOOD_STD_STORE=$ROOT/target/std-store $BLOOD --db $ROOT/target/db-apple \
  build my_package.c_entry --staticlib --emit-header $ROOT/target/apple-bindings/build/include/mymodule.h \
  -o $ROOT/target/apple-bindings/build/libmymodule-macos.a --target arm64-apple-macos15.0
# repeat with each triple from `blood_swift targets`, writing the same header path
```

The compiler's `--staticlib` header now carries the five embedding declarations itself; do not add
a second runtime header. For an Apple target the archive contains the `@export` roots and
runtime objects, so link it directly. SwiftPM cannot inject a path into a binary target; the
archive is the product. `package` reads the archive's own `LC_BUILD_VERSION`; it never trusts the
label, so a compiler that stamps the wrong platform or floor fails packaging instead of shipping a
mislabeled member. The visionOS slices are labelled `visionos-arm64{,-simulator}` in `--slice` but
`xcodebuild` names their members `xros-arm64{,-simulator}`.

## Deliberately refused in v1

- record or tagged **inputs**, except a record the schema marks `flat` (v1 generates outputs;
  add a new wire shape first)
- optional handles, non-shared handles, callbacks, SIMD/`f16`, and `Vec` returns
- a module map with a second header, a missing platform slice, or a library whose Mach-O build
  version disagrees with its slice label

## Verification

The generator's Blood tests cover schema parsing, rejected names, header drift,
runtime-header drift, Swift emission, module maps, manifests, derived path safety, UTF-8 diagnostic
boundaries, the derived no-error-case schema, every destination row (label, triple, LC platform,
floor, SDK, member), `all`/`default`/subset parsing, SwiftPM platform projection (including
`.macCatalyst` and `.watchOS("26.0")`), and missing/extra/reordered slice selection.
No Swift test suite is kept in this repository; to test a generated package end to end, pass
`--tests DIR` to `generate` or `derive` pointing at a directory of your own `.swift` test files,
which are copied into the generated SwiftPM test target. Then run `swift test -c debug` and
`swift test -c release` against the generated package and static XCFramework.

Measured on Xcode 27.2 (build 27B52), Swift 6.4.2, macOS 27 arm64: the ten table destinations
package into one XCFramework and each generated package builds with
`swift build --triple … --sdk …`. Negative fixtures reject a macOS archive under `ios-arm64`
(platform 1 vs 2), a simulator archive under `ios-arm64` (7 vs 2), a duplicate label, a 16.0 iOS
archive, an x86_64 simulator archive, a slice outside `--platforms`, and a missing slice; a failing
repackage leaves the previous XCFramework's file-hash digest unchanged. The watchOS device member
stamps `minos 26.0`; its simulator member stamped `10.0` (since raised to `10.4` for `os_sync_wait_on_address`).
