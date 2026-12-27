# jni

Minimal, opt-in pure-Blood JNI 1.6 `JNIEnv*` vtable bindings (`namespace jni`).

- **Zero C sources:** declares `ffi: Ffi { symbols: ["@indirect"] }` and dispatches through `priv`-op `@indirect` calls on `JniCall` (since `std.ffi.CFn<F>` is held as data).
- **Capabilities:** `caps: []`, `deps: []` (depend on it with `Dep { name: "jni", allow_ffi: true }`). Every wrapper requires `std.Unsafe` (for raw vtable pointer reads) and `JniCall`, so only a local package declaring `ffi` can wire them (`provide { std.Unsafe } { provide { jni.JniCall } { .. } }`).
- **Types (64-bit little-endian):** transparent 64-bit handles (`JniEnv`, `JavaVm`, `JClass`, `JObject`, `JString`, `JByteArray`, `JMethodId`, `JFieldId`), linear owning refs (`LocalRef`, `GlobalRef`), little-endian 8-byte `JValue`, and `JniError`.
- **Safety boundaries:** checks null `JNIEnv*`, null required refs, negative/overflowing indices, embedded NUL bytes (`JniError.EmbeddedNul`), and malformed UTF-8 (`JniError.InvalidUtf8`) before reading the vtable, and encodes supplementary scalars (`U+10000..=U+10FFFF`) as 6-byte JNI Modified UTF-8 surrogate pairs. Callers must call `exception_check` / `exception_clear` after throwing JNI calls before making further JNI calls.
