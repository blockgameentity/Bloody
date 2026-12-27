# `pkg/mcp` and `pkg/mcp/stdio`

Pure-Blood, zero-`unsafe`, sans-I/O Model Context Protocol (MCP) server core (`namespace mcp`,
`caps: []`) layered on `pkg/jsonrpc`, paired with a thin newline-delimited JSON-RPC transport
(`pkg/mcp/stdio`, `namespace mcp.stdio`, `caps: [.Stdio]`).

Instead of storing callbacks or erasing effects behind a trait, `mcp.Session` answers protocol
requests (`server/discover`, `initialize`, `ping`, cached `*/list`, `logging/setLevel`) directly
and yields typed `mcp.Event` values to your own loop. Handlers run with arbitrary `needs`, `fails`,
mutable local state, and `std.mem.Arena`.

## Supported protocol surface

- **Versions (dual-era):** `2025-06-18`, `2025-11-25`, and `2026-07-28` (default/latest).
  - *Modern era (`2026-07-28`, `Version.Era.Modern`):* stateless and handshake-free. Every request
    carries `params._meta["io.modelcontextprotocol/protocolVersion"]` and required
    `params._meta["io.modelcontextprotocol/clientCapabilities"]` (plus optional `clientInfo` and
    `logLevel`, surfaced on `RequestMetadata`). Discovery uses `server/discover`; removed methods
    (`initialize`, `ping`, `logging/setLevel`) return `-32601`. Unknown or handshake-era versions
    sent in `_meta` return `ERROR_UNSUPPORTED_PROTOCOL_VERSION` (`-32022`) with
    `data: {"supported":[...],"requested":"..."}` (newest to oldest).
  - *Handshake era (`2025-06-18`, `2025-11-25`, `Version.Era.Handshake`):* legacy `initialize`
    negotiates up to `Version.latest_handshake()` (`2025-11-25`). Clients requesting older,
    unknown, or modern versions (such as `2024-11-05`, `2026-07-28`, or `2099-01-01`) via
    `initialize` negotiate to `2025-11-25`.
- **Lifecycle:** legacy handshake sessions follow `Uninitialized -> Initializing -> Ready`; `ping`
  works in every phase; pipelined requests are accepted in `Initializing` and `Ready`; capabilities
  are snapshotted at `initialize`; unsolicited notifications (`log`, `*/list_changed`) queue only in
  `Ready`. Modern `2026-07-28` requests never require `initialize`, do not mutate `Session.phase()`,
  and compute capabilities live from the current `Catalog` and `Session.Config`.
- **Modern result envelope & caching:** every `2026-07-28` result includes `"resultType":"complete"`
  and `_meta["io.modelcontextprotocol/serverInfo"]`. `CacheableResult` methods (`server/discover`,
  `tools/list`, `resources/list`, `resources/templates/list`, `resources/read`, `prompts/list`)
  also include `ttlMs` and `cacheScope` configured session-wide via `Session.Config.cache`
  (`CachePolicy` and `CachePolicy.Scope`, defaulting to `ttl: .None` / `"ttlMs":0` and `.Private`).
  Negative durations fail `Session.new` with `Error.Kind.InvalidConfig`; sub-millisecond durations
  truncate toward zero. Because this setting covers dynamic `resources/read` contents as well as
  discovery and lists, set `.Public` only when no cacheable response is user-specific (it allows
  shared caches to reuse responses across authorization contexts). `tools/call` and `prompts/get`
  are uncached.
- **Primitives:** tools (`inputSchema`, `outputSchema`, `structuredContent`, `Tool.Annotations`,
  `isError`), resources (static or dynamic), static URI templates, prompts (static or dynamic, with
  `Vec<(str, str)>` arguments to avoid unseeded map HashDoS), and cursor-based `Page<T>`. On modern
  `resources/read` calls, `ERROR_RESOURCE_NOT_FOUND` (`-32002`) is translated automatically to
  `-32602` (`jsonrpc.ERR_INVALID_PARAMS`) per SEP-2164 while preserving `message` and `data`.
- **Notifications & hooks:** inbound `notifications/cancelled` (with bounded FIFO
  recent-cancellation tracking), request `_meta.progressToken` (string or integer `i64`;
  notification `_meta` stays an open JSON object), outbound `notifications/progress` via
  `Session.notify_progress(call, Progress { progress, total, message })` (using the token stored for
  `call` and requiring strictly increasing finite `progress`), legacy `logging/setLevel` +
  `Session.log`, per-request `Session.log_call` (emits `Outbound.Kind.CallNotification(call)`;
  modern calls require `_meta["io.modelcontextprotocol/logLevel"]` and are suppressed when absent),
  automatic `*/list_changed` on `Session.set_catalog`, and manual
  `Session.notify_list_changed(ListKind)` for dynamic lists. `server/discover` omits `listChanged`
  in `2026-07-28` until `subscriptions/listen` is implemented.
- **Out of scope for `2026-07-28`:** `subscriptions/listen`, `input_required` multi-round-trip
  results, `io.modelcontextprotocol/tasks`, and non-object `structuredContent` (and non-object
  `outputSchema`).
- **Framing & safety:** `id: null` and JSON-RPC batches are rejected with `-32600` (malformed
  batches such as `[1, bad` return `-32700`). Invalid UTF-8 and lone UTF-16 surrogates return
  `-32700`. Error responses with an unreadable `id` omit `"id"` once `2025-11-25` is negotiated or
  a modern `_meta["io.modelcontextprotocol/protocolVersion"]` string has been seen (and emit
  `"id":null` otherwise, such as while `Uninitialized` or on `2025-06-18`). `Schema` and
  `JsonObject` are sealed, validated, and compacted with no `\r` or `\n` while preserving exact
  number lexemes. `Schema` validates strict JSON syntax (UTF-8, no lone surrogates) and top-level
  `"type": "object"` only; callers own full JSON Schema dialect validation, input validation, and
  output conformance. `LineFramer` strips a trailing `\r`, skips blank lines, flushes a non-empty
  final line at EOF, and discards overlong lines in O(1) memory until `\n`.
- **Single size limit:** `mcp.stdio.Runner` reads `session.max_message_bytes()` (default 4 MiB)
  as the single source of truth for inbound line length. `mcp.stdio.Config` only sets
  `read_chunk_bytes` (default 64 KiB).

## Broken pipes and stderr

`mcp.stdio.Runner` writes outbound frames through `std.sys.Stdio.write_out_no_sigpipe`, so a closed
stdout pipe yields `StopReason.BrokenPipe` instead of terminating the process with `SIGPIPE` on
POSIX. Callers do not need `std.sys.Process` or `ignore_sigpipe()`. `Runner` never writes to
stderr.

## Minimal stdio example

```blood
namespace greet

@derive(std.Json)
@std.Json(deny_unknown_fields)
pub struct GreetArgs {
    pub name: str
}

pub fn main() -> u8 needs { std.sys.Stdio } {
    try {
        let schema = mcp.Schema.parse(
            r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#,
        )?
        let catalog = mcp.Catalog.new(
            tools: [mcp.Tool.new("greet", "Say hello.", move schema)],
        )?
        let session = mcp.Session.new(mcp.Session.Config.new("greet", "0.1.0"), move catalog)?
        let runner = mcp.stdio.Runner.new()
        while runner.next(mut session)? is .Some(event) {
            match move event {
                .CallTool(call) => {
                    let out = match try call.decode<GreetArgs>() {
                        .Ok(args) => mcp.Tool.Result.text("Hello, ${args.name}!"),
                        .Err(bad) => mcp.Tool.Result.error(bad.format()),
                    }
                    let _ = session.reply_tool(call.id, move out)
                }
                _ => ()
            }
        }
        0
    } catch {
        mcp.Error { message, .. } => { std.sys.Stdio.eprintln("greet: $message"); 1 }
        mcp.stdio.Error { message, .. } => { std.sys.Stdio.eprintln("greet: $message"); 1 }
    }
}
```
