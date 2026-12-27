# jsonrpc

Pure-Blood, zero-`unsafe`, zero-FFI, transport-independent JSON-RPC 2.0 implementation
(`namespace jsonrpc`, `caps: []`, `deps: []`).

## Scope & Design

- **Transport-independent:** encodes and decodes JSON-RPC 2.0 payloads as UTF-8 bytes and strings
  without coupling to stdio, sockets, HTTP, WebSockets, or `Content-Length` framing. Callers such
  as `compiler/lsp` keep their own framing layer separate while reusing `jsonrpc.Id`,
  `jsonrpc.RpcError`, error-code constants (`ERR_*`), `Message`, and direct response/notification
  encoders.
- **Typed identifiers & illegal-state prevention:**
  - `Id` (`Int { value: i64 }`, `Str { value: str }`, `Null`) implements `std.Eq`, `std.Hash`,
    `std.Show`, and `std.Json`, keeping integer `1` distinct from string `"1"` and explicit
    `"id": null` (`Option.Some(Id.Null)`) distinct from an omitted `"id"` (`Option.None`,
    notification).
  - `Response` carries an `Outcome` enum (`Result { raw: str }` or `Error { error: RpcError }`),
    making responses with both or neither field unrepresentable.
- **Strict RFC 8259 + JSON-RPC 2.0 validation:**
  - Single-pass pull parsing over `std.json.Pull.with_surrogates(..., .Reject)` validates complete
    JSON syntax, UTF-8, unpaired UTF-16 surrogates, nesting depth (`std.json.MAX_DEPTH`), and
    trailing non-whitespace bytes before reporting semantic errors (so syntax errors always map
    to `-32700` Parse error rather than `-32600` Invalid Request).
  - Enforces `"jsonrpc": "2.0"`, structured `params` (array or object per Section 4.2), integer
    `id` and `error.code` values, duplicate key rejection on envelope fields, non-empty batches,
    and configurable `Options` caps (`max_payload_bytes` capped at `MAX_SAFE_PAYLOAD_BYTES`,
    `max_batch_len`).
- **Zero-allocation hot paths + ergonomic owned APIs:**
  - Borrowed views (`RequestView`, `ResponseView`, `IdView`) slice directly into the wire buffer
    with zero heap allocations; `Server<H>.handle_into` dispatches single requests on the stack
    and reuses internal span scratch for batches; `Client.begin_batch_into`, `Client.call_into`,
    `Client.receive_one_typed`, and `Client.receive_with` support zero-allocation buffer reuse.
  - Owned envelopes (`Request`, `Notification`, `Response`, `Incoming`, `ResponsePacket`,
    `Message`) support bidirectional peer protocols and storage across turns.

## API Overview

- **Types & constants:** `VERSION`, `ERR_PARSE_ERROR` (`-32700`), `ERR_INVALID_REQUEST` (`-32600`),
  `ERR_METHOD_NOT_FOUND` (`-32601`), `ERR_INVALID_PARAMS` (`-32602`), `ERR_INTERNAL_ERROR` (`-32603`),
  `ERR_SERVER_ERROR_MIN`/`MAX`, `Options`, `Id`, `IdView`, `RpcError`, `ErrorKind`, `Error`,
  `Request`, `Notification`, `Outcome`, `Response`, `Message`, `IncomingItem`, `Incoming`,
  `ResponsePacket`, `RequestView`, `ResponseView`, `IncomingViewItem`.
- **Parsing:** `parse_request_view*`, `parse_incoming*`, `parse_response_view*`, `parse_response*`,
  `parse_response_packet*`, `parse_message*`, `parse_id*`, `validate_json_value_bytes`,
  `validate_params_bytes`.
- **Encoding:** `encode_id_into`, `encode_id_view_into`, `encode_rpc_error_object_into`,
  `encode_request*`, `encode_notification*`, `encode_result*`, `encode_error*`, `encode_response*`,
  `encode_response_batch_into`, `encode_message*`, `write_json_value_into`.
- **Server:** `Handler` trait (`call`, `notify`), `ResultWriter` (`null`, `bool`, `i64`, `u64`,
  `f64`, `str`, `value<T>`, `raw`, `raw_bytes`, `with_json_writer`), `Server.Config`,
  `Server<H>` (`new`, `with_config`, `handle_into`, `handle_bytes`, `handle_str`, `handler`,
  `into_handler`).
- **Client:** `Client.Config`, `Client` (`new`, `with_config`, `call*`, `call_with_id*`, `notify*`,
  `begin_batch`, `begin_batch_with_capacity`, `begin_batch_into`, `receive_one_typed`,
  `receive_with`, `receive`, `request`, `request_into`, `pending_count`, `is_pending`, `cancel`,
  `clear_pending`), `BatchBuilder`.

## Verification

```sh
BLOOD_JOBS=2 blood --db /tmp/blood-jsonrpc-db load --stage-only .
BLOOD_JOBS=2 blood --db /tmp/blood-jsonrpc-db check pkg/jsonrpc/
BLOOD_JOBS=2 blood --db /tmp/blood-jsonrpc-db lint pkg/jsonrpc/
BLOOD_JOBS=2 blood --db /tmp/blood-jsonrpc-db test pkg/jsonrpc/
BLOOD_JOBS=2 blood --db /tmp/blood-jsonrpc-db test --release pkg/jsonrpc/
```

## Limitations

- Numeric `Id` values are represented as signed 64-bit integers (`i64`); fractional numbers
  (discouraged by JSON-RPC 2.0 Section 4) and integers outside `[i64.MIN, i64.MAX]` are rejected
  as invalid IDs.
- `Server<H>` and `Client` are synchronous and sans-I/O; async scheduling, cancellation tokens,
  timeouts, and transport framing (`Content-Length`, newline-delimited, HTTP, WebSocket) belong
  to the transport/application layer.
- `ResultWriter.with_json_writer` expects callers to use scoped `Writer.object` / `Writer.array`
  helpers when failing mid-write so `std.json.Writer` restores `depth == 0` before rollback.