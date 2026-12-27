# grpc

> [!WARNING]
> **Blood TLS is early pre-alpha and unaudited. Do not use it in production.** APIs will change.
>
> `grpc` uses TLS 1.3 via `pkg/http`, `pkg/tls/io`, and [Blood's TLS 1.3 implementation](../tls/README.md) when configured with TLS. See the [security policy](../../.github/SECURITY.md).

`grpc` implements gRPC over HTTP/2 (`http.H2Socket`) in pure Blood: h2c opt-in or TLS 1.3 ALPN `h2`, wire protocol, metadata, status, framing, gzip, deadlines, `Channel`, `ServerConnection`, typed helpers, generated services and affine `Receiver` combinators. `caps: [.Clock, .Fs, .Net, .Process, .Random, .Scheduler]`; deps `http`, `proto`. The app owns sockets, TLS identities and the accept loop.

## Quickstart

`bproto --grpc` writes a `.grpc.blood` sidecar beside each `.pb.blood`. From the repo root:

```sh
blood build bproto.main -o target/bproto
target/bproto generate --grpc --proto-path schema --out src/generated v1/service.proto
target/bproto check --grpc --proto-path schema --out src/generated v1/service.proto
```

Operands are relative to `--proto-path`; `--out` gets deterministic `.pb.blood`, `.grpc.blood` and `bproto.manifest`. See [`apps/bproto/README.md`](../../apps/bproto/README.md) for CLI, safety and exit codes.

**Deps.** Generated messages use `proto`; service sidecars use `grpc` and `proto`; methods carry `needs { std.sys.Net, std.sys.Poll, std.sys.Clock }`. Run `blood pkg add proto` and `blood pkg add grpc`. The second changes nothing at first and prints the `Dep` and `Grant` lines it needs. Paste those into the `deps` and `grants` lists in `package.blood` (in a workspace, `grants` go in `workspace.blood`), then run `blood pkg lock`. Packages in this repository use `Dep { name: "grpc", caps: [.Clock, .Fs, .Net, .Process, .Random, .Scheduler] }` and `Dep { name: "proto", caps: [] }`. A package that sets its own `caps` needs those six there too. Add `http`, `tls`, `tls.io` (pure Blood, no `allow_ffi: true`) only when wiring sockets/TLS; `ffi: Ffi {}` is only for native FFI. `bproto` is the generator, not a runtime dependency.

## Typed client

Open one reusable `Channel`, wrap it in the generated client, close when done; loopback/private addresses need `.with_private_ips()`:

```blood
let cfg = grpc.ChannelConfig.cleartext("127.0.0.1", port)?
    .with_private_ips().with_default_timeout_ms(5_000)
let channel = grpc.Channel.open(move cfg)?
let client = buildlog.v1.BuildLogClient.new(move channel)
defer buildlog.v1.BuildLogClient.close(move client)
```

Functions using these calls declare the named services; the app wires host layers with `provide`.

**Unary.** `<method>` returns reply; `<method>_with` takes `CallOptions`; `_reply`/`_reply_with` return `grpc.TypedUnary<T>` (`value`, `headers`, `trailers`). Exactly one response message; zero/multiple fail `Internal`; decode failure maps to `Internal("invalid response message")`; server/transport statuses propagate unchanged.

**Server streaming/receivers.** Handles support manual `recv`, `headers`, `trailers`, `close(mut client)` and consuming `.receiver()` -> `grpc.Receiver<T, Decoder>` / `.receiver_with(decoder)`. `Receiver` is affine, not linear; methods take `mut ch` (read-only `ch` for `headers`/`trailers`) because Blood structs cannot hold mutable borrows and one single-owner `Channel` multiplexes sibling calls. Every channel-taking method checks the nonce first: mismatched `recv` fails `FailedPrecondition("receiver belongs to a different channel")` with no sticky failure/consumed data; `cancel`/`close` no-op; `headers`/`trailers` return `.None`/empty metadata.

Combinators `for_each`, `for_each_if`, `fold`, `find` take the channel, declare `fails { Status, E, ReceiverMismatch }`, and release the call once on every exit path after matching. Mismatch fails `ReceiverMismatch` before pull/callback, returning raw `call` and remaining `limit` (`TakeLimit`; `limit.remaining()` -> `Option<u64>`) untouched; catch `grpc.ReceiverMismatch { call, limit }`, then release with `grpc.Channel.release(mut owning_channel, call)` or rebuild with `grpc.Receiver.recover<T, D>(grpc.ReceiverMismatch { call, limit }, fresh_decoder)` (old decoder gone, sticky cache empty).

`Receiver.close(mut ch)`/`close_checked(mut ch)` are non-consuming. Matching open receiver: release call once, mark closed; active call cancelled with `RST_STREAM(CANCEL)`; completed call releases idempotently (second close no-op; early response with pending request DATA sends `RST_STREAM(NO_ERROR)`). After close: `recv` fails `FailedPrecondition("receiver already closed")`, `cancel`/repeated close no-op, `headers`/`trailers` `.None`/empty. Different channel: `close` leaves both untouched; `close_checked` fails `FailedPrecondition("receiver belongs to a different channel")` and leaves receiver usable. Handles/receivers share the channel call entry, so repeated handle close is idempotent once gone and cancels only an active call. Raw pattern: `defer receiver.close(mut ch)`. Receiver methods live in [`consume.blood`](consume.blood); first failure is sticky, `cancel` on the owning channel leaves the receiver alive so later `recv` observes `Status.cancelled("client cancelled")`, `take(n)` never pulls past `n` (`take(0)` never pulls), and a limit stop returns `.None` without claiming final status.

**Client streaming/bidi.** Handles have typed `send`, `finish`, `cancel`, `recv` (client-streaming `recv`/`recv_reply` enforce one reply) and consuming `.receiver()` returning the same affine `Receiver`; convert only after send/finish and never mix with handle `recv`. Handles take `mut client`. `Channel` exposes raw `open_call` (`RequestState.Open`/`.HalfClosed`), `send`, `send_last`, `half_close`, `recv`, `headers`, `trailers`, `cancel`, `release`, `server_stream`, `client_stream`, `bidi_stream`; a private nonce rejects another/stale channel (`FailedPrecondition` on send/half-close/recv; no-op cancel/release; `None`/empty metadata).

## Server handlers and lifecycle

Implement generated `<Service>Server`; pass generated `<Service>Dispatcher` to `grpc.ServerConnection` (trait in [`buildlog.grpc.blood`](../../apps/bproto/tests/generated/buildlog/v1/buildlog.grpc.blood)).

- **Shapes.** Unary/server-streaming hooks wait for clean half-close and exactly one request message (zero/multiple fail `InvalidArgument`). Client streaming calls `_open` on headers, `_message` per decoded message, `_end` at half-close (zero valid); bidi calls `_open`, `_message` per frame with immediate replies flushed before half-close, `_end` at half-close. Unknown paths fail `Unimplemented`; malformed requests fail `InvalidArgument`; handler `grpc.Status` propagates verbatim, including after a streamed prefix.
- **Pending.** `.None` from a unary/client-streaming end hook, or a streaming hook returning without `ctx.finish(...)`, leaves the call pending: dispatcher keeps a `*Pending` entry, sends no final status, and services until deadline, reset/cancel, protocol error or connection loss. No buffered request messages; per-call state lives in your service keyed by `ctx.id()`.
- **Close hook.** `rpc_<method>_close(ctx, end)` gets `ServerEnd.Finished` (server finish), `Failed` (decode/cardinality/handler), or `Cancelled { cause }` (`CancelCause.Reset { code }`, `DeadlineExceeded`, `ConnectionClosed`, `ProtocolError`). Clean per-call state on every path, including normal finish and malformed message. Cancel is notified at most once even on repeated resets/malformed frames. Explicit `conn.close()` disconnects live calls with `CancelCause.ConnectionClosed` before closing the socket (hooks run once); closing after peer disconnect does not notify twice.
- **Context.** `ServerContext` has `id()`, `path()`, `metadata()`, `encoding()`, `deadline_ns()`, `has_sent_headers()`, `is_finished()`, `send_initial_metadata(meta)` (once; repeat fails `Internal`), `set_trailing_metadata(meta)`, `finish(status)`, `check_deadline(now_ns)`. Recorded metadata commits even if the handler later fails, so trailing metadata and streamed prefixes survive a late error.
- **Sync hooks.** Every hook runs synchronously on the connection's single `ServerConnection.poll` turn and must not block; response actions queue and flush after return; streaming hooks encode/send one sink message at a time. `ServerSink<T>` defaults to `SERVER_SINK_DEFAULT_MAX_MESSAGES = 64` (`ServerSink.new_bounded(max_messages)` overrides); call `out.send(ctx, msg)` so the sink checks finish state. Exceeding the sink bound fails `ResourceExhausted("server sink message limit exceeded")`; sending after `ctx.finish(...)` fails `FailedPrecondition("call already finished")`. Runtime caps one call at 64 queued response actions and 8 MiB queued payload; a sync server-stream/bidi hook queues at most its sink bound per invocation (no parallelism or mid-hook yielding). Response gzip is negotiated from peer `grpc-accept-encoding`; tiny/incompressible responses fall back per message to identity under the negotiated gzip header.

```blood
let dispatcher = buildlog.v1.BuildLogDispatcher.new(BuildLogService.new())
let conn = grpc.ServerConnection.new(move socket, move dispatcher)
while !conn.is_closed() {
    conn.poll(std.sys.Clock.now() + 20_000_000)
}
conn.close()
```

The app owns listener, accept loop, TLS identity/config and connection table; the runtime starts no thread/accept loop. `ServerConnection.poll` caps wait at the earliest active call deadline, treats read timeout as non-terminal, never throws to the accept loop. TLS uses `tls.ServerIdentity.from_pem(cert, key, names)`, `tls.TlsServer.from_config(tls.ServerConfig { identities, fallback: ..., alpn: ["h2"] })`, `http.accept_tls(fd, server, http.H2Config.streaming(), deadline)`; h2c uses `http.H2Socket.accept(fd, http.H2Config.streaming())`.

## Configuration

- `cleartext(host, port)`/`cleartext_url(url)` is the only h2c opt-in (no TLS fallback); private/loopback stay refused until `.with_private_ips()`. `tls(host, port, roots)`/`tls_url(url, roots)` never cleartext, verifies only the supplied `tls.TrustStore` (never system/user store), verifies `url.host` as identity and requires ALPN `h2` over TLS 1.3; no insecure-skip-verify; private/loopback also need `.with_private_ips()`.
- Hosts: bare ASCII DNS/IPv4 `[A-Za-z0-9._-]` or bracketed IPv6 literal; ports/userinfo/paths/queries/fragments/backslashes and non-ASCII/IDN fail `InvalidArgument`.
- Builders: `with_private_ips()`, `with_connect_timeout_ms(ms)` (10,000), `with_default_timeout_ms(ms)` (30,000), `without_default_timeout()`, `with_envelope_limits(EnvelopeLimits)` (4 MiB send/receive per message), `with_queue_limits(max_messages, max_bytes)` (64 / 8,388,608 per call). `Channel.open` uses `http.H2Config.streaming()`; `Channel.close(move ch)` closes the socket.
- One `Channel` owns one HTTP/2 connection and multiplexes calls interleaved on caller poll turns (no background worker); a stream-changing error fails only its call; `Channel.failure()` is sticky; reconnect with a new channel.

`CallOptions`: `with_timeout_ms`, `with_timeout_ns`, `with_deadline_unix_ms`, `with_deadline_unix_ns`, `with_compression`, `with_metadata`. Deadlines resolve against the clock at open, are sent as canonical `grpc-timeout` (1..8 digits plus unit, rounded up so they never shorten) and are enforced on every send, receive and poll. The channel default timeout applies only when `CallOptions` has no deadline; `CallOptions.default()` has no deadline, identity compression and empty metadata. Text keys are lowercase `[0-9a-z_.-]` with printable ASCII values; `-bin` keys use `append_bytes`, are sent as unpadded Standard Base64 and accept padded/unpadded Base64 (including comma-joined values) on receive. Reserved `grpc-*` and HTTP connection/host/content names are rejected. See [`options.blood`](options.blood), [`metadata.blood`](metadata.blood), [`channel.blood`](channel.blood).

## Status, cancellation and failures

`grpc.Status` carries one of the 17 gRPC codes, a percent-encoded message and optional raw `google.rpc.Status` bytes. `Status.with_details_bin` stores accepted bytes verbatim and parses them as `google.rpc.Status` when possible: parseable field 1 code (last if repeated) must agree with `Status.code` (mismatch fails `Internal`). Malformed details fail `Internal` on `Ok` and pass through verbatim on non-Ok; known fields with conflicting wire type are skipped as unknown. `Status.details_wire` returns raw bytes; typed `google.protobuf.Any` decoding belongs to the caller's generated `pkg/proto` codecs. [`status.blood`](status.blood) maps HTTP fallback (`400` -> Internal, `401` -> Unauthenticated, `403` -> PermissionDenied, `404` -> Unimplemented, `429/502/503/504` -> Unavailable, all else including `200` -> Unknown) and H2 reset codes; missing `grpc-status` never yields `Ok`. Messages encode leading/trailing spaces as `%20`, and `%`, control, non-ASCII bytes as uppercase `%XX`; decoding is tolerant.

- **Trailers-Only/late errors.** Immediate errors are one `HEADERS(END_STREAM)` block; initial headers are absent (`headers()` -> `.None`). Late non-Ok trailers follow queued prefix messages, with headers/trailers still readable before release. A gRPC content-type response keeps framed DATA even on non-200 HTTP status, and explicit wire `grpc-status`/trailers stay authoritative; non-gRPC bodies are discarded and resolve via wire status or HTTP fallback instead of framing messages.
- **Deadlines/cancellation.** Expiry marks only that call `DeadlineExceeded`, drops queued DATA (refunding connection and stream flow credit) and sends one control `RST_STREAM(CANCEL)`; siblings and connection stay usable. `Channel.cancel(rx)`/`Receiver.cancel` send `RST_STREAM(CANCEL)` and make later receives fail `Cancelled("client cancelled")` stickily; explicit cancellation stays `Cancelled` even if deadline later passes. Late response bytes in `CallState.feed_data` after finish/cancel are ignored without altering queued messages or terminal status. Releasing an early response whose request DATA is pending sends `RST_STREAM(NO_ERROR)`, drops pending DATA and frees the stream slot for reuse on the same connection.

## Supported and unsupported

Supported: unary, server streaming, client streaming and bidi; incremental framing; text/binary metadata; structured metadata/trailers; deadlines and per-call cancellation; Trailers-Only and late errors; status details validation/passthrough; gzip request/response (identity fallback per message); HTTP error fallback; malformed-frame cleanup with one-shot handler cancellation and connection reuse; h2c opt-in; TLS 1.3 ALPN `h2`; generated clients/servers/dispatchers; decoder markers; affine receiver combinators with mismatch cleanup.

Not supported or bounded:

- No HTTP/1.1, h2c Upgrade, automatic TLS fallback, plaintext default, insecure skip verify or system trust store. No reconnect/retry, connection pool, load balancing, health checking, reflection, interceptors or per-call worker threads: one connection serves interleaved calls on caller poll turns; transport/EOF failure is sticky (open a new `Channel`).
- Compression is only `identity` and `gzip`; unknown/malformed/duplicate `grpc-encoding` fails (`Unimplemented`/`Internal`). `ServerConnection` selects response gzip whenever the peer advertises gzip (falling back per message to identity at or below 20 bytes or when compression expands); `serve_reactor` defaults to `identity` (matching `serve_unary_reactor`) and handlers opt in per call before headers via `ServerCall.enable_gzip_response()`. Default envelope cap is 4 MiB each direction; 4 MiB + 1 fails `ResourceExhausted` (configurable per channel/connection, subject to HTTP/2 stream buffers). `ServerConnection` and `serve_reactor` cap each request DATA feed at 64 messages and `max(16 MiB, 4 * max_recv_message_bytes)` decoded bytes, failing `ResourceExhausted` before further buffering or inflation; `serve_unary_reactor` (including its Linux `io_uring` backend) rejects a second message, including a partial trailing or follow-up frame once its 5-byte header arrives, before buffering or inflating it and maps that cardinality violation to `Internal`. Generated unary dispatchers on the general server perform their own cardinality checks after deframing. Receive queue defaults 64 messages / 8 MiB; server sink 64 messages; runtime response queue 64 actions / 8 MiB.
- Server hooks are synchronous on the connection loop and must not block; no handler parallelism or mid-hook yielding. Client-stream/bidi handling uses incremental hooks and service state keyed by `ctx.id()` (no `ServerSource` request buffer).
- Typed `google.protobuf.Any` status details are not decoded in `pkg/grpc` (raw bytes only). Generated client streaming/bidi handles expose either handle pulls or a consumed `Receiver`, not two consumers at once. If even the minimal fallback status cannot be sent, the server resets the stream `Internal`; that path is code-inspected rather than live-tested.

## Verification

Run tests normally and again prefixed with `BLOOD_RT_SCRUB=1`, using `--engine native`:

```sh
BLOOD_STD_STORE=0 BLOOD_CALLS=off blood --db target/grpc-verify/db check pkg/grpc/ pkg/proto/gen/ apps/bproto/
BLOOD_STD_STORE=0 BLOOD_CALLS=off blood --db target/grpc-verify/db test --engine native pkg/grpc/
BLOOD_STD_STORE=0 BLOOD_CALLS=off blood --db target/grpc-verify/db test --engine native pkg/proto/gen/
BLOOD_STD_STORE=0 BLOOD_CALLS=off blood --db target/grpc-verify/db test --engine native apps/bproto/
```

Run `blood map pkg/grpc` for the module map and `blood show <symbol>` for details. Tests live beside sources; fixtures live in [`apps/bproto`](../../apps/bproto).
