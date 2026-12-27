# redis

Pure-Blood RESP2/RESP3 bounded incremental codec and Redis client (`namespace redis`). Zero `unsafe` and zero C FFI; depends on `std`, `pkg/tls`, and `pkg/tls/io` for optional TLS 1.3 (`rediss://`) connections. Host I/O flows through `std.sys.{Net, Dns, Poll, Clock, Random, TlsRoots}`.

> [!WARNING]
> **Blood TLS is early pre-alpha and unaudited. Do not use it in production.** APIs will change.
>
> `redis` uses TLS 1.3 (`rediss://`, `TlsMode.Require`, `TlsMode.VerifyFull`) via `pkg/tls/io` and [Blood's TLS 1.3 implementation](../tls/README.md) when configured with TLS. See the [security policy](../../.github/SECURITY.md).

## Modules

- `error.blood` — `ServerErrorKind` (`Err`, `WrongType`, `NoAuth`, `WrongPass`, `NoPerm`, `Moved`, `Ask`, `ClusterDown`, `Loading`, `ReadOnly`, `Busy`, `Oom`, `NoScript`, `TryAgain`, `ExecAbort`, `CrossSlot`, `Custom`), compact 24-byte `ServerError` (`parse`, `from_owned`, `code`, `message`, `kind`, and `is_*` predicates), `ProtocolError`, and uniform `Error`.
- `resp.blood` — `Protocol` (`Resp2`, `Resp3`), bounded `Limits`, compact 32-byte owned `Value` / 64-byte `MapEntry` tree covering all RESP2 and RESP3 wire types (`Null`, `SimpleString`, `SimpleError`, `Int`, `Bulk`, `Array`, `Bool`, `Double`, `BigNumber`, `BulkError`, `Verbatim(VerbatimString)`, `Map`, `Set`, `Push`, `Attributed(Vec<AttributedValue>)`), compact 16-byte-per-node flat reusable `RespTape` (`TapeNode`, `TapeKind`, `O(1)` `next_sibling`, `to_value`), and zero-intermediate-allocation wire encoders (`encode_cmd1`–`encode_cmd4`, `encode_cmd_strs`, `encode_cmd_args`, `encode_value`, `encode_bulk_*`).
- `decoder.blood` — bounded, zero-rescan incremental RESP2/RESP3 state-machine `Decoder` (`decode_tape`, `decode_value`, `decode_one`, `decode_one_with`). Handles arbitrary chunk splits (down to 1 byte) in `O(N)` total work, RESP3 streamed strings (`$?` / `;N` / `;0`) and streamed aggregates (`*?`, `%?`, `~?` terminated by `.`), and fast-path single-pass decoding for complete primitives and flat arrays.
- `config.blood` — `TlsMode`, `Config` (with `std.Show` always redacting `password` as `"<REDACTED>"`), `validate_config`, and `Config.from_url` for `redis://` and `rediss://` URIs (IPv4, bracketed IPv6 `[::1]`, percent-decoded userinfo/query, db path, protocol version, and timeouts).
- `transport.blood` — linear `TcpTransport` over `std.sys.Net` (IPv4 and IPv6 via `std.sys.Dns` and `std.sys.IpAddr`), optional TLS 1.3 upgrade via `pkg/tls/io`, deadline-enforced I/O via `std.sys.Poll` + `std.sys.Clock`, and interleaved non-blocking flush for large pipelines (`> 16 KiB` or with a write deadline).
- `client.blood` — linear `Client` (`connect`, `connect_url`, `connect_with_roots`, `connect_with_fd`, `close`), RESP3 `HELLO 3` / RESP2 `AUTH`+`CLIENT SETNAME`+`SELECT` startup handshake, reusable `tx`/`rx` buffers, bounded out-of-band RESP3 push queue (`pop_push`, `next_push`, `queued_pushes`, `dropped_pushes`), and fail-closed framing synchronization.
- `commands.blood` — typed Redis command methods on `Client`: `cmd`, `cmd_raw`, `cmd_strs`, `ping`, `ping_msg`, `echo`, `select`, `dbsize`, `flushdb`, `get`, `get_str`, `get_i64`, `get_f64`, `set`, `set_bytes`, `set_ex`, `set_nx`, `set_with` (`SetOptions`), `mget`, `mget_str`, `mset`, `append`, `getdel`, `incr`, `incr_by`, `incr_by_float`, `decr`, `decr_by`, `del`, `del_many`, `exists`, `expire`, `pexpire`, `ttl`, `pttl`, `persist`, `key_type`, `scan` (`ScanResult`), `hget`, `hget_str`, `hset`, `hdel`, `hlen`, `hgetall`, `hincrby`, `lpush`, `rpush`, `lpop`, `rpop`, `llen`, `lrange`, `sadd`, `srem`, `sismember`, `scard`, `smembers`, `zadd`, `zscore`, `zcard`, `zrange_with_scores` (`ScoredMember`), `publish`, `subscribe`, `unsubscribe`, `multi`, `exec`, `discard_tx`, `watch`, `unwatch`, and `eval`.
- `pubsub.blood` - shared wire framing for Pub/Sub subscription commands and `PING` barriers.
- `pipeline.blood` — linear `Pipeline` that pre-encodes commands directly into a contiguous wire buffer (`std.bytes.Bytes`) as methods are called, executed via `Client.exec_pipeline` (`Vec<Result<Value, ServerError>>`), `Client.exec_pipeline_tape` (zero per-reply allocations into a reusable `RespTape`), or `Client.exec_pipeline_ok`.

## Protocol & Safety Invariants

- **Bounded decoding (`Limits`):** `Decoder` enforces `max_depth` (default `64`, hard ceiling `512`), `max_bulk_len` (default `512 MiB`), `max_aggregate_len` (default `1_048_576`), `max_frame_bytes` (default `64 MiB`), and `max_line_len` (default `64 KiB`) before allocating. Bare `\r` or `\n`, invalid trailers, negative lengths `< -1`, invalid UTF-8 in text frames, malformed verbatim headers, and odd-length streamed maps fail with typed `Error.Protocol(ProtocolError)`.
- **Fail-closed framing:** Any I/O error, timeout, buffer-limit breach, or RESP protocol error marks `Client.is_closed() == true` so a desynchronized socket can never be reused. Server-level command errors (`-` / `!`) return `Error.Server(ServerError)` (or `Result.Err(ServerError)` per pipeline slot) while keeping the connection synchronized and open, except mid-batch Pub/Sub server errors and `SUNSUBSCRIBE` errors after a confirmation (including `NOPERM` on the barrier `PING`), which close the connection.
- **Deadlock-free pipelining:** Pipelines larger than `16 KiB` (or with `write_timeout_ms > 0`) interleave non-blocking reads while writing so send/receive socket buffers cannot deadlock, bounded by `Config.max_pipeline_rx_bytes` (default `64 MiB`).
- **Bounded out-of-band push inbox:** RESP3 `>` push frames arriving during ordinary commands are queued into a bounded `std.VecDeque` (default `1024`, configurable via `Config.max_queued_pushes`), with a cumulative `16 MiB` byte cap, evicting the oldest entry and incrementing `dropped_pushes` when full. Oversized pushes are dropped without evicting existing entries.

## Example

```blood
let client = redis.Client.connect_url("redis://127.0.0.1:6379/0?protocol=3")?
defer client.close()

client.set("greeting", "hello")?
let value = client.get_str("greeting")? // .Some("hello")

let pipe = redis.Pipeline.new()
pipe.incr("visits")
pipe.get("greeting")
let replies = client.exec_pipeline(move pipe)?
```

## Limitations

- Single-connection client; connection pooling (`pkg/pool`), Sentinel discovery, and automatic Cluster `MOVED`/`ASK` slot routing are not yet built in (`ServerError.kind()` exposes parsed `Moved`/`Ask` slot and address for caller-side routing).
- `Client` is a synchronous blocking client (no multiplexed concurrent callers on one connection); use one `Client` per task or a pool.
- TLS 1.3 relies on `pkg/tls` / `pkg/tls/io` (unaudited; supports TLS 1.3 only, no TLS 1.2 or client-cert mTLS yet).
