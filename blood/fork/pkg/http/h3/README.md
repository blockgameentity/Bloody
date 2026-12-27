# http.h3

Pure-Blood HTTP/3 (RFC 9114), QPACK header compression (RFC 9204), and HTTP/3 Datagrams (RFC 9297) client and server (`namespace http.h3`) layered cleanly over `pkg/quic`.

All HTTP/3 framing, QPACK encoding/decoding (99-entry static table, dynamic table with FIFO eviction and blocked-stream tracking, RFC 7541 Appendix B Huffman codec), header/message validation, and protocol state transitions are implemented in pure Blood with zero `std.Unsafe`; QUIC v1 transport and TLS 1.3 delegate to `pkg/quic`.

## Layered architecture

1. **Wire framing & header validation (`types.blood`, `frame.blood`, `validate.blood`, no capabilities):**
   - RFC 9114 §7 frame headers and `DATA`, `HEADERS`, `SETTINGS`, `GOAWAY`, `CANCEL_PUSH`, `MAX_PUSH_ID`, and GREASE/unknown frame handling, reusing `quic.encode_varint` / `quic.decode_varint` / `quic.varint_len`.
   - Strict RFC 9114 §7.2.4 `SETTINGS` validation (rejects duplicate IDs, forbidden HTTP/2 setting IDs `0x02..=0x05`, and invalid boolean values; skips unknown/GREASE IDs).
   - RFC 9297 §2.1 HTTP/3 Datagram quarter-stream-ID framing (`encode_h3_datagram` / `decode_h3_datagram`).
   - RFC 9114 §4.1–§4.3 & RFC 9110 §5.5 request/response/trailer header validation (pseudo-header order and completeness, standard and extended `CONNECT`, lowercase `tchar` names, forbidden connection-specific headers, `101` rejection, `content-length` consistency).
2. **QPACK & Huffman (`qpack.blood`, `huffman.blood`, no capabilities with explicit key):**
   - Complete 99-entry RFC 9204 Appendix A static table with O(1)-dispatched lookup for common pseudo-headers and status codes.
   - Full RFC 9204 dynamic table (ring buffer, FIFO eviction, Required Insert Count wrap encoding/decoding, pre-base and post-base indexing, encoder stream instructions, decoder stream `SectionAck` / `StreamCancel` / `InsertCountIncrement`, and blocked-stream signaling). `QpackEncoder.with_key` is capability-free, while `QpackEncoder.new` draws a 128-bit `SipKey` from `std.sys.Random` for its `std.SecureMap` stream-reference index.
   - Fast 12-bit lookup table RFC 7541 Appendix B Huffman decoder (4-step 64-bit word path + canonical long-code fallback, strict EOS and padding validation) delegating to `http.hpack_huffman_decode`, paired with a table-driven Huffman encoder.
3. **Pure protocol state machine & sans-I/O `Connection` (`state.blood`, `conn.blood`):**
   - `State` transitions are capability-free and directly unit-testable against raw byte streams, 1-byte fragmentation, and malformed wire inputs (`State.with_key` is capability-free; `State.new` requires `std.sys.Random`).
   - `Connection` wraps `quic.Connection` for deterministic in-memory tests and custom event loops. `Connection.client_with_tls_and_key` / `server_with_tls_and_key` take an explicit `SipKey` with `needs { quic.Native }` only, while `client_with_tls` / `server_with_tls` also require `std.sys.Random`.
4. **Live UDP `Client` and multi-connection `Server` (`endpoint.blood`, `needs { quic.Native, std.sys.Net, std.sys.Clock, std.sys.Poll, std.sys.Random }`):**
   - `Client`: ALPN `"h3"` verification, opening critical uni streams + `SETTINGS`, pipelined/multiplexed `send_request` / `send_request_bytes` + `recv_response` (out-of-order safe, automatic buffer recycling), synchronous `request`, streaming `send_headers` / `send_data` / `send_trailers`, `recycle_buf`, `send_goaway`, `cancel_stream`, and RFC 9297 `send_datagram`. Combined tracked client streams (including streams with queued flow-controlled uploads) are capped at 4,096.
   - `Server`: multi-connection UDP HTTP/3 server over `quic.Server`, sharing the identical `State` engine per connection, with coalesced `send_response`, zero-copy slice `send_response_bytes`, and bounded per-connection `recycle_buf`. `Server.bind` and `Server.drive_once` require `std.sys.Random` to seed `Server.conns` and each connection's `State` with a fresh `SipKey`.

## Verification commands

```sh
# Stage once (isolated DB), then check, lint, and run debug + release tests:
BLOOD_JOBS=2 blood --db /tmp/blood-h3-db load --stage-only .
BLOOD_JOBS=2 blood --db /tmp/blood-h3-db check pkg/http/h3/
BLOOD_JOBS=2 blood --db /tmp/blood-h3-db lint pkg/http/h3/
BLOOD_JOBS=2 blood --db /tmp/blood-h3-db test pkg/http/h3/
BLOOD_JOBS=2 blood --db /tmp/blood-h3-db test --release pkg/http/h3/
```

## Trust boundaries & limitations

- **Dependency trust boundary:** `pkg/http/h3` declares `Dep { name: "http", caps: [.Clock, .Fs, .Net, .Process, .Random, .Scheduler] }` (reusing pure helpers `http.hpack_huffman_decode`, `http.is_tchar`, `http.token_end`, `http.is_valid_host`, `http.is_valid_userinfo`, `http.is_forbidden_trailer`, `http.read_deadline`, and `http.h2.parse_status_bytes`; no `needs {}` calls against `http`) and `Dep { name: "quic", allow_ffi: true, caps: [.Net, .Clock, .Fs] }`. All HTTP/3 and QPACK code in `pkg/http/h3` is pure Blood with zero `std.Unsafe` and zero bespoke cryptography; QUIC v1 and TLS 1.3 execute inside `pkg/quic` (`libngtcp2` + OpenSSL).
- **Header representation:** `Header.name` and `Header.value` are stored as UTF-8 `str` (leveraging Blood's 23-byte inline SSO and zero-copy `.rodata` static table entries). Non-UTF-8 `obs-text` (`0x80..=0xFF`) octets in header values are rejected with `Error.MessageError`.
- **Server push:** Client never advertises `MAX_PUSH_ID` and rejects unsolicited server push streams with `H3_ID_ERROR`; server rejects client-opened push streams with `H3_STREAM_CREATION_ERROR`. Server push initiation is not implemented.
- **Priorities & 0-RTT:** RFC 9218 Extensible Priorities scheduling and 0-RTT early-data requests are not yet implemented (unknown/priority frames are safely ignored per RFC 9114 §7.2.8).
- **Dynamic QPACK encoder defaults:** The encoder defaults to static-only mode (`encoder_max_table_capacity: 0`, zero stream blocking, maximum universal compatibility). Callers can opt into dynamic-table insertion by setting `Config.encoder_max_table_capacity` and `Config.encoder_max_blocked_streams`; the decoder always supports whatever `Config.settings.qpack_max_table_capacity` and `qpack_blocked_streams` are advertised.
- **Single-threaded server reactor:** `Server` inherits `quic.Server`'s single-socket, single-threaded `drive_once` event loop. Workloads needing multi-core CPU scaling across many simultaneous connections should shard connections across multiple `Server` instances or worker threads above `Connection`.
- **Platform scope:** Inherits `pkg/quic`'s macOS and Linux target support (Windows and Wasm are not supported).

## Interoperability

- **Bidirectional interoperability:** Verified over isolated loopback UDP with real ECDSA P-256 X.509 CA + hostname verification (`localhost`, ALPN `h3`, 8 concurrent multiplexed GETs, POST with custom headers + body + client/server trailers, 1 MiB download, GREASE frame skipping, graceful close) against **Rust `h3 0.0.8` + `h3-quinn 0.0.10` + `quinn 0.11.12` + `rustls 0.23`** in both directions (`Blood Client -> Rust Server` and `Rust Client -> Blood Server`).
