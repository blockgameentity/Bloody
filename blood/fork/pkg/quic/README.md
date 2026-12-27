# quic

Interoperable QUIC v1 transport (RFC 9000, RFC 9001, RFC 9002, RFC 9221, RFC 9287) for Blood (`namespace quic`), backed by [`libngtcp2`](https://github.com/ngtcp2/ngtcp2), `libngtcp2_crypto_ossl`, and OpenSSL via a narrow C11 shim (`quic_shim.c`) and explicit `quic.Native` FFI bindings.

Zero bespoke cryptography and zero `std.Unsafe` in Blood code: TLS 1.3 handshake, X.509 certificate chain and hostname/IP verification, CSPRNG (`RAND_bytes`), AEAD packet protection, header protection, and 1-RTT key updates are all delegated to OpenSSL and `libngtcp2_crypto_ossl`.

## Layered architecture

1. **Pure RFC 9000 wire primitives (`varint.blood`, `packet.blood`, `types.blood`, no capabilities):**
   - `encode_varint` / `decode_varint` / `varint_len` (RFC 9000 §16, shared directly with HTTP/3 RFC 9114 framing and QPACK).
   - `parse_packet_header` (RFC 9000 §17 long/short header parser with RFC 9287 `fixed_bit` preservation for DCID routing and Version Negotiation).
   - `StreamId` (62-bit validated ID with RFC 9000 §2.1 initiator/direction helpers), `ConnectionId` (0..=20 bytes), `TransportConfig`, `ClientConfig`, `ServerConfig`, `Error`, `Event`, and RFC 9000 §20.1 transport error constants.
2. **Capability-free sans-I/O engine (`conn.blood`, `needs { quic.Native }` only):**
   - Linear `ClientTlsCtx`, `ServerTlsCtx`, and `Connection` handles with zero sockets or clocks.
   - `read_packet`, `write_packet`, `write_packets_batch`, `next_expiry_ns`, `handle_expiry`, `close`, `initiate_key_update`, `write_version_negotiation`.
   - Full stream API: `open_bidi_stream`, `open_uni_stream`, `stream_write`, `stream_finish`, `stream_read`, `stream_reset` (`RESET_STREAM`), `stream_stop_sending` (`STOP_SENDING`), `stream_state`, automatic `MAX_STREAMS` replenishment once a closed remote stream is drained, discarded, or reset by the peer, and coalesced FIFO `next_event`.
   - Unreliable datagrams (RFC 9221): `send_datagram`, `recv_datagram`, `max_datagram_size`.
3. **Live UDP endpoints (`endpoint.blood`, `needs { quic.Native, std.sys.Net, std.sys.Clock, std.sys.Poll }`):**
   - Linear `Client` (`Client.connect`, `stream_write_all`, `stream_read_to_end`, `drive_once`, `flush`, `close`) and multi-connection `Server` (`Server.bind`, DCID demultiplexing across IPv4/IPv6, automatic `< 1200B` Initial filtering, automatic Version Negotiation, `drive_once`, `flush_all`, `close`).
   - Uses batched UDP syscalls (`sendmsg_x` / `recvmsg_x` on macOS, `sendmmsg` / `recvmmsg` on Linux) when backed by `std.sys.Net.Live` with standard MTU (`<= 2048B`), falling back transparently to `std.sys.Net.send_to` / `recv_from` on non-native layers or jumbo payloads.

## Building HTTP/3 on top

[`pkg/http/h3`](../http/h3/README.md) is an HTTP/3 client and server built on this package. To write your own, build on either the sans-I/O `Connection` (for deterministic tests and custom reactors) or the live `Client` / `Server`:

- **Manifest & capabilities:**
  ```blood
  Package {
      name: "h3"
      caps: [.Net, .Clock, .Fs]
      deps: [Dep { name: "quic", allow_ffi: true, caps: [.Net, .Clock, .Fs] }]
  }
  ```
  Program roots wire `provide { quic.Native, std.sys.Net.Live, std.sys.Clock.Live, std.sys.Poll.Live }`.
  The `.Fs` grant is required by `pkg/tls`, which supplies the service-free reference-name parser.
- **ALPN:** Configure `alpn: ["h3"]` on `ClientConfig` and `ServerConfig`; inspect `negotiated_alpn()` after handshake completion.
- **Stream mapping (RFC 9114 §6):**
  - Open unidirectional control + QPACK encoder/decoder streams via `open_uni_stream()` (`2, 6, 10, ...` on client; `3, 7, 11, ...` on server) and classify peer streams via `stream_id.is_unidirectional()` / `stream_id.is_bidirectional()`.
  - Open client request/response streams via `open_bidi_stream()` (`0, 4, 8, ...`).
  - Cancel/abort streams with HTTP/3 application error codes via `stream_reset(id, code)` and `stream_stop_sending(id, code)`; close connections with `close(app_code, reason)`.
  - Reuse `quic.encode_varint`, `quic.decode_varint`, and `quic.varint_len` for HTTP/3 frame headers and QPACK integer prefixes.
  - Enable `TransportConfig { enable_datagrams: true, .. }` for HTTP/3 datagrams (RFC 9297 / WebTransport).

## Native dependency setup

`pkg/quic/package.blood` compiles `quic_shim.c` (`-std=c11 -Wall -Wextra -O2`) and links:

- `libngtcp2` (`>= 1.16`, tested on `1.25.0`)
- `libngtcp2_crypto_ossl`
- OpenSSL `libssl` + `libcrypto` (`>= 3.5` with `SSL_set_quic_tls_cbs`, tested on OpenSSL `4.1.0`)

On Apple Silicon macOS with Homebrew (`brew install libngtcp2 openssl`), headers and libraries under `/opt/homebrew/include` and `/opt/homebrew/lib` are searched automatically. On Linux, install `libngtcp2` (with OpenSSL crypto backend) and OpenSSL 3.5+ into `/usr/include` + `/usr/lib` or `/usr/local/include` + `/usr/local/lib`.

```sh
# Check, lint, and run focused debug & release tests (isolated store DB):
BLOOD_JOBS=2 blood --db /tmp/blood-quic-db check pkg/quic/
BLOOD_JOBS=2 blood --db /tmp/blood-quic-db lint pkg/quic/
BLOOD_JOBS=2 blood --db /tmp/blood-quic-db test pkg/quic/
BLOOD_JOBS=2 blood --db /tmp/blood-quic-db test --release pkg/quic/
```

## Trust boundaries & limitations

- **Trusted native FFI (`allow_ffi: true`):** `quic_shim.c`, `libngtcp2`, `libngtcp2_crypto_ossl`, and OpenSSL run as native C code with host process privileges; Blood does not sandbox foreign C libraries. `package.blood` explicitly enumerates all 36 `blood_quic_*` symbols (no wildcards), all `Native` extern ops are `priv`, and Blood code uses zero `std.Unsafe`.
- **Safe defaults:** `ClientConfig.verify` defaults to `VerifyMode.VerifyPeer` and refuses empty `server_name`. `VerifyMode.InsecureSkipVerify` is an explicit opt-in for local test harnesses only. `ServerConfig.max_connections` defaults to `1024` (must be `>= 1`), `Server` advertises `disable_active_migration`, and unread server events drop oldest once `65_536` are queued.
- **Current scope & limitations:**
  - Targets QUIC v1 (`0x00000001`) over macOS and Linux (Windows `Link` block and Wasm are not supported).
  - Does not yet expose 0-RTT session resumption / early data, client certificates (mTLS), server Retry token issuance, or active client connection migration.
  - `Server` is single-socket, single-threaded event-driven (`drive_once`); callers needing multi-core accept scaling should run multiple `Server` instances or shard connections above `Connection`.
- **Memory safety in `quic_shim.c`:** TX stream queues use fixed-address 64 KiB chunks recycled via a per-connection freelist so pointers held by `ngtcp2` until `acked_stream_data_offset` never move or dangle; completed streams are unlinked and freed once closed and drained.

## Interoperability

- **Interoperability:** Verified bidirectionally over live loopback UDP with real X.509 ECDSA P-256 CA + hostname verification (`ALPN: h3`, concurrent bidi streams, uni control stream, 1 MiB bulk stream, RFC 9221 datagrams, graceful `CONNECTION_CLOSE`) against **Quinn 0.11.12** (`rustls 0.23.48` + `ring 0.17.14` + `tokio 1.54.1`) in both directions (`Blood Client -> Quinn Server` and `Quinn Client -> Blood Server`).
