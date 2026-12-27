# otel

Pure-Blood OpenTelemetry core distributed tracing SDK and OTLP trace codecs (`namespace otel`).
Zero `unsafe`, zero C FFI; builds on `std` and `pkg/proto` (`deps: [proto]`).

For OTLP/HTTP export, `http.ClientHeaders` propagation adapters, and the `std.Log` sink, see [`pkg/otel/http`](http/) (`otel.http`).

## What is included

- **Identifiers & context (`id.blood`)**:
  - Reuses non-zero `std.log.TraceId`, `std.log.SpanId`, and `std.log.SpanContext` directly (no duplicate ID types or invalid-ID sentinels).
  - `TRACE_FLAG_SAMPLED` (`0x01`) and `TRACE_FLAG_RANDOM` (`0x02`), W3C `TraceState` (32-entry cap, vendor/tenant validation, update-to-front, delete, `TraceState.wire_len`, `TraceState.push_header`, `TraceState.to_header`), always-valid `TraceContext` (`span` + `trace_state`), and fast SplitMix64 `IdGenerator` (`IdGenerator.from_random` seeded once from `std.sys.Random`, or deterministic `IdGenerator.seeded`).
- **W3C propagation (`propagate.blood`)**:
  - W3C Trace Context `traceparent` delegated to `std.log.SpanContext` (`parse_traceparent`, `to_traceparent`, stack-only zero-alloc `to_traceparent_bytes`; version `00` preserves all 8 flag bits including `0x02`, future versions `01..=fe` mask flags to `0x01` per Level 1), `tracestate` (`parse_tracestate`, `parse_tracestate_bytes`), and `extract_trace_context_from_str`.
  - W3C Baggage (`Baggage`, `parse_baggage`, `Baggage.Parser` (`new`, `feed`, `finish`) for cumulative multi-header raw-byte parsing, percent-encoding/decoding, properties, 180-entry / 8 KiB limits).
  - `http.ClientHeaders` adapters live in [`pkg/otel/http`](http/) (`otel.http`).
- **Head-based sampling (`sampler.blood`)**:
  - Compact 48-byte `Copy` `Sampler` with precomputed 56-bit thresholds (zero heap allocation, zero dynamic dispatch): `Sampler.always_on`, `Sampler.always_off`, `Sampler.trace_id_ratio`, `Sampler.parent_based`, and `Sampler.parent_based_with`.
- **Spans, limits & bounded batching (`span.blood`, `attribute.blood`)**:
  - `Tracer` (`start_span`, `start_root`, `start_now`) and `Span` (`set_attribute`, `set_str`, `set_int`, `set_float`, `set_bool`, `add_event`, `record_error`, `add_link`, `set_status`, `finish`, `finish_now`).
  - Non-recording spans incur zero heap allocations (except cloning a non-empty parent `trace_state` when propagating) and skip `Clock.wall()` on `start_now`.
  - OTel `SpanLimits` (128 attributes/events/links defaults, in-place attribute key updates without dropping, UTF-8 code-point boundary truncation, dropped counters) and OTel status precedence (`Ok` locks status).
  - Bounded FIFO `BatchProcessor` (`std.VecDeque`, default 2048 queue / 512 batch, drop-newest on overflow, unsampled filtering, `BatchStats`), thread-safe `SharedBatchProcessor` (`std.sync.Shared<std.sync.Mutex<BatchProcessor>>`), and `MemoryExporter`.
- **Shared OTLP config & env helpers (`config.blood`)**:
  - `Compression { Identity, Gzip }` with `Compression.parse` (accepts `"none"` and `"gzip"`, ASCII case-insensitive).
  - `Header` (`name: str`, `value: std.Redacted<str>`, redacted in `std.Show`).
  - `parse_headers_env` (strict comma-separated `key=value` parser with static error messages that never echo secrets, literal `+`, raw UTF-8 fallback on malformed `%` or non-UTF-8 decoded bytes), `parse_timeout_env` (positive decimal milliseconds, rejecting `0` and values above `std.i64.MAX / 1_000_000`), and `resource_from_env` (`OTEL_SERVICE_NAME` and lenient `OTEL_RESOURCE_ATTRIBUTES`).
- **Interoperable OTLP trace codecs (`trace_proto.blood`, `trace_json.blood`)**:
  - Single-pass OTLP/Protobuf v1.x encoder and decoder over `pkg/proto` (`encode_spans_proto`, `encode_spans_proto_into`, `encode_export_trace_request`, `decode_export_trace_request`, `decode_export_trace_response`), including proto3 `oneof` default preservation (`false`, `0`, `0.0`, `""`), OTLP v1.3+ `Span.flags` remote bits, multi-scope `ScopeSpans` grouping, and `ExportTraceResponse` / `TracePartialSuccess` (OTLP `ExportTracePartialSuccess`).
  - OTLP/JSON v1.x encoder and response decoder (`encode_spans_json`, `encode_spans_json_into`, `decode_export_trace_response_json`) with lowerCamelCase keys, lowercase hex trace/span IDs, quoted int64/fixed64 timestamps, standard base64 `bytesValue`, and `ExportTraceResponse` / `TracePartialSuccess` decoding (supporting both quoted Proto3 int64 strings and JSON integers for `rejectedSpans`).

## Quick start

```blood
let res: otel.Resource = otel.Resource.with_service_name("checkout-api")
let tracer: otel.Tracer = otel.Tracer.new(otel.TracerConfig {
    scope: otel.Scope.new("checkout.http", "1.0.0"),
    sampler: otel.Sampler.parent_based(otel.SampleRule.ratio(0.25)),
})?
let batch: otel.BatchProcessor = otel.BatchProcessor.new(res, otel.BatchConfig.default())

let parent: Option<otel.TraceContext> = otel.extract_trace_context_from_str(traceparent, tracestate)
let span: otel.Span = tracer.start_now("POST /orders", .Server, parent)
span.set_str("http.request.method", "POST")
span.set_int("http.response.status_code", 201i64)
span.set_status(.Ok)
if span.finish_now() is .Some(done) {
    let _ = batch.on_end(move done)
}

let sink: otel.MemoryExporter = otel.MemoryExporter.new()
sink.export(batch.take_batch(0u64))
```

To export batches over OTLP/HTTP or inject/extract directly on `http.ClientHeaders`, use [`pkg/otel/http`](http/) (`otel.http`).

## Capabilities

- Production package declares `caps: [.Clock, .Env, .Random]` and `deps: [proto]`; tests add `test_caps: [.Scheduler]`. All pure ID, W3C propagation, sampling, span recording, batching, config parsing, and OTLP protobuf/JSON codecs need no host services (`needs {}`).
- `IdGenerator.from_random` / `Tracer.new` need `std.sys.Random`; `start_now` / `finish_now` need `std.sys.Clock`; `resource_from_env` needs `std.sys.Env`.

## Tests

```sh
blood check pkg/otel/
blood lint pkg/otel/
blood test pkg/otel/
blood test --release pkg/otel/
```

## Scope & limitations

- **Tracing only**: OTLP Metrics and Logs signals are not yet implemented in core `pkg/otel`.
- **Transport**: Core `pkg/otel` contains no network transport. OTLP/HTTP export, retries, and `http.ClientHeaders` adapters live in [`pkg/otel/http`](http/) (`otel.http`).
- **Batch scheduling**: `BatchProcessor` and `SharedBatchProcessor` provide explicit `should_flush`, `take_batch`, `take_batch_into`, and `take_batch_up_to_into` primitives rather than spawning a hidden background thread; callers running periodic background export drive `SharedBatchProcessor` from their own `std.tasks` scope.
- **Propagation**: W3C Trace Context and W3C Baggage are supported; legacy B3 / Jaeger header formats are not included.
- **Sampling**: Built-in head-based samplers (`AlwaysOn`, `AlwaysOff`, `TraceIdRatio`, `ParentBased`); dynamic trait-object custom samplers and tail-based sampling are not included.
