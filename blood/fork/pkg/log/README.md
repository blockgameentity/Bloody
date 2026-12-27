# log

Standard-library-only structured logging and tracing sinks and combinators for `std.Log` (`Ring`, `Stderr`, `File`, `Filter`, `Filter.By`, `With`), with no external dependencies or FFI. The package declares `caps: [.Clock, .Env, .Fs, .Stdio]`: every sink needs `.Clock`, `File` also needs `.Fs`, `Stderr` needs `.Stdio`, and `Filter.Spec.from_env` needs `.Env`.

The optional async-batched OTLP/HTTP Protobuf exporter lives in the separate [`pkg/otel/http`](../otel/http/) package (`otel.http`), which needs `.Net` and more for its `http` dependency (alongside `otel`, `log`, `proto`, and `schedule`), so this root package stays dependency-free and never needs `.Net`.

## Public types and layers

- `Ring` / `Ring.Buffer` — bounded in-memory sink and its embeddable buffer handle (`new`, `with_min_level`, `len`, `cap`, `dropped`, `clear`, `snapshot`, `drain`, `close`)
- `Stderr` / `Stderr.Config` / `Stderr.Format` / `Stderr.Control` — stderr sink, its configuration, line format, and `Stderr.dropped()` control surface
- `File` / `File.Config` / `File.Control` — append-mode JSONL file sink with rotation, `create_parent_dir`, `File.dropped()`, and `File.clear()`
- `Filter`, `Filter.Spec`, `Filter.Rule`, `Filter.By` — minimum-level and prefix filtering layers plus `Filter.Spec.with_rule` / `Filter.Spec.from_env`
- `With` — prepends static contextual fields to inner events and spans
- `Record.Kind`, `OwnedRecord`, `OwnedField`, `OwnedValue` — owned record model
- `SpanTracker`, `SpanTracker.Meta`, `SpanTracker.Active`, `SpanTracker.Preflight`, `SpanTracker.IdGen` - active-span tracking (1024-span cap) and process-unique ID generation for `std.Log` sinks

## Files

- `record.blood`, `format.blood` — structured log records and formatting
- `ring.blood`, `stderr.blood`, `file.blood` — in-memory ring, stderr, and JSONL file sinks
- `filter.blood`, `with.blood` — filtering and contextual field combinators
- `span.blood` - active-span tracking and process-unique span/trace ID generation

## Tests

```sh
blood check pkg/log/
blood test pkg/log/
```
