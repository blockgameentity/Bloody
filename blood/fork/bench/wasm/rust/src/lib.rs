// bench/wasm/rust/src/lib.rs — the Rust half of the `wasm32-unknown-unknown` duel.
//
// Built as a `cdylib` for `wasm32-unknown-unknown` with `-C opt-level=3 -C lto=fat
// -C codegen-units=1 -C panic=abort -C strip=symbols -C target-feature=+simd128`
// (see `rust/.cargo/config.toml` and `README.md`), so the crates compile with whatever
// wasm SIMD paths they have.
//
// Every export has the same shape as the Blood twin: `(ptr, len, seed, iters) -> u64`,
// one call runs the kernel `iters` times and folds a per-call checksum with the iteration
// index, so no optimizer can hoist the work out of the loop.
//
// The fold is bit-identical to `bench/wasm/blood/bench.blood` (see `README.md`):
//   P    = 0x100000001b3, FNV0 = 0xcbf29ce484222325
//   mix(h, v)     = (h ^ v) * P                         (wrapping)
//   fold_bytes(h, b) = every byte: h = (h ^ b) * P
//   fold_digest(d)   = h = FNV0; every digest byte i: h = (h ^ d[i]) * mix(P, i)
//   outer            = h = 0; for i in 0..iters: h = h * P ^ (call_checksum ^ seed ^ i)

use std::alloc::{alloc, dealloc, Layout};

use aho_corasick::{AhoCorasick, MatchKind};
use serde::Deserialize;

const P: u64 = 0x100000001b3;
const FNV0: u64 = 0xcbf29ce484222325;
/// One rejection answer for every kernel, matching the Blood twin's sentinel.
const REJECTED: u64 = 0xdead_beef_dead_beef;

#[inline]
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(P)
}

fn fold_bytes(h0: u64, bytes: &[u8]) -> u64 {
    let mut h = h0;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(P);
    }
    h
}

fn fold_digest(d: &[u8; 32]) -> u64 {
    let mut h = FNV0;
    for i in 0..32usize {
        h = (h ^ d[i] as u64).wrapping_mul(mix(P, i as u64));
    }
    h
}

fn drive(data: &[u8], seed: u32, iters: u32, one: fn(&[u8]) -> u64) -> u64 {
    let mut h = 0u64;
    for i in 0..iters as u64 {
        h = h.wrapping_mul(P) ^ (one(data) ^ seed as u64 ^ i);
    }
    h
}

// ── CSV: one RFC 4180 walk, shared by the span and count kernels ──────────────────────────────
//
// Field kinds are the Blood twin's `Quoting`: 0 Plain, 1 Quoted, 2 Escaped. A quoted field's
// span excludes its outer quotes, and `Escaped` means the quoted text contained a doubled quote.

trait CsvSink {
    fn field(&mut self, start: u64, end: u64, kind: u64);
    fn row(&mut self, fields: u64);
}

struct NullSink;

impl CsvSink for NullSink {
    #[inline]
    fn field(&mut self, _start: u64, _end: u64, _kind: u64) {}
    #[inline]
    fn row(&mut self, _fields: u64) {}
}

fn csv_walk(data: &[u8], sink: &mut impl CsvSink) -> (u64, u64) {
    let n = data.len();
    let mut i = 0usize;
    let mut rows = 0u64;
    let mut fields = 0u64;
    let mut row_fields = 0u64;
    while i < n {
        // A record that begins with a terminator is blank: no fields.
        if data[i] == b'\n' || data[i] == b'\r' {
            if data[i] == b'\r' && i + 1 < n && data[i + 1] == b'\n' {
                i += 1;
            }
            i += 1;
            rows += 1;
            fields += row_fields;
            sink.row(row_fields);
            row_fields = 0;
            continue;
        }
        let start = i as u64;
        if data[i] == b'"' {
            i += 1;
            let inner = i as u64;
            let mut end = n as u64;
            let mut escaped = false;
            loop {
                if i >= n {
                    break;
                }
                if data[i] == b'"' {
                    if i + 1 < n && data[i + 1] == b'"' {
                        escaped = true;
                        i += 2;
                        continue;
                    }
                    end = i as u64;
                    i += 1;
                    break;
                }
                i += 1;
            }
            sink.field(inner, end, if escaped { 2 } else { 1 });
            while i < n && data[i] != b',' && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
        } else {
            while i < n && data[i] != b',' && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            sink.field(start, i as u64, 0);
        }
        row_fields += 1;
        if i < n && data[i] == b',' {
            i += 1;
            continue;
        }
        if i < n && data[i] == b'\r' {
            i += 1;
        }
        if i < n && data[i] == b'\n' {
            i += 1;
        }
        rows += 1;
        fields += row_fields;
        sink.row(row_fields);
        row_fields = 0;
    }
    if row_fields > 0 {
        rows += 1;
        fields += row_fields;
        sink.row(row_fields);
    }
    (rows, fields)
}

// ── 1. csv_parse: the Blood `SpanFold` sink, fold for fold ───────────────────────────────────

/// `SpanFold`, field for field: hash (len, kind) per field, then `row.fields` per row.
struct SpanFold {
    hash: u64,
    rows: u64,
    fields: u64,
    bad: u64,
}

impl CsvSink for SpanFold {
    #[inline]
    fn field(&mut self, start: u64, end: u64, kind: u64) {
        self.hash = mix(mix(self.hash, end - start), kind);
        self.fields += 1;
    }
    #[inline]
    fn row(&mut self, n_fields: u64) {
        self.rows += 1;
        self.hash = mix(self.hash, n_fields);
        if n_fields != 5 {
            self.bad += 1;
        }
    }
}

fn one_csv_parse(data: &[u8]) -> u64 {
    let mut sink = SpanFold {
        hash: FNV0,
        rows: 0,
        fields: 0,
        bad: 0,
    };
    let _ = csv_walk(data, &mut sink);
    mix(mix(mix(sink.hash, sink.rows), sink.fields), sink.bad)
}

// ── 2. csv_count: quote-aware row and field counting, no spans ────────────────────────────────

fn one_csv_count(data: &[u8]) -> u64 {
    let (rows, fields) = csv_walk(data, &mut NullSink);
    mix(rows * 1_000_003 + fields, rows)
}
// ── 3. regex_teddy: aho-corasick, leftmost-longest, non-overlapping ───────────────────────────

const NEEDLES: [&str; 16] = [
    "GET /api/v1/users",
    "POST /api/v1/orders",
    "401 Unauthorized",
    "500 Internal Server Error",
    "timeout after",
    "connection reset",
    "cache miss",
    "TLS handshake",
    "rate limit",
    "permission denied",
    "not found",
    "invalid token",
    "cold start",
    "queue depth",
    "heap grow",
    "checksum mismatch",
];

fn one_regex_teddy(data: &[u8]) -> u64 {
    let ac = match AhoCorasick::builder()
        .match_kind(MatchKind::LeftmostLongest)
        .build(NEEDLES)
    {
        Ok(ac) => ac,
        Err(_) => return REJECTED,
    };
    let mut h = FNV0;
    let mut count = 0u64;
    for m in ac.find_iter(data) {
        h = mix(
            mix(mix(h, m.start() as u64), (m.end() - m.start()) as u64),
            m.pattern().as_usize() as u64,
        );
        count += 1;
    }
    mix(mix(h, count), data.len() as u64)
}

// ── 4. json_ndjson: serde_json over borrowed `&str` fields (zero copy, no escapes) ────────────

#[derive(Deserialize)]
struct Rec<'a> {
    id: u64,
    ts: u64,
    level: &'a str,
    msg: &'a str,
    lat: u64,
}

fn level_code(s: &str) -> u64 {
    match s {
        "info" => 1,
        "warn" => 2,
        "error" => 3,
        "debug" => 4,
        _ => 5,
    }
}

fn json_fold(h0: u64, rec: &Rec<'_>) -> u64 {
    mix(
        fold_bytes(mix(h0, rec.id), rec.msg.as_bytes()),
        mix(rec.ts, rec.lat),
    )
}

fn one_json_ndjson(data: &[u8]) -> u64 {
    let mut h = FNV0;
    let mut records = 0u64;
    let mut sum_id = 0u64;
    let mut sum_lat = 0u64;
    let mut levels = 0u64;
    for line in data.split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        let rec: Rec = match serde_json::from_slice(line) {
            Ok(rec) => rec,
            Err(_) => return REJECTED,
        };
        h = json_fold(h, &rec);
        records += 1;
        sum_id = sum_id.wrapping_add(rec.id);
        sum_lat = sum_lat.wrapping_add(rec.lat);
        levels += level_code(rec.level);
    }
    mix(mix(mix(mix(h, records), sum_id), sum_lat), levels)
}

// ── 5 & 6. blake3 / sha256 over the same 4 MiB ────────────────────────────────────────────────

fn one_blake3(data: &[u8]) -> u64 {
    let d = blake3::hash(data);
    fold_digest(d.as_bytes())
}

fn one_sha256(data: &[u8]) -> u64 {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    let out = hasher.finalize();
    let mut d = [0u8; 32];
    d.copy_from_slice(&out);
    fold_digest(&d)
}

// ── allocator ABI (the only `unsafe`: `std::alloc` plus the raw slice the host fills) ─────────

#[unsafe(no_mangle)]
pub extern "C" fn bench_alloc(len: u32) -> u32 {
    let layout = match Layout::from_size_align(len.max(1) as usize, 16) {
        Ok(layout) => layout,
        Err(_) => return 0,
    };
    // SAFETY: `layout` has non-zero size and a real alignment; the host writes only within
    // `len` bytes and hands the same pointer back to `bench_free`.
    unsafe { alloc(layout) as u32 }
}

#[unsafe(no_mangle)]
pub extern "C" fn bench_free(ptr: u32, len: u32) {
    if ptr == 0 {
        return;
    }
    let layout = match Layout::from_size_align(len.max(1) as usize, 16) {
        Ok(layout) => layout,
        Err(_) => return,
    };
    // SAFETY: `ptr` came from `bench_alloc(len)` and is freed exactly once.
    unsafe { dealloc(ptr as *mut u8, layout) }
}

fn slice<'a>(ptr: u32, len: u32) -> &'a [u8] {
    // SAFETY: the host owns linear memory and passes a pointer/length pair it just filled.
    unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) }
}

// ── the six exports ──────────────────────────────────────────────────────────────────────────

#[unsafe(no_mangle)]
pub extern "C" fn b_bench_csv_parse(ptr: u32, len: u32, seed: u32, iters: u32) -> u64 {
    drive(slice(ptr, len), seed, iters, one_csv_parse)
}

#[unsafe(no_mangle)]
pub extern "C" fn b_bench_csv_count(ptr: u32, len: u32, seed: u32, iters: u32) -> u64 {
    drive(slice(ptr, len), seed, iters, one_csv_count)
}

#[unsafe(no_mangle)]
pub extern "C" fn b_bench_regex_teddy(ptr: u32, len: u32, seed: u32, iters: u32) -> u64 {
    drive(slice(ptr, len), seed, iters, one_regex_teddy)
}

#[unsafe(no_mangle)]
pub extern "C" fn b_bench_json_ndjson(ptr: u32, len: u32, seed: u32, iters: u32) -> u64 {
    drive(slice(ptr, len), seed, iters, one_json_ndjson)
}

#[unsafe(no_mangle)]
pub extern "C" fn b_bench_blake3(ptr: u32, len: u32, seed: u32, iters: u32) -> u64 {
    drive(slice(ptr, len), seed, iters, one_blake3)
}

#[unsafe(no_mangle)]
pub extern "C" fn b_bench_sha256(ptr: u32, len: u32, seed: u32, iters: u32) -> u64 {
    drive(slice(ptr, len), seed, iters, one_sha256)
}

/// Keep-alive anchor with the same tag as the Blood twin.
#[unsafe(no_mangle)]
pub extern "C" fn b_bench_root(flag: u32) -> u32 {
    let one = [0u8];
    if flag == 0x424c_4431 {
        let _ = b_bench_csv_parse(one.as_ptr() as u32, 1, 0, 1);
        let _ = b_bench_csv_count(one.as_ptr() as u32, 1, 0, 1);
        let _ = b_bench_regex_teddy(one.as_ptr() as u32, 1, 0, 1);
        let _ = b_bench_json_ndjson(one.as_ptr() as u32, 1, 0, 1);
        let _ = b_bench_blake3(one.as_ptr() as u32, 1, 0, 1);
        let _ = b_bench_sha256(one.as_ptr() as u32, 1, 0, 1);
    }
    0x424c_4431
}