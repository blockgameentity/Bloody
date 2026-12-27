#!/usr/bin/env node
// bench/wasm/run.mjs — the honest Blood-vs-Rust wasm32 duel.
//
// Runs identically under `bun` (JSC) and `node` (V8):
//   bun  bench/wasm/run.mjs
//   node bench/wasm/run.mjs
//
// What it enforces before any number is printed (see README.md "Anti-cheat gates"):
//   1. fixtures are byte-identical to their pinned SHA-256 (regenerated deterministically if absent)
//   2. every module has zero host imports and no `name` custom section (both stripped)
//   3. the two modules are different binaries: identical SHA-256 refuses the run
//   4. every module exports the same six kernels plus an allocator
//   5. each module's payload checksum equals the pinned value, and equals the other module's
//   6. every timed sample's folded checksum is recomputed from the pinned payload and compared
//   7. 10x iters costs 10x time (8.5..11.5) for each module, so nothing was hoisted or cached
//
// Sizes are measured on the exact bytes that executed: raw, and `gzip -9 -n` (Apple gzip 487 today).

import { createHash, randomBytes } from 'node:crypto';
import { readFileSync, writeFileSync, existsSync, mkdirSync, renameSync, rmSync, realpathSync, lstatSync } from 'node:fs';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';

const HERE = dirname(fileURLToPath(import.meta.url));
const RUNTIME = typeof Bun !== 'undefined' ? 'bun (jsc)' : 'node (v8)';
const now = () => performance.now();

const P = 0x100000001b3n;
const MASK = (1n << 64n) - 1n;
/** wasm i64 results cross into JS as *signed* BigInt; every kernel returns a u64. */
const u64 = (v) => BigInt.asUintN(64, BigInt(v));

// ── the fold both sides implement (bench/wasm/blood/bench.blood header) ────────────────────────
function foldFrom(payload, seed, iters) {
  let h = 0n;
  for (let i = 0n; i < BigInt(iters); i++) h = ((h * P) & MASK) ^ ((payload ^ seed ^ i) & MASK);
  return h & MASK;
}

// ── fixture generation (deterministic, one exact-size buffer, no giant strings) ────────────────
const NEEDLES = [
  'GET /api/v1/users', 'POST /api/v1/orders', '401 Unauthorized', '500 Internal Server Error',
  'timeout after', 'connection reset', 'cache miss', 'TLS handshake', 'rate limit',
  'permission denied', 'not found', 'invalid token', 'cold start', 'queue depth', 'heap grow',
  'checksum mismatch',
];
const LEVELS = ['info', 'warn', 'error', 'debug'];
const FILLER = ['amber', 'birch', 'cedar', 'dune', 'ember', 'fern', 'gale', 'harbor', 'iris', 'juno'];

const CSV_ROWS = 18000;
const NDJSON_ROWS = 64000;
const REGEX_LINES = 50609;

function csvLine(i) {
  const d2 = String(i % 100).padStart(2, '0');
  return `${i},"name, ${i % 997}","say ""hi"" ${i % 13}",note-${i % 250},${i % 1000}.${d2}\r\n`;
}
function regexLine(i) {
  const mm = String(i % 60).padStart(2, '0');
  const ss = String((i * 7) % 60).padStart(2, '0');
  const ms = String((i * 13) % 1000).padStart(3, '0');
  const level = LEVELS[i % 4];
  const fill = `${FILLER[i % 10]} ${FILLER[(i * 3) % 10]} ${FILLER[(i * 7) % 10]} ${FILLER[(i * 11) % 10]}`;
  const hit = i % 37 === 0 ? `${NEEDLES[(i / 37) % 16]} ` : '';
  return `2026-12-09T10:${mm}:${ss}.${ms}Z level=${level} svc=api-${i % 17} msg=${fill} ${hit}dur=${i % 500}ms id=${i}\n`;
}
function ndjsonLine(i) {
  const level = LEVELS[i % 4];
  const msg = `${FILLER[i % 10]} ${FILLER[(i * 3) % 10]} ${FILLER[(i * 7) % 10]} ${FILLER[(i * 11) % 10]} ${FILLER[(i * 13) % 10]} #${i % 977}`;
  return `{"id":${i},"ts":${1765000000 + i},"level":"${level}","msg":"${msg}","lat":${100 + (i % 4000)}}\n`;
}

function buildText(lines) {
  // A generator can be walked once: materialize before the two passes (length, then bytes).
  const all = [...lines];
  let n = 0;
  for (const s of all) n += s.length;
  const b = Buffer.allocUnsafe(n);
  let at = 0;
  for (const s of all) { b.write(s, at, 'latin1'); at += s.length; }
  return b;
}

function* csvLines() { yield 'id,name,city,note,amount\r\n'; for (let i = 0; i < CSV_ROWS; i++) yield csvLine(i); }
function* regexLines() { for (let i = 0; i < REGEX_LINES; i++) yield regexLine(i); }
function* ndjsonLines() { for (let i = 0; i < NDJSON_ROWS; i++) yield ndjsonLine(i); }

function buildRand4mb() {
  const b = Buffer.allocUnsafe(4194304);
  let s = 0x9e3779b97f4a7c15n;
  for (let i = 0; i < 524288; i++) {
    s = (s ^ (s >> 12n)) & MASK; s = (s ^ (s << 25n)) & MASK; s = (s ^ (s >> 27n)) & MASK;
    b.writeBigUInt64LE((s * 0x2545f4914f6cdd1dn) & MASK, i * 8);
  }
  return b;
}

const sha256 = (b) => createHash('sha256').update(b).digest('hex');

const FIXTURES = {
  'csv_18k.csv': { build: () => buildText(csvLines()) },
  'rand_4mb.bin': { build: buildRand4mb },
  'regex_corpus.txt': { build: () => buildText(regexLines()) },
  'ndjson_64k.ndjson': { build: () => buildText(ndjsonLines()) },
};

// SHA256SUMS: one `<64 hex>  <name>` line per fixture. A malformed line or a repeated name refuses the
// run, so a second, conflicting pin can never shadow the first.
function readSums(sumsPath) {
  const out = {};
  for (const line of readFileSync(sumsPath, 'utf8').split('\n')) {
    if (!line) continue;
    const m = /^([0-9a-f]{64})\s+(\S+)$/.exec(line);
    if (!m) throw new Error(`${sumsPath}: malformed line: ${line}`);
    if (out[m[2]]) throw new Error(`${sumsPath}: duplicate entry for ${m[2]}`);
    out[m[2]] = m[1];
  }
  return out;
}

// Outside --freeze every fixture must match its pin. Under --freeze the fixtures are rebuilt from
// their deterministic generators (never read from a possibly edited cache) and nothing is written
// here: `publishFreeze` writes fixtures and pins only after the whole run has passed.
function ensureFixtures(dir, freeze) {
  mkdirSync(dir, { recursive: true });
  const sumsPath = join(dir, 'SHA256SUMS');
  const out = {};
  if (freeze) {
    for (const [name, spec] of Object.entries(FIXTURES)) out[name] = spec.build();
    return out;
  }
  if (!existsSync(sumsPath)) {
    throw new Error(`missing ${sumsPath}; run with --freeze once on a verified checkout to pin fixtures`);
  }
  const pinned = readSums(sumsPath);
  for (const [name, spec] of Object.entries(FIXTURES)) {
    const path = join(dir, name);
    let bytes = existsSync(path) ? readFileSync(path) : null;
    if (!bytes) { bytes = spec.build(); writeFileSync(path, bytes); }
    const h = sha256(bytes);
    if (!pinned[name]) {
      throw new Error(`fixture ${name}: no pinned sha256 in ${sumsPath}; run with --freeze once on a verified checkout`);
    }
    if (pinned[name] !== h) {
      throw new Error(`fixture ${name}: sha256 ${h} != pinned ${pinned[name]} (delete ${path} to regenerate)`);
    }
    out[name] = bytes;
  }
  return out;
}

// lstat that treats only a missing path as absent (a dangling symlink is still present).
function lstatOrNull(p) {
  try { return lstatSync(p); } catch (e) { if (e.code === 'ENOENT') return null; throw e; }
}

// Every path --freeze publishes, resolved. They must be distinct, and any that already exists must be
// a regular file (not a directory or symlink), so publication can never clobber a directory, follow
// a link, or write one output over another.
function freezeDestinations(dir, expectedPath) {
  const dests = [...Object.keys(FIXTURES).map((n) => join(dir, n)), join(dir, 'SHA256SUMS'), expectedPath].map((p) => resolve(p));
  for (const p of dests) {
    const st = lstatOrNull(p);
    if (st && !st.isFile()) throw new Error(`--freeze output ${p} exists and is not a regular file`);
  }
  const real = dests.map((p) => (lstatOrNull(p) ? realpathSync(p) : p));
  if (new Set(real).size !== real.length) throw new Error(`--freeze outputs overlap: ${dests.join(', ')}`);
  return real;
}

// Stages every output next to its destination under a random exclusive name, then installs them one
// by one, moving each previous file to a backup first. Any failure removes what was installed and
// restores every backup that was actually taken (each restore attempted independently), and the
// staged files are always deleted, so a failed freeze leaves the previous set intact.
function publishFreeze(dir, fixtures, expectedPath, payloads) {
  freezeDestinations(dir, expectedPath);
  const outputs = Object.entries(fixtures).map(([n, b]) => [join(dir, n), b]);
  const sums = Object.keys(FIXTURES).map((n) => `${sha256(fixtures[n])}  ${n}`).join('\n') + '\n';
  outputs.push([join(dir, 'SHA256SUMS'), sums]);
  const text = '# workload\tpayload_checksum\tfixture_bytes (pinned from a verified run)\n'
    + WORKLOADS.map((w) => `${w.id}\t${payloads[w.id]}\t${fixtures[w.fixture].length}`).join('\n') + '\n';
  outputs.push([expectedPath, text]);
  const tag = randomBytes(6).toString('hex');
  const staged = [];
  const installed = [];
  try {
    for (const [path, data] of outputs) {
      const tmp = join(dirname(path), `.freeze-${tag}-${staged.length}`);
      staged.push([tmp, path]);
      writeFileSync(tmp, data, { flag: 'wx' });
    }
    for (const [tmp, path] of staged) {
      const entry = { path, bak: null, done: false };
      installed.push(entry);
      if (lstatOrNull(path)) {
        const bak = join(dirname(path), `.freeze-bak-${tag}-${installed.length}`);
        renameSync(path, bak);
        entry.bak = bak;
      }
      renameSync(tmp, path);
      entry.done = true;
    }
  } catch (e) {
    const recovery = [];
    for (const entry of installed.reverse()) {
      try {
        if (entry.done) rmSync(entry.path, { force: true });
        if (entry.bak) renameSync(entry.bak, entry.path);
      } catch (r) {
        recovery.push(`${entry.path}: ${r.message}`);
      }
    }
    if (recovery.length > 0) e.message += ` (rollback also failed: ${recovery.join('; ')})`;
    throw e;
  } finally {
    for (const [tmp] of staged) rmSync(tmp, { force: true });
  }
  for (const entry of installed) if (entry.bak) rmSync(entry.bak, { force: true });
}

// ── the six workloads ─────────────────────────────────────────────────────────────────────────
const WORKLOADS = [
  { id: 'csv_parse', export: 'b_bench_csv_parse', fixture: 'csv_18k.csv' },
  { id: 'csv_count', export: 'b_bench_csv_count', fixture: 'csv_18k.csv' },
  // Asymmetric: Blood's v128 Teddy prefilter vs Rust's scalar aho-corasick. Reported apart from the
  // other rows and excluded from win counts. (The other rows are not individually certified as
  // algorithm-identical either; only this pairing is known to differ in kind.)
  { id: 'regex_teddy', export: 'b_bench_regex_teddy', fixture: 'regex_corpus.txt',
    asymmetric: 'Blood v128 Teddy prefilter vs Rust scalar aho-corasick: ecosystem row, not algorithm parity' },
  { id: 'json_ndjson', export: 'b_bench_json_ndjson', fixture: 'ndjson_64k.ndjson' },
  { id: 'blake3_4mb', export: 'b_bench_blake3', fixture: 'rand_4mb.bin' },
  { id: 'sha256_4mb', export: 'b_bench_sha256', fixture: 'rand_4mb.bin' },
];

// ── modules ──────────────────────────────────────────────────────────────────────────────────
function loadModule(path, label) {
  if (!existsSync(path)) throw new Error(`${label}: ${path} does not exist`);
  const bytes = readFileSync(path);
  if (!WebAssembly.validate(bytes)) throw new Error(`${label}: WebAssembly.validate rejected ${path}`);
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error(`${label}: ${imports.length} host import(s): ${JSON.stringify(imports)}`);
  const nameSections = WebAssembly.Module.customSections(mod, 'name');
  if (nameSections.length !== 0) throw new Error(`${label}: not stripped (name section present)`);
  const inst = new WebAssembly.Instance(mod, {});
  const ex = inst.exports;
  if (!(ex.memory instanceof WebAssembly.Memory)) throw new Error(`${label}: does not export memory`);
  for (const w of WORKLOADS) if (typeof ex[w.export] !== 'function') throw new Error(`${label}: missing export ${w.export}`);
  const alloc = typeof ex.bench_alloc === 'function'
    ? { alloc: (n) => ex.bench_alloc(n), free: (p, n) => ex.bench_free(p, n), abi: 'bench_alloc(len)' }
    : { alloc: (n) => ex.blood_alloc(n, 16), free: (p, n) => ex.blood_free(p, n), abi: 'blood_alloc(len, 16)' };
  return { label, path, bytes, mod, inst, ex, alloc };
}

function putFixture(m, bytes) {
  const ptr = m.alloc.alloc(bytes.length);
  if (!Number.isInteger(ptr) || ptr <= 0) throw new Error(`${m.label}: allocator returned ${ptr} for ${bytes.length} bytes`);
  new Uint8Array(m.ex.memory.buffer, ptr, bytes.length).set(bytes);
  return { ptr: Number(ptr), len: bytes.length };
}

// ── gzip, on the exact bytes, with the same pinned tool for both sides ────────────────────────
let gzipVersion = 'node zlib (gzip binary not found)';
let gzipCli = true;
{
  // macOS gzip prints its banner on stderr; read both streams.
  const v = spawnSync('gzip', ['--version'], { encoding: 'utf8' });
  if (v.status !== 0 || v.error) gzipCli = false;
  else gzipVersion = ((v.stdout || '') + (v.stderr || '')).trim().split('\n')[0];
}

function gzipSize(bytes) {
  if (!gzipCli) return gzipSync(bytes, { level: 9 }).length;
  return execFileSync('gzip', ['-9', '-n', '-c'], { input: bytes, maxBuffer: 1 << 28 }).length;
}

// ── timing ───────────────────────────────────────────────────────────────────────────────────
const MIN_SAMPLE_MS = 25;
const WARMUPS = 5;
const SAMPLES = 21;

function tuneIters(fn, ptr, len, payload) {
  let iters = 1;
  for (let guard = 0; guard < 12; guard++) {
    const t0 = now();
    const got = fn(ptr, len, 0, iters);
    const ms = now() - t0;
    if (u64(got) !== foldFrom(payload, 0n, iters)) throw new Error(`tuning call returned a checksum mismatch at iters=${iters}`);
    if (ms >= MIN_SAMPLE_MS) return iters;
    const want = Math.ceil(iters * Math.max(2, (MIN_SAMPLE_MS * 2) / Math.max(ms, 0.05)));
    iters = Math.min(want, 1 << 24);
  }
  return iters;
}

function sample(fn, ptr, len, payload, seed, iters) {
  const t0 = now();
  const got = u64(fn(ptr, len, seed, iters));
  const ms = now() - t0;
  const want = foldFrom(payload, BigInt(seed), iters);
  if (got !== want) throw new Error(`sample checksum mismatch (seed=${seed} iters=${iters}): ${got} != ${want}`);
  return ms;
}

function stats(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const q = (f) => s[Math.min(s.length - 1, Math.floor(f * (s.length - 1)))];
  return { min: s[0], med: q(0.5), p25: q(0.25), p75: q(0.75) };
}

// ── main ─────────────────────────────────────────────────────────────────────────────────────
function parseArgs(argv) {
  const out = {
    blood: join(HERE, 'out', 'blood_bench.wasm'), rust: join(HERE, 'out', 'rust_bench.wasm'),
    fixtures: join(HERE, 'fixtures'), expected: join(HERE, 'expected.tsv'), freeze: false, json: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--blood') out.blood = resolve(argv[++i]);
    else if (a === '--rust') out.rust = resolve(argv[++i]);
    else if (a === '--fixtures') out.fixtures = resolve(argv[++i]);
    else if (a === '--expected') out.expected = resolve(argv[++i]);
    else if (a === '--json') out.json = resolve(argv[++i]);
    else if (a === '--freeze') out.freeze = true;
    else if (a === '--help' || a === '-h') { console.log('usage: run.mjs [--blood WASM] [--rust WASM] [--fixtures DIR] [--expected TSV] [--json PATH] [--freeze]'); process.exit(0); }
    else throw new Error(`unknown argument ${a}`);
  }
  return out;
}

// Outside --freeze every workload needs exactly one valid pin: a missing file, a missing or
// duplicated row, or a malformed one refuses the run before anything is timed.
function readExpected(path, freeze) {
  if (!existsSync(path)) {
    if (freeze) return {};
    throw new Error(`missing ${path}; run with --freeze once on a verified checkout to pin checksums`);
  }
  const out = {};
  for (const line of readFileSync(path, 'utf8').split('\n')) {
    if (!line || line.startsWith('#')) continue;
    const [id, checksum, bytes] = line.split('\t');
    if (!id) continue;
    if (out[id]) throw new Error(`${path}: duplicate row for ${id}`);
    if (!/^[0-9]+$/.test(checksum ?? '') || !/^[0-9]+$/.test(bytes ?? '')) throw new Error(`${path}: malformed row for ${id}`);
    out[id] = { checksum: BigInt(checksum), bytes: Number(bytes) };
  }
  if (!freeze) {
    for (const w of WORKLOADS) if (!out[w.id]) throw new Error(`${path}: no pinned row for ${w.id}`);
  }
  return out;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  // The report must never land on a fixture or a pin; --freeze destinations are checked up front.
  const pinPaths = [...Object.keys(FIXTURES).map((n) => join(args.fixtures, n)), join(args.fixtures, 'SHA256SUMS'), args.expected]
    .map((p) => (existsSync(p) ? realpathSync(p) : resolve(p)));
  if (args.json && (pinPaths.includes(existsSync(args.json) ? realpathSync(args.json) : resolve(args.json))
      || (lstatOrNull(args.json) && !existsSync(args.json)))) {
    throw new Error(`--json ${args.json} would overwrite a fixture or pin file (or is a dangling link)`);
  }
  if (args.freeze) freezeDestinations(args.fixtures, args.expected);
  const fixtures = ensureFixtures(args.fixtures, args.freeze);
  const pinned = readExpected(args.expected, args.freeze);
  // A missing Rust (or Blood) module is a refused run, never a one-sided table.
  const modules = [loadModule(args.blood, 'blood'), loadModule(args.rust, 'rust')];
  // Two copies of one binary compare nothing: the modules must be different files.
  const digests = modules.map((m) => createHash('sha256').update(m.bytes).digest('hex'));
  if (digests[0] === digests[1]) {
    throw new Error(`both modules are the same binary (sha256 ${digests[0]}) — build Blood's and Rust's halves separately`);
  }

  const results = [];
  const sizes = [];
  const payloads = {};

  for (const w of WORKLOADS) {
    if (pinned[w.id] && pinned[w.id].bytes !== fixtures[w.fixture].length) {
      throw new Error(`${w.id}: fixture is ${fixtures[w.fixture].length} B, expected.tsv pins ${pinned[w.id].bytes} B`);
    }
  }

  for (const m of modules) {
    sizes.push({
      impl: m.label, module: m.path.replace(HERE + '/', ''),
      raw: m.bytes.length, gzip: gzipSize(m.bytes), alloc: m.alloc.abi,
    });
  }

  for (const w of WORKLOADS) {
    const bytes = fixtures[w.fixture];
    // Every module computes the SAME payload checksum, and it is the pinned one.
    const seen = [];
    for (const m of modules) {
      const { ptr, len } = putFixture(m, bytes);
      const payload = u64(m.ex[w.export](ptr, len, 0, 1));
      if (payload === 0xdeadbeefdeadbeefn) throw new Error(`${w.id}: ${m.label} rejected the fixture (REJECTED sentinel)`);
      seen.push({ label: m.label, ex: m.ex, ptr, len, payload });
      m.alloc.free(ptr, len);
    }
    if (seen.length === 2 && seen[0].payload !== seen[1].payload) {
      throw new Error(`${w.id}: checksum disagreement — blood ${seen[0].payload} vs rust ${seen[1].payload}`);
    }
    const payload = seen[0].payload;
    if (pinned[w.id] && pinned[w.id].checksum !== payload) {
      throw new Error(`${w.id}: checksum ${payload} != pinned ${pinned[w.id].checksum}`);
    }
    payloads[w.id] = payload;

    // Hold one fixture per module for the whole timed region (copied once, outside the loop).
    const probes = modules.map((m) => ({ label: m.label, ex: m.ex, ...putFixture(m, bytes) }));
    const iters = Math.max(...probes.map((p) => tuneIters(p.ex[w.export], p.ptr, p.len, payload)));
    for (const p of probes) for (let k = 0; k < WARMUPS; k++) sample(p.ex[w.export], p.ptr, p.len, payload, 1, iters);

    // liveness: 10x iters must cost ~10x time, gated per module. A module whose kernel was hoisted
    // or cached cannot hide behind the other module's timing, so each one records its own ratio.
    const ratios = {};
    for (const p of probes) {
      const base = sample(p.ex[w.export], p.ptr, p.len, payload, 1, iters);
      const ten = sample(p.ex[w.export], p.ptr, p.len, payload, 1, iters * 10);
      ratios[`${p.label}_ratio_10x`] = ten / base;
    }
    for (const [key, ratio] of Object.entries(ratios)) {
      if (!(ratio >= 8.5 && ratio <= 11.5)) throw new Error(`${w.id}: non-linear ${key.replace('_ratio_10x', '')} timing (10x iters took ${ratio.toFixed(2)}x) — the kernel was hoisted or cached`);
    }

    const timings = new Map(probes.map((p) => [p.label, []]));
    for (let k = 0; k < SAMPLES; k++) {
      const order = k % 2 === 0 ? probes : [...probes].reverse();
      for (const p of order) timings.get(p.label).push(sample(p.ex[w.export], p.ptr, p.len, payload, (k + 1) >>> 0, iters));
    }
    for (const p of probes) {
      const st = stats(timings.get(p.label));
      const mb = (bytes.length * iters) / 1e6;
      results.push({
        workload: w.id, impl: p.label, runtime: RUNTIME, input_bytes: bytes.length, iters,
        ms_min: st.min, ms_med: st.med, ms_p25: st.p25, ms_p75: st.p75,
        mb_per_sec: mb / (st.med / 1000), ratio_10x: ratios[`${p.label}_ratio_10x`], checksum: payload.toString(),
      });
      const m = modules.find((x) => x.label === p.label);
      m.alloc.free(p.ptr, p.len);
    }
  }

  if (args.freeze) {
    // Every gate above has passed for the freshly generated fixtures; only now publish the pins.
    publishFreeze(args.fixtures, fixtures, args.expected, payloads);
    console.log(`pinned ${args.expected} and ${join(args.fixtures, 'SHA256SUMS')}`);
  }

  report(results, sizes, args);
}

function report(results, sizes, args) {
  const lines = [];
  lines.push(`# Blood vs Rust — wasm32-unknown-unknown (${RUNTIME})`, '');
  lines.push(`- runtime: ${RUNTIME} ${typeof Bun !== 'undefined' ? Bun.version : process.version}`);
  lines.push(`- platform: ${process.platform}/${process.arch}`);
  lines.push(`- gzip: ${gzipVersion} (\`-9 -n\`)`);
  lines.push(`- fixtures: pinned SHA-256 in \`bench/wasm/fixtures/SHA256SUMS\``);
  lines.push(`- samples: ${WARMUPS} warmups + ${SAMPLES} ABBA samples, >= ${MIN_SAMPLE_MS} ms each`, '');
  lines.push('| workload | impl | input MiB | iters | min ms | med ms | p25..p75 ms | MB/s (med) | MB/s (min) | 10x ratio | checksum |');
  lines.push('|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|');
  for (const r of results) {
    const mib = (r.input_bytes / 1048576).toFixed(2);
    const mbMin = (r.input_bytes * r.iters) / 1e6 / (r.ms_min / 1000);
    lines.push(`| ${r.workload} | ${r.impl} | ${mib} | ${r.iters} | ${r.ms_min.toFixed(3)} | ${r.ms_med.toFixed(3)} | ${r.ms_p25.toFixed(3)}..${r.ms_p75.toFixed(3)} | ${r.mb_per_sec.toFixed(0)} | ${mbMin.toFixed(0)} | ${r.ratio_10x.toFixed(2)} | ${r.checksum} |`);
  }
  const ratioRow = (w) => {
    const b = results.find((r) => r.workload === w && r.impl === 'blood');
    const r = results.find((r) => r.workload === w && r.impl === 'rust');
    if (b && r) lines.push(`| ${w} | ${b.ms_med.toFixed(3)} | ${r.ms_med.toFixed(3)} | ${(r.ms_med / b.ms_med).toFixed(2)}x |`);
  };
  lines.push('', '## speed ratio (median, blood vs rust)', '', '| workload | blood ms | rust ms | rust / blood |', '|---|---:|---:|---:|');
  for (const w of WORKLOADS.filter((x) => !x.asymmetric)) ratioRow(w.id);
  const asym = WORKLOADS.filter((x) => x.asymmetric);
  if (asym.length > 0) {
    lines.push('', '## asymmetric rows (known different algorithms; excluded from win counts)', '');
    for (const w of asym) lines.push(`- ${w.id}: ${w.asymmetric}`);
    lines.push('', '| workload | blood ms | rust ms | rust / blood |', '|---|---:|---:|---:|');
    for (const w of asym) ratioRow(w.id);
  }
  lines.push('', '## size ledger (exact bytes that executed; zero wasm-opt on either side)', '', '| module | impl | raw B | gzip -9 -n B | allocator ABI |', '|---|---|---:|---:|---|');
  for (const s of sizes) lines.push(`| ${s.module} | ${s.impl} | ${s.raw} | ${s.gzip} | ${s.alloc} |`);

  const text = lines.join('\n') + '\n';
  console.log(text);
  mkdirSync(join(HERE, 'out'), { recursive: true });
  const tag = typeof Bun !== 'undefined' ? 'bun' : 'node';
  writeFileSync(join(HERE, 'out', `report-${tag}.md`), text);
  const json = {
    generated_by: 'bench/wasm/run.mjs',
    runtime: RUNTIME,
    runtime_version: typeof Bun !== 'undefined' ? Bun.version : process.version,
    platform: `${process.platform}/${process.arch}`,
    gzip: gzipVersion,
    workloads: results.map((r) => ({
      workload: r.workload, impl: r.impl, mb_per_sec: r.mb_per_sec, ms_med: r.ms_med, ms_min: r.ms_min,
      iters: r.iters, input_bytes: r.input_bytes, checksum: r.checksum,
      excluded_from_wins: Boolean(WORKLOADS.find((w) => w.id === r.workload)?.asymmetric),
      asymmetric: WORKLOADS.find((w) => w.id === r.workload)?.asymmetric ?? null,
      raw_bytes: sizes.find((s) => s.impl === r.impl)?.raw,
      gzip_bytes: sizes.find((s) => s.impl === r.impl)?.gzip,
    })),
    sizes,
  };
  writeFileSync(join(HERE, 'out', `wasm-duel-${tag}.json`), JSON.stringify(json, null, 2) + '\n');
  if (args.json) writeFileSync(args.json, JSON.stringify(json, null, 2) + '\n');
}

main();