#!/usr/bin/env node
// Regression probe for the resolver's deep wasm32 call chain. The old 64 KiB stack trapped in
// num_suffix_code; the current explicit 1 MiB stack must resolve every literal without a shim.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const OUT = resolve(ROOT, 'bench/wasm/out');
const blood = process.env.BLOOD || 'blood';
mkdirSync(OUT, { recursive: true });
const dbPath = resolve(OUT, 'resolver-probe-store');
rmSync(dbPath, { recursive: true, force: true });
const run = (args) => execFileSync(blood, ['--db', dbPath, ...args], {
  cwd: ROOT,
  env: { ...process.env, BLOOD_OBJ_CACHE: '0' },
  stdio: 'inherit',
  timeout: 180000,
});
run(['load', '.']);
const wasmPath = resolve(OUT, 'resolver-probe.wasm');
run(['build', 'resolver-probe', '--cdylib', '--target', 'wasm32-unknown-unknown', '--symbols', '--read-only-store', '-o', wasmPath]);

const bytes = readFileSync(wasmPath);
const module = new WebAssembly.Module(bytes);
if (WebAssembly.Module.imports(module).length !== 0) throw new Error('resolver probe has host imports');
const ex = new WebAssembly.Instance(module, {}).exports;
const sources = [
  'fn main() -> u8 { 0u8 }',
  'fn main() { () }',
  'fn main() -> bool { true }',
  'fn main() -> str { "x" }',
  'fn main() -> u8 { 1u8 }',
  'fn main() -> u64 { 42 }',
  'fn main() -> f64 { 1.5f64 }',
];
for (const source of sources) {
  const input = new TextEncoder().encode(source);
  const ptr = ex.blood_alloc(input.length, 1) >>> 0;
  if (ptr === 0) throw new Error(`blood_alloc failed for ${source}`);
  new Uint8Array(ex.memory.buffer, ptr, input.length).set(input);
  const expressions = ex.probe_resolve(ptr, input.length);
  ex.blood_free(ptr, input.length);
  if (expressions !== 1n) throw new Error(`${source}: got ${expressions}, want one expression`);
  console.log(`ok ${source}`);
}
console.log(`${sources.length} resolver cases passed (${bytes.length} wasm bytes)`);
