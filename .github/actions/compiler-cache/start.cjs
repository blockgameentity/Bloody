const { execFileSync } = require('node:child_process')
const { createHash } = require('node:crypto')
const fs = require('node:fs')
const path = require('node:path')
const env = process.env
const win = process.platform === 'win32'
const target = win ? 'pc-windows-msvc' : 'unknown-linux-musl'
const digest = win
  ? 'f3e893fc0fda950e02e2537fb4b9d2437d1cd5885bdf663daa0632c4d2e3bc76'
  : '4b3f16ecc0fb2062961848ec79443fe1a925be80b9d1f9a6985a4fbd839e357c'
const name = 'sccache-v0.22.0-x86_64-' + target
const cwd = fs.mkdtempSync(path.join(env.RUNNER_TEMP, 'compiler-'))
const url = 'https://github.com/mozilla/sccache/releases/download/v0.22.0/' + name + '.tar.gz'
execFileSync('curl', ['-fsSL', '--retry', '2', '--max-time', '45', '-o', 'cache.tgz', url], { cwd })
if (createHash('sha256').update(fs.readFileSync(path.join(cwd, 'cache.tgz'))).digest('hex') !== digest)
  throw Error('sccache archive checksum failed')
execFileSync('tar', ['-xzf', 'cache.tgz'], { cwd })
const exe = path.join(cwd, name, win ? 'sccache.exe' : 'sccache')
// Only the server needs the runtime credential. Never put it in GITHUB_ENV.
if (!env.ACTIONS_RUNTIME_TOKEN || !env.ACTIONS_RESULTS_URL) throw Error('No Actions cache endpoint')
const nightly = env.CACHE_PURPOSE === 'nightly'
const write = env.GITHUB_EVENT_NAME === 'push' &&
  env.GITHUB_REF === (nightly ? 'refs/heads/nightly' : 'refs/heads/main')
if (nightly && !write) throw Error('Nightly cache requires a nightly push')
execFileSync(exe, ['--start-server'], {
  stdio: 'inherit',
  env: { ...env, SCCACHE_GHA_ENABLED: 'on', ACTIONS_CACHE_SERVICE_V2: 'true',
         SCCACHE_GHA_VERSION: nightly ? 'nightly-v1' : 'checks-v1',
         SCCACHE_GHA_RW_MODE: write ? 'READ_WRITE' : 'READ_ONLY' }
})
fs.appendFileSync(env.GITHUB_ENV, 'RUSTC_WRAPPER=' + exe + '\n')
