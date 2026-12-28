// Zero-dependency GitHub Actions Cache v2 local node24 action (local_only compliant).
// Runs as a node24 action so GitHub Actions injects ACTIONS_RESULTS_URL and ACTIONS_RUNTIME_TOKEN.

import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const cmd = (process.env.INPUT_CMD || '').trim()
const key = (process.env.INPUT_KEY || '').trim()
const rawPath = (process.env.INPUT_PATH || '').trim()
const strict = (process.env.INPUT_STRICT || '').trim().toLowerCase() === 'true'
const baseUrl = (process.env.ACTIONS_RESULTS_URL || '').replace(/\/+$/, '')
const token = process.env.ACTIONS_RUNTIME_TOKEN || ''
const version = createHash('sha256').update(`blood-cache-v2|${key}`).digest('hex')

function expandPath(p) {
  if (!p) return ''
  if (p === '~') return os.homedir()
  if (p.startsWith('~/') || p.startsWith('~\\')) return path.join(os.homedir(), p.slice(2))
  return path.resolve(p)
}

function setOutput(name, value) {
  const out = process.env.GITHUB_OUTPUT
  if (out) fs.appendFileSync(out, `${name}=${value}\n`)
}

function hasEndpoint() {
  return Boolean(baseUrl && token)
}

async function twirp(method, body) {
  const url = `${baseUrl}/twirp/github.actions.results.api.v1.CacheService/${method}`
  const res = await fetch(url, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(body),
  })
  const text = await res.text()
  if (!res.ok) throw new Error(`${method} HTTP ${res.status}: ${text.slice(0, 300)}`)
  return text ? JSON.parse(text) : {}
}

async function lookup() {
  if (!hasEndpoint()) return null
  const data = await twirp('GetCacheEntryDownloadURL', {
    key,
    restore_keys: [],
    version,
  })
  return data.ok && data.signed_download_url ? data.signed_download_url : null
}

async function uploadBlob(signedUrl, file) {
  const size = fs.statSync(file).size
  const chunkSize = 32 * 1024 * 1024
  if (size <= chunkSize) {
    const buf = fs.readFileSync(file)
    const res = await fetch(signedUrl, {
      method: 'PUT',
      headers: {
        'x-ms-blob-type': 'BlockBlob',
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(size),
      },
      body: buf,
    })
    if (!res.ok) throw new Error(`blob PUT HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`)
    return size
  }
  const fd = fs.openSync(file, 'r')
  const blockIds = []
  try {
    let offset = 0
    let idx = 0
    while (offset < size) {
      const len = Math.min(chunkSize, size - offset)
      const buf = Buffer.allocUnsafe(len)
      fs.readSync(fd, buf, 0, len, offset)
      const blockId = Buffer.from(String(idx).padStart(8, '0')).toString('base64')
      blockIds.push(blockId)
      const sep = signedUrl.includes('?') ? '&' : '?'
      const putUrl = `${signedUrl}${sep}comp=block&blockid=${encodeURIComponent(blockId)}`
      const res = await fetch(putUrl, {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(len),
        },
        body: buf,
      })
      if (!res.ok) throw new Error(`blob PutBlock ${idx} HTTP ${res.status}`)
      offset += len
      idx += 1
    }
  } finally {
    fs.closeSync(fd)
  }
  const xml =
    '<?xml version="1.0" encoding="utf-8"?><BlockList>' +
    blockIds.map((id) => `<Latest>${id}</Latest>`).join('') +
    '</BlockList>'
  const sep = signedUrl.includes('?') ? '&' : '?'
  const commitRes = await fetch(`${signedUrl}${sep}comp=blocklist`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/xml' },
    body: xml,
  })
  if (!commitRes.ok) throw new Error(`blob PutBlockList HTTP ${commitRes.status}`)
  return size
}

const tarExe = process.platform === 'win32' ? 'tar.exe' : 'tar'

async function main() {
  if (!cmd || !key) {
    throw new Error('local cache action requires inputs: cmd and key')
  }
  if (cmd === 'exists') {
    let hit = false
    try {
      hit = Boolean(await lookup())
    } catch (err) {
      console.warn(`cache exists(${key}): ${err.message}`)
    }
    console.log(`cache exists(${key}): ${hit}`)
    setOutput('cache-hit', hit ? 'true' : 'false')
    return
  }

  const targetDir = expandPath(rawPath)
  if (!targetDir) throw new Error(`cache ${cmd} requires input: path`)
  const tmpTgz = path.join(os.tmpdir(), `gh-cache-${createHash('sha256').update(key).digest('hex').slice(0, 16)}.tar.gz`)

  if (cmd === 'restore') {
    let hit = false
    try {
      const url = await lookup()
      if (url) {
        const res = await fetch(url)
        if (!res.ok) throw new Error(`download HTTP ${res.status}`)
        const buf = Buffer.from(await res.arrayBuffer())
        fs.writeFileSync(tmpTgz, buf)
        fs.mkdirSync(targetDir, { recursive: true })
        execFileSync(tarExe, ['-xzf', tmpTgz, '-C', targetDir], { stdio: 'inherit' })
        fs.rmSync(tmpTgz, { force: true })
        console.log(`cache restored: ${key} -> ${targetDir} (${buf.length} bytes)`)
        hit = true
      } else {
        console.log(`cache miss: ${key}`)
      }
    } catch (err) {
      fs.rmSync(tmpTgz, { force: true })
      console.warn(`cache restore(${key}): ${err.message}`)
      hit = false
    }
    setOutput('cache-hit', hit ? 'true' : 'false')
    return
  }

  if (cmd === 'save') {
    try {
      if (!hasEndpoint()) throw new Error('ACTIONS_RESULTS_URL / ACTIONS_RUNTIME_TOKEN unset')
      if (!fs.existsSync(targetDir)) throw new Error(`path does not exist: ${targetDir}`)
      execFileSync(tarExe, ['-czf', tmpTgz, '-C', targetDir, '.'], { stdio: 'inherit' })
      const created = await twirp('CreateCacheEntry', { key, version })
      if (!created.ok || !created.signed_upload_url) {
        console.log(`cache save(${key}): already exists or skipped`)
        return
      }
      const sizeBytes = await uploadBlob(created.signed_upload_url, tmpTgz)
      const fin = await twirp('FinalizeCacheEntryUpload', { key, version, size_bytes: sizeBytes })
      if (!fin.ok) throw new Error('FinalizeCacheEntryUpload returned ok=false')
      console.log(`cache saved: ${key} (${sizeBytes} bytes)`)
    } catch (err) {
      console.warn(`cache save(${key}): ${err.message}`)
      if (strict) throw err
    } finally {
      fs.rmSync(tmpTgz, { force: true })
    }
    return
  }

  throw new Error(`unknown cmd: ${cmd}`)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
