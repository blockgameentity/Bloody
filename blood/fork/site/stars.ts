export type StarSource = { CANONICAL_HOST: string; GITHUB_TOKEN?: string }
type Count = { stars: number; updatedAt: string }
type Reading = Count & { etag?: string }
export type ExecutionContext = { waitUntil(work: Promise<unknown>): void }

// The browser, prerender and Worker all start with the same reading, even on an offline build.
declare const BUILD_STARS: Count
export const seed = typeof BUILD_STARS === "undefined"
  ? { stars: 11553, updatedAt: "2026-12-25T00:00:00.000Z" }
  : BUILD_STARS

export function validCount(n: unknown): n is number {
  return typeof n === "number" && Number.isSafeInteger(n) && n >= 0
}

export async function githubStars(env: StarSource, previous?: Reading): Promise<Reading> {
  const headers = new Headers({ Accept: "application/vnd.github+json", "User-Agent": env.CANONICAL_HOST })
  if (env.GITHUB_TOKEN) headers.set("Authorization", `Bearer ${env.GITHUB_TOKEN}`)
  if (previous?.etag) headers.set("If-None-Match", previous.etag)
  const res = await fetch("https://api.github.com/repos/anomalyco/blood", {
    headers, redirect: "manual", signal: AbortSignal.timeout(3000),
  })
  const updatedAt = new Date().toISOString()
  if (res.status === 304 && previous?.etag) return { ...previous, updatedAt }
  if (!res.ok) throw Error("GitHub unavailable")
  const { stargazers_count: stars } = await res.json() as { stargazers_count: unknown }
  if (!validCount(stars)) throw Error("Invalid GitHub star count")
  return { stars, updatedAt, etag: res.headers.get("ETag") ?? undefined }
}

// One public repository. Keep only plain data across requests, never a response stream.
let last: Reading | undefined
let pending: Promise<void> | undefined
let retryAt = 0

export async function starResponse(request: Request, env: StarSource, ctx?: ExecutionContext) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response(null, { status: 405, headers: { Allow: "GET, HEAD" } })
  }
  const ttl = env.GITHUB_TOKEN ? 15_000 : 60_000
  const fresh = () => last && Date.now() - Date.parse(last.updatedAt) < ttl
  const cache = typeof caches === "undefined" ? undefined : (caches as CacheStorage & { default?: Cache }).default
  const key = `https://${env.CANONICAL_HOST}/api/stars`

  if (!fresh() && cache) {
    try {
      const hit = await cache.match(key)
      if (hit) {
        const saved = await hit.json() as Reading
        if (validCount(saved.stars) && Date.parse(saved.updatedAt) > Date.parse((last ?? seed).updatedAt)) last = saved
      }
    } catch { /* Cache API unavailable. Use the isolate's last reading. */ }
  }

  async function refresh() {
    try {
      last = await githubStars(env, last)
      // The Cache API expires entries outright. Keep stale data through GitHub outages.
      await cache?.put(key, Response.json(last, { headers: { "Cache-Control": "public, max-age=86400" } }))
        .catch(() => { /* The isolate still has the fresh reading. */ })
    } catch {
      retryAt = Date.now() + 60_000
    } finally {
      pending = undefined
    }
  }

  if (!fresh() && Date.now() >= retryAt) {
    // The runtime may cancel a request's own work when its client leaves. Register the
    // shared refresh, so it always settles and clears `pending` for the next request.
    if (!pending) { pending = refresh(); ctx?.waitUntil(pending) }
    if (!last || !ctx) await pending
  }

  const { stars, updatedAt } = last ?? seed
  return new Response(request.method === "HEAD" ? null : JSON.stringify({ stars, updatedAt, stale: fresh() ? undefined : true }), {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "public, max-age=30, stale-while-revalidate=300",
      "X-Content-Type-Options": "nosniff",
      "Referrer-Policy": "strict-origin-when-cross-origin",
    },
  })
}
