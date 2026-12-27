import { starResponse, type ExecutionContext, type StarSource } from "./stars"

type Env = StarSource & {
  ASSETS: { fetch(request: Request): Promise<Response> }
  ANY_HOST?: string
}

const INSTALL_SCRIPTS: Record<string, string> = {
  "/install.sh": "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh",
  "/install.ps1": "https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1",
}

const TOOL_REDIRECTS: Record<string, string> = {
  "/bgrep": "https://github.com/anomalyco/blood/tree/dev/apps/bgrep",
  "/bfd": "https://github.com/anomalyco/blood/tree/dev/apps/bfd",
  "/bdu": "https://github.com/anomalyco/blood/tree/dev/apps/bdu",
  "/bjq": "https://github.com/anomalyco/blood/tree/dev/apps/bjq",
  "/bawk": "https://github.com/anomalyco/blood/tree/dev/apps/bawk2",
}

const SECURITY_HEADERS: Record<string, string> = {
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
  "Cross-Origin-Opener-Policy": "same-origin",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
  "Content-Security-Policy": [
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval' https://static.cloudflareinsights.com",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "media-src 'self' data: blob:",
    "connect-src 'self' https://cloudflareinsights.com",
    "worker-src 'self' blob:",
    "manifest-src 'self'",
    "frame-src 'none'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    "upgrade-insecure-requests",
  ].join("; "),
}

function redirectToCanonical(url: URL, host: string): Response {
  const next = new URL(url.toString())
  next.protocol = "https:"
  next.hostname = host
  next.port = ""
  return Response.redirect(next.toString(), 301)
}

export default {
  async fetch(request: Request, env: Env, ctx?: ExecutionContext): Promise<Response> {
    const url = new URL(request.url)

    if (!env.ANY_HOST && (url.hostname !== env.CANONICAL_HOST || url.protocol !== "https:")) {
      return redirectToCanonical(url, env.CANONICAL_HOST)
    }

    const normalizedPath = url.pathname.length > 1 ? url.pathname.replace(/\/+$/, "") : url.pathname
    const toolTarget = TOOL_REDIRECTS[normalizedPath]
    if (toolTarget) {
      return Response.redirect(toolTarget, 301)
    }

    if (normalizedPath === "/changelog" && url.pathname !== "/changelog") {
      const next = new URL(url.toString())
      next.pathname = "/changelog"
      return Response.redirect(next.toString(), 301)
    }
    if (url.pathname === "/api/stars") return starResponse(request, env, ctx)

    const upstream = INSTALL_SCRIPTS[url.pathname]
    if (upstream && (request.method === "GET" || request.method === "HEAD")) {
      const res = await fetch(upstream, {
        method: request.method,
        headers: { "User-Agent": env.CANONICAL_HOST },
      })
      if (!res.ok) return new Response("Upstream install script unavailable\n", { status: 502 })
      return new Response(request.method === "HEAD" ? null : res.body, {
        status: 200,
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "Cache-Control": "public, max-age=60",
          "X-Content-Type-Options": "nosniff",
          "Referrer-Policy": "strict-origin-when-cross-origin",
        },
      })
    }

    const response = await env.ASSETS.fetch(request)
    const headers = new Headers(response.headers)
    const contentType = headers.get("Content-Type") ?? ""

    if (url.searchParams.has("v") || url.pathname.startsWith("/fonts/")) {
      headers.set("Cache-Control", "public, max-age=31536000, immutable")
    } else if (contentType.includes("text/html")) {
      headers.set("Cache-Control", "public, max-age=0, must-revalidate")
    }

    for (const [k, v] of Object.entries(SECURITY_HEADERS)) {
      headers.set(k, v)
    }

    if (env.CANONICAL_HOST !== "blood-lang.org") {
      headers.set("X-Robots-Tag", "noindex, nofollow")
    }

    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    })
  },
}