import { describe, expect, test } from "bun:test"
import { mkdtemp, mkdir, readdir, rm, symlink } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import {
  compareSemverDesc,
  loadReleases,
  parseRelease,
  renderChangelogPage,
  renderMarkdown,
  safeHref,
} from "./changelog"
import worker from "./worker"

const RELEASES_DIR = resolve(import.meta.dir, "../releases")
const DIST_ASSETS = resolve(import.meta.dir, "./dist/assets")

describe("semver sorting", () => {
  test("orders releases descending with stable ahead of prerelease and build metadata", () => {
    const input = [
      "v0.0.2+build",
      "v0.0.9",
      "v0.0.10",
      "v0.0.20",
      "v0.0.19",
      "v0.0.21-rc.2",
      "v0.0.21",
      "v0.0.21-rc.10",
      "v0.0.21-alpha.1",
      "v0.0.23",
      "v0.0.24-rc.1",
      "v0.0.24",
      "v0.1.0",
      "v1.0.0",
      "v0.0.100",
    ]
    expect([...input].sort(compareSemverDesc)).toEqual([
      "v1.0.0",
      "v0.1.0",
      "v0.0.100",
      "v0.0.24",
      "v0.0.24-rc.1",
      "v0.0.23",
      "v0.0.21",
      "v0.0.21-rc.10",
      "v0.0.21-rc.2",
      "v0.0.21-alpha.1",
      "v0.0.20",
      "v0.0.19",
      "v0.0.10",
      "v0.0.9",
      "v0.0.2+build",
    ])
    expect(() => compareSemverDesc("not-a-semver", "v0.0.1")).not.toThrow()
  })
})

describe("loadReleases", () => {
  test("excludes pending/, private/, non-release files, and symlinks", async () => {
    const dir = await mkdtemp(join(tmpdir(), "blood-changelog-"))
    try {
      await mkdir(join(dir, "pending"))
      await mkdir(join(dir, "private"))
      await Bun.write(join(dir, "v0.0.2.md"), "# Blood 0.0.2\n\nSecond.\n")
      await Bun.write(join(dir, "v0.0.10.md"), "# Blood 0.0.10\n\nTenth.\n")
      await Bun.write(join(dir, "README.md"), "# Ignore me\n")
      await Bun.write(join(dir, "pending", "v0.0.11.md"), "# Blood 0.0.11\n\nUNRELEASED_SECRET\n")
      await Bun.write(join(dir, "private", "v0.0.12.md"), "# Blood 0.0.12\n\nPRIVATE_SECRET\n")
      await symlink(join(dir, "pending", "v0.0.11.md"), join(dir, "v0.0.99.md"))

      const releases = await loadReleases(dir)
      expect(releases.map(r => r.tag)).toEqual(["v0.0.10", "v0.0.2"])
      const html = renderChangelogPage(releases, { cssHref: "./changelog.css", jsHref: "./changelog.js" })
      expect(html).not.toContain("UNRELEASED_SECRET")
      expect(html).not.toContain("PRIVATE_SECRET")
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })

  test("loads every published release in repo releases/ including v0.0.19..v0.0.23", async () => {
    const files = (await readdir(RELEASES_DIR, { withFileTypes: true }))
      .filter(e => e.isFile() && /^v\d+\.\d+\.\d+.*\.md$/.test(e.name))
      .map(e => e.name.slice(0, -3))
      .sort(compareSemverDesc)

    const releases = await loadReleases(RELEASES_DIR)
    expect(releases.map(r => r.tag)).toEqual(files)
    for (const tag of ["v0.0.19", "v0.0.20", "v0.0.21", "v0.0.22", "v0.0.23"]) {
      expect(files).toContain(tag)
    }

    const v21 = releases.find(r => r.tag === "v0.0.21")!
    expect(v21.hasBreaking).toBe(true)
    expect(v21.hasChecksums).toBe(true)
    expect(v21.platforms).toEqual(["macOS arm64", "Linux x86-64", "Linux arm64", "Windows x86-64"])
    expect(v21.assets.length).toBe(8)
    expect(v21.commitSha).toBe("37743b769c9addf5c6ed0357caede6d6e8979992")
  })
})

describe("markdown safety and rendering", () => {
  test("allows only credential-free https, single-slash root-relative, and fragment hrefs", () => {
    expect(safeHref("https://github.com/anomalyco/blood")).toBe("https://github.com/anomalyco/blood")
    expect(safeHref("/changelog")).toBe("/changelog")
    expect(safeHref("#v0.0.21")).toBe("#v0.0.21")
    expect(safeHref("javascript:alert(1)")).toBeNull()
    expect(safeHref("JAVASCRIPT:alert(1)")).toBeNull()
    expect(safeHref("data:text/html,<script>alert(1)</script>")).toBeNull()
    expect(safeHref("http://example.com")).toBeNull()
    expect(safeHref("//evil.example/x")).toBeNull()
    expect(safeHref("/\\evil.example/x")).toBeNull()
    expect(safeHref("https:///evil.example/x")).toBeNull()
    expect(safeHref("https://user:pass@example.com/")).toBeNull()
    expect(safeHref("https://user@example.com/")).toBeNull()
    expect(safeHref("https://:pass@example.com/")).toBeNull()
    expect(safeHref("https://example.com/\nfoo")).toBeNull()
  })

  test("escapes inline and block raw HTML exactly once, blocks images, and strips unsafe links", () => {
    const md = [
      "<script>alert('xss')</script> and <img src=x onerror=alert(1)>",
      "",
      "<div>hi & <b>#55</b></div>",
      "",
      "<script>",
      "alert(1)",
      "</script>",
      "",
      "inline <span>ok</span> and a < b & c and ![alt](https://evil.example/x.png)",
      "",
      "[click](javascript:alert(1)) and [ok](https://example.com/a?b=1&c=2)",
      "",
      "```blood",
      "fn main() { let s = \"<script>\" }",
      "```",
    ].join("\n")
    const html = renderMarkdown(md)
    expect(html).not.toContain("<script>")
    expect(html).not.toContain("<img ")
    expect(html).not.toContain("<div>")
    expect(html).not.toContain("<span>")
    expect(html).not.toContain("javascript:")
    expect(html).not.toContain("evil.example")
    expect(html).not.toContain("&amp;lt;")
    expect(html).not.toContain("&amp;amp;")
    expect(html).not.toContain("/issues/55")
    expect(html).toContain("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;")
    expect(html).toContain("&lt;div&gt;hi &amp; &lt;b&gt;#55&lt;/b&gt;&lt;/div&gt;")
    expect(html).toContain("&lt;script&gt;\nalert(1)\n&lt;/script&gt;")
    expect(html).toContain("inline &lt;span&gt;ok&lt;/span&gt; and a &lt; b &amp; c and alt")
    expect(html).toContain('href="https://example.com/a?b=1&amp;c=2"')
    expect(html).toContain('class="tk-k"')
    expect(html).toContain('class="tk-s"')
    expect(html).toContain("&lt;script&gt;")
  })

  test("auto-links #NNN refs in prose and standalone code spans without nesting or corrupting code", () => {
    const html = renderMarkdown(
      "Fixed (`#2678`), #42, `r#test`, `foo #99`, [see #7](https://example.com), [#123](https://example.com), and [`#456`](https://example.com).",
    )
    expect(html).toContain('href="https://github.com/anomalyco/blood/issues/2678"')
    expect(html).toContain('href="https://github.com/anomalyco/blood/issues/42"')
    expect(html).toContain("<code>r#test</code>")
    expect(html).toContain("<code>foo #99</code>")
    expect(html).not.toContain("/issues/99")
    expect(html).not.toContain("/issues/7")
    expect(html).not.toContain("/issues/123")
    expect(html).not.toContain("/issues/456")
    expect(html).toContain("><code>#456</code></a>")
    expect(html).not.toMatch(/<a\b[^>]*>(?:(?!<\/a>)[\s\S])*<a\b/)

    // Angle-bracket autolinks inside link labels and image alt text must not emit nested/stray <a>.
    const nested = renderMarkdown(
      [
        "[<https://other.com>](https://example.com)",
        "[see <https://other.com> and more](https://example.com)",
        "[<https://other.com>][r]",
        "[![<https://other.com>](https://i.com/a.png)](https://example.com)",
        "![<https://other.com>](https://i.com/a.png)",
        "![**bold** and `code`](https://i.com/a.png)",
        "",
        "[r]: https://example.com",
      ].join("\n\n"),
    )
    expect(nested).not.toMatch(/<a\b[^>]*>(?:(?!<\/a>)[\s\S])*<a\b/)
    expect(nested).not.toContain('href="https://other.com')
    expect(nested).toContain('<a href="https://example.com/" target="_blank" rel="noopener">https://other.com</a>')
    expect(nested).toContain("<p>https://other.com</p>")
    expect(nested).toContain("<p>bold and code</p>")

    // Sentinel-like entities and literal U+E000 in href/title stay escaped and never leak/collide.
    const attrHtml = renderMarkdown('[x](https://example.com/?a=&#xE000;&b=\uE000 "t &#xE000; \uE000 & <q>")')
    expect(attrHtml).toContain('href="https://example.com/?a=&amp;#xE000;&amp;b=%EE%80%80"')
    expect(attrHtml).toContain('title="t &amp;#xE000; \uE000 &amp; &lt;q&gt;"')
    expect(attrHtml).not.toContain("\uE001")
  })

  test("renders standard GFM constructs in linear time", () => {
    const md = [
      "## C#",
      "",
      "***both***, *see [a](https://example.com/x*y)*, 2*3 and 4*5, _italic_, \\*, ~~old~~, [x](https://example.com \"title\")",
      "",
      "| col | val |",
      "| :--- | ---: |",
      "| a | 1 |",
      "",
      "- outer",
      "  - inner",
      "  ```sh",
      "  echo hi",
      "  ```",
    ].join("\n")
    const html = renderMarkdown(md)
    expect(html).toContain("<h3>C#</h3>")
    expect(html).toContain("<em><strong>both</strong></em>")
    expect(html).toContain('<em>see <a href="https://example.com/x*y"')
    expect(html).toContain("2<em>3 and 4</em>5")
    expect(html).toContain("<em>italic</em>, *, <del>old</del>")
    expect(html).toContain('<a href="https://example.com/" title="title"')
    expect(html).toContain("<table><thead><tr><th align=\"left\">col</th><th align=\"right\">val</th></tr></thead>")
    expect(html).toContain("<ul><li>outer<ul><li>inner</li></ul>")
    expect(html).toContain('<pre class="cl-code"><code data-lang="sh">')

    const t0 = performance.now()
    renderMarkdown("*a ".repeat(5000))
    expect(performance.now() - t0).toBeLessThan(500)

    const n = 15000
    const leaves = "\n\n" + "a *b* ".repeat(n)
    const plain = "X".repeat(n + 1) + leaves
    const heavy = "\uE000" + "T".repeat(n) + leaves
    renderMarkdown(plain)
    const tb = performance.now()
    renderMarkdown(plain)
    const baselineMs = performance.now() - tb
    const t1 = performance.now()
    const sentinelOut = renderMarkdown(heavy)
    const heavyMs = performance.now() - t1
    expect(heavyMs).toBeLessThan(Math.min(500, Math.max(baselineMs, 1) * 10))
    expect(sentinelOut).toContain("\uE000" + "T".repeat(n))
    expect(sentinelOut).not.toContain("\uE001")
  })

  test("parses GitHub warning alerts and preserves bold with nested code and refs", () => {
    const rel = parseRelease(
      "v0.0.99",
      [
        "# Blood 0.0.99",
        "",
        "Short lead.",
        "",
        "> [!WARNING]",
        "> Early pre-alpha.",
        "",
        "## Breaking changes",
        "",
        "- **`std.sync.Mutex.with_try` removed (`#2038`):** use `with`.",
      ].join("\n"),
    )
    expect(rel.leadHtml).toBe("Short lead.")
    expect(rel.hasBreaking).toBe(true)
    expect(rel.bodyHtml).toContain('class="cl-callout cl-callout-warning"')
    expect(rel.bodyHtml).toContain('data-kind="breaking"')
    expect(rel.bodyHtml).toContain("<strong><code>std.sync.Mutex.with_try</code> removed (")
    expect(rel.bodyHtml).toContain('href="https://github.com/anomalyco/blood/issues/2038"')
  })

  test("ignores negated/fenced breaking headings, fenced ---, unsafe asset names, and foreign workflow URLs", () => {
    const sha = "a".repeat(40)
    const digest = "b".repeat(64)
    const rel = parseRelease(
      "v0.0.98",
      [
        "# Blood 0.0.98",
        "",
        "Lead.",
        "",
        "## No breaking changes",
        "",
        "```md",
        "## Breaking changes",
        "---",
        `Blood \`0.0.98\` compiler release archives built from \`${sha}\`.`,
        "```",
        "",
        "---",
        "",
        `Blood \`0.0.98\` compiler release archives built from \`${sha}\` ([workflow run](https://evil.example/actions/runs/1)).`,
        "",
        "### Assets",
        `- \`blood.zip\` (experimental (0.x); SHA-256 \`${digest}\`)`,
        `- \`..\` (SHA-256 \`${digest}\`)`,
        `- \`.\` (SHA-256 \`${digest}\`)`,
      ].join("\n"),
    )
    expect(rel.hasBreaking).toBe(false)
    expect(rel.bodyHtml).not.toContain('data-kind="breaking"')
    expect(rel.workflowUrl).toBeNull()
    expect(rel.assets.map(a => a.name)).toEqual(["blood.zip", "..", "."])
    expect(rel.assets[0]!.note).toBe("experimental (0.x)")
    expect(rel.assets[0]!.downloadUrl).toContain("/releases/download/v0.0.98/blood.zip")
    expect(rel.assets[1]!.downloadUrl).toBeNull()
    expect(rel.assets[2]!.downloadUrl).toBeNull()

    const fencedOnly = parseRelease(
      "v0.0.96",
      [
        "# Blood 0.0.96",
        "",
        "Lead.",
        "",
        "```md",
        "---",
        `Blood \`0.0.96\` compiler release archives built from \`${sha}\`.`,
        "```",
      ].join("\n"),
    )
    expect(fencedOnly.commitSha).toBeNull()
    expect(fencedOnly.bodyHtml).toContain("compiler release archives built from")

    const inlineTriple = parseRelease(
      "v0.0.95",
      [
        "# Blood 0.0.95",
        "",
        "Lead.",
        "",
        "```foo``` is now supported.",
        "",
        "---",
        "",
        `Blood \`0.0.95\` compiler release archives built from \`${sha}\`.`,
      ].join("\n"),
    )
    expect(inlineTriple.commitSha).toBe(sha)
    expect(inlineTriple.bodyHtml).toContain("<code>foo</code> is now supported.")
    expect(inlineTriple.bodyHtml).not.toContain("compiler release archives built from")

    const noAssets = parseRelease(
      "v0.0.97",
      [
        "# Blood 0.0.97",
        "",
        "Lead.",
        "",
        "---",
        "",
        `Blood \`0.0.97\` compiler release archives built from \`${sha}\` ([workflow run](https://github.com/anomalyco/blood/actions/runs/42)).`,
        "",
        "Source-only tag.",
      ].join("\n"),
    )
    const page = renderChangelogPage([noAssets], { cssHref: "./changelog.css", jsHref: "./changelog.js" })
    expect(page).toContain("https://github.com/anomalyco/blood/actions/runs/42")
    expect(page).toContain("Source-only tag.")
    expect(page).not.toContain('class="cl-asset-list"')
  })

  test("splits the lead from rendered GFM without breaking reference links or opening blocks", () => {
    const refLead = parseRelease(
      "v0.0.94",
      "# Blood 0.0.94\n\nSee [docs][d].\n\nMore [docs][d].\n\n[d]: https://example.com",
    )
    expect(refLead.leadHtml).toBe('See <a href="https://example.com/" target="_blank" rel="noopener">docs</a>.')
    expect(refLead.bodyHtml).toBe('<p>More <a href="https://example.com/" target="_blank" rel="noopener">docs</a>.</p>')

    const refOnly = parseRelease("v0.0.94", "# Blood 0.0.94\n\nSee [docs][d].\n\n[d]: https://example.com")
    expect(refOnly.leadHtml).toBe('See <a href="https://example.com/" target="_blank" rel="noopener">docs</a>.')
    expect(refOnly.bodyHtml).toBe("")

    const setext = parseRelease("v0.0.94", "# Blood 0.0.94\n\nBreaking changes\n---\n\n- a")
    expect(setext.leadHtml).toBe("")
    expect(setext.hasBreaking).toBe(true)
    expect(setext.bodyHtml).toBe('<h3 data-kind="breaking">Breaking changes</h3>\n<ul><li>a</li></ul>')

    const plusList = parseRelease("v0.0.94", "# Blood 0.0.94\n\n+ one\n+ two")
    expect(plusList.leadHtml).toBe("")
    expect(plusList.bodyHtml).toBe("<ul><li>one</li><li>two</li></ul>")

    const parenList = parseRelease("v0.0.94", "# Blood 0.0.94\n\n1) one\n2) two")
    expect(parenList.leadHtml).toBe("")
    expect(parenList.bodyHtml).toBe("<ol><li>one</li><li>two</li></ol>")

    const table = parseRelease("v0.0.94", "# Blood 0.0.94\n\n| a | b |\n| - | - |\n| 1 | 2 |")
    expect(table.leadHtml).toBe("")
    expect(table.bodyHtml).toBe("<table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>")

    const sha = "c".repeat(40)
    const indented = parseRelease(
      "v0.0.94",
      `\n  # Blood 0.0.94  \n  \n    code line\n    line 2\n\n---\n\nBlood \`0.0.94\` compiler release archives built from \`${sha}\`.\n`,
    )
    expect(indented.title).toBe("Blood 0.0.94")
    expect(indented.leadHtml).toBe("")
    expect(indented.bodyHtml).toBe('<pre class="cl-code"><code>code line\nline 2</code></pre>')
    expect(indented.commitSha).toBe(sha)

    const indentedNoH1 = parseRelease("v0.0.94", "\n    # not a title\n    line 2\n")
    expect(indentedNoH1.title).toBe("Blood 0.0.94")
    expect(indentedNoH1.leadHtml).toBe("")
    expect(indentedNoH1.bodyHtml).toBe('<pre class="cl-code"><code># not a title\nline 2</code></pre>')

    const escapedClose = parseRelease(
      "v0.0.94",
      '# Blood 0.0.94\n\nBefore </p>, `</p>`, and [x](https://example.com "</p>") after.\n\nBody.',
    )
    expect(escapedClose.leadHtml).toBe(
      'Before &lt;/p&gt;, <code>&lt;/p&gt;</code>, and <a href="https://example.com/" title="&lt;/p&gt;" target="_blank" rel="noopener">x</a> after.',
    )
    expect(escapedClose.bodyHtml).toBe("<p>Body.</p>")

    const page = renderChangelogPage([setext, plusList], { cssHref: "./changelog.css", jsHref: "./changelog.js" })
    expect(page).toContain('<span class="cl-flag">breaking</span>')
    expect(page).not.toContain('class="cl-lead"')
  })
})

describe("built output and CSP compliance", () => {
  test("changelog.html renders every release with no inline scripts or event handlers", async () => {
    const releases = await loadReleases(RELEASES_DIR)
    const html = await Bun.file(join(DIST_ASSETS, "changelog.html")).text()

    for (const r of releases) {
      expect(html).toContain(`id="${r.tag}"`)
      expect(html).toContain(`href="https://github.com/anomalyco/blood/releases/tag/${r.tag}"`)
    }
    expect(html).toContain('<span class="cl-stamp">latest</span>')
    expect(html).toContain("blood update")

    // Every <script> tag must be an external src with an empty body (matches worker.ts CSP).
    const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
    expect(scripts.length).toBe(1)
    for (const [, attrs, body] of scripts) {
      expect(attrs).toMatch(/\bsrc="\.\/changelog\.js(\?v=[a-z0-9]+)?"/)
      expect(body!.trim()).toBe("")
    }
    // No inline event handler attributes or nested anchors.
    expect(html).not.toMatch(/<[a-z][^>]*\son[a-z]+\s*=/i)
    expect(html).not.toMatch(/<a\b[^>]*>(?:(?!<\/a>)[\s\S])*<a\b/)
  })

  test("built index.html and changelog.html contain zero dead per-tool links", async () => {
    const indexHtml = await Bun.file(join(DIST_ASSETS, "index.html")).text()
    const changelogHtml = await Bun.file(join(DIST_ASSETS, "changelog.html")).text()
    const homeJs = await Bun.file(join(DIST_ASSETS, "Home.js")).text()

    const deadHref = /href="(?:https:\/\/blood-lang\.org)?\/(?:bgrep|bfd|bdu|bjq|bawk)\/?"/
    expect(indexHtml).not.toMatch(deadHref)
    expect(changelogHtml).not.toMatch(deadHref)
    expect(homeJs).not.toMatch(/href:"(?:https:\/\/blood-lang\.org)?\/(?:bgrep|bfd|bdu|bjq|bawk)\/?"/)
    expect(indexHtml).toContain('href="./changelog"')
  })
})

describe("worker routing and redirects", () => {
  const makeEnv = (seen: string[]) => ({
    CANONICAL_HOST: "blood-lang.org",
    ASSETS: {
      async fetch(req: Request) {
        const path = new URL(req.url).pathname
        seen.push(path)
        if (path === "/changelog") {
          return new Response("<!doctype html><title>Changelog - Blood</title>", {
            status: 200,
            headers: { "Content-Type": "text/html; charset=utf-8" },
          })
        }
        return new Response("Not found", { status: 404 })
      },
    },
  })

  test("serves /changelog with security headers and redirects /changelog/ to /changelog", async () => {
    const seen: string[] = []
    const env = makeEnv(seen)

    const ok = await worker.fetch(new Request("https://blood-lang.org/changelog"), env)
    expect(ok.status).toBe(200)
    expect(ok.headers.get("Cache-Control")).toBe("public, max-age=0, must-revalidate")
    expect(ok.headers.get("Content-Security-Policy")).toContain("script-src 'self'")
    expect(seen).toEqual(["/changelog"])

    const slash = await worker.fetch(new Request("https://blood-lang.org/changelog/?from=nav"), env)
    expect(slash.status).toBe(301)
    expect(slash.headers.get("Location")).toBe("https://blood-lang.org/changelog?from=nav")
  })

  test("redirects removed per-tool routes (with and without trailing slash) to GitHub", async () => {
    const expected: [string, string][] = [
      ["/bgrep", "https://github.com/anomalyco/blood/tree/dev/apps/bgrep"],
      ["/bfd", "https://github.com/anomalyco/blood/tree/dev/apps/bfd"],
      ["/bdu", "https://github.com/anomalyco/blood/tree/dev/apps/bdu"],
      ["/bjq", "https://github.com/anomalyco/blood/tree/dev/apps/bjq"],
      ["/bawk", "https://github.com/anomalyco/blood/tree/dev/apps/bawk2"],
    ]
    const seen: string[] = []
    const env = makeEnv(seen)
    for (const [route, target] of expected) {
      for (const path of [route, `${route}/`]) {
        const res = await worker.fetch(new Request(`https://blood-lang.org${path}`), env)
        expect(res.status).toBe(301)
        expect(res.headers.get("Location")).toBe(target)
      }
    }
    expect(seen).toEqual([])
  })
})
