import { readdir } from "node:fs/promises"
import { join } from "node:path"
import { highlightBlood, highlightShell } from "./vendor/landing-base/src/highlight"

const REPO_URL = "https://github.com/anomalyco/blood"
const WORKFLOW_RUN_PREFIX = `${REPO_URL}/actions/runs/`
const DISCORD_URL = "https://discord.gg/blood-lang"
const SITE_URL = "https://blood-lang.org"

const RELEASE_FILE_RE = /^(v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)\.md$/
const ASSET_NAME_RE = /^(?!\.\.?$)[A-Za-z0-9._-]+$/
const ISSUE_REF_RE = /^#([1-9]\d{0,6})$/
const BARE_ISSUE_RE = /(^|[\s(\[])#([1-9]\d{0,6})(?![A-Za-z0-9_])/g
const ALERT_RE = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$/i
const INLINE_HTML_TAG_RE = /^<[A-Za-z/!?][\s\S]*>$/

// Exact Blood drop and Anton wordmark geometry shared with sheet.tsx.
const DROP_BOX = "354 297.48 316 450.54"
const DROP_PATH = "M 494.75 307.36 A 20 20 0 0 1 529.25 307.36 L 648.24 510 A 158 158 0 1 1 375.76 510 Z"
const ANTON_BLOOD = [946.09, 15.39, 933.07] as const
const ANTON_STRETCH = 1000 / ANTON_BLOOD[0]
const ANTON_CAP = 347.19
const ANTON_LEFT = ANTON_BLOOD[1] * ANTON_STRETCH
const ANTON_WIDTH = (ANTON_BLOOD[2] - ANTON_BLOOD[1]) * ANTON_STRETCH
const ANTON_ADV = ANTON_BLOOD[0] * ANTON_STRETCH

const OUT_ARROW =
  '<svg class="cl-out" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true"><path d="M2.25 9.75 9.5 2.5" vector-effect="non-scaling-stroke"/><path d="M4.25 2.25H9.75V7.75" vector-effect="non-scaling-stroke"/></svg>'

export interface ReleaseAsset {
  name: string
  sha256: string
  note?: string
  downloadUrl: string | null
}

export interface Release {
  tag: string
  version: string
  title: string
  leadHtml: string
  bodyHtml: string
  commitSha: string | null
  workflowUrl: string | null
  assets: ReleaseAsset[]
  assetsNoteHtml: string
  platforms: string[]
  hasChecksums: boolean
  hasBreaking: boolean
}

/** Sort semver tags descending (newest release first; stable beats prerelease). */
export function compareSemverDesc(a: string, b: string): number {
  try {
    return Bun.semver.order(b, a)
  } catch {
    return b.localeCompare(a)
  }
}

/** Allow only https:// URLs (no credentials), single-slash root-relative paths, and #fragments. */
export function safeHref(raw: string): string | null {
  const trimmed = raw.trim()
  if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) return null
  if (trimmed.startsWith("#")) return trimmed
  if (trimmed.startsWith("/")) {
    if (trimmed.startsWith("//") || trimmed.startsWith("/\\")) return null
    return trimmed
  }
  if (!/^https:\/\/[^/\\]/i.test(trimmed)) return null
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol !== "https:" || !parsed.hostname) return null
    if (parsed.username || parsed.password) return null
    return parsed.toString()
  } catch {
    return null
  }
}

function issueLink(num: string): string {
  return `<a class="cl-ref" href="${REPO_URL}/issues/${num}" target="_blank" rel="noopener">#${num}</a>`
}

function linkifyText(raw: string): string {
  if (INLINE_HTML_TAG_RE.test(raw)) return Bun.escapeHTML(raw)
  let out = ""
  let last = 0
  for (const m of raw.matchAll(BARE_ISSUE_RE)) {
    const idx = m.index! + m[1]!.length
    out += Bun.escapeHTML(raw.slice(last, idx)) + issueLink(m[2]!)
    last = m.index! + m[0].length
  }
  return out + Bun.escapeHTML(raw.slice(last))
}

function isBreakingHeading(plain: string): boolean {
  return /\bbreaking\b/i.test(plain) && !/\b(?:no|non|not|without|zero)[-\s]+breaking\b/i.test(plain)
}

function cellAlign(meta?: { align?: "left" | "center" | "right" }): string {
  const align = meta?.align
  return align === "left" || align === "center" || align === "right" ? ` align="${align}"` : ""
}

function renderCodeBlock(code: string, langRaw: string): string {
  const lang = langRaw.trim().toLowerCase().split(/\s+/)[0] ?? ""
  let inner: string
  if (lang === "blood") inner = highlightBlood(code)
  else if (lang === "sh" || lang === "bash" || lang === "zsh" || lang === "shell") inner = highlightShell(code)
  else inner = Bun.escapeHTML(code)
  const attr = lang && /^[a-z0-9_+-]+$/.test(lang) ? ` data-lang="${Bun.escapeHTML(lang)}"` : ""
  return `<pre class="cl-code"><code${attr}>${inner}</code></pre>`
}

/** Strip leading blank lines and trailing whitespace while preserving first-line indentation. */
function trimBlankLines(text: string): string {
  return text.replace(/^(?:[ \t]*\n)+/, "").trimEnd()
}

/**
 * Render GFM via Bun.markdown.render with raw HTML escaped exactly once.
 *
 * Bun.markdown.render invokes `text` bottom-up for leaf runs (including inside
 * code, codespan, html, link, and image in Bun 1.4.x). Buffering leaf runs into
 * per-call tokens lets each container choose raw, plain-escaped, or #NNN-linked
 * output in a single final pass without double-escaping or nested <a> tags, and
 * stays correct if a newer Bun skips `text` inside code/codespan/html.
 */
function renderMarkdownWithMeta(markdown: string): { html: string; hasBreaking: boolean } {
  const texts: string[] = []
  const nextOpen = (): string => `\uE000${crypto.randomUUID().replaceAll("-", "")}`
  let open = nextOpen()
  while (markdown.includes(open)) open = nextOpen()
  const close = "\uE001"
  const tokenRe = new RegExp(`${open}([PC]?)(\\d+)${close}`, "g")
  const plainToken = (s: string): string => `${open}P${texts.push(s) - 1}${close}`

  const toRaw = (s: string): string =>
    s.replace(tokenRe, (_, kind: string, n: string) => (kind === "C" ? `#${n}` : texts[Number(n)]!))

  const disableRefs = (s: string): string =>
    s
      .replace(/<\/?a\b[^>]*>/g, "")
      .replace(tokenRe, (_, kind: string, n: string) =>
        kind === "C" ? `<code>#${n}</code>` : `${open}P${n}${close}`,
      )

  let hasBreaking = false
  const rendered = Bun.markdown.render(
    markdown,
    {
      text: (s) => `${open}${texts.push(s) - 1}${close}`,
      html: (c) => Bun.escapeHTML(toRaw(c)),
      code: (c, meta) => `${renderCodeBlock(toRaw(c).replace(/\n$/, ""), meta?.language ?? "")}\n`,
      codespan: (c) => {
        const raw = toRaw(c)
        const ref = ISSUE_REF_RE.exec(raw.trim())
        return ref ? `${open}C${ref[1]!}${close}` : `<code>${Bun.escapeHTML(raw)}</code>`
      },
      link: (c, meta) => {
        const label = disableRefs(c)
        const href = safeHref(meta.href)
        if (!href) return label
        const title = meta.title ? ` title="${plainToken(meta.title)}"` : ""
        const ext = href.startsWith("https://") ? ' target="_blank" rel="noopener"' : ""
        return `<a href="${plainToken(href)}"${title}${ext}>${label}</a>`
      },
      // Render alt text only so external images cannot leak requests or violate CSP.
      image: (c) => disableRefs(c).replace(/<[^>]*>/g, ""),
      strong: (c) => `<strong>${c}</strong>`,
      emphasis: (c) => `<em>${c}</em>`,
      strikethrough: (c) => `<del>${c}</del>`,
      paragraph: (c) => `<p>${c}</p>\n`,
      // h1 is page title and h2 is release version, so release sections start at h3.
      heading: (c, { level }) => {
        const plain = toRaw(c.replace(/<[^>]*>/g, ""))
        const tag = level <= 2 ? "h3" : "h4"
        let kind = ""
        if (isBreakingHeading(plain)) {
          kind = ' data-kind="breaking"'
          if (level <= 3) hasBreaking = true
        } else if (/\bknown issues?\b/i.test(plain)) {
          kind = ' data-kind="known"'
        }
        return `<${tag}${kind}>${c}</${tag}>\n`
      },
      blockquote: (c) => {
        const first = /^<p>([^\n<]*)(\n|<\/p>\n?)/.exec(c)
        const alert = first ? ALERT_RE.exec(toRaw(first[1]!)) : null
        if (first && alert) {
          const kind = alert[1]!.toLowerCase()
          const rest = c.slice(first[0].length)
          const inner = (first[2] === "\n" ? `<p>${rest}` : rest).trim()
          return `<aside class="cl-callout cl-callout-${kind}"><p class="cl-callout-label">${kind}</p>${inner}</aside>\n`
        }
        return `<blockquote>${c.trim()}</blockquote>\n`
      },
      list: (c, meta) => {
        const tag = meta.ordered ? "ol" : "ul"
        const start = meta.ordered && meta.start && meta.start !== 1 ? ` start="${meta.start}"` : ""
        return `<${tag}${start}>${c}</${tag}>\n`
      },
      listItem: (c) => `<li>${c.trim()}</li>`,
      hr: () => "<hr>\n",
      table: (c) => `<table>${c}</table>\n`,
      thead: (c) => `<thead>${c}</thead>`,
      tbody: (c) => `<tbody>${c}</tbody>`,
      tr: (c) => `<tr>${c}</tr>`,
      th: (c, meta) => `<th${cellAlign(meta)}>${c}</th>`,
      td: (c, meta) => `<td${cellAlign(meta)}>${c}</td>`,
    },
    { tables: true, strikethrough: true, tasklists: false },
  )

  const html = rendered
    .replace(tokenRe, (_, kind: string, n: string) => {
      if (kind === "C") return issueLink(n)
      const raw = texts[Number(n)]!
      return kind !== "P" ? linkifyText(raw) : Bun.escapeHTML(raw)
    })
    .trim()

  return { html, hasBreaking }
}

/** Render GitHub-flavored Markdown safely (raw HTML is always escaped once). */
export function renderMarkdown(markdown: string): string {
  return renderMarkdownWithMeta(markdown).html
}

function detectPlatforms(assets: ReleaseAsset[]): string[] {
  const names = assets.map(a => a.name)
  const found: string[] = []
  if (names.some(n => n.includes("macos-arm64"))) found.push("macOS arm64")
  if (names.some(n => n.includes("linux-x86_64"))) found.push("Linux x86-64")
  if (names.some(n => n.includes("linux-arm64"))) found.push("Linux arm64")
  if (names.some(n => n.includes("windows-x86_64"))) found.push("Windows x86-64")
  return found
}

function findLastFooterSeparator(text: string): number {
  let fenceChar = ""
  let fenceLen = 0
  let lastSep = -1
  let pos = 0
  for (const line of text.split("\n")) {
    if (fenceChar) {
      if (new RegExp(`^ {0,3}${fenceChar}{${fenceLen},}[ \\t]*$`).test(line)) fenceChar = ""
    } else {
      const open = /^ {0,3}(`{3,}(?=[^`]*$)|~{3,})/.exec(line)
      if (open) {
        fenceChar = open[1]![0]!
        fenceLen = open[1]!.length
      } else if (line === "---" && pos > 0 && pos + 3 < text.length) {
        lastSep = pos - 1
      }
    }
    pos += line.length + 1
  }
  return lastSep
}

function parseArchiveFooter(tag: string, footer: string): {
  commitSha: string | null
  workflowUrl: string | null
  assets: ReleaseAsset[]
  assetsNoteHtml: string
} | null {
  const trimmed = footer.trim()
  const head = /^Blood `[^`]+` compiler release archives built from `([0-9a-f]{40})`(?: \(\[workflow run\]\(([^)\s]+)\)\))?\./.exec(trimmed)
  if (!head) return null

  const commitSha = head[1]!
  const workflowUrl = head[2] ? safeHref(head[2]) : null
  const restLines = trimmed.slice(head[0].length).trim().split("\n")
  const assets: ReleaseAsset[] = []
  const notes: string[] = []
  let inAssets = false

  for (const raw of restLines) {
    const line = raw.trim()
    if (!line) continue
    if (/^###\s+Assets\s*$/i.test(line)) {
      inAssets = true
      continue
    }
    if (inAssets) {
      const m = /^-\s+`([^`]+)`\s+\((?:(.+?);\s*)?SHA-256\s+`([0-9a-f]{64})`\)\s*$/.exec(line)
      if (m) {
        const name = m[1]!
        const note = m[2]?.trim() || undefined
        const sha256 = m[3]!
        const downloadUrl = ASSET_NAME_RE.test(name)
          ? `${REPO_URL}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(name)}`
          : null
        assets.push({ name, sha256, note, downloadUrl })
        continue
      }
      inAssets = false
    }
    notes.push(line)
  }

  return {
    commitSha,
    workflowUrl: workflowUrl && workflowUrl.startsWith(WORKFLOW_RUN_PREFIX) ? workflowUrl : null,
    assets,
    assetsNoteHtml: notes.length ? renderMarkdown(notes.join("\n\n")) : "",
  }
}

/** Parse one archived releases/vX.Y.Z.md document into structured, escaped HTML. */
export function parseRelease(tag: string, rawMarkdown: string): Release {
  const version = tag.startsWith("v") ? tag.slice(1) : tag
  let text = trimBlankLines(rawMarkdown.replace(/\r\n/g, "\n"))

  let title = `Blood ${version}`
  const h1 = /^ {0,3}#[ \t]+([^\n]+)(?:\n|$)/.exec(text)
  if (h1) {
    title = h1[1]!.trim() || title
    text = trimBlankLines(text.slice(h1[0].length))
  }

  // Split off the trailing archive/checksum footer generated by compiler-publish.sh.
  let commitSha: string | null = null
  let workflowUrl: string | null = null
  let assets: ReleaseAsset[] = []
  let assetsNoteHtml = ""
  const sep = findLastFooterSeparator(text)
  if (sep !== -1) {
    const parsed = parseArchiveFooter(tag, text.slice(sep + 5))
    if (parsed) {
      commitSha = parsed.commitSha
      workflowUrl = parsed.workflowUrl
      assets = parsed.assets
      assetsNoteHtml = parsed.assetsNoteHtml
      text = text.slice(0, sep).trimEnd()
    }
  }

  // Render once so Bun.markdown stays the single block parser, then pull out an
  // opening top-level paragraph as the release lead. Paragraphs are leaf blocks
  // and raw HTML and attributes are escaped, so the first </p> always closes it.
  const { html, hasBreaking } = renderMarkdownWithMeta(text)
  let leadHtml = ""
  let bodyHtml = html
  if (html.startsWith("<p>")) {
    const end = html.indexOf("</p>")
    if (end !== -1) {
      leadHtml = html.slice(3, end)
      bodyHtml = html.slice(end + 4).trimStart()
    }
  }

  return {
    tag,
    version,
    title,
    leadHtml,
    bodyHtml,
    commitSha,
    workflowUrl,
    assets,
    assetsNoteHtml,
    platforms: detectPlatforms(assets),
    hasChecksums: assets.some(a => a.name === "SHA256SUMS.txt"),
    hasBreaking,
  }
}

/**
 * Load all published release notes from releases/v*.md, sorted newest-first by semver.
 * Strictly reads top-level regular files only, so releases/pending/, releases/private/,
 * and symlinks are never included.
 */
export async function loadReleases(releasesDir: string): Promise<Release[]> {
  const entries = await readdir(releasesDir, { withFileTypes: true })
  const tags: string[] = []
  for (const entry of entries) {
    if (!entry.isFile()) continue
    const m = RELEASE_FILE_RE.exec(entry.name)
    if (m) tags.push(m[1]!)
  }
  tags.sort(compareSemverDesc)
  if (tags.length === 0) {
    throw new Error(`No published release notes found in ${releasesDir}`)
  }
  const releases: Release[] = []
  for (const tag of tags) {
    const md = await Bun.file(join(releasesDir, `${tag}.md`)).text()
    releases.push(parseRelease(tag, md))
  }
  return releases
}

function renderAssets(release: Release): string {
  if (release.assets.length === 0 && !release.workflowUrl && !release.assetsNoteHtml) return ""
  const rows = release.assets.map(asset => {
    const nameHtml = asset.downloadUrl
      ? `<a class="cl-asset-name" href="${Bun.escapeHTML(asset.downloadUrl)}" target="_blank" rel="noopener">${Bun.escapeHTML(asset.name)}</a>`
      : `<span class="cl-asset-name">${Bun.escapeHTML(asset.name)}</span>`
    const noteHtml = asset.note ? `<span class="cl-asset-note">${Bun.escapeHTML(asset.note)}</span>` : ""
    return `<li class="cl-asset-row"><div class="cl-asset-file">${nameHtml}${noteHtml}</div><code class="cl-asset-sha" title="SHA-256">${Bun.escapeHTML(asset.sha256)}</code></li>`
  }).join("\n")

  const provParts: string[] = []
  if (release.commitSha) {
    const shaEsc = Bun.escapeHTML(release.commitSha)
    const shortEsc = Bun.escapeHTML(release.commitSha.slice(0, 12))
    provParts.push(`built from <a href="${REPO_URL}/commit/${shaEsc}" target="_blank" rel="noopener"><code>${shortEsc}</code></a>`)
  }
  if (release.workflowUrl) {
    provParts.push(`<a href="${Bun.escapeHTML(release.workflowUrl)}" target="_blank" rel="noopener">workflow run${OUT_ARROW}</a>`)
  }
  const provenance = provParts.length ? `<p class="cl-assets-prov">${provParts.join(" · ")}</p>` : ""
  const listHtml = release.assets.length ? `<ul class="cl-asset-list">\n      ${rows}\n    </ul>` : ""

  return `<details class="cl-assets">
  <summary><span>assets &amp; sha-256 checksums</span><span class="cl-count">${release.assets.length}</span></summary>
  <div class="cl-assets-body">
    ${provenance}
    ${listHtml}
    ${release.assetsNoteHtml ? `<div class="cl-assets-note">${release.assetsNoteHtml}</div>` : ""}
  </div>
</details>`
}

function renderRelease(release: Release, isLatest: boolean, prevTag: string | null): string {
  const tagEsc = Bun.escapeHTML(release.tag)
  const releaseUrl = `${REPO_URL}/releases/tag/${encodeURIComponent(release.tag)}`
  const links: string[] = [
    `<a href="${releaseUrl}" target="_blank" rel="noopener">release${OUT_ARROW}</a>`,
  ]
  if (prevTag) {
    links.push(
      `<a href="${REPO_URL}/compare/${encodeURIComponent(prevTag)}...${encodeURIComponent(release.tag)}" target="_blank" rel="noopener">compare${OUT_ARROW}</a>`,
    )
  }
  if (release.hasChecksums) {
    links.push(
      `<a href="${REPO_URL}/releases/download/${encodeURIComponent(release.tag)}/SHA256SUMS.txt" target="_blank" rel="noopener">checksums${OUT_ARROW}</a>`,
    )
  }

  const commitHtml = release.commitSha
    ? `<p class="cl-commit">commit <a href="${REPO_URL}/commit/${Bun.escapeHTML(release.commitSha)}" target="_blank" rel="noopener">${Bun.escapeHTML(release.commitSha.slice(0, 7))}</a></p>`
    : ""
  const platformsHtml = release.platforms.length
    ? `<p class="cl-platforms">${release.platforms.map(p => Bun.escapeHTML(p)).join(" · ")}</p>`
    : ""
  const badges: string[] = []
  if (isLatest) badges.push('<span class="cl-stamp">latest</span>')
  if (release.hasBreaking) badges.push('<span class="cl-flag">breaking</span>')

  return `<article id="${tagEsc}" class="cl-release" aria-labelledby="h-${tagEsc}">
  <header class="cl-rail">
    <div class="cl-rail-inner">
      <div class="cl-ver-row">
        <h2 id="h-${tagEsc}" class="cl-ver"><a href="#${tagEsc}">${tagEsc}</a></h2>
        ${badges.join("")}
      </div>
      ${commitHtml}
      ${platformsHtml}
      <nav class="cl-links" aria-label="${tagEsc} links">
        ${links.join("\n        ")}
      </nav>
    </div>
  </header>
  <div class="cl-body">
    ${release.leadHtml ? `<p class="cl-lead">${release.leadHtml}</p>` : ""}
    ${release.bodyHtml}
    ${renderAssets(release)}
  </div>
</article>`
}

/** Render the standalone static /changelog HTML page (zero inline scripts or event handlers). */
export function renderChangelogPage(
  releases: Release[],
  opts: { cssHref: string; jsHref: string },
): string {
  if (releases.length === 0) throw new Error("Cannot render changelog with zero releases")
  const latest = releases[0]!
  const countLabel = `${releases.length} ${releases.length === 1 ? "release" : "releases"}`
  const description = `Release notes, breaking changes, and SHA-256 checksums for the Blood compiler. Latest release: ${latest.tag}.`
  const jumpLinks = releases
    .map((r, i) => `<a href="#${Bun.escapeHTML(r.tag)}"${i === 0 ? ' data-latest=""' : ""}>${Bun.escapeHTML(r.tag)}</a>`)
    .join("")
  const articles = releases
    .map((r, i) => renderRelease(r, i === 0, releases[i + 1]?.tag ?? null))
    .join("\n")

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Changelog - Blood</title>
<meta name="description" content="${Bun.escapeHTML(description)}">
<meta name="theme-color" content="#090909">
<link rel="canonical" href="${SITE_URL}/changelog">
<link rel="alternate" type="text/plain" href="./llms.txt">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Blood">
<meta property="og:url" content="${SITE_URL}/changelog">
<meta property="og:title" content="Changelog - Blood">
<meta property="og:description" content="${Bun.escapeHTML(description)}">
<meta property="og:image" content="${SITE_URL}/card.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Blood compiler changelog">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="./favicon.svg">
<link rel="preload" href="./fonts/openmono-kinky-400.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="./fonts/openmono-kinky-400i.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="./fonts/openmono-brand-700.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="./fonts/openmono-cond-500.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="./fonts/anton.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${Bun.escapeHTML(opts.cssHref)}">
</head>
<body>
<div class="cl-root">
  <svg width="0" height="0" class="cl-ink-defs" aria-hidden="true">
    <filter id="bs-ink" x="-6%" y="-6%" width="112%" height="112%" color-interpolation-filters="sRGB">
      <feTurbulence type="fractalNoise" baseFrequency="0.025 0.0325" numOctaves="2" seed="3" result="n"/>
      <feDisplacementMap in="SourceGraphic" in2="n" scale="1.9" xChannelSelector="R" yChannelSelector="G"/>
    </filter>
    <filter id="bs-stamp-ink" x="-12%" y="-25%" width="124%" height="150%" color-interpolation-filters="sRGB">
      <feTurbulence type="fractalNoise" baseFrequency="0.055 0.085" numOctaves="2" seed="7" result="n"/>
      <feDisplacementMap in="SourceGraphic" in2="n" scale="3.4" xChannelSelector="R" yChannelSelector="G"/>
    </filter>
  </svg>
  <div class="cl-ink-grain" aria-hidden="true"></div>
  <div class="cl-ink-grain cl-ink-paper" aria-hidden="true"></div>

  <div class="cl-sheet">
    <main class="cl-main">
      <header class="cl-hero">
        <div class="cl-lockup-bar">
          <a class="cl-lockup" href="./" aria-label="Back to Blood" title="blood-lang.org">
            <svg class="cl-lockup-drop" viewBox="${DROP_BOX}" fill="currentColor" aria-hidden="true">
              <path d="${DROP_PATH}"/>
            </svg>
            <svg class="cl-lockup-word" viewBox="${ANTON_LEFT} 0 ${ANTON_WIDTH} ${ANTON_CAP}" preserveAspectRatio="none" aria-hidden="true">
              <text x="0" y="${ANTON_CAP}" textLength="${ANTON_ADV}" lengthAdjust="spacingAndGlyphs" font-size="404" fill="currentColor">BLOOD</text>
            </svg>
          </a>
          <nav class="cl-folio" aria-label="Site">
            <a href="./">home</a>
            <a href="${REPO_URL}" target="_blank" rel="noopener">github${OUT_ARROW}</a>
            <a href="${DISCORD_URL}" target="_blank" rel="noopener">discord${OUT_ARROW}</a>
            <a href="./llms.txt">llms.txt</a>
          </nav>
        </div>

        <div class="cl-masthead">
          <div class="cl-title-row">
            <h1>changelog</h1>
            <p class="cl-meta-line"><span>${Bun.escapeHTML(countLabel)}</span><span>latest <a href="#${Bun.escapeHTML(latest.tag)}">${Bun.escapeHTML(latest.tag)}</a></span></p>
          </div>
          <p class="cl-intro">
            Compiler releases, breaking changes, and SHA-256 checksums.
            <span class="cl-intro-sub">Every entry is generated directly from the archived release notes in <a href="${REPO_URL}/tree/HEAD/releases" target="_blank" rel="noopener">releases/</a>.</span>
          </p>
          <p class="cl-warning">
            <strong>early pre-alpha.</strong> no backward compatibility before 1.0. cryptography and TLS are unaudited; do not use them in production.
          </p>

          <div class="cl-update">
            <div class="cl-cmd-box">
              <span class="cl-prompt" aria-hidden="true">$</span>
              <code class="cl-cmd">blood update</code>
              <button type="button" class="cl-copy" data-copy="blood update" aria-label="Copy blood update command">copy</button>
            </div>
            <div class="cl-update-links">
              <a href="${REPO_URL}#readme" target="_blank" rel="noopener">install guide${OUT_ARROW}</a>
              <a href="${REPO_URL}/releases" target="_blank" rel="noopener">all GitHub releases${OUT_ARROW}</a>
            </div>
          </div>

          <nav class="cl-jump" aria-label="Jump to version">
            <span class="cl-jump-label">versions</span>
            <div class="cl-jump-list">${jumpLinks}</div>
          </nav>
        </div>
      </header>

      <section class="cl-releases" aria-label="Releases">
        ${articles}
      </section>
    </main>

    <footer class="cl-footer">
      <div class="cl-copyright">
        <a class="cl-sig-link" href="https://anoma.ly" aria-label="Anomaly">
          <span class="cl-sig-mark" aria-hidden="true"></span>
        </a>
        <p class="cl-colophon">
          ©2026 <a href="https://anoma.ly">anomaly</a> · <a href="./">home</a> · <a href="${REPO_URL}" target="_blank" rel="noopener">github</a> · <a href="${DISCORD_URL}" target="_blank" rel="noopener">discord</a> · <a href="./llms.txt">llms.txt</a>
        </p>
      </div>
    </footer>
  </div>
</div>
<script type="module" src="${Bun.escapeHTML(opts.jsHref)}"></script>
</body>
</html>
`
}
