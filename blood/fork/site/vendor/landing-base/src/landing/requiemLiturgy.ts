/**
 * Act III of the requiem (bloodRequiem.ts): the page's own words turn into compiler liturgy.
 *
 * Every change is a write to an existing Text node's `data`, recorded in one ledger
 * (`Map<Text, Possession>`) that holds the node's true words, so `exorcise()` can put every word
 * back in one synchronous pass and `heal()` can do it gently, viewport first. Nothing is added to
 * or removed from the DOM, so React's own nodes stay its own. If the app rewrites a possessed node
 * (a tab steps), the ledger takes the app's new words as the truth and never writes over them.
 *
 * Every face on the site is monospace, so a swap of the same length takes the same width. Numbers
 * keep every separator and unit and only trade digits for hex, so they cannot move a pixel. Phrase
 * swaps are measured: the block around each one (its size, and where every element inside it
 * sits) is read before and after, and any swap that moved anything goes back to the number-only
 * form in the same task, before a frame is painted. Nothing anyone might copy is touched.
 */

/** Never possessed: code, commands, links, controls, the chart's rack, and anything copyable. */
const SACRED = [
  "code", "pre", "kbd", "samp", "a[href]", "button", "input", "textarea", "select", "option", "label",
  "script", "style", "noscript", "svg", "[contenteditable]", "[role=button]", "[role=tab]", "[role=tablist]",
  ".bs-install-inline", ".bs-install-bar", ".bs-command", ".bs-copy", ".bs-code", ".bs-out", ".bs-tabs",
  ".bs-charts", ".nb-wrap", ".bs-sr-only", ".bs-corner", ".bg-verify-code", "[data-copy]",
  // The requiem's own overlays (not <html>, which carries the act).
  "body [data-requiem]",
].join(", ")
/** Words that look like something to type or paste. */
const COPYABLE = /:\/\/|\bbrew\b|\bcurl\b|\bnpx\b|\$ |\.sh\b|\.md\b/i
const BLOCK = "p, dd, dt, li, h1, h2, h3, h4, h5, h6, td, th, figcaption, blockquote, div"

/* ------------------------------------------------------------------ the liturgy */

/** For stamps and headings, fitted by length. */
const PHRASES = [
  "here lies a value. it was dropped exactly once.",
  "no borrow outlives its owner", "kept forever under its hash", "every edit is a confession",
  "what is read is kept", "dropped exactly once", "the store remembers",
  "systems confess", "nothing unclean", "dropped once", "exactly once", "one keeper",
  "confessed", "one owner", "no leaks", "confess", "unclean", "sealed", "buried", "owned", "freed", "kept", "once",
] as const

/** For prose: whole sentences, cut to length on a word and filled to the letter. */
const SENTENCES = [
  "here lies a value. it was dropped exactly once.",
  "what is read is kept.",
  "no borrow outlives its owner.",
  "every edit is a confession.",
  "kept forever under its hash.",
  "nothing unclean. one keeper.",
  "the store remembers what you forgot.",
  "every effect is named before it is done.",
  "the borrow ends. the owner remains.",
  "what was proven is never proven twice.",
  "no value is freed twice. no value is lost.",
] as const

/** Filler words by length, so a sentence cut on a word boundary still fills its slot exactly. */
const FILL = ["", "", "", "one", "kept", "owned", "sealed", "confess", "absolved", "confessed", "remembered", "unborrowed"] as const

const NBSP = " "

/** FNV-1a, 32-bit: the same words always turn the same way. */
export function fnv1a(s: string, seed = 0x811c9dc5): number {
  let h = seed >>> 0
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h >>> 0
}

const HEX = "0123456789abcdef"
/** A standalone number (not the 64 of arm64), digits with its separators. */
const NUMBER = /(?<![A-Za-z0-9])\d[\d,]*(?:\.\d+)?/g

/** `21.50 ms` → `9f.3c ms`: each digit becomes a hex digit of the number's hash, every separator stays. */
export function hashNumbers(text: string): string {
  return text.replace(NUMBER, m => {
    let h = fnv1a(m)
    let out = ""
    let letter = false
    for (const ch of m) {
      if (ch < "0" || ch > "9") { out += ch; continue }
      const nib = h & 15
      h = (h >>> 4) | ((h & 15) << 28)
      if (nib > 9) letter = true
      out += HEX[nib]
    }
    // A hash with no letter in it reads as a number: its first digit owns up.
    if (!letter) {
      const i = out.search(/\d/)
      out = out.slice(0, i) + HEX[10 + (fnv1a(m, 7) % 6)] + out.slice(i + 1)
    }
    return out
  })
}

/** The phrase (or two, joined) that fills `len` best, NBSP-padded to exactly `len`; null if none fits well. */
function fitPhrase(len: number, seed: number, center: boolean): string | null {
  const tries: string[] = [...PHRASES]
  if (len > 24) for (const a of PHRASES) for (const b of PHRASES) if (a !== b && a.length + b.length + 2 <= len) tries.push(`${a}. ${b}`)
  let best = ""
  for (let i = 0; i < tries.length; i++) {
    const p = tries[(i + seed) % tries.length]!
    if (p.length <= len && p.length > best.length) best = p
  }
  if (best.length < Math.max(3, len * 0.55)) return null
  const pad = len - best.length
  if (!center) return best + NBSP.repeat(pad)
  const left = pad >> 1
  return NBSP.repeat(left) + best + NBSP.repeat(pad - left)
}

/** Liturgy sentences filling exactly `len` characters, broken only on spaces. */
function fitProse(len: number, seed: number): string {
  let out = ""
  for (let i = 0; out.length < len; i++) out += (out ? " " : "") + SENTENCES[(seed + i) % SENTENCES.length]!
  if (out.length > len) {
    const cut = out.lastIndexOf(" ", len)
    out = cut > 0 ? out.slice(0, cut) : out.slice(0, len)
  }
  while (out.length < len) {
    const r = len - out.length
    // Three or fewer: the sentence trails off.
    if (r <= 3) { out += ".".repeat(r); break }
    out += " " + FILL[Math.min(r - 1, FILL.length - 1)]!
  }
  return out
}

/** Keep the node's own leading and trailing whitespace; swap only its core. */
function core(text: string): [string, string, string] {
  const m = /^(\s*)([\s\S]*?)(\s*)$/.exec(text)!
  return [m[1]!, m[2]!, m[3]!]
}

/* ------------------------------------------------------------------ the ledger */

type Kind = "stamp" | "head" | "rail" | "prose"

interface Possession {
  /** The true words: what the app last wrote. */
  orig: string
  /** What the liturgy wrote over them. */
  now: string
  kind: Kind
}

export class Liturgy {
  private readonly ledger = new Map<Text, Possession>()
  private readonly sacred = new WeakMap<Element, boolean>()
  private title: { orig: string; now: string } | null = null
  private stage = -1
  private healing = 0
  private healTimer = 0

  /** Words possessed right now. */
  get possessed(): number { return this.ledger.size }

  /**
   * One wave of possession, cumulative. 0: every number turns to its hash. 1: stamps and headings
   * take their liturgy. 2: rail copy, the hero's lead and a third of the prose near the viewport.
   * 3: the rest of that prose. Called again at the same stage, it is upkeep: any node the app
   * rewrote since is possessed again, its new words the truth.
   */
  wave(stage: 0 | 1 | 2 | 3): void {
    if (typeof document === "undefined" || this.healing) return
    this.stage = Math.max(this.stage, stage)
    const at = this.stage
    if (!this.title) {
      const orig = document.title
      const now = "here lies a value · dropped exactly once"
      document.title = now
      this.title = { orig, now }
    }
    const vh = window.innerHeight
    const swaps: { node: Text; next: string; safe: string; block: Element | null }[] = []
    for (const node of this.scan()) {
      const parent = node.parentElement!
      let p = this.ledger.get(node)
      if (p && node.data !== p.now) { p.orig = node.data; p.now = node.data }
      const orig = p ? p.orig : node.data
      const kind = p?.kind ?? kindOf(parent)
      const safe = hashNumbers(orig)
      let next = safe
      const seed = fnv1a(orig)
      const [lead, mid, trail] = core(orig)
      const plain = !/\s\s/.test(mid)
      if (at >= 1 && plain && (kind === "stamp" || kind === "head")) {
        const fit = fitPhrase(mid.length, seed, kind === "stamp")
        if (fit) next = lead + fit + trail
      } else if (at >= 2 && plain && mid.length >= 12 && (kind === "rail" || (kind === "prose" && seed % 3 === 0))) {
        let near = at >= 3
        if (!near) {
          const r = parent.getBoundingClientRect()
          near = r.bottom > -vh * 0.5 && r.top < vh * 1.5
        }
        if (near) next = lead + fitProse(mid.length, seed % SENTENCES.length) + trail
      }
      // A swap that once moved its block stays a number-only swap.
      if (this.held.has(node)) next = safe
      if (next === node.data) continue
      if (!p) {
        if (next === orig) continue
        p = { orig, now: orig, kind }
        this.ledger.set(node, p)
      }
      swaps.push({ node, next, safe, block: next !== safe ? parent.closest(BLOCK) : null })
    }
    if (swaps.length === 0) return

    // Measure every block a phrase swap could move, write everything, measure again, and send any
    // swap that moved its block back to the number-only form. Two layouts per wave, whatever its size.
    const blocks = new Map<Element, string>()
    for (const s of swaps) if (s.block && !blocks.has(s.block)) blocks.set(s.block, box(s.block))
    for (const s of swaps) this.write(s.node, s.next)
    const moved = new Set<Element>()
    for (const [el, before] of blocks) if (box(el) !== before) moved.add(el)
    for (const s of swaps) {
      if (!s.block || !moved.has(s.block)) continue
      this.write(s.node, s.safe)
      this.held.add(s.node)
    }
  }

  /** Nodes whose phrase swap moved their block: they only ever take the number-only form. */
  private readonly held = new WeakSet<Text>()
  /** Who is waiting for the page to be clean. */
  private readonly healed: (() => void)[] = []

  /** Put every word back now, in one synchronous pass. */
  exorcise(): void {
    if (this.healTimer) { cancelAnimationFrame(this.healTimer); this.healTimer = 0 }
    this.healing = 0
    for (const [node, p] of this.ledger) if (node.data === p.now) node.data = p.orig
    this.ledger.clear()
    if (this.title) {
      if (document.title === this.title.now) document.title = this.title.orig
      this.title = null
    }
  }

  /** Put every word back over `ms`, nearest the reader's eye first; `done` once the page is clean. */
  heal(ms: number, done?: () => void): void {
    if (done) this.healed.push(done)
    if (this.healing) return
    if (this.title && document.title === this.title.now) document.title = this.title.orig
    this.title = null
    const vh = window.innerHeight
    const order = [...this.ledger.entries()]
      .map(([node, p]) => {
        const r = node.parentElement?.getBoundingClientRect()
        const mid = r ? (r.top + r.bottom) / 2 : 1e9
        const onScreen = r ? r.bottom > 0 && r.top < vh : false
        return { node, p, d: onScreen ? Math.abs(mid - vh / 2) : 1e6 + Math.abs(mid) }
      })
      .sort((a, b) => a.d - b.d)
    const start = performance.now()
    this.healing = start
    let i = 0
    const step = () => {
      this.healTimer = 0
      if (this.healing !== start) return
      const k = (performance.now() - start) / ms
      // Eased: the first words come back slowly, as if remembered, then the rest.
      const goal = k >= 1 ? order.length : Math.ceil(order.length * k * k)
      for (; i < goal; i++) {
        const { node, p } = order[i]!
        if (node.data === p.now) node.data = p.orig
        this.ledger.delete(node)
      }
      if (i < order.length) { this.healTimer = requestAnimationFrame(step); return }
      this.exorcise()
      for (const fn of this.healed.splice(0)) fn()
    }
    this.healTimer = requestAnimationFrame(step)
  }

  private write(node: Text, text: string): void {
    const p = this.ledger.get(node)
    if (!p) return
    node.data = text
    p.now = text
  }

  /** Every Text node on the page the liturgy may touch. */
  private scan(): Text[] {
    const out: Text[] = []
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const t = n as Text
      const parent = t.parentElement
      if (!parent || !/\S/.test(t.data)) continue
      if (this.isSacred(parent)) continue
      const known = this.ledger.get(t)
      if (COPYABLE.test(known ? known.orig : t.data)) continue
      out.push(t)
    }
    return out
  }

  private isSacred(el: Element): boolean {
    let v = this.sacred.get(el)
    if (v === undefined) {
      v = el.closest(SACRED) !== null
      this.sacred.set(el, v)
    }
    return v
  }
}

function kindOf(el: Element): Kind {
  if (el.closest(".bs-stamp")) return "stamp"
  if (el.closest("h1, h2, h3, h4, dt")) return "head"
  if (el.closest(".bs-rail, .bs-hero-lead")) return "rail"
  return "prose"
}

/**
 * A block's layout as the reader sees it: its own size and where each element inside it sits
 * (a stamp, a code span, a link). A swap that moves where a line wraps moves one of these, even
 * when the block keeps its size, so it is caught too.
 */
function box(el: Element): string {
  const r = el.getBoundingClientRect()
  let sig = `${r.width.toFixed(2)}x${r.height.toFixed(2)}`
  const kids = el.getElementsByTagName("*")
  for (let i = 0; i < kids.length && i < 96; i++) {
    const k = kids[i]!.getBoundingClientRect()
    sig += `|${(k.left - r.left).toFixed(1)},${(k.top - r.top).toFixed(1)}`
  }
  return sig
}