import { type CSSProperties, useEffect, useRef, useState } from "react"
import { cellsHtml, inkCells } from "../highlight"
import { BloodCode, BloodTabSpot, BloodText, type Cell, suggestTravel, useTabStrip } from "./bloodUi"
import { BGREP_LAUNCH } from "./launchMode"
import { type EffectMode, EffectsVisSim, FAULT_OPS, type HandlerEnv } from "./EffectsVisSim"
import { NeoBloodCode, type NeoLineSpec } from "./NeoBloodCode"
import { type ProofMode, ProofVisSim } from "./ProofVisSim"
import { STORE_NODES, type StoreCycle, StoreWaveSim, storeBfs } from "./StoreWaveSim"

/*
 * The landing page's explainer bands. Each is a rail (what it is, one link) beside a column of
 * at most ~880px, so a note beside a line of code sits a few characters from it. A band is the
 * same height on every one of its tabs, so switching never moves the page below it.
 */

/* -------------------------------------------------------------------------- */
/* Shared pieces                                                              */
/* -------------------------------------------------------------------------- */

type Tone = "ok" | "warn" | "fact"
/**
 * A line of code, the note about it, and the expression in it that the note is about. `brief`
 * is the same note cut to fit beside its line, for a sentence too long for the margin.
 */
interface Line { code: string; note?: string; brief?: string; tone?: Tone; mark?: string }

/** Character cells, and the HTML that prints them. */
interface Ink { html: string; cells: Cell[] }
const ink = (cells: Cell[]): Ink => ({ html: cellsHtml(cells), cells })

/**
 * A line ready to print, `len` cells long. One with a note also has the note as it is printed
 * beside the line (`side`), the cells of the expression the note is about (`ref`), the same
 * line with the note's number after that expression (`numbered`), and the note as a numbered
 * line of its own (`foot`).
 */
interface InkLine extends Ink { len: number; side?: string; tone?: Tone; ref?: { at: number; len: number }; numbered?: Ink; foot?: Ink }

/** Lines of Blood as character cells: each with its token's class, and the expression a note is about marked `bs-ref`. */
function inkLines(lines: readonly Line[]): InkLine[] {
  let n = 0
  return lines.map(({ code, note, brief, tone, mark }) => {
    const cells: Cell[] = inkCells(code)
    if (!note) return { ...ink(cells), len: code.length }
    const at = mark ? code.indexOf(mark) : -1
    const end = at < 0 ? code.length : at + mark!.length
    for (let i = Math.max(at, 0); at >= 0 && i < end; i++) {
      cells[i] = { ch: cells[i]!.ch, cls: `${cells[i]!.cls ? `${cells[i]!.cls} ` : ""}bs-ref` }
    }
    // The number takes the cell after the expression, a space or the end of the line, so no
    // character of the code moves to make room for it.
    const sup: Cell = { ch: String(++n), cls: "bs-sup" }
    const numbered = [...cells]
    if (code[end] === " ") numbered[end] = sup
    else numbered.push(sup)
    const fn = `bs-fn${tone ? ` bs-fn-${tone}` : ""}`
    const foot = [sup, { ch: " ", cls: "" }, ...[...note].map(ch => ({ ch, cls: fn }))]
    const ref = at < 0 ? undefined : { at, len: end - at }
    return { ...ink(cells), len: code.length, side: brief ?? note, tone, ref, numbered: ink(numbered), foot: ink(foot) }
  })
}
const BLANK_LINE: InkLine = inkLines([{ code: "" }])[0]!

/**
 * A tab's lines padded with blank ones up to its band's tallest tab, so switching tabs never
 * changes how many rows the block lays out and nothing under it jumps.
 */
function padLines(lines: readonly NeoLineSpec[], rows: number): NeoLineSpec[] {
  return Array.from({ length: Math.max(rows, lines.length) }, (_, i) => lines[i] ?? { id: `pad-${i}`, code: "" })
}

/** Cells between the longest line a note explains and the notes. */
const NOTE_GAP = 2
/** The longest line with a note, and the longest note beside one, in cells. */
function marginOf(lines: readonly InkLine[]): { code: number; note: number } {
  let code = 0, note = 0
  for (const l of lines) {
    if (l.side === undefined) continue
    code = Math.max(code, l.len)
    note = Math.max(note, l.side.length)
  }
  return { code, note }
}

/** What a block of annotated code needs on every one of its tabs. */
interface Room {
  /** Rows where the notes stand beside their lines: its lines. */
  codeRows: number
  /** Rows where the notes go under the code: its lines, a blank one, and its notes. */
  footRows: number
  /** Cells: its longest annotated line with its note beside it. */
  cells: number
}
function roomFor(sets: readonly InkLine[][]): Room {
  let codeRows = 0, footRows = 0, cells = 0
  for (const lines of sets) {
    const m = marginOf(lines)
    codeRows = Math.max(codeRows, lines.length)
    footRows = Math.max(footRows, lines.length + 1 + lines.filter(l => l.side !== undefined).length)
    cells = Math.max(cells, m.code + NOTE_GAP + m.note)
  }
  return { codeRows, footRows, cells }
}

const CH_PROBE = "0".repeat(40)

/** The line a pointer is on a note of (the note, its number or its expression), or null. */
function notedLine(target: EventTarget): number | null {
  const hit = (target as Element).closest?.(".bs-ref, .bs-sup, .bs-fn, .bs-anote")
  const of = hit?.closest<HTMLElement>(".bs-aline")?.dataset.of
  return of === undefined ? null : Number(of)
}

/**
 * Code with its notes. The expression a note is about is stamped: white on a block of the drop's
 * crimson (landing.css), and the note stands beside its line. It always
 * lays out the rows of its tallest tab (`room.codeRows`) and not one more, so no tab moves the
 * page below it and no empty row stands under the code; every line and note changes in place by
 * the sweep. Where the block is too narrow for a note beside its line, the notes go under the
 * code, numbered, and the block is `room.footRows` tall. `tally` is one line summing the block
 * up, in the foot under it.
 */
function AnnotatedCode({ lines, room, tally }: { lines: InkLine[]; room: Room; tally?: string }) {
  const boxRef = useRef<HTMLDivElement>(null)
  const probeRef = useRef<HTMLSpanElement>(null)
  // How many character cells wide the block is. Until it is measured: exactly enough.
  const [cells, setCells] = useState(room.cells)
  const [hover, setHover] = useState<number | null>(null)

  useEffect(() => {
    const box = boxRef.current, probe = probeRef.current
    if (!box || !probe) return
    const measure = () => {
      const ch = probe.getBoundingClientRect().width / CH_PROBE.length
      if (ch > 0) setCells(Math.floor((box.clientWidth + 0.5) / ch))
    }
    measure()
    const watch = new ResizeObserver(measure)
    watch.observe(box)
    return () => watch.disconnect()
  }, [])

  const below = cells < room.cells
  const noted = lines.flatMap((l, i) => (l.side === undefined ? [] : [i]))
  const hot = hover !== null && lines[hover]?.side !== undefined ? hover : null
  const rows = Math.max(below ? room.footRows : room.codeRows, lines.length)

  return (
    <div ref={boxRef} className="bs-anno">
      <span ref={probeRef} className="bs-anno-ch" aria-hidden="true">{CH_PROBE}</span>
      <div
        className="bs-acode"
        style={{ columnGap: `${NOTE_GAP}ch` }}
        data-below={below ? "" : undefined}
        onPointerOver={e => setHover(notedLine(e.target))}
        onPointerLeave={() => setHover(null)}
      >
        {Array.from({ length: rows }, (_, i) => {
          const l = lines[i] ?? BLANK_LINE
          // Under the code and one blank row: the notes, in order.
          const footOf = below ? noted[i - lines.length - 1] : undefined
          const of = footOf ?? (l.side === undefined ? undefined : i)
          const print: Ink = footOf !== undefined ? lines[footOf]!.foot! : below && l.numbered ? l.numbered : l
          return (
            <div key={i} className="bs-aline" data-of={of} data-hot={of !== undefined && of === hot ? "" : undefined}>
              <code className={l.side === undefined ? "bs-acode-wide" : undefined} style={{ gridRow: i + 1 }}>
                {/* The block of crimson behind the expression, on the code's own character grid. */}
                {l.ref && <span className="bs-mark" style={{ "--at": l.ref.at, "--len": l.ref.len } as CSSProperties} aria-hidden="true" />}
                <BloodCode html={print.html} cells={print.cells} />
              </code>
              <span className={`bs-anote${l.tone ? ` bs-anote-${l.tone}` : ""}`} style={{ gridRow: i + 1 }}>
                <BloodText text={below || l.side === undefined ? "" : l.side} />
              </span>
            </div>
          )
        })}
      </div>
      {tally !== undefined && (
        <div className="bs-foot">
          <BloodText className="bs-foot-left" text={tally} />
        </div>
      )}
    </div>
  )
}
/** A row of tabs under the gliding white spotlight. */
export function Tabs<T extends string>({ items, value, onChange, label }: { items: [T, string][]; value: T; onChange: (v: T) => void; label: string }) {
  const current = items.findIndex(([id]) => id === value)
  const stripRef = useTabStrip(current)
  return (
    <div className="bs-chart-tabs" role="tablist" aria-label={label} ref={stripRef}>
      {items.map(([id, text], i) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={value === id}
          data-current={value === id ? "" : undefined}
          onClick={() => { suggestTravel(current, i); onChange(id) }}
        >
          {text}
        </button>
      ))}
      <BloodTabSpot />
    </div>
  )
}

/* -------------------------------------------------------------------------- */
/* Band · Typed effects                                                       */
/* -------------------------------------------------------------------------- */

type EffectTab = "test" | "prod" | "net" | "faults"
const EFFECT_TABS: [EffectTab, string][] = [
  ["test", "test handlers"],
  ["prod", "real OS"],
  ["net", "try Net.get()"],
  ["faults", "fault injection"],
]

export function EffectsBand({ showLink = true }: { showLink?: boolean } = {}) {
  const [tab, setTab] = useState<EffectTab>("test")
  const [faultStep, setFaultStep] = useState(4)
  const [seed, setSeed] = useState(17)
  const [wave, setWave] = useState(0)

  const mode: EffectMode = tab === "faults" ? "faults" : "swap"
  const env: HandlerEnv = tab === "prod" ? "prod" : "test"
  const tryNet = tab === "net"

  const pickTab = (next: EffectTab) => {
    setTab(next)
    setWave(w => w + 1)
  }

  const pickFault = (step: number) => {
    setFaultStep(step)
    setSeed(s => (s * 7 + 13) % 64)
    setWave(w => w + 1)
  }

  const faultOp = FAULT_OPS[faultStep - 1]!
  const effectBody: NeoLineSpec[] =
    tab === "net"
      ? [
          { id: "ef-fn", code: "fn save_note(path: str, body: str) -> u64" },
          { id: "ef-needs", code: "    needs { Fs, Clock } fails { IoFailed } {", mark: "needs { Fs, Clock }", note: "only Fs & Clock allowed", tone: "fact" },
          { id: "ef-ts", code: "    let ts = Clock.now_ms()" },
          { id: "ef-net", code: "    Net.get(\"https://example.com\")?", mark: "Net.get(\"https://example.com\")?", note: "compile error: Net not in needs", tone: "warn" },
          { id: "ef-write", code: "    Fs.write_atomic(path, \"$ts:$body\")?" },
          { id: "ef-ret", code: "    ts" },
          { id: "ef-end", code: "}" },
        ]
      : tab === "test" || tab === "prod"
        ? [
            { id: "ef-fn", code: "fn save_note(path: str, body: str) -> u64" },
            { id: "ef-needs", code: "    needs { Fs, Clock } fails { IoFailed } {", mark: "needs { Fs, Clock }", note: "declared effects", tone: "fact" },
            { id: "ef-ts", code: "    let ts = Clock.now_ms()" },
            { id: "ef-write", code: "    Fs.write_atomic(path, \"$ts:$body\")?" },
            { id: "ef-ret", code: "    ts" },
            { id: "ef-end", code: "}" },
            { id: "ef-gap", code: "" },
            tab === "test"
              ? { id: "ef-prov", code: "provide { MemFs, FixedClock(1700) } {", mark: "provide { MemFs, FixedClock(1700) }", note: "in-memory handlers", tone: "ok" }
              : { id: "ef-prov", code: "provide { SystemFs, SystemClock } {", mark: "provide { SystemFs, SystemClock }", note: "real OS, monomorphized", tone: "ok" },
            tab === "test"
              ? { id: "ef-call", code: "    assert save_note(\"a.txt\", \"hi\")? == 1700" }
              : { id: "ef-call", code: "    save_note(\"a.txt\", \"hi\")?" },
            { id: "ef-end2", code: "}" },
          ]
        : [
            { id: "fl-test", code: "test \"commit survives power loss at any disk op\" {" },
            { id: "fl-for", code: "    for cut: u64 in 1..6 {", mark: "1..6", note: `now testing cut = ${faultStep} (${faultOp.label})`, tone: "fact" },
            { id: "fl-fault", code: `        Disk.faults(SimFsFaults { eio_at: ${faultStep} })`, mark: `eio_at: ${faultStep}`, note: `fail op ${faultStep} with EIO`, tone: "warn" },
            { id: "fl-prov", code: "        provide { SimFs, DeterministicTasks } {" },
            { id: "fl-try", code: "            let _ = try kv.commit(\"/db\", \"k\", \"v\")" },
            { id: "fl-crash", code: `            Disk.crash(seed: ${seed})`, mark: `seed: ${seed}`, note: "tear unsynced writes", tone: "warn" },
            { id: "fl-assert", code: "            assert kv.open(\"/db\")?.invariants_hold()", mark: "invariants_hold()", note: "WAL recovers cleanly", tone: "ok" },
            { id: "fl-end1", code: "        }" },
            { id: "fl-end2", code: "    }" },
            { id: "fl-end3", code: "}" },
          ]

  const effectLines = padLines(effectBody, 10)

  const tally =
    tab === "net"
      ? "undeclared effect · compile error"
      : tab === "test"
        ? "static dispatch · 0 runtime overhead · 0 temp dirs"
        : tab === "prod"
          ? "direct OS calls · 0 vtable dispatch"
          : `exhaustive cuts 1..5 · op ${faultStep} (${faultOp.label}) fails EIO · crash seed #${seed} replays identically`

  return (
    <section id="effects" className="bs-band" aria-label="Typed effects">
      <div className="bs-rail">
        <h2>typed effects</h2>
        <p>functions declare effects in <code>needs</code>. tests use <code>provide</code> to substitute handlers at compile time.</p>
        {!BGREP_LAUNCH && showLink && <a className="bs-rail-link" href="/effects">effects &amp; testing →</a>}
      </div>
      <div className="bs-body bs-explain">
        <div className="bs-charts-head bs-charts-head-only">
          <Tabs label="Typed effects mode" items={EFFECT_TABS} value={tab} onChange={pickTab} />
        </div>
        <EffectsVisSim
          mode={mode}
          env={env}
          tryNet={tryNet}
          faultStep={faultStep}
          wave={wave}
          onToggleEnv={next => pickTab(next)}
          onTryNet={() => pickTab("net")}
          onPickFault={pickFault}
        />
        <div className="ef-code-wrap">
          <NeoBloodCode lines={effectLines} tally={tally} rows={10} />
        </div>
      </div>
    </section>
  )
}
/* -------------------------------------------------------------------------- */
/* Band · Zero unsafe, checks proved away                                     */
/* -------------------------------------------------------------------------- */

const PROOF_TABS: [ProofMode, string][] = [["proved", "blood (proved)"], ["naive", "naive checks"], ["rust", "rust (unsafe)"]]

const PROOF_NEO: Record<ProofMode, NeoLineSpec[]> = {
  proved: [
    { id: "pf-fn", code: "fn has_byte(data: [u8], b: u8) -> bool {" },
    { id: "pf-needle", code: "    let needle: simd<u8, 32> = std.simd.u8x32.splat(b)" },
    { id: "pf-pos", code: "    let mut pos: u64 = 0" },
    { id: "pf-while", code: "    while pos + 32 <= data.len {", mark: "pos + 32 <= data.len", note: "fact: pos + 32 <= len", tone: "fact" },
    { id: "pf-load", code: "        let v: simd<u8, 32> = std.simd.u8x32.load(data, pos)", mark: "std.simd.u8x32.load(data, pos)", note: "proved: in bounds", tone: "ok" },
    { id: "pf-cmp", code: "        if (v == needle).bitmask() != 0u32 { return true }" },
    { id: "pf-inc", code: "        pos += 32", mark: "pos += 32", note: "proved: no overflow", tone: "ok" },
    { id: "pf-endw", code: "    }" },
    { id: "pf-for", code: "    for i in pos..data.len {" },
    { id: "pf-tail", code: "        if data[i] == b { return true }", mark: "data[i]", note: "proved: in bounds", tone: "ok" },
    { id: "pf-endf", code: "    }" },
    { id: "pf-ret", code: "    false" },
    { id: "pf-end", code: "}" },
  ],
  naive: [
    { id: "pf-fn", code: "fn has_byte(data: [u8], b: u8) -> bool {" },
    { id: "pf-needle", code: "    let needle: simd<u8, 32> = std.simd.u8x32.splat(b)" },
    { id: "pf-pos", code: "    let mut pos: u64 = 0" },
    { id: "pf-while", code: "    while pos + 32 <= data.len {", mark: "pos + 32 <= data.len", note: "no facts used", tone: "fact" },
    { id: "pf-load", code: "        let v: simd<u8, 32> = std.simd.u8x32.load(data, pos)", mark: "std.simd.u8x32.load(data, pos)", note: "trap: bounds check", tone: "warn" },
    { id: "pf-cmp", code: "        if (v == needle).bitmask() != 0u32 { return true }" },
    { id: "pf-inc", code: "        pos += 32", mark: "pos += 32", note: "trap: overflow check", tone: "warn" },
    { id: "pf-endw", code: "    }" },
    { id: "pf-for", code: "    for i in pos..data.len {" },
    { id: "pf-tail", code: "        if data[i] == b { return true }", mark: "data[i]", note: "trap: bounds check", tone: "warn" },
    { id: "pf-endf", code: "    }" },
    { id: "pf-ret", code: "    false" },
    { id: "pf-end", code: "}" },
  ],
  rust: [
    { id: "pf-fn", code: "fn has_byte(data: &[u8], b: u8) -> bool {" },
    { id: "pf-needle", code: "    let needle = unsafe { _mm256_set1_epi8(b as i8) };" },
    { id: "pf-pos", code: "    let (p, mut pos) = (data.as_ptr(), 0usize);" },
    { id: "pf-while", code: "    while pos + 32 <= data.len() {" },
    { id: "pf-load", code: "        let v = unsafe { _mm256_loadu_si256(p.add(pos) as _) };", mark: "unsafe { _mm256_loadu_si256(p.add(pos) as _) }", note: "raw ptr: manual audit", tone: "warn" },
    { id: "pf-cmp", code: "        let m = unsafe { _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, needle)) };" },
    { id: "pf-r-ret", code: "        if m != 0 { return true }" },
    { id: "pf-inc", code: "        pos = pos.wrapping_add(32);" },
    { id: "pf-endw", code: "    }" },
    { id: "pf-for", code: "    for i in pos..data.len() {" },
    { id: "pf-tail", code: "        if unsafe { *data.get_unchecked(i) } == b { return true }", mark: "unsafe { *data.get_unchecked(i) }", note: "manual unchecked", tone: "warn" },
    { id: "pf-endf", code: "    }" },
    { id: "pf-ret", code: "    false" },
    { id: "pf-end", code: "}" },
  ],
}

export function ProofBand({ showLink = true }: { showLink?: boolean } = {}) {
  const [mode, setMode] = useState<ProofMode>("proved")
  const [wave, setWave] = useState(0)
  const tally =
    mode === "proved" ? "3 checks proved away · 0 runtime traps · 0 unsafe"
    : mode === "naive" ? "3 runtime checks left: 2 bounds, 1 overflow"
    : "SIMD · 3 unsafe blocks · 0 traps"
  return (
    <section id="proof" className="bs-band" aria-label="Zero unsafe, checks proved away" data-proof={mode}>
      <div className="bs-rail">
        <h2>zero unsafe</h2>
        <p>Blood checks indexing, SIMD loads and arithmetic without <code>unsafe</code>.</p>
        <p>the compiler removes checks it proves redundant. the Rust example uses <code>unsafe</code> and <code>get_unchecked</code>.</p>
        {!BGREP_LAUNCH && showLink && <a className="bs-rail-link" href="/contracts">proofs &amp; checks →</a>}
      </div>
      <div className="bs-body bs-explain">
        <div className="bs-charts-head bs-charts-head-only">
          <Tabs
            items={PROOF_TABS}
            value={mode}
            onChange={m => { setMode(m); setWave(w => w + 1) }}
            label="Proof pass"
          />
        </div>
        <ProofVisSim mode={mode} wave={wave} />
        <div className="ef-code-wrap">
          <NeoBloodCode lines={padLines(PROOF_NEO[mode], 14)} rows={14} tally={tally} />
        </div>
      </div>
    </section>
  )
}

/* -------------------------------------------------------------------------- */
/* Band · Typed store                                                         */
/* -------------------------------------------------------------------------- */

const CACHE_TABS: [StoreCycle, string][] = [["body", "edit a body"], ["rename", "rename a symbol"], ["sig", "change a signature"]]

export function StoreBand({ showLink = true }: { showLink?: boolean } = {}) {
  const [cycle, setCycle] = useState<StoreCycle>("body")
  const [selected, setSelected] = useState(1) // parse
  const [hops, setHops] = useState<number[]>(() => storeBfs(1))
  const [renamed, setRenamed] = useState<Record<number, boolean>>({})
  const [wave, setWave] = useState(0)

  const pickNode = (id: number) => {
    setSelected(id)
    setWave(w => w + 1)
    if (cycle === "rename") setRenamed(prev => ({ ...prev, [id]: !prev[id] }))
    setHops(storeBfs(id))
  }

  const sel = STORE_NODES[selected]!
  const isFlipped = !!renamed[selected]
  const curName = isFlipped ? sel.alt : sel.name
  const prevName = isFlipped ? sel.name : sel.alt
  const callers = Math.max(0, hops.filter(h => h < 99).length - 1)

  const stat =
    cycle === "body" ? `${curName}: 32 ms · 1 fn + reached tests  (cargo: whole crate)`
    : cycle === "rename" ? `${prevName} → ${curName}: 0 ms · 0 callers broken  (cargo: edit & rebuild callers)`
    : callers === 0 ? `${curName}: 0 callers · only its tests rerun`
    : `${curName} + ${callers} ${callers === 1 ? "caller" : "callers"} + reached tests  (cargo: whole crate)`

  const note =
    cycle === "body" ? "callers stay cached · rerun affected tests"
    : cycle === "rename" ? "numeric IDs survive renames · no rebuild"
    : "recheck callers · reuse unrelated results"

  return (
    <section id="store" className="bs-band" aria-label="Typed store">
      <div className="bs-rail">
        <h2>typed store</h2>
        <p>Blood caches checks and tests by function ID and hash. unlike a crate rebuild in <code>cargo</code>, an edit can reuse results within the crate.</p>
        {!BGREP_LAUNCH && showLink && <a className="bs-rail-link" href="/store">inside the store →</a>}
      </div>
      <div className="bs-body bs-explain">
        <div className="bs-charts-head bs-charts-head-only">
          <Tabs
            items={CACHE_TABS}
            value={cycle}
            onChange={c => {
              const sigRing = [1, 0, 2, 5]
              const allRing = [1, 2, 5, 0, 4, 3]
              let nextId = selected
              if (c === cycle) {
                const ring = c === "sig" ? sigRing : allRing
                const pos = ring.indexOf(selected)
                nextId = ring[(pos + 1) % ring.length]!
                setSelected(nextId)
                setHops(storeBfs(nextId))
              } else if (c === "sig" && !sigRing.includes(selected)) {
                nextId = 1
                setSelected(nextId)
                setHops(storeBfs(nextId))
              }
              setCycle(c)
              setWave(w => w + 1)
              if (c === "rename") setRenamed(prev => ({ ...prev, [nextId]: !prev[nextId] }))
            }}
            label="Store edits"
          />
        </div>
        <p className="bs-store-stat">
          <BloodText text={stat} />
        </p>
        <StoreWaveSim cycle={cycle} selected={selected} hops={hops} wave={wave} renamed={renamed} onPick={pickNode} />
        <div className="bs-foot">
          <span className="bs-foot-left">
            <BloodText text={note} />
          </span>
        </div>
      </div>
    </section>
  )
}

/* -------------------------------------------------------------------------- */
/* Band · One built-in tool                                                   */
/* -------------------------------------------------------------------------- */

type ToolTab = "edit" | "test" | "prove" | "vs"
const TOOL_TABS: [ToolTab, string][] = [["edit", "edit"], ["test", "test"], ["prove", "proofs"], ["vs", "benchmark"]]

/** Each pane: the exact command, what it does in one plain line, then what it prints. */
const TOOL_OUT: Record<ToolTab, { cmd: string; say: string; lines: { text: string; tone?: "hi" | "red" }[] }> = {
  edit: {
    cmd: "$ blood edit pkg/csv/parse.blood",
    say: "# rechecks only what your edit can change, not the whole project",
    lines: [
      { text: "staged   1 definition changed (parse_row)", tone: "hi" },
      { text: "checked  1 of 1,546 files in 32 ms, 1,545 cached results reused", tone: "red" },
      { text: "errors   0 type · 0 ownership · 0 lint" },
    ],
  },
  test: {
    cmd: "$ blood test parse_row",
    say: "# runs only the tests that reach the code you changed",
    lines: [
      { text: "reached  3 tests from parse_row, 412 unaffected tests cached" },
      { text: "passed   t_quoted · t_stream · t_select", tone: "hi" },
      { text: "result   3/3 passed in 18 ms", tone: "red" },
    ],
  },
  prove: {
    cmd: "$ blood profile --prove pkg/csv/csv.blood",
    say: "# shows which bounds and overflow checks were proved away, and what is left",
    lines: [
      { text: "proved   148 / 148 loop sites", tone: "red" },
      { text: "checked  0 runtime traps left in hot loops", tone: "hi" },
      { text: "allocs   0 heap allocs in scan_all" },
    ],
  },
  vs: {
    cmd: "$ blood profile apps/bgrep --vs \"rg --no-config\" -- \"fn \" .",
    say: "# races your program against a rival and checks both print the same output",
    lines: [
      { text: "schedule ABBA · 5 runs · output checksums equal" },
      { text: "wall     blood 16.95 ms  vs  rival 29.39 ms  (1.73× faster)", tone: "red" },
      { text: "flags    --sample · --alloc · --mca (llvm-mca) · --threads · --save", tone: "hi" },
    ],
  },
}

export function ToolchainBand() {
  const [tab, setTab] = useState<ToolTab>("edit")
  const out = TOOL_OUT[tab]
  return (
    <section id="tools" className="bs-band" aria-label="One built-in tool">
      <div className="bs-rail">
        <h2>toolchain</h2>
        <p>one binary includes the compiler, formatter, linter, test runner, profiler, benchmark runner, proof auditor and MCP server.</p>
        <a className="bs-rail-link" href="/tooling">cli &amp; profiler →</a>
      </div>
      <div className="bs-body bs-explain">
        <div className="bs-charts-head">
          <Tabs items={TOOL_TABS} value={tab} onChange={setTab} label="Blood commands" />
          <span className="bs-rival-tag">one binary · json &amp; human</span>
        </div>
        <div className="bs-term">
          <div className="bs-term-cmd"><BloodText text={out.cmd} /></div>
          <div className="bs-term-say"><BloodText text={out.say} /></div>
          {out.lines.map((l, i) => (
            <div key={i} className={`bs-term-line${l.tone ? ` bs-term-${l.tone}` : ""}`}>
              <BloodText text={l.text} />
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}
