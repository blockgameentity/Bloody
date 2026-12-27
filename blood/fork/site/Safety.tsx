import {useEffect, useMemo, useRef, useState} from "react"
import {Try} from "./Try"
import {Code, Rust} from "./Borrowing"
import {useNarrowSim} from "./inkSim"
import {Pages} from "./Travel"
import {instantiate} from "./ExhibitWasm"
import {playStreamCue, unlockStreamSfx} from "./StreamSfx"
import {Tabs} from "./FeatureSections"
import examples from "./examples.json"
import {disc, KAWAII, kawaiiSparkle, noise, paper, screen, seed, unit} from "./Halftone"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"
import "./Search.css"

type Scan = (bytes: Uint8Array, byte: number) => Uint8Array
async function loadScan(): Promise<Scan> {
  const {instance} = await instantiate()
  const wasm = instance.exports as unknown as {
    memory: WebAssembly.Memory, blood_alloc: (n: number, align: number) => number,
    airlock_scan: (ptr: number, n: number, b: number) => number
  }
  const cap = 128, ptr = wasm.blood_alloc(cap, 16)
  return (bytes, byte) => {
    const n = Math.min(bytes.length, cap)
    new Uint8Array(wasm.memory.buffer, ptr, n).set(bytes.subarray(0, n))
    const hits = new Uint8Array(n)
    const locate = (off: number, len: number) => {
      if (!len || !wasm.airlock_scan(ptr + off, len, byte)) return
      if (len === 1) { hits[off] = 1; return }
      const mid = len >> 1
      locate(off, mid); locate(off + mid, len - mid)
    }
    let pos = 0
    while (pos + 32 <= n) { locate(pos, 32); pos += 32 }
    for (let i = pos; i < n; i++) if (wasm.airlock_scan(ptr + i, 1, byte)) hits[i] = 1
    return hits
  }
}

// Desktop: 32 + 32 + 6 = 70 ASCII bytes. Phone: 32 + 6 = 38 ASCII bytes.
const READS = [
  "the loop compares 32 bytes at a time, then checks the remaining bytes.",
  "compare 32 bytes, then the last bytes.",
] as const
const encoder = new TextEncoder()

const WIDTH = 32, OVER = 3, ORIGIN = 3
const clamp = (x: number, max: number) => Math.max(0, Math.min(max, x))

// Expose the two plates once per resize. The grain on the glass moves with
// the reader; the byte divisions, stars and end of the tape stay put.
function engrave(canvas: HTMLCanvasElement, w: number, h: number, cell: number, glass: boolean, kawaii = false) {
  const scale = 2
  canvas.width = Math.ceil(w*scale)
  canvas.height = Math.ceil(h*scale)
  const c = canvas.getContext("2d")!
  c.scale(canvas.width/w, canvas.height/h)
  c.translate(w/2, h/2)
  if (kawaii) {
    const rim = h * .273, wall = w / 2 - ORIGIN - OVER * cell
    const rand = seed(1729)
    const cols = [KAWAII.gold, KAWAII.pinkSoft, KAWAII.cream, KAWAII.lav, KAWAII.sky] as const
    if (glass) {
      // Glossy frosted-rose & pearl magnifying capsule
      const rx = w / 2 - 1, ry = rim * 1.02
      const g = c.createLinearGradient(0, -ry, 0, ry)
      g.addColorStop(0, "rgba(255,230,242,0.38)")
      g.addColorStop(0.45, "rgba(255,147,174,0.12)")
      g.addColorStop(1, "rgba(168,224,255,0.28)")
      c.fillStyle = g
      c.beginPath(); c.roundRect(-rx, -ry, rx * 2, ry * 2, 16); c.fill()
      c.strokeStyle = "rgba(255,196,213,0.78)"; c.lineWidth = 1.8; c.stroke()
      // Bright curved specular top gloss
      c.strokeStyle = "rgba(255,252,248,0.68)"; c.lineWidth = 2.8; c.lineCap = "round"
      c.beginPath(); c.moveTo(-rx + 18, -ry + 5.5); c.lineTo(rx - 18, -ry + 5.5); c.stroke()
      kawaiiSparkle(c, -rx + 14, -ry + 12, 5.2, KAWAII.gold)
      kawaiiSparkle(c, rx - 14, ry - 12, 4.4, KAWAII.cream)
      return
    }
    // Twinkling pastel stars above and below the tape
    for (let i = 0; i < w * .12; i++) {
      const x = (rand() - .5) * w, y = (rand() - .5) * h
      if (Math.abs(y) <= rim * .78) continue
      const r = .7 + rand() ** 3 * 1.8
      c.globalAlpha = (.3 + .58 * rand()) * unit((h / 2 - Math.abs(y)) / 18)
      if (i % 5 === 0) kawaiiSparkle(c, x, y, r * 2.5, cols[i % cols.length]!)
      else { c.fillStyle = cols[i % cols.length]!; disc(c, x, y, r) }
    }
    c.globalAlpha = 1
    // Soft rounded midnight-lavender tape track with subtle byte flutes
    const tapeL = -w / 2 + ORIGIN, tapeW = wall - tapeL, tapeH = rim * 1.18
    const tg = c.createLinearGradient(0, -tapeH / 2, 0, tapeH / 2)
    tg.addColorStop(0, "rgba(74,52,108,0.58)"); tg.addColorStop(1, "rgba(44,30,70,0.72)")
    c.fillStyle = tg
    c.beginPath(); c.roundRect(tapeL, -tapeH / 2, tapeW, tapeH, 11); c.fill()
    c.strokeStyle = "rgba(205,184,255,0.45)"; c.lineWidth = 1.4; c.stroke()
    c.strokeStyle = "rgba(205,184,255,0.16)"; c.lineWidth = 0.8
    for (let x = tapeL + cell; x < wall - 1; x += cell) {
      c.beginPath(); c.moveTo(x, -tapeH / 2 + 4); c.lineTo(x, tapeH / 2 - 4); c.stroke()
    }
    // Cute candy-striped strawberry-cream end barrier wall
    const wallW = Math.max(8, OVER * cell - 1), wallH = rim * 2.05
    c.save()
    c.beginPath(); c.roundRect(wall + 1, -wallH / 2, wallW, wallH, 9); c.clip()
    c.fillStyle = KAWAII.pinkSoft; c.fillRect(wall, -wallH / 2, wallW + 2, wallH)
    c.fillStyle = KAWAII.pinkHot
    for (let y = -wallH; y < wallH * 1.5; y += 11) {
      c.beginPath(); c.moveTo(wall - 2, y); c.lineTo(wall + wallW + 4, y - 10)
      c.lineTo(wall + wallW + 4, y - 4.5); c.lineTo(wall - 2, y + 5.5); c.closePath(); c.fill()
    }
    c.restore()
    c.strokeStyle = KAWAII.cocoa; c.lineWidth = 1.8
    c.beginPath(); c.roundRect(wall + 1, -wallH / 2, wallW, wallH, 9); c.stroke()
    c.strokeStyle = "rgba(255,250,248,0.65)"; c.lineWidth = 1.6; c.lineCap = "round"
    c.beginPath(); c.moveTo(wall + 4, -wallH / 2 + 8); c.lineTo(wall + 4, wallH / 2 - 8); c.stroke()
    return
  }
  c.fillStyle = paper
  const rand = seed(1729)
  const rim = h*.273, wall = w/2 - ORIGIN - OVER*cell
  if (!glass) {
    for (let i=0; i<w*.34; i++) {
      const x = (rand()-.5)*w, y = (rand()-.5)*h
      const r = .6 + rand()**5*1.25
      c.globalAlpha = (.17+.54*rand())*unit((h/2-Math.abs(y))/20)
      if (Math.abs(y) > rim*.7) c.fillRect(x,y,r,r)
    }
    c.globalAlpha = 1
  }
  screen(c, w/2, h/2, (x,y) => {
    const u = x/w+.5, dy = Math.abs(y), grain = .52*noise(x*.08,y*.25)+.48*rand()
    if (glass) {
      // Long specular crescent on the lit side, reflected light underneath.
      const curve = Math.sqrt(Math.max(0, 4*u*(1-u)))
      const d = rim*(.69+.31*curve)-dy
      const shine = y<0 ? .29+.77*(1-u)**2 : .16+.31*u
      const edge = Math.exp(-Math.abs(d)/2.2)
      const light = edge + .83*Math.exp(-Math.abs(d-5)/7) + .26*Math.exp(-Math.abs(d)/15)
      const bevel = Math.exp(-Math.abs(Math.abs(x)-w/2)/8)*unit((rim-dy)/13)
      return (shine*light + .6*bevel + .10*unit(d/9))*(.55+.84*grain)
    }
    const fromWall = x-wall
    if (fromWall >= 0) {
      const z = dy/(rim*1.21), edge = fromWall/cell
      if (z<1 && edge<.86) return (.25+Math.sqrt(1-z*z)*(.94-edge))*(.8+.42*grain)
      return .4*grain*unit(1-z**6)*unit((3-edge)/2)*Number((x-y+w)%8<3)
    }
    if (x < -w/2+ORIGIN) return 0
    const byte = (x+w/2-ORIGIN)/cell
    const flute = Math.abs(byte-Math.round(byte))*cell
    const d = rim*.55-dy
    const body = .12+.28*Math.exp(-Math.abs(d)/6)
    const tooth = flute<.85 && d>0 ? .44*unit((dy-10)/12) : 0
    return (body*unit((d+11)/10)+tooth)*(.32+grain)
  }, 1.6)
}

function spring(x: number, v: number, goal: number, dt: number, rate = 25) {
  const d = x-goal, k = v+rate*d, decay = Math.exp(-rate*dt)
  return [goal+(d+k*dt)*decay, (v-rate*k*dt)*decay] as const
}

function Search() {
  const narrow = useNarrowSim()
  const text = narrow ? READS[1] : READS[0]
  const bytes = useMemo(() => encoder.encode(text), [text])
  const root = useRef<HTMLDivElement>(null)
  const scan = useRef<Promise<Scan> | null>(null)
  const needle = useRef("b")

  useEffect(() => {
    const find = <T extends HTMLElement = HTMLElement>(name: string) => root.current!.querySelector<T>(".search-"+name)!
    const stage = find("stage"), hit = find("hit"), lens = find("window"), tip = find("probe")
    const base = find<HTMLCanvasElement>("tape"), glass = find<HTMLCanvasElement>("glass")
    const letters = Array.from(hit.querySelectorAll<HTMLElement>(".search-byte"))
    const replay = find("replay"), mark = find("needle"), result = find("result"), alarm = find("alarm")
    const n = bytes.length, limit = n-WIDTH, tail = n-n%WIDTH, aligned = tail-WIDTH
    const seen = new Float32Array(n)
    let locate: Scan | null | undefined, hits: Uint8Array = new Uint8Array(n)
    let cell = 0, width = 0, height = 0, visible = false, disposed = false, raf = 0, last = 0
    let mode: "rewind" | "play" | "focus" | "coast" | "idle" | "done" = "play"
    let ariaPos = -1, pos = 0, velocity = 0, target = 0, prev = 0, elapsed = 0
    let probe = tail, probeV = 0, probeLight = 0, alarmTimer = 0, notch = 0, stopped = false
    let drag: {id: number, x: number, y: number, at: number, index: number, time: number, moved: boolean} | undefined
    const reduce = matchMedia("(prefers-reduced-motion: reduce)")

    function lookup() {
      if (locate) hits = locate(bytes, needle.current.charCodeAt(0))
      letters.forEach((el,i) => {
        el.toggleAttribute("data-match",!!hits[i])
        if (hits[i]) el.style.setProperty("--read",String(seen[i]))
      })
      mark.textContent = needle.current === " " ? "space" : needle.current
      wake()
    }
    ;(scan.current ??= loadScan()).then(fn => {
      if (!disposed) { locate = fn; lookup() }
    }, () => { if (!disposed) { locate = null; wake() } })

    // Let a rejected read outlast the spring back to the wall.
    function holdAlarm(hold: boolean) {
      clearTimeout(alarmTimer)
      alarmTimer = hold ? window.setTimeout(() => { alarmTimer = 0; wake() },1600) : 0
    }

    // One click per byte, brighter when a match enters the window. A knock at the end.
    function ratchet() {
      const at = Math.round(clamp(pos,limit)), end = pos>limit+.05
      if (drag?.moved || mode==="coast" || end) {
        const p = isKawaii() ? 1.5 : 1, pan = (at/limit-.5)*.5
        if (end && !stopped) playStreamCue("stop",{pitch:p,pan},true,visible)
        else if (at !== notch) playStreamCue("ratchet",{pitch:p*(hits[at>notch ? at+WIDTH-1 : at] ? 1.35 : 1),pan},true,visible)
      }
      notch = at; stopped = end
    }

    let dancedLetters = false
    function paint(now = performance.now()) {
      ratchet()
      const head = clamp(pos, limit), over = Math.max(0, pos-limit)
      const x = ORIGIN+cell*pos
      const d = reduce.matches ? REST_DANCE : sampleDance(now)
      if (d.active && !drag) {
        const dg = d.gain
        const maxSlide = Math.min(cell * 3.5, width * 0.04)
        const rawDx = Math.sin(d.beatPos * Math.PI * 0.5) * maxSlide * dg
        // Clamp visual slide strictly inside [0, limit] so it never implies a fake trap.
        const visX = clamp(x + rawDx - ORIGIN, limit * cell) + ORIGIN
        const visY = -d.bounce * (2.5 + 8 * dg)
        const visRot = d.sway * (0.4 + 1.8 * dg)
        lens.style.transform = `translate3d(${visX.toFixed(2)}px,${visY.toFixed(2)}px,0) rotate(${visRot.toFixed(2)}deg)`
        const tipY = -d.snare * (3.5 + 11 * dg)
        tip.style.transform = `translate3d(${(ORIGIN+cell*probe).toFixed(2)}px,${tipY.toFixed(2)}px,0)`
        for (let i = 0; i < n; i++) {
          const match = hits[i]!
          const wv = Math.sin(d.beatPos * Math.PI - i * (match ? 0.35 : 0.22))
          if (match) {
            const by = -(d.kick * (4 + 13 * dg) + Math.max(0, wv) * (2 + 6 * dg))
            const sc = 1 + d.kick * (0.06 + 0.18 * dg)
            letters[i]!.style.transform = `translate3d(0,${by.toFixed(2)}px,0) scale(${sc.toFixed(4)})`
          } else {
            const by = wv * (0.9 + 3.6 * dg)
            letters[i]!.style.transform = `translate3d(0,${by.toFixed(2)}px,0)`
          }
        }
        dancedLetters = true
      } else {
        lens.style.transform = `translate3d(${x}px,0,0)`
        tip.style.transform = `translate3d(${ORIGIN+cell*probe}px,0,0)`
        if (dancedLetters) {
          for (let i = 0; i < n; i++) letters[i]!.style.transform = ""
          dancedLetters = false
        }
      }
      stage.dataset.winX = x.toFixed(3)
      tip.style.opacity = String(probeLight)
      alarm.style.opacity = String(unit(over*2))
      const a = Math.min(prev,head), b = Math.max(prev,head)+WIDTH
      let found = 0, all = true
      for (let i=0; i<n; i++) {
        // Integrate the swept interval as well as the two fractional edges.
        const swept = unit(Math.min(i+1-a, b-i))
        const tailRead = mode==="done" ? 1 : probeLight*unit(1-Math.abs(i-probe))
        const match = hits[i]!
        const read = mode === "rewind" ? 0 : Math.fround(Math.max(seen[i]!,swept,tailRead))
        if (read !== seen[i]) {
          seen[i] = read
          if (match) letters[i]!.style.setProperty("--read",String(read))
        }
        if (read < .5) all = false
        else if (match) found++
      }
      prev = head
      const value = Math.round(head)
      if (ariaPos !== value) {
        ariaPos = value
        hit.setAttribute("aria-valuenow", String(value))
        hit.setAttribute("aria-valuetext", `bytes ${value+1} to ${value+WIDTH} of ${n}`)
      }
      const trapped = over>.01 || !!alarmTimer
      stage.toggleAttribute("data-trap", trapped)
      result.toggleAttribute("data-trap", trapped)
      const message = trapped ? "out-of-bounds read blocked."
        : locate === null ? "WebAssembly unavailable" : !locate ? "loading…"
        : all && !found ? `no ${needle.current === " " ? "space" : `“${needle.current}”`} found.`
        : `found ${found}` + (all ? ". all reads stayed in bounds." : "")
      if (result.textContent !== message) result.textContent = message
    }

    function frame(now: number) {
      raf = 0
      const dt = Math.min(.05, Math.max(0,(now-last)/1000))
      last = now
      if (!drag) {
        if (reduce.matches && mode !== "idle" && mode !== "done") {
          if (mode === "play" || mode === "rewind") {
            pos = aligned; prev = 0; probe = n-1; probeLight = 1; mode = "done"
          } else {
            pos = mode === "focus" ? target : clamp(pos,limit)
            probeLight = 0; mode = "idle"
          }
          velocity = 0
        }
        if (mode === "play") {
          elapsed += dt
          target = elapsed < .3 ? 0 : aligned
          const t = elapsed-(aligned ? .77 : .32)
          if (t >= 0) {
            const to = Math.min(n-1,tail+Math.floor(t/.09))
            ;[probe, probeV] = spring(probe,probeV,to,dt,53)
            probeLight = Math.min(1,probeLight+dt*12)
            if (t > .09*(n-tail)+.13) { mode = "done"; probe = n-1; probeV = 0 }
          }
        }
        if (mode === "coast") {
          // Friction carries the hand's release velocity to a fractional stop.
          const decay = Math.exp(-19*dt)
          pos += velocity*(1-decay)/19
          velocity *= decay
          if (pos > limit) {
            pos = resist(pos); velocity = 0; target = limit; mode = "focus"; holdAlarm(true)
          }
          else if (pos <= 0 || Math.abs(velocity) < .04) {
            pos = Math.max(0,pos); velocity = 0; mode = "idle"
          }
        } else if (mode !== "idle" && mode !== "done") {
          ;[pos, velocity] = spring(pos,velocity,target,dt)
          if (pos<0) pos = velocity = 0
          if (Math.abs(pos-target)<.01 && Math.abs(velocity)<.25) {
            pos = target; velocity = 0
            if (mode === "focus") mode = "idle"
            else if (mode === "rewind" && !probeLight) { mode = "play"; elapsed = 0; probe = tail; probeV = 0 }
          }
        }
      }
      const fade = mode !== "play" && mode !== "done" && probeLight>0
      if (fade) probeLight = reduce.matches ? 0 : Math.max(0,probeLight-dt*12)
      const d = reduce.matches ? REST_DANCE : sampleDance(now)
      if (drag) tip.style.opacity = String(probeLight)
      else paint(now)
      if (fade || d.active || (!drag && mode!=="idle" && mode!=="done")) raf = requestAnimationFrame(frame)
    }
    function wake() {
      if (raf || !visible || document.hidden || !cell) return
      last = performance.now()
      raf = requestAnimationFrame(frame)
    }

    function start() {
      seen.fill(0); lookup(); holdAlarm(false); target = 0; mode = "rewind"
      wake()
    }
    function focus(to: number) {
      target = clamp(to,limit); holdAlarm(to>limit)
      mode = "focus"; wake()
    }
    function down(e: PointerEvent) {
      if (e.button || !e.isPrimary || drag || !cell) return
      hit.dataset.pointer = "1"
      const box = hit.getBoundingClientRect()
      const point = (e.clientX-box.left-ORIGIN)/cell, dy = Math.abs(e.clientY-box.top-box.height/2)
      const index = point>=n ? n : point>=0 && dy<box.height*.19 ? Math.floor(point) : -1
      const inside = point>=pos-.5 && point<pos+WIDTH+.5
      if (!inside && dy>box.height*.32) return
      // Invert the rubber curve if a reader catches the glass on its way back.
      const d = Math.max(0,pos-limit)
      const at = clamp(pos,limit)+d/(1-d/OVER)
      drag = {id:e.pointerId, x:e.clientX, y:e.clientY, at, index, time:e.timeStamp, moved:false}
      unlockStreamSfx()
      mode = "idle"; velocity = 0
      hit.setPointerCapture(e.pointerId)
      wake()
    }
    function resist(x: number) {
      const past = Math.max(0,x-limit)
      return clamp(x,limit)+past/(1+past/OVER)
    }
    function move(e: PointerEvent) {
      if (!drag || e.pointerId!==drag.id || !cell || !visible) return
      const dx = e.clientX-drag.x, dy = e.clientY-drag.y
      if (!dx && !drag.moved) return
      if (!drag.moved && e.pointerType==="touch" && (Math.abs(dx)<5 || Math.abs(dy)>Math.abs(dx))) return
      if (!drag.moved && Math.abs(dx)>=2) { drag.moved = true; hit.dataset.dragging = "1"; holdAlarm(false) }
      const next = resist(drag.at+dx/cell)
      const dt = Math.max(.001,(e.timeStamp-drag.time)/1000)
      velocity += ((next-pos)/dt-velocity)*(1-Math.exp(-dt*38))
      drag.time = e.timeStamp
      pos = next
      // Apply the transform in this input turn. The animation loop only moves the probe while held.
      paint()
    }
    function up(e: PointerEvent) {
      if (!drag || e.pointerId!==drag.id) return
      const {moved,index,time} = drag
      drag = undefined; delete hit.dataset.dragging
      if (e.type!=="pointerup") { velocity = 0; focus(clamp(pos,limit)); return }
      if (!moved && index>=0) {
        if (index<n && needle.current !== text[index]) {
          needle.current = text[index]!; seen.fill(0); lookup()
        }
        focus(index>=n ? limit+1 : index<pos || index>=pos+WIDTH ? index-WIDTH/2 : pos)
        return
      }
      const pause = e.timeStamp-time
      velocity *= pause>90 ? 0 : Math.exp(-Math.max(0,pause-15)/30)
      velocity = Math.max(-145, Math.min(145,velocity))
      if (pos>limit) { velocity = 0; focus(limit+1); return }
      mode = "coast"
      wake()
    }
    function key(e: KeyboardEvent) {
      if (drag || e.metaKey || e.ctrlKey) return
      delete hit.dataset.pointer
      const base = mode==="focus" ? target : Math.round(pos), step = e.shiftKey ? WIDTH : e.altKey ? 1 : 4
      if (e.key==="ArrowRight" || e.key==="ArrowUp") focus(base+step)
      else if (e.key==="ArrowLeft" || e.key==="ArrowDown") focus(base-step)
      else if (e.key==="Home") focus(0)
      else if (e.key==="End") focus(limit)
      else if (e.key==="Enter") start()
      else if (!e.altKey && /^[ -~]$/.test(e.key)) { needle.current = e.key; start() }
      else return
      e.preventDefault(); e.stopPropagation()
    }

    const resize = new ResizeObserver(([entry]) => {
      width = entry!.contentRect.width
      height = entry!.contentRect.height
      cell = 0
      if (visible) draw()
    })
    function draw() {
      if (!width || cell) return
      cell = (width-2*ORIGIN)/(n+OVER)
      stage.style.setProperty("--cell",`${cell}px`)
      stage.style.setProperty("--origin",`${ORIGIN}px`)
      const kw = isKawaii()
      engrave(base,width,height,cell,false,kw)
      engrave(glass,WIDTH*cell,height,cell,true,kw)
      wake()
    }
    function sync() {
      if (!visible || document.hidden) {
        cancelAnimationFrame(raf); raf = 0
        if (mode === "coast") { mode = "idle"; velocity = 0 }
      }
      else wake()
    }
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry!.isIntersecting
      if (visible) draw()
      sync()
    })
    observer.observe(stage); resize.observe(stage)
    const events = new AbortController(), options = {signal:events.signal}
    hit.addEventListener("pointerdown",down,options)
    hit.addEventListener("pointermove",move,options)
    hit.addEventListener("pointerup",up,options)
    hit.addEventListener("pointercancel",up,options)
    hit.addEventListener("lostpointercapture",up,options)
    hit.addEventListener("keydown",key,options)
    hit.addEventListener("blur",() => { delete hit.dataset.pointer },options)
    replay.addEventListener("click",e => { e.stopPropagation(); start() },options)
    const offDance = subscribeDance(wake)
    const offKawaii = subscribeKawaii(() => { cell = 0; if (visible) draw() })
    document.addEventListener("visibilitychange",sync,options)
    reduce.addEventListener("change",sync,options)
    lookup()
    return () => {
      offDance(); offKawaii(); disposed = true; clearTimeout(alarmTimer); delete hit.dataset.dragging; delete hit.dataset.pointer
      cancelAnimationFrame(raf); events.abort(); observer.disconnect(); resize.disconnect()
    }
  },[text,bytes])

  return <div className="byte-search" ref={root}>
    <div className="search-head">
      <Try act={narrow ? "tap a byte or drag past the end." : "click a byte or drag the window past the end."}>find <mark className="search-needle">b</mark> in this text.</Try>
      <button type="button" className="search-replay">replay</button>
    </div>
    <div className="search-stage">
      <canvas className="search-tape" aria-hidden="true"/>
      <div className="search-hit" tabIndex={0} role="slider"
        aria-label={`32-byte window over ${text.length} bytes. drag or use the arrow keys to move it past the end and trigger a bounds check. type a letter to search.`}
        aria-valuemin={0} aria-valuemax={text.length-WIDTH} aria-valuenow={0}>
        <div className="search-window" aria-hidden="true">
          <canvas className="search-glass"/>
          <span>32 bytes<span className="search-at-once"> at once</span></span>
          <div className="search-shade"/>
        </div>
        <div className="search-bytes" aria-hidden="true">{Array.from(text,(ch,i)=>
          <span className="search-byte" key={i} data-space={ch===" " || undefined}>{ch===" " ? "·" : ch}</span>)}</div>
        <div className="search-probe" aria-hidden="true"><span>then 1 byte</span></div>
        <div className="search-alarm" aria-hidden="true"/>
        <span className="search-end" aria-hidden="true">end</span>
      </div>
    </div>
    <p className="search-result" role="status">loading…</p>
  </div>
}

// The page's own has_byte: Blood 0.0.18, release, x86-64, from objdump. Registers and
// offsets are untouched; the two jump targets have names.
const assembly = [
  ["loop:"],
  ["    mov       rdx, rcx"],
  ["    add       rcx, 32"],
  ["    cmp       rcx, rbx", "loop condition"],
  ["    ja        tail"],
  ["    vpcmpeqb  ymm1, ymm0, [rdi+rdx]", "32 bytes"],
  ["    vpmovmskb edx, ymm1"],
  ["    test      edx, edx"],
  ["    je        loop"],
]

export function Bounds() {
  const [lang, pick] = useState<"blood" | "x86" | "rust">("blood")
  return <section id="proof" className="bs-band">
    <div className="bs-rail"><h2>zero unsafe</h2>
      <p>safe code can load 32 bytes at once. the length check in the loop lets the compiler remove the extra bounds check in release builds.</p>
    </div>
    <div className="bs-body bs-explain">
      <Search/>
      <div className="bs-charts-head bs-charts-head-only">
        <Tabs items={[["blood", "Blood"], ["x86", "compiled"], ["rust", "Rust"]]} value={lang} onChange={pick} label="Byte search"/>
      </div>
      <Pages className="ink-pages scan-versions" index={["blood","x86","rust"].indexOf(lang)}>
        <div>
          <p className="model-use scan-from">the loop condition shows the compiler that <code>load</code> stays in bounds.</p>
          <Code source={examples.simd} mark="pos + 32 <= data.len()"/>
        </div>
        <div>
          <p className="model-use scan-from">Blood compiles <code>has_byte</code> to this x86-64 loop. it checks the length once per 32 bytes.</p>
          <pre className="rust-example scan-asm">{assembly.map(([op,note])=><span key={op}>{op}{note && <em>{note}</em>}{"\n"}</span>)}</pre>
        </div>
        <div>
          <p className="model-use scan-from">the same search in Rust. its AVX2 load takes a raw pointer, so it needs <code>unsafe</code>. <code>data.contains(&amp;b)</code> is a safe alternative.</p>
          <Rust source={examples.rustScan} mark="unsafe { _mm256_loadu_si256(block.as_ptr().cast()) }"/>
        </div>
      </Pages>
    </div>
  </section>
}
