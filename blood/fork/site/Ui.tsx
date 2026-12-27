import {useCallback, useEffect, useLayoutEffect, useRef, useState} from "react"
import {Tabs} from "./FeatureSections"
import {OutArrow} from "./sheet"
import {Try} from "./Try"
import {CodeRow, Source, Syntax} from "./NeoBloodCode"
import {groovePlaying} from "./bloodGroove"
import {isKawaii, REST_DANCE, sampleDance, subscribeDance, subscribeKawaii} from "./Dance"
import {attachBeatAudio, playBeatTick, playBeatVoices, silenceBeatSfx, unlockBeatSfx, type BeatAudioExports, type BeatTrack} from "./BeatSfx"
import {openWindow} from "./pkg/ui/web/js/window.js"
import {semantics} from "./pkg/ui/web/js/host.js"
import {decodeHalf, drawQuads2d, labels} from "./pkg/ui/web/js/render.js"
import {A11Y_ACT, A11Y_FLAG, CLIP, EV, NO_CLIP, STRIDE} from "./pkg/ui/web/js/abi.js"
import {lines, moduleUrl} from "./beat.json"
import "./Ui.css"

const WIDE_W = 500, NARROW_W = 360, H = 352, WIDE_AT = 440, SCALE = 2
const HK_PLAY = 1, HK_DARK = 3, HK_KAWAII = 4, HK_MOTION = 5, HK_STILL = 6
const HK_WEB = 7, HK_MAC = 8, HK_LINUX = 9, HK_DANCE = 10, HK_DANCE_OFF = 18
const BEAT_NAMES = ["pulse", "heartbeat", "drip", "rush"] as const

type Platform = "browser" | "macOS" | "Linux"
const tabs: [Platform, string][] = [["browser", "browser"], ["macOS", "macOS"], ["Linux", "Linux"]]
const motion = matchMedia("(prefers-reduced-motion: reduce)")
const windowHotkey = (p: Platform) => p === "macOS" ? HK_MAC : p === "Linux" ? HK_LINUX : HK_WEB

function linToSrgbByte(c: number): number {
  if (!(c > 0)) return 0
  if (c >= 1) return 255
  const s = c < 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055
  return Math.min(255, Math.max(0, Math.round(255 * s)))
}

interface InkBucket {
  k0: number
  k1: number
  clip: number
  css: string
  data: Float32Array
  len: number
}

function createInkPainter() {
  const buckets: InkBucket[] = []
  return function drawInk(
    ctx: CanvasRenderingContext2D,
    strokes: Uint8Array | undefined,
    strokeCount: number,
    clips: Uint8Array | undefined,
    clipCount: number,
    scale: number,
  ) {
    if (!strokes || !(strokeCount > 0)) return
    const count = Math.min(strokeCount, Math.floor(strokes.byteLength / STRIDE.stroke))
    if (!count) return
    const dv = new DataView(strokes.buffer, strokes.byteOffset, count * STRIDE.stroke)
    for (let i = 0; i < buckets.length; i++) buckets[i]!.len = 0

    for (let i = 0; i < count; i++) {
      const p = i * STRIDE.stroke
      if (dv.getUint32(p + 60, true) !== 0) continue
      const k0 = dv.getUint32(p + 40, true)
      const k1 = dv.getUint32(p + 44, true)
      if (((k1 >>> 16) & 0x7fff) === 0) continue
      const x0 = dv.getFloat32(p, true)
      const y0 = dv.getFloat32(p + 4, true)
      const x1 = dv.getFloat32(p + 16, true)
      const y1 = dv.getFloat32(p + 20, true)
      const hw = dv.getFloat32(p + 24, true)
      if (!(hw > 0)) continue

      let rx: number, ry: number, rw: number, rh: number
      if (Math.abs(y1 - y0) <= 0.001) {
        rx = x0 < x1 ? x0 : x1
        rw = Math.abs(x1 - x0)
        ry = y0 - hw
        rh = hw * 2
      } else if (Math.abs(x1 - x0) <= 0.001) {
        rx = x0 - hw
        rw = hw * 2
        ry = y0 < y1 ? y0 : y1
        rh = Math.abs(y1 - y0)
      } else {
        continue
      }
      if (!(rw > 0 && rh > 0)) continue

      const clip = dv.getUint32(p + 48, true)
      let bucket: InkBucket | undefined
      for (let b = 0; b < buckets.length; b++) {
        const cand = buckets[b]!
        if (cand.k0 === k0 && cand.k1 === k1 && cand.clip === clip) { bucket = cand; break }
      }
      if (!bucket) {
        const rawA = decodeHalf(k1 >>> 16)
        if (!(rawA > 0) || !Number.isFinite(rawA)) continue
        const r = linToSrgbByte(decodeHalf(k0 & 0xffff) / rawA)
        const g = linToSrgbByte(decodeHalf(k0 >>> 16) / rawA)
        const b = linToSrgbByte(decodeHalf(k1 & 0xffff) / rawA)
        const a = Math.min(1, rawA)
        bucket = { k0, k1, clip, css: `rgba(${r},${g},${b},${a})`, data: new Float32Array(256), len: 0 }
        buckets.push(bucket)
      }
      if (bucket.len + 4 > bucket.data.length) {
        const next = new Float32Array(bucket.data.length * 2)
        next.set(bucket.data)
        bucket.data = next
      }
      const d = bucket.data, o = bucket.len
      d[o] = rx; d[o + 1] = ry; d[o + 2] = rw; d[o + 3] = rh
      bucket.len = o + 4
    }

    const clipDv = clips && clipCount > 0 ? new DataView(clips.buffer, clips.byteOffset, clipCount * STRIDE.clip) : null
    ctx.setTransform(scale, 0, 0, scale, 0, 0)
    ctx.globalAlpha = 1
    ctx.globalCompositeOperation = "source-over"
    for (let b = 0; b < buckets.length; b++) {
      const bucket = buckets[b]!
      if (!bucket.len) continue
      const clipped = bucket.clip !== NO_CLIP && clipDv && bucket.clip < clipCount
      if (clipped) {
        const cp = bucket.clip * STRIDE.clip
        const cx = clipDv.getFloat32(cp + CLIP.rect, true)
        const cy = clipDv.getFloat32(cp + CLIP.rect + 4, true)
        const cw = clipDv.getFloat32(cp + CLIP.rect + 8, true)
        const ch = clipDv.getFloat32(cp + CLIP.rect + 12, true)
        ctx.save()
        ctx.beginPath()
        ctx.rect(cx, cy, cw, ch)
        ctx.clip()
      }
      ctx.fillStyle = bucket.css
      ctx.beginPath()
      const d = bucket.data
      for (let o = 0; o < bucket.len; o += 4) ctx.rect(d[o]!, d[o + 1]!, d[o + 2]!, d[o + 3]!)
      ctx.fill()
      if (clipped) ctx.restore()
    }
  }
}

// Switch between the 500 × 352 wide window (with sidebar/beat switcher) and
// the compact 360 × 352 window on narrow containers.
function useWindow(frame: React.RefObject<HTMLDivElement | null>) {
  const [visible, show] = useState(false)
  const [near, load] = useState(false)
  const [logicalW, setLogicalW] = useState(() => (typeof innerWidth === "number" && innerWidth <= 500 ? NARROW_W : WIDE_W))
  useLayoutEffect(() => {
    const el = frame.current!
    const apply = (width: number) => {
      if (!(width > 0)) return
      const lw = width >= WIDE_AT ? WIDE_W : NARROW_W
      el.style.setProperty("--w", String(lw))
      el.style.setProperty("--scale", String(width / lw))
      setLogicalW(prev => prev === lw ? prev : lw)
    }
    apply(el.getBoundingClientRect().width)
    const size = new ResizeObserver(([entry]) => apply(entry!.contentRect.width))
    const preload = new IntersectionObserver(([entry]) => {
      if (entry!.isIntersecting) { load(true); preload.disconnect() }
    }, {rootMargin: "500px"})
    const viewport = new IntersectionObserver(([entry]) => show(entry!.isIntersecting))
    for (const observer of [size, preload, viewport]) observer.observe(el)
    return () => { size.disconnect(); preload.disconnect(); viewport.disconnect() }
  }, [frame])
  useEffect(() => {
    if (!visible) return
    const el = frame.current!
    let raf = 0
    function sway() {
      raf = 0
      const d = sampleDance()
      el.style.transform = d === REST_DANCE ? "" :
        `translateY(${-6 * d.bounce + 2 * d.kick}px) rotate(${d.sway * (d.kawaii ? 2 : 1.2)}deg)`
      if (d.active) wake()
    }
    function wake() { if (!raf) raf = requestAnimationFrame(sway) }
    const stop = subscribeDance(wake)
    wake()
    return () => { stop(); cancelAnimationFrame(raf); el.style.transform = "" }
  }, [visible, frame])
  return {near, visible, logicalW}
}

// Native shaders blend translucent fills and text in linear light.
function context(canvas: HTMLCanvasElement) {
  try {
    const options = {colorSpace: "srgb-linear" as PredefinedColorSpace, colorType: "float16"}
    const linear = canvas.getContext("2d", options)
    if (linear) return linear
  } catch { /* Older browsers reject the options. */ }
  return canvas.getContext("2d")
}

async function openBeat(w: number, h: number) {
  const response = await fetch(moduleUrl)
  if (!response.ok) throw Error("beat unavailable")
  let bytes = await response.arrayBuffer()
  // Some hosts unpack a .gz file on the way out.
  if (new Uint8Array(bytes)[0] === 0x1f)
    bytes = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
  return openWindow(bytes, w, h, motion.matches)
}

function inkLuma(ink: string): number {
  const m = ink.match(/[\d.]+/g)
  if (!m || m.length < 3) return 0
  return 0.2126 * Number(m[0]) + 0.7152 * Number(m[1]) + 0.0722 * Number(m[2])
}

// Parse the authoritative active column (0..7) and step/play state straight from Blood's frame.
function readStepFromFrame(runs: Array<{text: string; ink: string}>): number {
  const seen = new Uint8Array(8)
  let found = 0, max = -1, best = -1, sum = 0
  for (const r of runs) {
    if (r.text.length === 1 && r.text >= "1" && r.text <= "8") {
      const idx = r.text.charCodeAt(0) - 49
      if (seen[idx]) continue
      seen[idx] = 1
      const l = inkLuma(r.ink)
      sum += l
      found++
      if (l > max) { max = l; best = idx }
    }
  }
  if (found < 8) return -1
  const avgOther = (sum - max) / 7
  return max - avgOther > 45 ? best : -1
}

function readBpmFromFrame(runs: Array<{text: string}>): number | null {
  for (const r of runs) {
    if (r.text.endsWith(" bpm")) {
      const n = Number(r.text.slice(0, -4))
      if (Number.isFinite(n)) return n
    }
  }
  return null
}

// The web host projects Blood's hit rectangles onto real buttons. Their click,
// focus and keyboard actions go back to the same surface, including on touch.
function Live({near, active, platform, logicalW, failed, fail, mark}: {
  near: boolean, active: boolean, platform: Platform, logicalW: number,
  failed: boolean, fail: () => void, mark: (name: string) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const access = useRef<HTMLDivElement>(null)
  const [app, setApp] = useState<Awaited<ReturnType<typeof openBeat>>>()
  const [live, ready] = useState(false)
  const [status, say] = useState("")
  const armed = useRef(false)
  const keyed = useRef("")
  const platformRef = useRef(platform)
  platformRef.current = platform
  const widthRef = useRef(logicalW)
  widthRef.current = logicalW
  const openedW = useRef(logicalW)
  const resume = useRef<(() => () => void) | null>(null)
  const dispatch = useRef<((type?: number, mods?: number, a?: number, b?: number) => void) | null>(null)

  useEffect(() => {
    if (!near || failed) return
    let disposed = false
    let view: typeof app
    const w0 = widthRef.current
    openedW.current = w0
    openBeat(w0, H).then(ui => {
      if (disposed) ui.close()
      else { view = ui; attachBeatAudio((ui as {exports?: BeatAudioExports}).exports ?? null); setApp(ui) }
    }).catch(() => { if (!disposed) fail() })
    return () => { disposed = true; attachBeatAudio(null); view?.close(); setApp(undefined) }
  }, [near, failed, fail])

  useLayoutEffect(() => {
    if (!app || failed) return
    const controls = access.current!
    const cv = canvas.current!
    const ctx = context(cv)
    if (!ctx) { fail(); return }
    const drawInk = createInkPainter()
    let raf = 0, timer = 0, painting = false, initialized = false, justResumed = false
    let curW = openedW.current
    let prevStep = -1, prevPlaying: boolean | null = null, prevBeat = -1, prevBpm: number | null = null
    let prevGrid: Uint8Array | null = null
    let pausedForMotion = false
    const sync = semantics(controls, null, step, null)

    function clearSchedule() {
      if (raf) { cancelAnimationFrame(raf); raf = 0 }
      if (timer) { clearTimeout(timer); timer = 0 }
    }

    function step(type = 0, mods = 0, a = 0, b = 0) {
      clearSchedule()
      try {
        const now = performance.now()
        const frame = app!.step(now, type, mods, a, b)
        if (type === EV.resize && a > 0) curW = Math.round(a / 16)
        if (!painting || document.hidden) {
          // Nothing is drawn, but a change of motion setting still needs to know whether it plays.
          prevPlaying = (frame.controls as Array<{id: bigint; name: string; flags: number}>).some(c => c.name === "pause")
          return
        }
        if (cv.width !== curW * SCALE || cv.height !== H * SCALE) {
          cv.width = curW * SCALE
          cv.height = H * SCALE
        }
        drawQuads2d(ctx, frame, curW, H, SCALE)
        drawInk(ctx, frame.strokes, frame.strokeCount, frame.clips, frame.clipCount, SCALE)
        labels(ctx, frame.runs, curW, H, SCALE, "all", false)
        const focused = document.activeElement
        const label = controls.contains(focused) ? focused!.getAttribute("aria-label") : null
        sync(frame, false)
        ready(true)

        // Read authoritative pattern & transport state directly from Blood's semantic controls.
        const ctrls = frame.controls as Array<{id: bigint; name: string; flags: number}>
        let playCtrl: {name: string; flags: number} | undefined
        let curBeat = -1
        let pressedName = ""
        if (type === EV.key) { pressedName = keyed.current; keyed.current = "" }
        const pressedId = (type === EV.a11yAction && mods === A11Y_ACT.press)
          ? (BigInt(a >>> 0) | (BigInt(b >>> 0) << 32n)) : null
        const curGrid = new Uint8Array(32)
        let gotGrid = 0
        for (const c of ctrls) {
          if (pressedId !== null && c.id === pressedId) pressedName = c.name
          if (c.name === "play" || c.name === "pause") { playCtrl = c; continue }
          const beatIdx = BEAT_NAMES.indexOf(c.name as typeof BEAT_NAMES[number])
          if (beatIdx >= 0) {
            if (c.flags & A11Y_FLAG.selected) curBeat = beatIdx
            continue
          }
          const comma = c.name.indexOf(", step ")
          if (comma > 0) {
            const tr = c.name.slice(0, comma)
            const r = tr === "kick" ? 0 : tr === "snare" ? 1 : tr === "hat" ? 2 : tr === "bass" ? 3 : -1
            const st = Number(c.name.slice(comma + 7)) - 1
            if (r >= 0 && st >= 0 && st < 8) {
              curGrid[r * 8 + st] = (c.flags & A11Y_FLAG.selected) ? 1 : 0
              gotGrid++
            }
          }
        }
        const nowPlaying = playCtrl ? playCtrl.name === "pause" : false
        const runs = frame.runs as Array<{text: string; ink: string}>
        const curStep = readStepFromFrame(runs)
        const curBpm = readBpmFromFrame(runs)
        // The song counts from its first note, before the page starts to dance.
        const songActive = groovePlaying() || sampleDance(now).active
        const kawaii = isKawaii()

        if (gotGrid === 32 && prevGrid && (type === EV.a11yAction || type === EV.key)) {
          let toggled = -1, changed = 0
          for (let i = 0; i < 32; i++) {
            if (curGrid[i] !== prevGrid[i]) {
              if (toggled < 0) toggled = i
              changed++
            }
          }
          const beatChanged = (curBeat >= 0 && prevBeat >= 0 && curBeat !== prevBeat) || changed > 1
          if (beatChanged) {
            mark(".Load(i)")
            const name = curBeat >= 0 ? BEAT_NAMES[curBeat] : "beat"
            say(`${name}`)
            if (armed.current && !songActive) playBeatTick(kawaii)
          } else if (changed === 1 && toggled >= 0) {
            mark(".Toggle(i)")
            const r = (toggled >> 3) as BeatTrack
            const st = toggled & 7
            const on = curGrid[toggled] === 1
            const names = ["kick", "snare", "hat", "bass"]
            say(`${names[r]} step ${st + 1} ${on ? "on" : "off"}`)
            if (armed.current && !songActive) {
              if (on) playBeatVoices([r], st, kawaii)
              else playBeatTick(kawaii)
            }
          } else if (curBpm !== null && prevBpm !== null && curBpm !== prevBpm) {
            mark(".Tempo(bpm)")
            say(`${curBpm} bpm`)
            if (armed.current && !songActive) playBeatTick(kawaii)
          } else if (pressedName === "slower" || pressedName === "faster") {
            mark(".Tempo(bpm)")
            if (curBpm !== null) say(`${curBpm} bpm`)
            if (armed.current && !songActive) playBeatTick(kawaii)
          } else if (prevPlaying !== null && nowPlaying !== prevPlaying) {
            mark(".Play")
            pausedForMotion = false
            say(nowPlaying ? `playing, ${curBpm ?? prevBpm ?? 96} bpm` : "paused")
            if (armed.current && !songActive) playBeatTick(kawaii)
          }
        }

        // Fire step audio only when Blood advances to a new column (never while the song plays,
        // right on resume, or on the tap that starts playback, which already ticks).
        if (!justResumed && gotGrid === 32 && nowPlaying && prevPlaying && !songActive && curStep >= 0 && curStep !== prevStep) {
          if (armed.current) {
            const hits: BeatTrack[] = []
            for (let r = 0; r < 4; r++) {
              if (curGrid[r * 8 + curStep]) hits.push(r as BeatTrack)
            }
            if (hits.length) playBeatVoices(hits, curStep, kawaii)
          }
        }

        if (gotGrid === 32) prevGrid = curGrid
        if (curBeat >= 0) prevBeat = curBeat
        if (curBpm !== null) prevBpm = curBpm
        prevPlaying = nowPlaying
        prevStep = curStep
        justResumed = false

        if (frame.wakeup.kind === "now") {
          raf = requestAnimationFrame(() => { raf = 0; step() })
        } else if (frame.wakeup.kind === "at") {
          const wait = Math.max(0, Math.min(2_147_483_647, frame.wakeup.deadline - performance.now()))
          if (wait <= 20) raf = requestAnimationFrame(() => { raf = 0; step() })
          else timer = window.setTimeout(() => { timer = 0; step() }, wait)
        }

        // A new layout replaces the buttons. Keep focus on the same one, or on play.
        // Focusing steps the app again, so this comes last.
        if (label !== null && !controls.contains(document.activeElement)) {
          const buttons = [...controls.querySelectorAll("button")]
          const next = buttons.find(b => b.getAttribute("aria-label") === label) ??
            buttons.find(b => /^(play|pause)$/.test(b.getAttribute("aria-label") ?? ""))
          next?.focus({preventScroll: true})
        }
      } catch { fail() }
    }

    dispatch.current = step
    resume.current = () => {
      painting = true
      justResumed = true
      if (widthRef.current !== curW) step(EV.resize, 0, widthRef.current * 16, H * 16)
      else step()
      if (!initialized) {
        initialized = true
        step(EV.hotkey, 0, windowHotkey(platformRef.current), 0)
        if (isKawaii()) step(EV.hotkey, 0, HK_KAWAII, 0)
        if (motion.matches) step(EV.hotkey, 0, HK_STILL, 0)
        else step(EV.hotkey, 0, HK_PLAY, 0)
      } else {
        step(EV.hotkey, 0, windowHotkey(platformRef.current), 0)
        step(EV.hotkey, 0, isKawaii() ? HK_KAWAII : HK_DARK, 0)
        step(EV.hotkey, 0, motion.matches ? HK_STILL : HK_MOTION, 0)
      }
      return () => {
        painting = false
        clearSchedule()
        silenceBeatSfx()
      }
    }

    const onVis = () => {
      if (document.hidden) {
        clearSchedule()
        silenceBeatSfx()
      } else if (painting) {
        justResumed = true
        step()
      }
    }
    document.addEventListener("visibilitychange", onVis)
    const onMotion = () => {
      step(EV.hotkey, 0, motion.matches ? HK_STILL : HK_MOTION, 0)
      if (motion.matches ? prevPlaying && !pausedForMotion : pausedForMotion) {
        pausedForMotion = motion.matches
        step(EV.hotkey, 0, HK_PLAY, 0)
      }
    }
    motion.addEventListener("change", onMotion)

    // Repaint once webfonts finish loading so canvas 2D uses OpenMono Kinky / HemoMono.
    let fontAlive = true
    document.fonts?.ready.then(() => { if (fontAlive && painting) step() }, () => {})

    return () => {
      fontAlive = false
      document.removeEventListener("visibilitychange", onVis)
      motion.removeEventListener("change", onMotion)
      clearSchedule()
      silenceBeatSfx()
      dispatch.current = null
      resume.current = null
      sync.destroy()
      controls.replaceChildren()
    }
  }, [app, failed, fail, mark])

  // Start/stop stepping with visibility.
  useLayoutEffect(() => {
    if (active) return resume.current?.()
  }, [active, app, failed])

  // Switch the window chrome drawn inside Blood on tab change.
  useLayoutEffect(() => {
    if (app && !failed && active) dispatch.current?.(EV.hotkey, 0, windowHotkey(platform), 0)
  }, [app, failed, active, platform])

  // Resize the live Blood surface when crossing the 440 px breakpoint.
  useLayoutEffect(() => {
    if (app && !failed && active) dispatch.current?.(EV.resize, 0, logicalW * 16, H * 16)
  }, [app, failed, active, logicalW])

  // Push kawaii theme flag directly into the Blood app.
  useEffect(() => {
    if (!app || failed) return
    return subscribeKawaii(on => {
      if (active) dispatch.current?.(EV.hotkey, 0, on ? HK_KAWAII : HK_DARK, 0)
    })
  }, [app, failed, active])

  // When the page's song plays, mute the drum machine and let the drums dance with sampleDance().
  useEffect(() => {
    if (!app || failed || !active) return
    let raf = 0, lastCol = -1, wasDancing = false
    function tick() {
      raf = 0
      const d = sampleDance()
      if (d.active && !motion.matches) {
        if (!wasDancing) {
          wasDancing = true
          silenceBeatSfx()
        }
        const col = Math.floor(d.barPhase * 8) & 7
        if (col !== lastCol) {
          lastCol = col
          dispatch.current?.(EV.hotkey, 0, HK_DANCE + col, 0)
        }
        raf = requestAnimationFrame(tick)
      } else if (wasDancing) {
        wasDancing = false
        lastCol = -1
        dispatch.current?.(EV.hotkey, 0, HK_DANCE_OFF, 0)
      }
    }
    const wake = () => { if (!raf) raf = requestAnimationFrame(tick) }
    const stop = subscribeDance(wake)
    wake()
    return () => {
      stop()
      if (raf) cancelAnimationFrame(raf)
      if (wasDancing) dispatch.current?.(EV.hotkey, 0, HK_DANCE_OFF, 0)
    }
  }, [app, failed, active])

  const arm = () => {
    armed.current = true
    unlockBeatSfx()
  }

  return <>
    <img src="./beat-still.png" alt={failed ? "Drum machine app. Live preview unavailable." : ""}/>
    <canvas ref={canvas} width={logicalW * SCALE} height={H * SCALE} hidden={!live || failed} aria-hidden="true"/>
    <span className="bs-sr-only" role="status">{status}</span>
    <div className="ui-controls" ref={access}
      onPointerDownCapture={() => { unlockBeatSfx() }}
      onPointerMove={e => {
        if (!e.isPrimary || e.pointerType === "touch" || !active) return
        const r = e.currentTarget.parentElement!.getBoundingClientRect()
        if (!(r.width > 0 && r.height > 0)) return
        const x = Math.round(((e.clientX - r.left) / r.width) * widthRef.current * 16)
        const y = Math.round(((e.clientY - r.top) / r.height) * H * 16)
        dispatch.current?.(EV.move, 0, x, y)
      }}
      onPointerLeave={() => { if (active) dispatch.current?.(EV.move, 0, -16, -16) }}
      onClickCapture={e => { if ((e.target as Element).closest("button")) arm() }}
      onMouseDownCapture={e => {
        e.preventDefault()
        if (e.currentTarget.contains(document.activeElement)) (document.activeElement as HTMLElement).blur()
      }}
      onKeyDownCapture={e => {
        const press = (e.key === "Enter" || e.key === " ") && !e.repeat &&
          !e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey
        if (press) arm()
        keyed.current = press ? (e.target as Element).getAttribute("aria-label") ?? "" : ""
        if (!e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey && (e.key === "ArrowLeft" || e.key === "ArrowRight"))
          e.currentTarget.closest("section")?.querySelector<HTMLElement>("[aria-selected=true]")?.focus({preventScroll: true})
      }}/>
  </>
}

function Listing({lit}: {lit: string}) {
  return <Source>{lines.map((code, i) => {
    const [, name] = code.match(/^\s*(\.\w+(?:\([^)]+\))?) =>/) ?? []
    if (!name) return <CodeRow key={i}><Syntax code={code}/></CodeRow>
    const at = code.indexOf(name)
    return <CodeRow key={i}>{code.slice(0, at)}<span className="source-args" data-lit={lit === name ? "" : undefined}>
      <Syntax code={name}/></span><Syntax code={code.slice(at + name.length)}/></CodeRow>
  })}</Source>
}

export function Ui() {
  const [platform, choose] = useState<Platform>("browser")
  const [failed, setFailed] = useState(false)
  const [lit, setLit] = useState("")
  const frame = useRef<HTMLDivElement>(null)
  const {near, visible, logicalW} = useWindow(frame)
  const timer = useRef(0)
  useEffect(() => () => clearTimeout(timer.current), [])
  const mark = useCallback((name: string) => {
    setLit(name)
    clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setLit(""), 580)
  }, [])
  const fail = useCallback(() => setFailed(true), [])
  return <section className="bs-band" id="ui">
    <div className="bs-rail">
      <h2>native ui</h2>
      <p>build native apps in Blood. the same code runs on macOS, Linux and in the browser.</p>
      <a className="bs-rail-link" href="https://github.com/anomalyco/blood/tree/HEAD/pkg/ui">pkg/ui <OutArrow/></a>
    </div>
    <div className="bs-body bs-explain" data-failed={failed ? "" : undefined}>
      <div className="bs-charts-head bs-charts-head-only">
        <Tabs items={tabs} label="Demo platform" value={platform} onChange={choose}/>
      </div>
      <Try act={failed ? "the live app did not load." : "tap a drum."}>
        {platform === "browser" ? "a drum machine." : `in a ${platform} window.`}
      </Try>
      <div className="ui-demo">
        <div ref={frame} className="ui-window" data-os={platform} role="group" aria-label="Drum machine">
          <div className="ui-surface">
            <Live near={near} active={visible} platform={platform} logicalW={logicalW} failed={failed} fail={fail} mark={mark}/>
          </div>
        </div>
        <Listing lit={lit}/>
      </div>
    </div>
  </section>
}