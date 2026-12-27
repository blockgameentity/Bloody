/**
 * Lazy-loaded live Requiem engine for every public page on blood-lang.org.
 * Never imported on cold page load: bloodGroove.ts fetches this chunk ONLY after a visitor
 * starts holding ← or → across tabs. Each route plays its own Requiem variation and WebGPU/WebGL2
 * coarse-ink finale through the full 20-bar progression.
 */

import { hushTabSfx, setTabSfxGain } from "./bloodSfx"
import {
  createHemoAnimeOpController,
  getHemoAnimeVariantMeta,
  type HemoAnimeVariantId,
  isHemoAnimeVariantId,
  stopAllHemoAnimeOp,
} from "./hemoAnimeOp"
import { createStageFx, type FinaleKind, hemoKawaiiOn, leaveHemoKawaiiMode, type StageFx } from "./requiemStageFx"
import type { BeatEvent, RequiemPhase, StemLevels, VariationCallbacks, VariationController, VariationId, VariationMeta } from "./requiemLabTypes"
import * as Variations from "./requiemVariations"
import {
  createExtraVariationController,
  EXTRA_VARIATIONS,
  type ExtraVariationId,
  getExtraVariationMeta,
  stopAllExtraVariations,
} from "./requiemVariationsExtra"

export type LiveVariationId = VariationId | ExtraVariationId | HemoAnimeVariantId
type LiveController = Omit<VariationController, "id"> & { readonly id: LiveVariationId }

interface RoutePreset {
  id: LiveVariationId
  finale: FinaleKind
}

const ROUTE_PRESETS: Record<string, RoutePreset> = {
  "/": { id: "infinite-blood", finale: "shatter" },
  "/teaser": { id: "infinite-blood", finale: "shatter" },
  "/bgrep": { id: "iron-abbey", finale: "shatter" },
  "/bfd": { id: "catacomb", finale: "bloom" },
  "/bdu": { id: "acid-monastery", finale: "caustic" },
  "/bjq": { id: "phantom-synth", finale: "bloom" },
  "/bawk": { id: "sub-ritual", finale: "caustic" },
  "/changelog": { id: "dies-irae", finale: "shatter" },
}

/**
 * The yin-yang: on the serious page every route plays its own Dark Mode Requiem (01–07) and Bar 20 wipes
 * into Hemo-chan Kawaii Mode; held again from Kawaii Mode, Run #2 gives EVERY public route its own
 * distinct Kawaii / Anime variation (08–14, each with its own BPM, key, groove, and slowed Bars 12–13
 * rainy spotlight vocoder solo!) before Bar 20 wipes the whole site back to the serious sheet.
 */
const ANIME_ROUTE_PRESETS: Record<string, RoutePreset> = {
  "/": { id: "hemo-anime-op", finale: "shatter" },
  "/teaser": { id: "hemo-anime-op", finale: "shatter" },
  "/bgrep": { id: "hyper-grep-eurobeat", finale: "shatter" },
  "/bfd": { id: "pixel-quest-chiptune", finale: "bloom" },
  "/bdu": { id: "denpa-future-bass", finale: "caustic" },
  "/bjq": { id: "neon-shibuya-kei", finale: "bloom" },
  "/bawk": { id: "cyber-idol-trance", finale: "caustic" },
  "/changelog": { id: "starlight-finale", finale: "shatter" },
}

const EXTRA_SET = new Set<string>(EXTRA_VARIATIONS.map(v => v.id))
const isExtra = (id: LiveVariationId): id is ExtraVariationId => EXTRA_SET.has(id)
const isAnime = (id: LiveVariationId): id is HemoAnimeVariantId => isHemoAnimeVariantId(id)
const FINALE_ACTS = new Set<RequiemPhase>(["freeze", "return", "verdict"])

/**
 * Every song plays its full mysterious 3-bar lead-in (Bars -3..-1) before Bar 0 locks in:
 * - On Dark Mode (Run #1), the mechanical tab click crossfades smoothly (1 -> 0 over steps 1..12)
 *   straight into `leadMorph`'s blooming B2->motif synth (0 -> 1 over steps 2..13), with zero cut.
 * - On Kawaii Mode (Run #2), the Kawaii pentatonic chimes melt softly into the music box while
 *   the 3D moon starts to breathe and the first comets stray across the Midnight sky.
 */
const ANIME_TAB_FADE = [0.55, 0.42, 0.3, 0.18] as const

function smoothStep(x: number, a: number, b: number): number {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

const ACT_LABELS: Record<RequiemPhase, string | null> = {
  idle: null,
  leadin: null,
  lockin: null,
  doubletime: "double-time",
  choir: "choir",
  rain: "blood rain",
  freeze: "freeze",
  return: "return",
  verdict: "finale",
}

interface VariationsApi {
  getVariationMeta(id: VariationId): VariationMeta
  createVariationController(id: VariationId, cb: VariationCallbacks): VariationController
  stopAllVariations(): void
}
const V = Variations as unknown as VariationsApi

function resolvePreset(pathname: string): RoutePreset {
  const norm = pathname.replace(/\/+$/, "") || "/"
  return ROUTE_PRESETS[norm] ?? ROUTE_PRESETS["/"]!
}

function resolveAnimePreset(pathname: string): RoutePreset {
  const norm = pathname.replace(/\/+$/, "") || "/"
  return ANIME_ROUTE_PRESETS[norm] ?? ANIME_ROUTE_PRESETS["/"]!
}

function getMeta(id: LiveVariationId): VariationMeta {
  if (isAnime(id)) {
    const m = getHemoAnimeVariantMeta(id)
    return { ...m, id: m.fxStyle }
  }
  if (isExtra(id)) {
    const m = getExtraVariationMeta(id)
    return { ...m, id: m.fxStyle }
  }
  return V.getVariationMeta(id)
}

export interface RequiemLiveHost {
  stepTab(delta: 1 | -1): void
  onUpdate(update: {
    active: boolean
    phase: RequiemPhase
    bar: number
    bpm: number
    song: string
    act: string | null
    stems: readonly string[]
    rack: readonly string[] | null
    kick: number
    levels: readonly number[]
    hits: readonly number[]
  }): void
  onEnded(): void
}

export interface RequiemLiveHandle {
  readonly id: LiveVariationId
  setDir(dir: 1 | -1): void
  stepLeadIn(): void
  /** Called on keyup: lets Bar 18..20 climax finish cleanly (returns false), or releases early (returns true). */
  releaseOnKeyUp(): boolean
  /** True once Bar 20 verdict/finale has begun so a fresh hold immediately launches the next run. */
  isFinishing(): boolean
  /** Hard synchronous stop (blur, hidden tab, mute, route detach). */
  stop(): void
  readLevels(out: Float32Array): boolean
}

let activeCtrl: LiveController | null = null
let activeFx: StageFx | null = null

export function stopAllLiveRequiem(): void {
  setTabSfxGain(1)
  activeCtrl?.stop()
  activeCtrl = null
  V.stopAllVariations()
  stopAllExtraVariations()
  stopAllHemoAnimeOp()
  activeFx?.reset()
  activeFx = null
}

export function startLiveRequiem(pathname: string, initialDir: 1 | -1, host: RequiemLiveHost): RequiemLiveHandle {
  stopAllLiveRequiem()

  const encore = hemoKawaiiOn()
  const preset = encore ? resolveAnimePreset(pathname) : resolvePreset(pathname)
  const meta = getMeta(preset.id)
  const root = document.querySelector<HTMLElement>(".bs-sheet") ?? document.body
  let dir: 1 | -1 = initialDir
  let curPhase: RequiemPhase = "leadin"
  let released = false
  let stopped = false
  let reachedVerdict = false
  const animeRun = isAnime(preset.id)
  const peaks = new Float32Array(6)

  let ctrl: LiveController | null = null
  const fx = createStageFx({
    root,
    meta,
    meters: (): StemLevels | null => ctrl?.readMeters() ?? null,
  })
  fx.setFinale(preset.finale)
  fx.setAnimeEncore(encore)
  fx.listen()
  activeFx = fx

  const emitBeat = (ev: BeatEvent) => {
    const m = ctrl?.readMeters()
    const lv = m ? m.levels : [0, 0, 0, 0, 0, 0]
    const ht = m ? m.hits : [0, 0, 0, 0, 0, 0]
    for (let i = 0; i < 6; i++) {
      if ((lv[i] ?? 0) > peaks[i]!) peaks[i] = lv[i]!
    }
    const useChoirRack = ev.phase === "choir" || ev.phase === "rain" || ev.phase === "freeze" || ev.phase === "return" || ev.phase === "verdict"
    const rack = useChoirRack ? meta.choirLabels : null
    host.onUpdate({
      active: ev.phase !== "leadin" && ev.phase !== "idle",
      phase: ev.phase,
      bar: ev.bar,
      bpm: meta.bpm,
      song: meta.name.toLowerCase(),
      act: ACT_LABELS[ev.phase],
      stems: meta.grooveLabels.slice(0, 5),
      rack,
      kick: ev.kick,
      levels: lv,
      hits: ht,
    })
  }

  const cb: VariationCallbacks = {
    onPhase: (p, b, g) => {
      if (stopped || activeCtrl !== ctrl) return
      curPhase = p
      if (p === "verdict") reachedVerdict = true
      fx.onPhase(p, b, g)
    },
    onBeat: ev => {
      if (stopped || activeCtrl !== ctrl) return
      curPhase = ev.phase
      if (ev.phase === "leadin" && ev.step16 % 2 === 0) {
        // Crossfade UI tab clicks smoothly into the 3-bar lead-in (zero silence gap, zero click spam).
        const stepIdx = ((ev.bar + 3) * 8) + (ev.step16 >> 1)
        if (animeRun) {
          const animeFade = ANIME_TAB_FADE[stepIdx]
          if (animeFade !== undefined) {
            setTabSfxGain(animeFade)
          } else {
            setTabSfxGain(0)
            hushTabSfx(240)
          }
        } else {
          const p = Math.min(1, stepIdx / 23)
          const tabGain = 1 - smoothStep(p, 0.04, 0.52)
          if (tabGain > 0.02) {
            setTabSfxGain(tabGain)
          } else {
            setTabSfxGain(0)
            hushTabSfx(240)
          }
        }
        host.stepTab(dir)
      } else if (
        (ev.phase === "lockin" && ev.step16 % 4 === 0) ||
        (ev.phase === "doubletime" && ev.step16 % 2 === 0) ||
        (ev.phase === "choir" && ev.step16 % 8 === 0) ||
        (ev.phase === "rain" && (ev.bar >= 14 ? ev.step16 % 2 === 0 : ev.step16 % 8 === 0))
      ) {
        setTabSfxGain(0)
        hushTabSfx(140)
        host.stepTab(dir)
      } else if (ev.phase === "return" && ev.step16 % 4 === 0) {
        setTabSfxGain(0)
        hushTabSfx(140)
        host.stepTab(dir === 1 ? -1 : 1)
      }
      fx.onBeat(ev)
      if (ev.step16 % 4 === 0 || ev.kick > 0.5) emitBeat(ev)
    },
    onStop: () => {
      if (stopped || activeCtrl !== ctrl) return
      stopped = true
      setTabSfxGain(1)
      activeCtrl = null
      ctrl = null
      fx.release()
      // The encore's verdict has wiped the page back to serious; make sure nothing pink is left.
      if (encore && reachedVerdict) leaveHemoKawaiiMode()
      host.onEnded()
    },
  }

  if (isAnime(preset.id)) {
    // The full lead-in from Bar -3, not the one-bar held start: the build is the point.
    ctrl = createHemoAnimeOpController(cb, preset.id)
    activeCtrl = ctrl
    ctrl.start("leadin")
  } else {
    ctrl = isExtra(preset.id)
      ? createExtraVariationController(preset.id, cb)
      : V.createVariationController(preset.id, cb)
    activeCtrl = ctrl
    ctrl.start("leadin")
  }
  // Never set manualLead on start: the engine's own 8th-note clock drives all 24 lead-in steps
  // (Bars -3..-1) cleanly without cutting out mid-morph.
  return {
    id: preset.id,
    setDir(next) { dir = next },
    stepLeadIn() { /* clock-driven */ },
    releaseOnKeyUp() {
      if (stopped || released) return true
      if (FINALE_ACTS.has(curPhase)) return false
      released = true
      setTabSfxGain(1)
      ctrl?.release()
      fx.release()
      return true
    },
    isFinishing() { return stopped || reachedVerdict },
    stop() {
      if (stopped) return
      stopped = true
      setTabSfxGain(1)
      if (activeCtrl === ctrl) activeCtrl = null
      ctrl?.stop()
      ctrl = null
      V.stopAllVariations()
      stopAllExtraVariations()
      stopAllHemoAnimeOp()
      if (activeFx === fx) activeFx = null
      fx.reset()
    },
    readLevels(out) {
      if (stopped || !ctrl) return false
      const m = ctrl.readMeters()
      for (let i = 0; i < 6; i++) out[i] = m.levels[i] ?? 0
      return true
    },
  }
}