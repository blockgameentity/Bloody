import {useLayoutEffect, useMemo, useRef, useState} from "react"
import {Try} from "./Try"
import {Tabs} from "./FeatureSections"
import {Lines, Source, Syntax} from "./NeoBloodCode"
import {Pages} from "./Travel"
import {createEffectsStage, type EffectMode} from "./EffectsStage"
import examples from "./examples.json"
import "./Effects.css"

const choices: [EffectMode, string][] = [["prod", "main"], ["test", "test"], ["faults", "write error"]]
const outcomes: Record<EffectMode, string> = {
  prod: "save_note writes “hi” to disk and returns the current time.",
  test: "the file stays in memory. the clock always returns 0.",
  faults: "the second write fails with an I/O error. the file still contains “first”.",
}
const devices: {cls: string; labels: [string, string][]}[] = [
  {cls: "eff-clock", labels: [["system clock", "Clock.Live"], ["fixed clock", "Clock.Fixed"]]},
  {cls: "eff-disk", labels: [["disk", "SystemFs"], ["in memory", "MemFs"], ["simulated", "SimFs"]]},
]
const wrapSig = (s: string) => s.replace(") needs {", ")\n    needs {").replace(" } fails {", " }\n    fails {")
const saveLines = wrapSig(examples.save).split("\n")
const snippet = (m: EffectMode) => (m === "prod" ? wrapSig(examples.prod) : m === "faults" ? examples.faults.replace("\n\n", "\n") : examples.test)
  .split("\n").map((code, i) => ({
    id: `line-${i}`, code,
    mark: code.includes("provide {") ? "provide" : code.trimStart().startsWith("needs {") ? "needs" : code.includes("eio_at") ? "eio_at: 2" : undefined,
  }))

export function Effects() {
  const [mode, pick] = useState<EffectMode>("prod")
  const index = choices.findIndex(([m]) => m === mode)
  const stageRef = useRef<HTMLDivElement>(null), svgRef = useRef<SVGSVGElement>(null)
  const anchors = useRef<(HTMLSpanElement | null)[]>([]), slots = useRef<(HTMLCanvasElement | null)[]>([])
  const ctrlRef = useRef<ReturnType<typeof createEffectsStage> | null>(null)
  const snippets = useMemo(() => choices.map(([m]) => ({m, lines: snippet(m)})), [])

  useLayoutEffect(() => {
    const stage = stageRef.current!, ctrl = createEffectsStage(slots.current[0]!, slots.current[1]!, svgRef.current!)
    ctrlRef.current = ctrl
    const boxIn = (el: HTMLElement) => {
      let left = el.offsetLeft, top = el.offsetTop
      for (let p = el.offsetParent as HTMLElement | null; p && p !== stage; p = p.offsetParent as HTMLElement | null) {
        left += p.offsetLeft + p.clientLeft
        top += p.offsetTop + p.clientTop
      }
      return {left, top, width: el.offsetWidth, height: el.offsetHeight}
    }
    const measure = () => {
      const sr = {left: 0, top: 0, width: stage.offsetWidth, height: stage.offsetHeight}
      if (!sr.width || !sr.height) return
      const [ca, da] = anchors.current.map(e => boxIn(e!)) as [ReturnType<typeof boxIn>, ReturnType<typeof boxIn>]
      const [cs, ds] = slots.current.map(e => boxIn(e!)) as [ReturnType<typeof boxIn>, ReturnType<typeof boxIn>]
      // Effects.css decides whether the clock and disk sit side by side.
      const narrow = Math.abs(cs.top - ds.top) < 1
      const anchor: [[number, number], [number, number]] = [[ca.left + 8, ca.top + ca.height * 0.52], [da.left + 8, da.top + da.height * 0.52]]
      ctrl.layout(sr, anchor, [cs, ds], narrow)
    }
    measure()
    const ro = new ResizeObserver(measure); ro.observe(stage)
    let alive = true; document.fonts.ready.then(() => { if (alive) { measure(); ctrl.refreshFonts() } })
    return () => { alive = false; ro.disconnect(); ctrl.dispose(); ctrlRef.current = null }
  }, [])

  const slotIdx = [mode === "prod" ? 0 : 1, mode === "prod" ? 0 : mode === "test" ? 1 : 2] as const
  const aria = `save_note calls Clock.now() and Fs.write_atomic(). ${outcomes[mode]}`

  return (
    <section id="effects" className="bs-band">
      <div className="bs-rail">
        <h2>effects</h2>
        <p><code>needs</code> lists the services a function uses.</p>
        <p><code>provide</code> chooses which ones it gets, so a test can replace them.</p>
      </div>
      <div className="bs-body bs-explain">
        <div className="bs-charts-head bs-charts-head-only">
          <Tabs items={choices} label="Where save_note runs" value={mode} onChange={next => { pick(next); ctrlRef.current?.run(next) }} />
        </div>
        <Try act="compare main with the tests.">save_note uses a clock and a file system.</Try>
        <div className="eff-stage" ref={stageRef} role="group" aria-label={aria}>
          <svg className="eff-wires" ref={svgRef} aria-hidden="true">
            {devices.map(d => (
              <g key={d.cls}>
                <path className="pen-ghost" /><path className="pen" /><path className="pen call-spark" strokeDasharray=".2 2" pathLength={1} opacity={0} />
                <circle className="eff-dot" r={3.1} /><circle className="eff-socket" r={5.5} /><circle className="eff-plug" r={3} />
              </g>
            ))}
          </svg>
          <div className="eff-code">
            <Source>
              <div className="source-lines">
                {saveLines.map((code, i) => (
                  <span className="source-row" key={i}>
                    <code className="source-text">
                      <Syntax code={code} />
                      {(i === 3 || i === 4) && <span className="eff-anchor" ref={el => { anchors.current[i - 3] = el }} aria-hidden="true" />}
                    </code>
                  </span>
                ))}
              </div>
            </Source>
          </div>
          <Pages className="ink-pages effect-outcome" index={index}>
            {choices.map(([m]) => <p key={m}>{outcomes[m]}</p>)}
          </Pages>
          <div className="eff-devices">
            {devices.map((d, i) => (
              <div className={`eff-device ${d.cls}`} key={d.cls}>
                <canvas className="eff-art" ref={el => { slots.current[i] = el }} aria-hidden="true" />
                <Pages className="ink-pages eff-cap" index={slotIdx[i]!}>
                  {d.labels.map(([plain, layer]) => (
                    <div className="eff-label" key={layer}><span className="eff-plain">{plain}</span><span className="eff-layer">{layer}</span></div>
                  ))}
                </Pages>
              </div>
            ))}
          </div>
          <div className="eff-lower">
            <Source><Pages index={index}>{snippets.map(({m, lines}) => <Lines key={m} lines={lines} />)}</Pages></Source>
          </div>
        </div>
      </div>
    </section>
  )
}