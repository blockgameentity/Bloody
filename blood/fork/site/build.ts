import {benchmarks} from "./timings"
import {loadReleases, renderChangelogPage} from "./changelog"
import {cp,mkdir,rm} from "node:fs/promises"
import {resolve} from "node:path"
import { githubStars, seed } from "./stars"
const work="./dist/home-src",out="./dist/assets",workerOut="./dist/worker"
// Watch builds keep the fixed seed, so a CSS-only edit leaves Home.js unchanged.
const stars = Bun.env.WATCH === "1" ? Promise.resolve(seed) : githubStars({ CANONICAL_HOST: "blood-lang.org" }).catch(() => seed)
await mkdir(work,{recursive:true})
// Clear copied and generated subtrees so deleted files cannot linger, while
// keeping the pinned benchmark receipts cached at the top of work (timings.ts).
for(const sub of ["src","public","server"])await rm(work+"/"+sub,{recursive:true,force:true})
await cp("./vendor/landing-base",work,{recursive:true})
await mkdir(out,{recursive:true})
for(const file of new Bun.Glob("*.{tsx,css}").scanSync("."))await cp(file,work+"/src/landing/"+file.split("/").pop())
for(const file of ["footer-signature.svg","favicon.svg"])await cp(work+"/public/"+file,out+"/"+file)
await cp("./wasm-bin/airlock.wasm",out+"/examples.wasm")
await cp("./wasm-bin/derived.wasm",out+"/derived.wasm")
for(const file of ["Derived.ts","Halftone.ts","Sky.ts","Scribble.ts","Vacuum.ts","Cosmos.ts","Planets.ts","Atlas.ts","SfxVoice.ts","Click.ts","Comet.ts","Jump.ts","Dance.ts","StreamSfx.ts","BeatSfx.ts","AirlockSound.ts","stars.ts","Star.ts"])await cp(file,work+"/src/landing/"+file)
// Keep the archived menu usable from this subdirectory.
const landing=work+"/src/landing/"
// Pin the web frame reader to the same pkg/ui revision as beat-ui.wasm, and extract the live Beat.blood excerpt.
await cp("./vendor/ui-web-js/pkg",landing+"pkg",{recursive:true})
const pageMono = "\"OpenMono Kinky\", \"OpenMono Kinky Fallback\", \"Open Mono\", \"IBM Plex Mono\", ui-monospace, \"SF Mono\", Menlo, monospace"
const renderPath = landing+"pkg/ui/web/js/render.js"
const renderSrc = (await Bun.file(renderPath).text())
  .replaceAll("ui-monospace,SFMono-Regular,Menlo,monospace", pageMono)
await Bun.write(renderPath, renderSrc)
const windowPath = landing+"pkg/ui/web/js/window.js"
await Bun.write(windowPath, (await Bun.file(windowPath).text()).replace("return {\n    get dead() { return dead },", "return {\n    exports: e,\n    get dead() { return dead },"))
const beatSrc = await Bun.file("Beat.blood").text()
const matchOs = beatSrc.match(/^        match s\.os \{[\s\S]+?^        \}/m)![0]
const handler = beatSrc.match(/^pub fn on\([\s\S]+?^}/m)![0]
const lines = (matchOs.replace(/^        /gm,"")+"\n\n"+handler)
  .replace(/^ +/gm, spaces => spaces.slice(spaces.length/2))
  .split("\n")
for (const line of lines) if (line.length > 49) throw new Error(`Beat.blood listing line exceeds 49 chars (${line.length}): ${line}`)
const moduleBytes = Bun.gzipSync(await Bun.file("./wasm-bin/beat-ui.wasm").bytes(), {level:9})
const moduleUrl = `./beat.wasm.gz?v=${Bun.hash(moduleBytes).toString(36)}`
await Bun.write(out+"/beat.wasm.gz", moduleBytes)
await Bun.write(landing+"beat.json", JSON.stringify({lines, moduleUrl}))
for(const file of ["beat-still.png","card.png"])await cp(file, out+"/"+file)
async function adapt(file:string, transform:(text:string)=>string){
 const src=await Bun.file(landing+file).text()
 await Bun.write(landing+file,transform(src))
}
// Narrow the archived Node readFile declaration for TypeScript 6.
await adapt("requiemDsp.ts",text=>text.replace("Promise<Uint8Array>","Promise<Uint8Array<ArrayBuffer>>"))
function mustReplace(src:string, from:string, to:string, label:string){
 const next=src.replace(from,to)
 if(next===src)throw new Error("adapt failed: "+label)
 return next
}
// Expose step16 and snare from the live clock so Dance.ts stays locked to the real beat.
await adapt("requiemLive.ts",text=>{
 let t=mustReplace(text,"    bar: number\n    bpm: number","    bar: number\n    step16: number\n    bpm: number\n    snare: number","requiemLive.type")
 t=mustReplace(t,"      bar: ev.bar,\n      bpm: meta.bpm,","      bar: ev.bar,\n      step16: ev.step16,\n      bpm: meta.bpm,\n      snare: ev.snare,","requiemLive.emit")
 t=mustReplace(t,"if (ev.step16 % 4 === 0 || ev.kick > 0.5) emitBeat(ev)","if (ev.step16 % 4 === 0 || ev.kick > 0.5 || ev.snare > 0.45) emitBeat(ev)","requiemLive.snare")
 return t
})
// Keep the song running across up/down jumps (macOS stops auto-repeat of the held key),
// capture keyup so nothing can swallow release, and expose groovePlaying() plus beat fields.
await adapt("bloodGroove.ts",text=>{
 let t=mustReplace(text,"  bpm?: number\n}","  bpm?: number\n  step16?: number\n  snare?: number\n}","bloodGroove.type")
 t=mustReplace(t,"export const grooveRestFrame = (): GrooveFrame => REST","export const grooveRestFrame = (): GrooveFrame => REST\nexport const groovePlaying = (): boolean => (liveHandle !== null && !liveHandle.isFinishing()) || !!hold?.summoned","bloodGroove.playing")
 t=mustReplace(t,"          bpm: u.bpm,\n        })","          bpm: u.bpm,\n          step16: u.step16,\n          snare: u.snare,\n        })","bloodGroove.publish")
 t=mustReplace(t,"  if (h.repeats > 2 && now - h.seenAt > Math.max(600, h.gap * 4)) {\n    dropHold()\n    releaseLive()\n    return\n  }\n  if (liveHandle) return","  if (liveHandle) return\n  if (!h.summoned && h.repeats > 2 && now - h.seenAt > Math.max(600, h.gap * 4)) {\n    dropHold()\n    releaseLive()\n    return\n  }","bloodGroove.pumpHold")
 t=mustReplace(t,"function stopLive(): void {\n  liveToken++","function stopLive(): void {\n  dropHold()\n  liveToken++","bloodGroove.stopLive")
 t=mustReplace(t,"      onEnded: () => {\n        if (token !== liveToken) return\n        liveHandle = null\n        clearPage()\n      },","      onEnded: () => {\n        if (token !== liveToken) return\n        dropHold()\n        liveHandle = null\n        clearPage()\n      },","bloodGroove.onEnded")
 t=mustReplace(t,"  }, () => { liveChunk = null })","  }, () => { liveChunk = null; if (hold === h) h.summoned = false })","bloodGroove.chunkFail")
 t=mustReplace(t,'  window.addEventListener("keyup", onKeyUp)','  window.addEventListener("keyup", onKeyUp, true)\n  window.matchMedia?.("(prefers-reduced-motion: reduce)").addEventListener("change", () => { if (reducedMotion()) halt() })',"bloodGroove.keyup")
 return t
})
await cp(work+"/public/audio",out+"/audio",{recursive:true})
await rm(out+"/wasm",{recursive:true,force:true})
await cp(work+"/public/wasm",out+"/wasm",{recursive:true})
await rm(out+"/wasm/blood_motion.wasm.publish.lock",{force:true})
await Bun.write(landing+"results.json", JSON.stringify(await benchmarks(work)))
const derived = await Bun.file("derive/examples.blood").text()
const [_, soa, jsonExample, cli, http, extra] = derived.trim().split(/\n\n(?=@derive\()/)
if(!soa?.includes("std.SoA") || !jsonExample?.includes("std.Json") || !cli?.includes("cli.Command") ||
   !http?.includes("http.Api") || extra) throw Error("derive examples")
const tests = await Bun.file("derive/examples_tests.blood").text()
const samples = {soa, json:jsonExample, cli, http}
const checks = tests.trim().split(/\n\n(?=test ")/).slice(1)
if(checks.length!==Object.keys(samples).length)throw Error("missing derive test")
for (const [i,[id,text]] of Object.entries(samples).entries()) {
 await Bun.write(out+"/derive-"+id+".blood.txt", "namespace derived\n\n"+text+"\n\n"+checks[i]+"\n")
}
// The page shows the declaration. The .blood.txt files keep the function that uses it.
await Bun.write(landing+"derive.json", JSON.stringify(Object.fromEntries(Object.entries(samples).map(([id,text])=>[id,text.split("\n\n")[0]]))))
for(const file of ["Shrinking","Refinements","Concurrency","Incremental","examples","Orbit"])await cp(file+".blood",out+"/"+file.toLowerCase()+".blood.txt")
await cp("llms.txt",out+"/llms.txt")
await cp("wasm-sizes.json",out+"/wasm-sizes.json")
const demo=await Bun.file("examples.blood").text()
const section=(start:string,end:string)=>{
 const from=demo.indexOf(start),to=demo.indexOf(end,from+start.length)
 if(from<0||to<0)throw Error(start)
 return demo.slice(from,to).trim()
}
const save=section("fn save_note","test \"save a note\"")
const lockTest=(await Bun.file("airlock/check_tests.blood").text()).split("\n\n")[1]!.trim()
const model=await Bun.file("airlock/model.blood").text()
await Bun.write(out+"/airlock.blood.txt",model.slice(0,model.indexOf("fn phase("))+lockTest+"\n")
const rust=(await Bun.file("comparison.rs.txt").text()).split("\n\n")
const month=await Bun.file("Refinements.blood").text()
const inkSource=await Bun.file("airlock/ink.blood").text()
const inkFrom=inkSource.indexOf("fn move_fluid("),inkTo=inkSource.indexOf("\n}\n",inkFrom)
if(inkFrom<0||inkTo<0)throw Error("missing ink step")
const vault=await Bun.file("Shrinking.blood").text()
const examples={
 quarter:month.slice(month.indexOf("type Month"),month.indexOf("pub fn quarter_of")).trim(),
 vault:vault.slice(vault.indexOf("fn apply"),vault.indexOf("\ntest ")).trim(),
 vaultTest:vault.slice(vault.indexOf("\ntest ")).trim(),
 guard:month.slice(month.indexOf("pub fn quarter_of"),month.indexOf("fn check_month")).trim(),
 flow:inkSource.slice(inkFrom,inkTo+2),
 lockTest, rustScan:rust.slice(0,2).join("\n\n"),rustLoan:rust[2]!,loan:section("fn longer",'test "the result'),
 save,
 test:section('test "save a note"',"pub fn main"),
 prod:section("pub fn main",'test "a failed'),
 faults:section('test "a failed',"fn has_byte"),
 simd:section("fn has_byte",'test "SIMD')
}
await Bun.write(landing+"examples.json",JSON.stringify(examples))
// The original ink listens on window. Avoid forcing layout on every pointer
// move while dragging a graphic several screens away from the hero.
await adapt("InkFieldBg.tsx", text=>text
 .replaceAll("      const [x, y] = local(e)", "      if (!visible || document.hidden) return\n      const [x, y] = local(e)"))
// Layout belongs to the resize observer. A click or a scrub can reuse the
// positions without reading back the layout it just changed.
// Reading a font size makes the browser settle every style first. Numbers that
// appear together share one reading.
await adapt("bloodDom.tsx",text=>text
 .replace("parseFloat(getComputedStyle(host).fontSize) || 13","fontPx(host)")
 .replace("export class TickerView {",`const sizes = new Map<string, number>()
function fontPx(host: HTMLElement) {
  const key = host.className+"|"+host.parentElement?.className
  let px = sizes.get(key)
  if (!px) {
    px = parseFloat(getComputedStyle(host).fontSize) || 13
    sizes.set(key,px)
    setTimeout(()=>sizes.clear())
  }
  return px
}

export class TickerView {`))
await adapt("bloodUi.tsx",text=>text
 .replace("  // Where every tab sits", `  const positions = useRef(new WeakMap<HTMLElement,{tab:HTMLElement,l:number,r:number}>())
  // Where every tab sits`)
 .replace("const top = tabs[0]?.getBoundingClientRect().top ?? box.top", `const rects = tabs.map(t => t.getBoundingClientRect())
    const top = rects[0]?.top ?? box.top
    const scroll = row.scrollLeft`)
 .replace("for (const t of tabs) {\n      const b = t.getBoundingClientRect()", "for (const [i,t] of tabs.entries()) {\n      const b = rects[i]!")
 .replace("b.left - box.left + row.scrollLeft", "b.left - box.left + scroll")
 .replace('if (t.getAttribute("aria-selected") === "true") sel = { tab: t, l, r: l + b.width }',`const bounds = { tab: t, l, r: l + b.width }
      positions.current.set(t, bounds)
      if (t.getAttribute("aria-selected") === "true") sel = bounds`)
 .replace("const m = measure()\n    const s = st.current\n    if (!m?.sel) return", `const s = st.current
    const tab = ref.current?.parentElement?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')
    if (!tab || s.tab === tab) return
    const m = {sel:positions.current.get(tab)}
    if (!m.sel) return`))
// Only the shared tab strip is needed from the original explainer sections.
await adapt("FeatureSections.tsx",text=>{
 const strip=text.match(/export function Tabs[\s\S]*?\n\}/)?.[0]
 if(!strip)throw Error("tab strip missing")
 return 'import {BloodTabSpot, suggestTravel, useTabStrip} from "./bloodUi"\n'
   +strip.replace("aria-selected={value === id}", "tabIndex={value === id ? 0 : -1} aria-selected={value === id}")+"\n"
})
const universe=Buffer.from(await Bun.file("./wasm-bin/universe.wasm").arrayBuffer()).toString("base64")
const deriveRev=Bun.hash(await Bun.file(out+"/derived.wasm").arrayBuffer()).toString(36)
const inkRev=Bun.hash(await Bun.file(out+"/examples.wasm").arrayBuffer()).toString(36)
await adapt("BenchCharts.tsx",text=>text
 .replace('import { type ArrowKey, grooveBeat, grooveDetach, grooveKey, grooveMeters } from "./bloodGroove"','import { type ArrowKey, grooveBeat, grooveDetach, grooveKey, grooveMeters, groovePlaying } from "./bloodGroove"\nimport { sampleDance } from "./Dance"')
 // During the song the chart keeps its rows. Each bar bounces out from its measured length and escalates with Dance.ts.
 .replace("vizTargets[i]!.frac = 0.012 + 0.985 * meters[i]!","vizTargets[i]!.frac = Math.min(1, (targetRef.current[i]?.frac ?? 0) + (0.16 + 0.36 * sampleDance().gain) * meters[i]!)")
 .replace("gl.uniform1f(uBeat, grooveBeat())","const _d = sampleDance(); gl.uniform1f(uBeat, _d.active ? _d.kick * _d.gain : 0)")
 .replace("float ly = css.y - (float(idx) * rowH + barCy);\n  if (abs(ly) > halfH)", "float ly = css.y - (float(idx) * rowH + barCy + sin(time * 7.2 + float(idx) * 1.15) * beat * 2.4);\n  if (abs(ly) > halfH * (1.0 + beat * 0.28))")
 .replace("float r = halfH + 3.2;\n  if (abs(p.y) > r + 5.", "p.y -= sin(time * 7.2 + float(i) * 1.15) * beat * 2.6;\n  float r = halfH + 3.2 + beat * 2.2;\n  if (abs(p.y) > r + 5.")
 .replace("const list = meters ? vizTargets : targetRef.current","const list = meters ? vizTargets.slice(0, targetRef.current.length) : targetRef.current")
 // The hatch alone shows what the rival still has left to run.
 .replace("    if (abs(abs(ly) - (halfH - 0.4)) < 0.55 || css.x >= rightEdge - 0.8) winCol = FRAME;\n","")
 .replace("const vec3 FRAME = vec3(0.165);\n","")
 .replace("const vec3 HATCH = vec3(0.135)","const vec3 HATCH = vec3(0.19)")
 // Mount every slot up front, so a new row fades in instead of appearing.
 .replace("visible ? shown.rows[i]! : lastSlotsRef.current[i]\n","visible ? shown.rows[i]! : lastSlotsRef.current[i] ?? shown.rows[0]\n")
 // A moving bar keeps its ink. Lighting it up reads as a flash on every tab.
 .replace("float e = clamp(energies[idx], 0.0, 1.0);","float e = 0.0;")
 // The rack keeps all six song stems. Only reserve the tallest chart while browsing results.
 .replace("maxRows = HOME_MAX_ROWS,", "maxRows: dataRows = HOME_MAX_ROWS,")
 .replace("const stageH = maxRows * row.rowH", "const maxRows = Math.max(VIZ_ROWS, dataRows)")
 .replace("const shown = rack ?? active", "const shown = active\n  const stageH = dataRows * row.rowH")
 .replace("const BAR_HALF_H = 6", "const BAR_HALF_H = 8")
 .replace('const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches', 'let reduced = matchMedia("(prefers-reduced-motion: reduce)").matches')
 .replace("barCy: 46, barHalfH: 5", "barCy: 46, barHalfH: 6")
 .replace(/    let visible = true\n    const io = new IntersectionObserver\(e => \{ visible = e\[0\][\s\S]*?(?=    return \(\) => \{\n      disposed = true)/,`    let visible=false, raf=0, last=0, elapsed=0
    function tick(now:number){
      raf=0
      if(!visible||document.hidden||disposed)return
      const dt=last?Math.min(.05,(now-last)/1000):0
      elapsed+=dt
      last=now
      sync()
      draw(elapsed,dt)
      raf=requestAnimationFrame(tick)
    }
    function resume(){
      cancelAnimationFrame(raf)
      last=0
      if(visible&&!document.hidden&&!reduced) raf=requestAnimationFrame(tick)
    }
    const rmq=matchMedia("(prefers-reduced-motion: reduce)")
    const onRm=()=>{reduced=rmq.matches;setLive(!reduced);if(reduced){sync();draw(1.5,0)}resume()}
    rmq.addEventListener("change",onRm)
    const io=new IntersectionObserver(([e])=>{visible=!!e?.isIntersecting;resume()})
    io.observe(canvas)
    document.addEventListener("visibilitychange",resume)
`)
 .replace("cancelAnimationFrame(handoffRaf)\n      cancelAnimationFrame(raf)",'document.removeEventListener("visibilitychange",resume)\n      rmq.removeEventListener("change",onRm)\n      cancelAnimationFrame(handoffRaf)\n      cancelAnimationFrame(raf)')
 .replace(/      const vertical = e.key === "ArrowDown"[\s\S]*?(?=      const idx = tabSection\(sections\))/, '      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return\n      const sections=pageSections()\n')
 .replace('target.isContentEditable)) return','target.isContentEditable || (!groovePlaying() && target.closest?.(\'[role="radio"],[role="slider"],canvas[role="button"],svg [role="button"]\')))) return')
 .replace("const tabSection = (sections: HTMLElement[]): number => {",`const tabSection = (sections: HTMLElement[]): number => {
      const focus = document.activeElement
      const parent = focus?.getAttribute("role") === "tab" ? focus.closest<HTMLElement>(".bs-band,.bs-hero") : null
      if (parent && onScreen(parent) && sections.includes(parent)) return sections.indexOf(parent)
      const at = jumpedTo()
      if (at && hasTabs(at)) return sections.indexOf(at)`)
 // Up and down pick the section (Jump.ts), and left and right work it until the reader scrolls or clicks.
 .replace("    const markActive = (sections",`    let jumped: HTMLElement | null = null
    let jumpedAt = 0
    const onScreen = (el: HTMLElement) => {
      const r = el.getBoundingClientRect()
      return r.bottom > 40 && r.top < window.innerHeight - 40
    }
    const jumpedTo = () => jumped && (onScreen(jumped) || performance.now() - jumpedAt < 1500) ? jumped : null
    const onJump = (e: Event) => {
      jumped = (e as CustomEvent<HTMLElement>).detail
      jumpedAt = performance.now()
      clicked = null
      activeIdx = null
      markActive(pageSections(), null)
    }
    window.addEventListener("blood-section", onJump)
    const markActive = (sections`)
 .replace("      const idx = tabSection(sections)\n      if (idx < 0",`      const at = jumpedTo()
      if (at && !hasTabs(at)) {
        e.preventDefault()
        if (groovePlaying()) grooveKey(e.key as ArrowKey, e.repeat, stepTabs)
        else at.querySelector('[role="slider"],canvas[role="button"]')?.dispatchEvent(new KeyboardEvent("keydown", { key: e.key, bubbles: true, cancelable: true }))
        return
      }
      const idx = tabSection(sections)
      if (idx < 0`)
 .replace("      const idx = tabSection(sections)\n      if (!stepTabsIn","      const at = jumpedTo()\n      if (at && !hasTabs(at)) return false\n      if (!at && groovePlaying()) { const def = defaultSection(sections); if (def >= 0 && !hasTabs(sections[def]!)) return false }\n      const idx = tabSection(sections)\n      if (idx < 0 || !stepTabsIn")
 .replace("if (r.bottom < 0 || r.top > window.innerHeight) {","if (!jumpedTo() && !groovePlaying() && (r.bottom < 0 || r.top > window.innerHeight)) {")
 .replace("    const onUserScroll = () => {\n","    const onUserScroll = () => {\n      jumped = null\n")
 .replace("    const onPointerDown = (e: PointerEvent) => {\n","    const onPointerDown = (e: PointerEvent) => {\n      jumped = null\n")
 .replace('window.removeEventListener("keydown", onKey)','window.removeEventListener("blood-section", onJump)\n      window.removeEventListener("keydown", onKey)')
 .replace("aria-selected={tab === id}", "tabIndex={tab === id ? 0 : -1} aria-selected={tab === id}")
 .replace("document.activeElement.blur()", 'const list=document.activeElement.closest(\'[role="tablist"]\');requestAnimationFrame(()=>list?.querySelector<HTMLElement>(\'[role="tab"][aria-selected="true"]\')?.focus({preventScroll:true}))'))
const { stars: count, updatedAt } = await stars
const starSeed = { BUILD_STARS: JSON.stringify({ stars: count, updatedAt }) }
const define={...starSeed,"import.meta.env.UNIVERSE":JSON.stringify(universe),"import.meta.env.DERIVE_REV":JSON.stringify(deriveRev),"import.meta.env.INK_REV":JSON.stringify(inkRev),"import.meta.env.DEV":"false","process.env.NODE_ENV":'"production"'}
const external=["/footer-signature.svg","/fonts/*","/wasm/*","/audio/*"]
const relative=(text:string)=>text.replace(/(["'`( ])\/(footer-signature\.svg|(?:audio|wasm|fonts|stickers)\/)/g,"$1./$2")
const result=await Bun.build({entrypoints:[landing+"entry.tsx"],naming:"Home.[ext]",target:"browser",minify:true,define,external,plugins:[{
 // MUTE=1 builds a staging copy that starts muted. Otherwise the page keeps the reader's saved choice.
 name:"silent staging",setup(build){
  if(Bun.env.MUTE!=="1")return
  build.onLoad({filter:/bloodSfx\.ts$/},async args=>{
   let contents=await Bun.file(args.path).text()
   contents=mustReplace(contents,"let muted = false","let muted = true","bloodSfx.muteDefault")
   contents=mustReplace(contents,'muted = window.localStorage.getItem(MUTE_KEY) === "1"',"muted = true","bloodSfx.muteStorage")
   return {contents,loader:"ts"}
  })
 }
}]})
if(!result.success)throw new Error(result.logs.join("\n"))
for(const item of result.outputs){
 const name=item.path.split("/").pop()??""
 if(!["Home.js","Home.css"].includes(name))throw Error(name)
 await Bun.write(out+"/"+name,relative(await item.text()))
}
// People and agents that never run the script still get the whole page.
const server=await Bun.build({entrypoints:[landing+"prerender.tsx"],outdir:work+"/server",target:"bun",define,external})
if(!server.success)throw new Error(server.logs.join("\n"))
const media={matches:false,addEventListener(){},removeEventListener(){}}
Object.assign(globalThis,{matchMedia:()=>media,location:new URL("https://blood-lang.org/")})
const {html:prerender}=await import(resolve(work+"/server/prerender.js")+"?v="+Date.now())
const body=relative(prerender())
await cp(work+"/public/fonts",out+"/fonts",{recursive:true})
for(const part of ["kana","b","l","o1","o2","d"])await cp(`${work}/public/stickers/hemo/${part}.webp`,`${out}/stickers/hemo/${part}.webp`)
const watch=Bun.env.WATCH==="1"
const html=await Bun.file("index.html").text()
const reload=watch?await Bun.file("reload.js").text():""
const hash=(s:string)=>Bun.hash(s).toString(36)
const code=hash(html+reload+await Bun.file(out+"/Home.js").text()+Bun.hash(await Bun.file(out+"/examples.wasm").arrayBuffer()))
const css=hash(await Bun.file(out+"/Home.css").text())
const version=code+":"+css
let page=html.replace("./Home.css","./Home.css?v="+css).replace("./Home.js","./Home.js?v="+code)
 .replace('<div id="root"></div>',()=>`<div id="root">${body}</div>`)
if(!page.includes(body))throw Error("the page has no place for its content")
if(watch){
 await Bun.write(out+"/reload.js",reload)
 await Bun.write(out+"/build.txt",version)
 page=page.replace("</head>",`<meta name="preview-build" content="${version}"></head>`).replace("</body>",`<script type="module" src="./reload.js?v=${code}"></script></body>`)
}else{
 await rm(out+"/reload.js",{force:true})
 await rm(out+"/build.txt",{force:true})
}
await Bun.write(out+"/index.html",page)
const changelogCss = await Bun.file("./changelog.css").text()
const changelogJs = await Bun.file("./changelog.js").text()
await Bun.write(out+"/changelog.css", changelogCss)
await Bun.write(out+"/changelog.js", changelogJs)
const releases = await loadReleases(resolve("../releases"))
await Bun.write(out+"/changelog.html", renderChangelogPage(releases, {
  cssHref: "./changelog.css?v=" + hash(changelogCss),
  jsHref: "./changelog.js?v=" + hash(changelogJs),
}))
for (const file of ["apple-touch-icon.png", "favicon-32.png", "icon-512.png"]) {
  if (await Bun.file("./public/" + file).exists()) await cp("./public/" + file, out + "/" + file)
}
const worker = await Bun.build({
  entrypoints: ["./worker.ts"],
  outdir: workerOut,
  naming: "index.js",
  target: "browser",
  format: "esm",
  define: starSeed,
  minify: true,
})
if (!worker.success) throw new Error(worker.logs.join("\n"))
