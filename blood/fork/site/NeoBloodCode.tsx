import {Children, memo, useRef, type ClipboardEvent, type ReactNode} from "react"
import {cellsHtml, inkCells} from "../highlight"
import {useLayer, useTravel} from "./Travel"
import "./Source.css"

export type NeoTone = "ok" | "warn" | "fact"
export interface NeoLineSpec {
  id: string
  code: string
  mark?: string
  choices?: readonly string[]
  note?: string
  tone?: NeoTone
}

// Each word rolls on its own spring. A quick return catches the original
// word where it is; passing over a third choice never brings it into view.
export function Word({offset, children}: {offset:number, children:ReactNode}) {
  const ref = useLayer<HTMLSpanElement>(offset, "roll")
  return <span className="source-word" ref={ref} aria-hidden={!!offset} inert={!!offset}>{children}</span>
}

export function Roll({index, children}: {index:number, children:ReactNode}) {
  return <span className="source-wordset">{Children.map(children, (node,i)=>
    <Word offset={i-index}>{node}</Word>
  )}</span>
}

// Only the ink and the closing punctuation change size or position. The
// glyphs are typeset at their natural size, even halfway through a reversal.
export function Stamp({size, children, tail}: {size:number, children:ReactNode, tail?:string}) {
  const bg = useRef<HTMLSpanElement>(null)
  const end = useRef<HTMLSpanElement>(null)
  const words = useRef<HTMLSpanElement>(null)
  useTravel(size, width => {
    bg.current!.style.transform = `scaleX(${(width+.52)/10})`
    words.current!.style.setProperty("--word-end", `${width+.18}ch`)
    end.current!.style.transform = `translate3d(${width}ch,0,0)`
  }, false, .37)
  return <span className="source-stamp" style={{paddingRight:`${tail?.length ?? 0}ch`}}>
    <span className="source-ink" ref={bg}/>
    <span className="source-words" ref={words}>{children}</span>
    <span className="source-end tk-p" ref={end}>{tail}</span>
  </span>
}

// Keep annotations, alternate examples and departing words out of the
// clipboard. Preserve partial selections, indentation and empty lines.
function copyCode(e: ClipboardEvent) {
  const s = window.getSelection()
  if (!s || !s.rangeCount || s.isCollapsed) return
  const selected = s.getRangeAt(0)
  if (!e.currentTarget.contains(selected.commonAncestorContainer)) return
  const lines = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(".source-text"))
    .filter(line => !line.closest("[inert]") && selected.intersectsNode(line))
  const value = lines.map(line => {
    const r = document.createRange()
    r.selectNodeContents(line)
    if (line.contains(selected.startContainer)) r.setStart(selected.startContainer, selected.startOffset)
    if (line.contains(selected.endContainer)) r.setEnd(selected.endContainer, selected.endOffset)
    const copy = r.cloneContents()
    copy.querySelectorAll("[aria-hidden=true],[inert]").forEach(n => n.remove())
    return copy.textContent ?? ""
  }).join("\n")
  if (value) {
    e.clipboardData.setData("text/plain", value)
    e.preventDefault()
  }
}

export function Source({children}: {children:ReactNode}) {
  return <div className="home-source" onCopy={copyCode}>{children}</div>
}

export const Syntax = memo(function Syntax({code, mark, choices}: Pick<NeoLineSpec,"code"|"mark"|"choices">) {
  const cells = inkCells(code)
  const part = (from:number, end?:number) =>
    <span dangerouslySetInnerHTML={{__html:cellsHtml(cells.slice(from,end))}}/>
  if (!code) return null
  const start = mark ? code.indexOf(mark) : -1
  if (start < 0 || !mark) return part(0)
  if (choices) {
    const index = choices.indexOf(mark)
    if (index >= 0) return <>{part(0,start)}<Stamp size={mark.length} tail={code.slice(start+mark.length)}>
      {choices.map((word,i)=><Word key={word} offset={i-index}>{word}</Word>)}
    </Stamp></>
  }
  return <>{part(0,start)}<mark>{mark}</mark>{part(start+mark.length)}</>
})

type Annotation = Pick<NeoLineSpec, "note" | "tone">

export function CodeRow({children, note, tone}: Annotation & {children:ReactNode}) {
  return <span className="source-row">
    <code className="source-text">{children}</code>
    {note && <i className="source-note" data-tone={tone}>{note}</i>}
  </span>
}

const Line = memo(function Line({code, mark, choices, note, tone}: NeoLineSpec) {
  return <CodeRow note={note} tone={tone}><Syntax code={code} mark={mark} choices={choices}/></CodeRow>
})

export function Lines({lines, rows = 0}: {lines:readonly NeoLineSpec[], rows?:number}) {
  return <div className="source-lines" style={{minHeight:`${rows}lh`}}>
    {lines.map(line=><Line key={line.id} {...line}/>)}
  </div>
}

export function NeoBloodCode(props:{lines:readonly NeoLineSpec[], rows?:number}) {
  return <Source><Lines {...props}/></Source>
}