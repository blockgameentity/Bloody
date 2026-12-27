import {useEffect, useRef, useState} from "react"
import {BloodNumber} from "./bloodUi"
import {mountStar} from "./Star"
import {seed, validCount} from "./stars"

function followStars(show: (n: number, gained: boolean) => void) {
  let current = seed, timer = 0, request: AbortController | undefined
  async function refresh(recheck = false) {
    if (document.hidden || request) return
    clearTimeout(timer)
    const controller = request = new AbortController()
    let again = false
    try {
      const res = await fetch("/api/stars", {
        cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(6000)]),
      })
      if (!res.ok) return
      const {stars, updatedAt, stale} = await res.json()
      if (controller.signal.aborted || !validCount(stars)) return
      // Give the edge one chance to finish a background refresh. Never roll back to an old reading.
      again = stale && !recheck
      if (Date.parse(updatedAt) > Date.parse(current.updatedAt) && !(stale && stars < current.stars)) {
        show(stars, stars > current.stars)
        current = {stars, updatedAt}
      }
    } catch { /* Keep the last confirmed number. */ }
    finally {
      if (!controller.signal.aborted) {
        request = undefined
        timer = window.setTimeout(() => refresh(again), again ? 3500 : 30000)
      }
    }
  }
  function stop() {
    clearTimeout(timer)
    request?.abort()
    request = undefined
  }
  const visibility = () => document.hidden ? stop() : void refresh()
  window.addEventListener("focus", visibility)
  document.addEventListener("visibilitychange", visibility)
  visibility()
  return () => {
    stop()
    window.removeEventListener("focus", visibility)
    document.removeEventListener("visibilitychange", visibility)
  }
}

export function StarLink({repo}: {repo: string}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [stars, setStars] = useState(seed.stars)
  useEffect(() => {
    const gem = mountStar(canvas.current!)
    const stop = followStars((n, gained) => {
      setStars(n)
      if (gained) gem?.glint()
    })
    return () => { stop(); gem?.dispose() }
  }, [])
  return <a href={repo} className="star-link" target="_blank" rel="noopener"
    aria-label={`Star on GitHub, ${stars.toLocaleString("en-US")} stars`}>
    <span className="star-gem" aria-hidden="true">
      <canvas ref={canvas}/>
      <svg viewBox="0 0 100 100">
        <defs>
          <linearGradient id="star-ruby" x2=".4" y2="1">
            <stop stopColor="#ff7c83"/><stop offset=".46" stopColor="#ff1739"/><stop offset="1" stopColor="#80031f"/>
          </linearGradient>
        </defs>
        <g transform="rotate(7 50 50)" strokeLinejoin="round">
          <path fill="url(#star-ruby)" stroke="#ed2344" strokeWidth="3"
            d="M50 19 59 39 81 41 64 56 69 78 50 67 31 78 36 56 19 41 41 39Z"/>
          <path fill="#860322" d="M50 19 59 39 50 51 81 41 64 56 50 51 69 78 50 67 50 51 31 78 36 56 50 51 19 41 41 39 50 51Z"/>
          <path fill="none" stroke="#ffddd4" strokeWidth="2.3" strokeLinecap="round" d="M47 27 41 40 26 42"/>
        </g>
      </svg>
    </span>
    Star on GitHub
    <span className="star-count"><BloodNumber n={stars}/></span>
  </a>
}
