import {flushSync} from "react-dom"
import {createRoot} from "react-dom/client"
import {Home} from "./Home"

// Replaces the prerendered copy in one step, so nothing has to match it. Sections can
// differ in height on a phone, so keep the one being read where it is.
const root = document.getElementById("root")!
const reading = [...root.querySelectorAll("section[id]")].find(s => s.getBoundingClientRect().bottom > 0)
const top = reading?.getBoundingClientRect().top ?? 0
flushSync(() => createRoot(root).render(<Home/>))
const moved = reading && document.getElementById(reading.id)
if (moved && scrollY) scrollBy({top: moved.getBoundingClientRect().top - top, behavior: "instant"})
