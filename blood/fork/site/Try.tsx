import type {ReactNode} from "react"

/** Names the example above a demo, then says what to do with it. */
export function Try({children, act}: {children?: ReactNode; act: ReactNode}) {
  return <p className="try">{children}{children && " "}<span className="try-act">{act}</span></p>
}
