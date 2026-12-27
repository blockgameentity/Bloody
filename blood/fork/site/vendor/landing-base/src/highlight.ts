/** Blood text, highlighted with the site's `tk-*` classes (the same palette as the package's Rust and TS). */
import { BGREP_LAUNCH } from "./landing/launchMode"

type Role = "k" | "s" | "n" | "t" | "f" | "a" | "c" | "p"

const KEYWORDS = "namespace pub priv fn struct enum const type where test prop let loop while if else match continue break return requires ensures view mut move self Self true false for in is as linear trait impl service layer extern needs fails fail try catch provide assert quote defer errdefer scope fork all race race_ok with_timeout bundle default shareable from"
const SCALARS = "u8 u16 u32 u64 i8 i16 i32 i64 f16 f32 f64 bool str"

const RULES: [RegExp, Role | null][] = [
  [/\/\/[^\n]*/y, "c"],
  [/"(?:\\.|[^"\\\n])*"?/y, "s"],
  [/@[a-z_]+/y, "a"],
  [/#[0-9a-f]{6,64}\b/y, "n"],
  [/-?\b(?:0[xX][0-9a-fA-F](?:[0-9a-fA-F_]*[0-9a-fA-F])?(?:[ui](?:8|16|32|64))?|0[oO][0-7](?:[0-7_]*[0-7])?(?:[ui](?:8|16|32|64))?|0[bB][01](?:[01_]*[01])?(?:[ui](?:8|16|32|64))?|\d(?:[\d_]*\d)?(?:\.\d(?:[\d_]*\d)?)?(?:[eE][+-]?\d(?:[\d_]*\d)?)?_?(?:f32|f64)|\d(?:[\d_]*\d)?(?:\.\d(?:[\d_]*\d)?(?:[eE][+-]?\d(?:[\d_]*\d)?)?|[eE][+-]?\d(?:[\d_]*\d)?|[ui](?:8|16|32|64))?)\b/y, "n"],
  [/\br#[A-Za-z_]\w*/y, null], // a raw identifier such as r#test is a name, never a keyword
  [new RegExp(`\\b(?:${KEYWORDS.split(" ").join("|")})\\b`, "y"), "k"],
  [new RegExp(`\\b(?:${SCALARS.split(" ").join("|")})\\b`, "y"), "t"],
  [/(?<!\.|\bfn\s+)\b(?:buf|simd)(?=<\s*[A-Za-z_[(])|(?<!\.)\bdyn\b(?=\s+[A-Za-z_])/y, "t"],
  [/[A-Z]\w*/y, "t"],
  [/[a-z_]\w*(?=\s*\()/y, "f"],
  [/[A-Za-z_]\w*/y, null],
  [/->|=>|::|[{}()[\];,<>=:|&.+*/%-]/y, "p"],
]

const escape = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")

type Run = { role: Role | null; text: string }

/** Text as runs of one role each under a rule table; a run's trailing whitespace belongs to no role. */
function scan(code: string, rules: [RegExp, Role | null][]): Run[] {
  const runs: Run[] = []
  const push = (role: Role | null, text: string) => {
    const last = runs.at(-1)
    if (last && (last.role === role || (last.role && /^\s+$/.test(text)))) last.text += text
    else runs.push({ role, text })
  }
  let i = 0
  outer: while (i < code.length) {
    for (const [re, role] of rules) {
      re.lastIndex = i
      const m = re.exec(code)
      if (m && m[0].length > 0) {
        push(role, m[0])
        i += m[0].length
        continue outer
      }
    }
    push(null, code[i]!)
    i++
  }
  return runs
}

/** Blood text as runs of one role each; a run's trailing whitespace belongs to no role. */
export function bloodRuns(code: string): Run[] {
  return scan(code, RULES)
}

/* The other languages the tool pages quote beside Blood, in the same six inks. */
export type CodeLang = "blood" | "rust" | "c" | "ts" | "sh"

const words = (list: string) => new RegExp(`\\b(?:${list.split(" ").join("|")})\\b`, "y")
const C_LIKE: [RegExp, Role | null][] = [
  [/\/\/[^\n]*|\/\*[^\n]*?\*\/|\/\*[^\n]*/y, "c"],
  [/"(?:\\.|[^"\\\n])*"?|`(?:\\.|[^`\\\n])*`?/y, "s"],
  [/-?\b\d[\d_]*(?:\.\d+)?(?:[uif](?:8|16|32|64|size))?[uUlL]*\b|\b0x[\da-fA-F_]+\b/y, "n"],
]
const C_TAIL: [RegExp, Role | null][] = [
  [/[A-Z]\w*|\b\w+_t\b/y, "t"],
  [/[a-z_]\w*!?(?=\s*\()/y, "f"],
  [/[A-Za-z_]\w*/y, null],
  [/->|=>|::|[{}()[\];,<>=:|&.+*/%!?-]/y, "p"],
]
const LANG_RULES: Record<Exclude<CodeLang, "blood" | "sh">, [RegExp, Role | null][]> = {
  rust: [
    ...C_LIKE,
    [/#!?\[[^\]\n]*\]/y, "a"],
    [words("as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while"), "k"],
    [words("u8 u16 u32 u64 usize i8 i16 i32 i64 isize f32 f64 bool str char"), "t"],
    ...C_TAIL,
  ],
  c: [
    ...C_LIKE,
    [/#\s*[a-z]+/y, "a"],
    [words("break case const continue default do else enum extern for goto if inline return sizeof static struct switch typedef union volatile while"), "k"],
    [words("void char short int long float double signed unsigned"), "t"],
    ...C_TAIL,
  ],
  ts: [
    ...C_LIKE,
    [/'(?:\\.|[^'\\\n])*'?/y, "s"],
    [words("as async await break case catch class const continue default delete do else export extends false finally for from function if import in instanceof interface let new null of return switch this throw true try type typeof undefined var void while"), "k"],
    ...C_TAIL,
  ],
}

/* The tools the docs run, and the everyday commands beside them: a command's own name is crisp
 * white, a Blood tool's is the drop's crimson. */
const BLOOD_TOOLS = BGREP_LAUNCH
  ? new Set(["bgrep", "blood"])
  : new Set([
      "bgrep", "bfd", "bcsv", "bdu", "btoml", "btoml-adapter", "bdiff",
      "blood", "1brc", "blood_1brc", "bawk", "bwc", "bjq",
      "blood-sd", "bfzf", "bbench",
    ])
const CLI_TOOLS = BGREP_LAUNCH
  ? new Set([
      "rg", "fd", "ugrep", "hyperfine", "shasum", "sha256sum", "wc", "cmp", "diff", "patch",
      "du", "cut", "tee", "sudo", "sync", "time", "curl", "brew", "git", "gh", "cd",
      "python3", "clang", "rustc", "cargo", "bun", "node", "jq", "awk", "sed", "xargs",
      "cat", "head", "tail", "sort", "uniq", "find", "grep", "sh", "bash", "zsh", "env",
      "printf", "echo", "ls", "rm", "mkdir", "cp", "mv", "tar", "gzip",
    ])
  : new Set([
      "rg", "fd", "ugrep", "hyperfine", "shasum", "sha256sum", "wc", "cmp", "diff", "patch",
      "du", "cut", "tee", "sudo", "sync", "time", "curl", "brew", "git", "gh", "cd",
      "python3", "clang", "rustc", "cargo", "bun", "node", "jq", "awk", "sed", "xargs",
      "cat", "head", "tail", "sort", "uniq", "find", "grep", "sh", "bash", "zsh", "env",
      "printf", "echo", "ls", "rm", "mkdir", "cp", "mv", "tar", "gzip", "toml-test",
      "c_1brc", "rust_1brc",
    ])
/** Words a command itself can follow (`time -p rg …`, `env A=1 bfd …`, `… | xargs -0 bgrep …`, `sudo tee …`). */
const TAKES_COMMAND = new Set(["time", "env", "xargs", "sudo"])

const SHELL_WORD = /^[^\s|&;<>$'"#\\]+/
const SHELL_ENV_PREFIX = /^([A-Za-z_]\w*)(=)/
const SHELL_LONG_FLAG = /^--[\w-]+/
const SHELL_SHORT_FLAG = /^-[A-Za-z0-9][\w-]*/
const SHELL_OP = /^(?:&&|\|\||>>|>|<|\||;)/

interface ShellState {
  quote: "'" | '"' | null
  command: boolean
  wrapper: boolean
  continued: boolean
}

/**
 * Scan one line of a shell script (carrying open multi-line quotes and `\` line continuations
 * across lines when scanning a whole block): comments stepped back and italic, quoted text and
 * standalone numbers in warm cream, flags in stone, pipes/redirections/connectors/prompt quiet,
 * and commands in crisp white — or crimson when a Blood tool.
 */
function scanShellLine(line: string, st: ShellState): Run[] {
  const runs: Run[] = []
  const put = (role: Role | null, text: string) => {
    if (!text) return
    const last = runs.at(-1)
    if (last && last.role === role) last.text += text
    else runs.push({ role, text })
  }

  if (!st.quote && !st.continued) {
    st.command = true
    st.wrapper = false
  }
  st.continued = false

  if (!st.quote && /^\s*#/.test(line)) return [{ role: "c", text: line }]

  let i = 0
  while (i < line.length) {
    if (st.quote === "'") {
      const close = line.indexOf("'", i)
      if (close < 0) {
        put("s", line.slice(i))
        return runs
      }
      put("s", line.slice(i, close + 1))
      i = close + 1
      st.quote = null
      st.command = false
      st.wrapper = false
      continue
    }
    if (st.quote === '"') {
      let j = i
      let closed = false
      while (j < line.length) {
        if (line[j] === "\\" && j + 1 < line.length) { j += 2; continue }
        if (line[j] === '"') { j++; closed = true; break }
        j++
      }
      put("s", line.slice(i, j))
      i = j
      if (closed) {
        st.quote = null
        st.command = false
        st.wrapper = false
      }
      continue
    }

    const ch = line[i]!
    const rest = line.slice(i)
    if (/\s/.test(ch)) { put(null, ch); i++; continue }
    if (ch === "#") { put("c", rest); break }
    if (ch === "\\" && i === line.length - 1) {
      put("p", "\\")
      st.continued = true
      break
    }
    if (ch === "'" || ch === '"') {
      st.quote = ch
      put("s", ch)
      i++
      continue
    }
    const op = SHELL_OP.exec(rest)
    if (op) {
      put("p", op[0])
      i += op[0].length
      st.command = op[0] !== ">>" && op[0] !== ">" && op[0] !== "<"
      st.wrapper = false
      continue
    }
    if (ch === "$") {
      put("p", ch)
      i++
      // `$ ` is the prompt and the command follows it; `$HOME` is a variable expansion.
      const isPrompt = i === line.length || /^\s/.test(line.slice(i))
      if (isPrompt) { st.command = true; st.wrapper = false }
      else { st.command = false; st.wrapper = false }
      continue
    }
    if (st.command) {
      const envAssign = SHELL_ENV_PREFIX.exec(rest)
      if (envAssign) {
        put(null, envAssign[1]!)
        put("p", envAssign[2]!)
        i += envAssign[0].length
        // Consume optional immediate value of `VAR=val` while keeping `st.command = true` for the command after it
        if (i < line.length && !/\s/.test(line[i]!)) {
          if (line[i] === "'" || line[i] === '"') {
            const q = line[i]!
            let j = i + 1
            while (j < line.length) {
              if (q === '"' && line[j] === "\\" && j + 1 < line.length) { j += 2; continue }
              if (line[j] === q) { j++; break }
              j++
            }
            put("s", line.slice(i, j))
            i = j
          } else {
            const val = SHELL_WORD.exec(line.slice(i))
            if (val) {
              put(/^\d+$/.test(val[0]) ? "n" : null, val[0])
              i += val[0].length
            }
          }
        }
        continue
      }
    }
    const flag = SHELL_LONG_FLAG.exec(rest) ?? SHELL_SHORT_FLAG.exec(rest)
    if (flag) {
      put("t", flag[0])
      i += flag[0].length
      if (!st.wrapper) st.command = false
      continue
    }
    const word = SHELL_WORD.exec(rest)
    if (word) {
      const text = word[0]
      if (st.command) {
        if (st.wrapper && /^\d+$/.test(text)) {
          put("n", text)
        } else {
          const base = text.slice(text.lastIndexOf("/") + 1)
          put(BLOOD_TOOLS.has(base) ? "k" : CLI_TOOLS.has(base) ? "f" : null, text)
          const takes = TAKES_COMMAND.has(base)
          st.command = takes
          st.wrapper = takes
        }
      } else {
        put(/^\d+$/.test(text) ? "n" : null, text)
      }
      i += text.length
      continue
    }
    put(null, ch)
    i++
  }
  return runs
}

function shellRuns(line: string): Run[] {
  return scanShellLine(line, { quote: null, command: true, wrapper: false, continued: false })
}

/** A character of code and the class of the token it belongs to. */
export interface InkCell { ch: string; cls: string }

/** One line of code as character cells, each with its token's class. An empty line is one blank cell. */
export function inkCells(line: string, lang: CodeLang = "blood"): InkCell[] {
  const runs: Run[] = lang === "blood" ? bloodRuns(line)
    : lang === "sh" ? shellRuns(line)
    : /^\s*\*(?:\s|\/|$)/.test(line) ? [{ role: "c", text: line }] // a block comment's next line
    : scan(line, LANG_RULES[lang])
  const cells: InkCell[] = []
  for (const run of runs) {
    const body = run.text.trimEnd().length
    for (let i = 0; i < run.text.length; i++) cells.push({ ch: run.text[i]!, cls: run.role && i < body ? `tk-${run.role}` : "" })
  }
  if (cells.length === 0) cells.push({ ch: " ", cls: "" })
  return cells
}

/** Cells as HTML: one span for each run of a class. */
export function cellsHtml(cells: readonly InkCell[]): string {
  let html = ""
  for (let i = 0; i < cells.length;) {
    let j = i
    while (j < cells.length && cells[j]!.cls === cells[i]!.cls) j++
    const text = escape(cells.slice(i, j).map(c => c.ch).join(""))
    html += cells[i]!.cls ? `<span class="${cells[i]!.cls}">${text}</span>` : text
    i = j
  }
  return html
}
export function highlightBlood(code: string): string {
  return bloodRuns(code).map(({ role, text }) => {
    if (!role) return escape(text)
    const body = text.trimEnd()
    return `<span class="tk-${role}">${escape(body)}</span>${escape(text.slice(body.length))}`
  }).join("")
}

/** A block whose first line is a command: `$ ...`, a comment, or one of the tools the docs run. */
const SHELL = /^\s*(?:\$ |# |(?:blood|bgrep|brew|curl|rg|git|sh)(?: |$))/

/** A shell block in the sheet's inks: comments, pipes and the prompt stepped back, quoted text in the literal tone, the command white or crimson, its flags stone. */
export function highlightShell(code: string): string {
  const st: ShellState = { quote: null, command: true, wrapper: false, continued: false }
  return code.split("\n").map(line =>
    scanShellLine(line, st).map(({ role, text }) => {
      if (!role) return escape(text)
      const body = text.trimEnd()
      return body ? `<span class="tk-${role}">${escape(body)}</span>${escape(text.slice(body.length))}` : escape(text)
    }).join(""),
  ).join("\n")
}

const decode = (s: string) => s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&amp;/g, "&")

/** A block drawn with box-drawing characters is a diagram, not code. */
const DIAGRAM = /[│▼▲─┌┐└┘├┤]/

/** Highlight the page's unhighlighted code blocks. The package highlights the languages it knows and leaves the
 *  rest as plain escaped text, so a block with no spans is a diagram, a shell command, or Blood text. */
export function highlightBloodBlocks(html: string): string {
  return html.replace(/<pre><code>([^<]*)<\/code><\/pre>/g, (whole, body: string) => {
    if (DIAGRAM.test(body)) return whole
    const code = decode(body)
    return `<pre><code>${SHELL.test(code) ? highlightShell(code) : highlightBlood(code)}</code></pre>`
  })
}