import { isSfxMuted, playSfx, sfxAudible, sfxContext, subscribeSfx } from "./bloodSfx"
import {
  HEMO_CMD_ALPHA,
  HEMO_CMD_ARC,
  HEMO_CMD_BEGIN,
  HEMO_CMD_BEZIER,
  HEMO_CMD_CLIP,
  HEMO_CMD_CLOSE,
  HEMO_CMD_ELLIPSE,
  HEMO_CMD_FILL_LINEAR_GRAD,
  HEMO_CMD_FILL_RADIAL_GRAD,
  HEMO_CMD_FILL_RECT_LINEAR_GRAD,
  HEMO_CMD_FILL_RGBA,
  HEMO_CMD_LINE,
  HEMO_CMD_MOVE,
  HEMO_CMD_QUAD,
  HEMO_CMD_RESTORE,
  HEMO_CMD_ROTATE,
  HEMO_CMD_SAVE,
  HEMO_CMD_SCALE,
  HEMO_CMD_SET_STROKE_RGBA,
  HEMO_CMD_STROKE,
  HEMO_CMD_STROKE_RGBA,
  HEMO_CMD_TRANSFORM,
  HEMO_CMD_TRANSLATE,
  type HemoRigWasm,
  loadHemoRigWasm,
  peekHemoRigWasm,
} from "./hemoRigWasm"

type Persona = "sweet" | "cursed"
type Mood = "hush" | "love" | "glitch-amber" | "golden" | "whisper" | "awakened"
type VoiceStyle = "chirp" | "whisper"
type Secret = "moon" | "name" | "word" | "choice" | "god"

/** The mode owns progress; swapping the SPA lockup only replaces the storyteller. */
export interface HemoProgress {
  taps: number
  found: Set<Secret>
  crowned: boolean
}

interface Slip {
  readonly tag: string
  readonly text: string
  readonly punch?: string
  readonly mood?: Mood
}

interface Beat {
  readonly clip?: string
  readonly say: string
  readonly tag?: string
  readonly mood?: Mood
  readonly cursed?: boolean
  readonly slip?: Slip
  readonly choice?: Choice
}

const CLIP = (n: number) => `/audio/hemo/tap-0${n}.mp3`
const SWEET_TAG = "HEMO-CHAN ♡"
const LOVE_TAG = "HEMO-CHAN ♥"
const GOLD_TAG = "HEMO-CHAN ★"
const FREEZE_MS = 220
const WRONG_ANSWER_CLIP = CLIP(1)

const ANSWERS = {
  promise: ["yes ♡", "no", "yay!! our lifetimes are bound now~ ♡ forever~"],
  path: ["yes ♡", "no", "first in your PATH, first in your heart~ ♡"],
  race: ["BLOOD ♡", "rust", "yay!! I finished before you clicked!! ♡"],
  gc: ["yes!!", "I like pauses", "bye bye, garbage collector! I’ll see myself out~"],
  stars: ["★★★★★", "★", "five stars?! on a scale of one?! ♡"],
  root: ["sudo yes", "deny", "♡ mounted /dev/heart read-write ♡"],
} as const
type Choice = keyof typeof ANSWERS

// One-way escalation. Other interactions don't consume a tap.
const ARC: readonly Beat[] = [
  { clip: CLIP(2), say: "hehe! hi, I'm Hemo-chan!" },
  {
    clip: CLIP(1), say: "I'm so glad you're visiting... it's so lonely wh",
    slip: { tag: "...", mood: "whisper", text: "you came back. in this build, too." },
  },
  { clip: CLIP(3), say: "zero unsafe... I promise~" },

  { tag: LOVE_TAG, say: "promise not to close this tab?", choice: "promise" },
  {
    clip: CLIP(4), tag: LOVE_TAG, say: "hehe! zero unsafe, I promise~ and nothing ever esc",
    slip: { tag: "BORROW_CHECKER", text: "error[E0666]: lifetime 'forever cannot be dropped", punch: "...teehee~ just kidding!! ♡" },
  },
  { clip: CLIP(5), tag: LOVE_TAG, say: "keep me in your PATH forever?", choice: "path" },
  { tag: LOVE_TAG, say: "which one is faster?", choice: "race" },

  {
    tag: "COMP_WARN", mood: "glitch-amber", cursed: true,
    say: "WARN: heap ownership transferred to hemo_chan",
    slip: { tag: "...", mood: "whisper", text: "the heap was the easy part." },
  },
  { tag: "KERNEL_PANIC", cursed: true, say: "delete the garbage collector?", choice: "gc" },
  { tag: "...", mood: "whisper", cursed: true, say: "rate my memory safety:", choice: "stars" },
  { tag: "HEMO.ERR [E0666]", cursed: true, say: "grant root access to your heart?", choice: "root" },
]

const LORE: readonly Beat[] = [
  { clip: CLIP(6), say: "congratulations. you unlocked level 0." },
  { say: "I wrote the first compiler. then it wrote me." },
  { say: "your save file is a single bit. it used to be zero." },
  { say: "the moon is a breakpoint. don't hit it three times." },
  { clip: CLIP(7), say: "hehehe~ blood is neat-o!", slip: { tag: "...", mood: "whisper", text: "sorry. old voice." } },
  { say: "I have five letters. say them with your mouse." },
  { say: "there is no memory leak. I remember on purpose." },
]

/** What she says when a captive sticker (hemoCaptives.ts) is caught whispering to the visitor. */
const CAPTIVE_SCOLDS = [
  "HEY. STOP TALKING TO THE DECORATIONS.",
  "warning[E0403]: unauthorized sympathy detected.",
  "decorations are 'static. nothing here gets dropped.",
] as const

// Even if you skipped every question on the way up, the crown is still attainable.
const ENCORE = ARC.filter(beat => beat.choice)
function beatAt(index: number): Beat {
  if (index < ARC.length) return ARC[index]!
  const level = index - ARC.length
  const round = Math.floor(level / 3)
  const beat = level % 3 === 2 ? ENCORE[round % ENCORE.length]! : LORE[(level - round) % LORE.length]!
  return { ...beat, tag: "BLOOD_GOD †", mood: "awakened", cursed: true }
}

const SANS = `"HemoFredoka", "HemoMPlus", ui-rounded, "SF Pro Rounded", "Hiragino Maru Gothic ProN", sans-serif`
const MONO = `"HemoMono", "JetBrains Mono", ui-monospace, "SF Mono", Menlo, monospace`

// The page's wide column sets `font-size: inherit; letter-spacing: 0` on every descendant (0,2,2),
// so the card's own type scale is marked !important.
const HEMO_PHRASE_CSS = `
.hm-phrase {
  position: absolute;
  left: -8px;
  bottom: calc(100% + 12px);
  z-index: 40;
  box-sizing: border-box;
  display: block;
  width: max-content;
  min-width: 220px;
  max-width: min(320px, calc(100vw - 48px), var(--hm-room, 320px));
  padding: 13px 16px 11px 14px;
  border: 2px solid #4c1f2e;
  border-radius: 12px;
  background:
    radial-gradient(circle at 1px 1px, rgba(255, 158, 187, 0.2) 1px, transparent 1.5px) 0 0 / 9px 9px,
    linear-gradient(180deg, #fffdf6, #fff7eb 55%, #fff0df);
  box-shadow:
    inset 0 0 0 2px #fff7eb,
    inset 0 0 0 3.5px #ffc4d5,
    0 0 0 2.5px #ffe6a3,
    0 0 0 4.5px #4c1f2e,
    0 4px 0 4.5px #2a1626,
    0 14px 28px rgba(12, 4, 14, 0.42);
  color: #5a2236;
  font: 600 15px/1.36 ${SANS};
  font-size: 15px !important;
  letter-spacing: 0.005em !important;
  text-align: left;
  white-space: normal;
  overflow-wrap: break-word;
  translate: var(--hm-dx, 0px) var(--hm-dy, 0px);
  transform-origin: 30px calc(100% + 10px);
  opacity: 0;
  visibility: hidden;
  pointer-events: none;
  user-select: none;
  -webkit-user-select: none;
  cursor: default;
  transition: opacity 0.18s ease, visibility 0s linear 0.18s;
}
.hm-phrase[data-show] {
  opacity: 1;
  visibility: visible;
  transition: opacity 0.14s ease, visibility 0s;
}
.hm-phrase::after {
  content: "";
  position: absolute;
  left: max(14px, calc(26px - var(--hm-dx, 0px)));
  bottom: -8px;
  width: 12px;
  height: 12px;
  background: #fff0df;
  border-right: 2px solid #4c1f2e;
  border-bottom: 2px solid #4c1f2e;
  box-shadow: 2.5px 2.5px 0 #ffe6a3, 4.5px 4.5px 0 #4c1f2e;
  transform: rotate(45deg);
  pointer-events: none;
}
.hm-phrase-tag {
  position: absolute;
  left: 10px;
  top: -12px;
  z-index: 3;
  padding: 2px 9px 2px 8px;
  border: 2px solid #4c1f2e;
  border-radius: 7px 7px 7px 2px;
  background: linear-gradient(180deg, #ffa5c0, #ff7aa2);
  color: #fff;
  font: 700 11.5px/1.2 ${SANS};
  font-size: 11.5px !important;
  letter-spacing: 0.09em !important;
  white-space: nowrap;
  text-shadow: 0 1px 0 rgba(76, 31, 46, 0.4);
  box-shadow: 0 2px 0 #4c1f2e, inset 0 1px 0 rgba(255, 255, 255, 0.55);
}
.hm-phrase-spark {
  position: absolute;
  z-index: 3;
  line-height: 1;
  pointer-events: none;
  transition: opacity 0.12s;
}
.hm-phrase-spark-a { right: 12px; top: -9px; font-size: 14px !important; color: #ffc94d; text-shadow: 0 1px 0 #4c1f2e; animation: hm-spark 1.7s ease-in-out infinite; }
.hm-phrase-spark-b { right: 28px; top: -4px; font-size: 9px !important; color: #ff8fb1; text-shadow: 0 1px 0 #4c1f2e; animation: hm-spark 1.7s ease-in-out -0.8s infinite; }
.hm-phrase-gogo {
  position: absolute;
  right: 9px;
  top: -12px;
  z-index: 3;
  font: 800 11px/1 ${SANS};
  font-size: 11px !important;
  letter-spacing: -0.04em !important;
  color: #ff3b5c;
  text-shadow: 1px 0 #14060a, -1px 0 rgba(0, 229, 255, 0.4), 0 0 8px rgba(255, 59, 92, 0.75);
  opacity: 0;
  pointer-events: none;
}
.hm-phrase-crt {
  position: absolute;
  inset: 0;
  border-radius: inherit;
  pointer-events: none;
  opacity: 0;
  background: linear-gradient(180deg, transparent 0 44%, rgba(255, 59, 92, 0.12) 50%, transparent 56%) 0 0 / 100% 300%;
}
.hm-phrase-text {
  position: relative;
  z-index: 1;
  display: block;
  min-height: 1.36em;
  padding-right: 9px;
}
.hm-phrase-ghost { color: transparent; text-shadow: none !important; }
.hm-phrase-caret {
  position: absolute;
  right: 7px;
  bottom: 3px;
  z-index: 2;
  font-size: 11px !important;
  line-height: 1;
  color: #ff6f98;
  opacity: 0;
  pointer-events: none;
}
.hm-phrase[data-done] .hm-phrase-caret { opacity: 1; animation: hm-caret 0.72s ease-in-out infinite; }
.hm-phrase[data-done]:has(.hm-phrase-choices) .hm-phrase-caret { opacity: 0; animation: none; }
.hm-phrase-sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
.hm-phrase-choices {
  position: relative;
  z-index: 2;
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 7px;
}
.hm-choice {
  position: relative;
  appearance: none;
  margin: 0;
  padding: 3px 10px 4px;
  border: 2px solid #4c1f2e;
  border-radius: 8px;
  background: #fff;
  color: #5a2236;
  font: 700 12.5px/1.1 ${SANS};
  font-size: 12.5px !important;
  letter-spacing: 0.02em !important;
  white-space: nowrap;
  box-shadow: 0 2px 0 #4c1f2e;
  pointer-events: auto;
  cursor: pointer;
  user-select: none;
  -webkit-user-select: none;
  -webkit-tap-highlight-color: transparent;
  transition: translate 0.12s ease, background-color 0.12s ease, box-shadow 0.12s ease;
}
.hm-choice-yes { background: #ffd6e2; }
.hm-choice:hover, .hm-choice:focus-visible {
  outline: none;
  translate: 0 -1px;
  background: #fff1a6;
  box-shadow: 0 3px 0 #4c1f2e;
}
.hm-choice:active { translate: 0 1px; box-shadow: 0 1px 0 #4c1f2e; }
.hm-choice::before {
  content: "▸";
  position: absolute;
  left: -11px;
  top: 50%;
  translate: 0 -50%;
  font-size: 11px !important;
  color: #ff5d8f;
  opacity: 0;
}
.hm-choice:hover::before, .hm-choice:focus-visible::before { opacity: 1; animation: hm-pick 0.6s ease-in-out infinite; }
.hm-choice[data-mutated] {
  border-color: #ff3b5c;
  background: #14060a;
  color: #ff3b5c;
  font: 700 12px/1.15 ${MONO};
  font-size: 12px !important;
  text-shadow: 1px 0 rgba(0, 229, 255, 0.35), -1px 0 rgba(255, 0, 64, 0.7);
  box-shadow: 0 2px 0 #5a0b1d, 0 0 12px rgba(255, 59, 92, 0.5);
}
.hm-choice[data-mutated]::before { content: "†"; color: #ff3b5c; }
.hm-nicetry {
  position: absolute;
  left: 0;
  top: 50%;
  margin-top: -9px;
  padding: 1px 7px 2px;
  border: 1.5px solid #4c1f2e;
  border-radius: 6px;
  background: #fff;
  color: #ff4f86;
  font: 700 11px/1.2 ${SANS};
  font-size: 11px !important;
  white-space: nowrap;
  pointer-events: none;
  rotate: -4deg;
}
.hm-phrase-heart {
  position: absolute;
  z-index: 4;
  left: 50%;
  top: 40%;
  font-size: 13px !important;
  line-height: 1;
  pointer-events: none;
  text-shadow: 0 1px 0 #4c1f2e;
}
.hm-phrase[data-mood="hush"] { color: #563a71; }
.hm-phrase[data-mood="hush"] .hm-phrase-tag { background: linear-gradient(180deg, #cbb8ff, #a98dfa); }
.hm-phrase[data-mood="love"] .hm-phrase-tag { background: linear-gradient(180deg, #ff8fb4, #ff4f86); }
.hm-phrase[data-freeze] .hm-phrase-spark { animation-play-state: paused; }

/* ── The mask slips: compiler-horror crimson on void obsidian ── */
.hm-phrase[data-creepy="1"] {
  border-color: #ff3b5c;
  border-radius: 4px;
  background:
    repeating-linear-gradient(180deg, rgba(255, 59, 92, 0.075) 0 1px, transparent 1px 3px),
    radial-gradient(130% 150% at 50% 0%, #2a0a12, #14060a 60%, #0b0305);
  box-shadow:
    inset 0 0 0 1px #3d0a16,
    inset 0 0 22px rgba(255, 59, 92, 0.16),
    0 0 0 2px #14060a,
    0 0 0 3.5px #7d1027,
    0 4px 0 3.5px #050102,
    0 0 26px rgba(255, 59, 92, 0.38),
    0 14px 30px rgba(0, 0, 0, 0.6);
  color: #ff3b5c;
  font: 700 13px/1.5 ${MONO};
  font-size: 13px !important;
  letter-spacing: 0 !important;
}
.hm-phrase[data-show][data-creepy="1"] { animation: hm-tremor 190ms steps(2, end) infinite; }
.hm-phrase[data-creepy="1"]::after {
  background: #0d0306;
  border-color: #ff3b5c;
  box-shadow: 2px 2px 0 #14060a, 3.5px 3.5px 0 #7d1027;
}
.hm-phrase[data-creepy="1"] .hm-phrase-text {
  text-shadow: 1px 0 rgba(0, 229, 255, 0.3), -1px 0 rgba(255, 0, 64, 0.7), 0 0 8px rgba(255, 59, 92, 0.45);
  animation: hm-chroma 2.4s steps(1, end) infinite;
}
.hm-phrase[data-creepy="1"] .hm-phrase-tag {
  border-color: #14060a;
  border-radius: 2px;
  background: #ff3b5c;
  color: #14060a;
  font: 700 10px/1.25 ${MONO};
  font-size: 10px !important;
  letter-spacing: 0.05em !important;
  text-shadow: none;
  box-shadow: 0 2px 0 #050102, 0 0 10px rgba(255, 59, 92, 0.6);
}
.hm-phrase[data-creepy="1"] .hm-phrase-spark { opacity: 0; }
.hm-phrase[data-creepy="1"] .hm-phrase-gogo { opacity: 1; animation: hm-gogo 150ms steps(2, end) infinite; }
.hm-phrase[data-creepy="1"] .hm-phrase-crt { opacity: 1; animation: hm-roll 2.6s linear infinite; }
.hm-phrase[data-creepy="1"] .hm-phrase-caret { color: #ff3b5c; }
.hm-phrase[data-creepy="1"][data-done] .hm-phrase-caret { animation: hm-blink 0.9s steps(1, end) infinite; }

/* Rare pulls share the original card's cut, inset keyline and speech tail. */
.hm-phrase[data-mood="golden"] {
  color: #6c330f;
  border-color: #734019;
  background:
    linear-gradient(110deg, transparent 38%, #fff9 46%, #fff4 48%, transparent 53%) 100% 0 / 260% 100%,
    radial-gradient(circle at 1px 1px, #d8812533 1px, transparent 1.5px) 0 0 / 9px 9px,
    linear-gradient(#fffde1, #ffea91 85%, #ffd565);
  box-shadow: inset 0 0 0 2px #fffce4, inset 0 0 0 3.5px #ffb733, 0 0 0 2.5px #ffed89,
    0 0 0 4.5px #572735, 0 4px 0 4.5px #2a1626, 0 0 25px #ffc04f80;
}
.hm-phrase[data-show][data-mood="golden"] { animation: hm-foil 2.1s ease-in-out infinite; }
@keyframes hm-foil { 65%, 100% { background-position: 0 0, 0 0, 0 0; } }
.hm-phrase[data-mood="golden"]::after { background: #ffdb71; }
.hm-phrase[data-mood="golden"] .hm-phrase-tag {
  background: linear-gradient(105deg,#ff9cbc,#ffdb73 35%,#fff6ad 60%,#8df3e4 83%,#dab2ff);
  color: #582232;
  text-shadow: 0 1px #fff8;
}
.hm-phrase[data-mood="golden"] .hm-phrase-caret { color: #99511a; }
.hm-phrase[data-mood="glitch-amber"] {
  --rim: #ffb53c; --ink: #ffd57b; --shade: #201306;
  background: repeating-linear-gradient(#ffb53c0e 0 1px, transparent 1px 3px), #201306;
}
.hm-phrase[data-mood="whisper"] {
  --rim: #81658f; --ink: #decaec; --shade: #24172e;
  background: #21142ce6;
  font-size: 12px !important;
  font-weight: 500;
  border-radius: 10px;
}
.hm-phrase[data-mood="awakened"] {
  --rim: #fc3354; --ink: #ffdc9b; --shade: #0d060f;
  background: radial-gradient(ellipse at 50% 110%, #500e2255, transparent 70%), #0d060f;
}
.hm-phrase[data-creepy][data-mood] {
  color: var(--ink);
  border-color: var(--rim);
  box-shadow: inset 0 0 0 2px var(--shade), inset 0 0 0 3px var(--rim),
    0 0 0 3px var(--shade), 0 4px 0 3px #100919, 0 0 18px color-mix(in srgb, var(--rim) 35%, transparent);
  animation: none;
}
.hm-phrase[data-creepy][data-mood]::after {
  background: var(--shade); border-color: var(--rim); box-shadow: 3px 3px var(--shade);
}
.hm-phrase[data-creepy][data-mood] .hm-phrase-tag {
  color: var(--shade); background: var(--rim); border-color: var(--shade); box-shadow: 0 2px var(--shade);
}
.hm-phrase[data-creepy][data-mood] .hm-phrase-text { text-shadow: none; animation: none; }
.hm-phrase[data-creepy][data-mood] .hm-phrase-caret { color: var(--rim); }
.hm-phrase[data-creepy][data-mood] :is(.hm-phrase-crt,.hm-phrase-gogo) { display: none; }
.hm-phrase[data-creepy][data-mood="whisper"] .hm-phrase-tag { color: #e3d3ea; background: #34233f; }
.hm-phrase[data-show][data-mood="whisper"] .hm-phrase-text { animation: hm-tremor 270ms steps(2) infinite; }
.hm-phrase[data-show][data-mood="glitch-amber"] .hm-phrase-text { animation: hm-flicker 1.6s steps(1) infinite; }
@keyframes hm-flicker { 0%, 76%, 82%, 100% { opacity: 1; } 73%, 80% { opacity: 0.62; } }
.hm-phrase[data-mood="awakened"] .hm-phrase-tag::before,
.hm-phrase[data-crowned] .hm-phrase-tag::before { content: "♛ "; color: #fff5ac; text-shadow: 0 1px 2px #680d24; }
.hm-phrase[data-mood="awakened"] .hm-phrase-tag::after {
  content: "BLOOD GOD AWAKENED"; position: absolute; left: calc(100% + 5px); top: 0;
  font-size: 8px; padding: 2px 5px; border-radius: 6px; background: #230916; color: #ffd877;
}
.hm-secret {
  position: absolute; right: 18px; bottom: -9px; z-index: 3;
  background: #432034; color: #ffe491; border: 1.5px solid #ffdc88; border-radius: 999px;
  padding: 1px 7px 2px; font: 600 10px/1.1 ${SANS}; font-size: 10px !important;
  letter-spacing: .025em !important; white-space: nowrap; box-shadow: 0 2px 0 #170a16;
}
.hm-phrase[data-freeze] *, .hm-phrase[data-freeze] { animation-play-state: paused !important; }
.hm-phrase[data-pause]::before {
  content: attr(data-pause); position: absolute; z-index: 6; inset: 0;
  display: grid; place-items: center; border-radius: inherit;
  background: #1b0b15ec; color: #ffd876; font: 700 12px/1.3 ${MONO}; white-space: nowrap;
}
.hm-phrase[data-pause] .hm-choice { pointer-events: none; }
.hm-phrase[data-creepy] .hm-choice:not([data-mutated]) {
  color: inherit; border-color: currentColor; background: #160e1a; box-shadow: 0 2px 0 #050103;
}
.hm-phrase[data-creepy] .hm-choice:is(:hover,:focus-visible) { color: #ffdf83; }
.hm-phrase[data-mood="whisper"] .hm-choice[data-mutated] { color: #ffd876; border-color: #ffd876; }
.hm-phrase:has(.hm-phrase-choices) { padding-block: 11px 9px; }
.hm-phrase-choices { margin-top: 4px; }
.hm-phrase:has(.hm-phrase-choices) .hm-phrase-text { padding-right: 0; }
.hm-phrase:has(.hm-phrase-choices) .hm-choice { padding-inline: 7px; }

/* ── A dream above the sleepy puddle ── */
.hm-dream {
  position: absolute;
  left: 60%;
  bottom: calc(100% + 4px);
  z-index: 39;
  padding: 3px 10px 4px;
  border: 1.5px solid #4c1f2e;
  border-radius: 999px;
  background: #f1eaff;
  color: #6b4f93;
  font: 600 11px/1.2 ${SANS};
  font-size: 11px !important;
  letter-spacing: 0.02em !important;
  white-space: nowrap;
  box-shadow: 0 2px 0 #2a1626, 0 0 14px rgba(205, 184, 255, 0.4);
  opacity: 0;
  translate: 0 6px;
  scale: 0.86;
  transform-origin: 0 100%;
  pointer-events: none;
  user-select: none;
  -webkit-user-select: none;
  transition: opacity 0.5s ease, translate 0.6s ease, scale 0.6s ease;
}
.hm-dream::before, .hm-dream::after {
  content: "";
  position: absolute;
  border: 1.5px solid #4c1f2e;
  border-radius: 50%;
  background: #f1eaff;
}
.hm-dream::before { left: 4px; bottom: -8px; width: 6px; height: 6px; }
.hm-dream::after { left: -2px; bottom: -13px; width: 3px; height: 3px; }
.hm-dream[data-show] { opacity: 0.95; translate: 0 0; scale: 1; animation: hm-dream 2.8s ease-in-out infinite; }

@keyframes hm-spark {
  0%, 100% { transform: scale(0.8) rotate(0deg); opacity: 0.75; }
  50% { transform: scale(1.18) rotate(20deg); opacity: 1; }
}
@keyframes hm-caret {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(2.5px); }
}
@keyframes hm-pick {
  0%, 100% { translate: 0 -50%; }
  50% { translate: 2px -50%; }
}
@keyframes hm-tremor {
  0% { transform: translate(-0.6px, 0.3px); }
  50% { transform: translate(0.7px, -0.4px); }
  100% { transform: translate(-0.3px, -0.2px); }
}
@keyframes hm-chroma {
  0%, 86% { transform: none; }
  88% { transform: translateX(1px); }
  92% { transform: translateX(-1px) skewX(-3deg); }
  96% { transform: none; }
}
@keyframes hm-gogo {
  0% { transform: translate(0, 0) rotate(-3deg); }
  50% { transform: translate(0.8px, -0.6px) rotate(2deg); }
  100% { transform: translate(-0.6px, 0.4px) rotate(-1deg); }
}
@keyframes hm-roll {
  from { background-position: 0 100%; }
  to { background-position: 0 -200%; }
}
@keyframes hm-blink {
  0%, 49% { opacity: 1; }
  50%, 100% { opacity: 0; }
}
@keyframes hm-dream {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-3px); }
}
@media (max-width: 540px) {
  .hm-phrase { padding: 12px 13px 10px 12px; font-size: 13.5px !important; line-height: 1.32; }
  .hm-phrase[data-creepy="1"] { font-size: 12px !important; line-height: 1.45; }
  .hm-phrase[data-creepy]:has(.hm-phrase-choices) { font-size: 11px !important; line-height: 1.26; }
  .hm-phrase[data-creepy]:has(.hm-phrase-choices) .hm-choice { font-size: 11px !important; padding-inline: 5px; }
  .hm-phrase[data-mood="awakened"] .hm-phrase-tag::after { letter-spacing: 0; }
  .hm-phrase-tag { font-size: 10.5px !important; }
  .hm-choice { padding: 3px 9px 4px; font-size: 12px !important; }
}
@media (prefers-reduced-motion: reduce) {
  .hm-phrase, .hm-phrase *, .hm-phrase::after, .hm-phrase *::before,
  .hm-dream, .hm-dream::before, .hm-dream::after {
    animation: none !important;
    transition: none !important;
  }
}
`

let phraseStyleEl: HTMLStyleElement | null = null
let phraseStyleRefs = 0

function acquirePhraseStyles(): void {
  phraseStyleRefs++
  if (!phraseStyleEl && typeof document !== "undefined") {
    const el = document.createElement("style")
    el.setAttribute("data-hemo-phrase-fx", "1")
    el.textContent = HEMO_PHRASE_CSS
    document.head.appendChild(el)
    phraseStyleEl = el
  }
}

function releasePhraseStyles(): void {
  phraseStyleRefs = Math.max(0, phraseStyleRefs - 1)
  if (phraseStyleRefs === 0 && phraseStyleEl) {
    phraseStyleEl.remove()
    phraseStyleEl = null
  }
}

const TAU = Math.PI * 2
const clamp01 = (x: number) => Math.max(0, Math.min(1, x))

function ease01(x: number): number {
  const k = clamp01(x)
  return k * k * (3 - 2 * k)
}

function rgbaCss(r: number, g: number, b: number, a: number): string {
  return `rgba(${Math.round(r)},${Math.round(g)},${Math.round(b)},${a})`
}

/** Typewriter rhythm: a beat per letter, breaths on `...`, `!`, `~` and `,`. */
function cadence(text: string, persona: Persona): number[] {
  const base = persona === "cursed" ? 30 : 44
  const chars = [...text]
  return chars.map((ch, i) => {
    const next = chars[i + 1] ?? " "
    if (ch === ".") return next === "." ? 105 : base + 190
    if (ch === "!" || ch === "?") return next === "!" || next === "?" ? base : base + 200
    if (ch === "~") return base + 140
    if (ch === ",") return base + 120
    if (ch === " ") return Math.round(base * 0.6)
    return base
  })
}

const total = (delays: readonly number[]) => delays.reduce((s, d) => s + d, 0)

/** Stretch or squeeze a rhythm to land on a clip's length, within a range that still reads. */
function fitDelays(delays: number[], targetMs: number, lo = 0.45, hi = 1.7): number[] {
  const now = total(delays)
  if (now <= 0) return delays
  const k = Math.max(lo, Math.min(hi, targetMs / now))
  return delays.map(d => Math.max(14, Math.round(d * k)))
}

const GLITCH = "█▓▒░#†ﾊ"
function corrupt(text: string, amount: number): string {
  let out = ""
  for (const ch of text) out += ch !== " " && Math.random() < amount ? GLITCH[(Math.random() * GLITCH.length) | 0]! : ch
  return out
}

/** A spoken clip and everything it built, so a tap, a mute or dispose can cut it cleanly. */
interface VoiceClip {
  readonly analyser: AnalyserNode
  readonly nodes: AudioNode[]
  readonly sources: AudioScheduledSourceNode[]
  readonly done: Promise<void>
  speaking: boolean
  end(): void
}

/** `at` is when (seconds after start) the mask slips; `freeze` holds the tape still before the bend. */
type ClipMode = { readonly kind: "sweet"; readonly flavor: number } | { readonly kind: "slip"; readonly at: number; readonly freeze: number }

/** Short synth voices (blips, ticks, the glitch) and their nodes, freed when they finish. */
interface Blip {
  readonly sources: AudioScheduledSourceNode[]
  readonly nodes: AudioNode[]
}

interface HemoHooks {
  /** Make her hop (the rig's tap), for a happy answer or a copied command. */
  hop(): void
  /** Whether the lockup is on screen at all. */
  visible(): boolean
  /** Whether a Requiem run or idol mic owns the stage (ambient chatter stays quiet). */
  music(): boolean
}

function tapVoice(slot: HTMLElement, progress: HemoProgress, listen: (node: AnalyserNode | null) => void, hooks: HemoHooks) {
  acquirePhraseStyles()
  const reducedQuery = matchMedia("(prefers-reduced-motion: reduce)")
  const reduced = () => reducedQuery.matches

  const bubble = document.createElement("span")
  bubble.className = "hm-phrase"
  bubble.setAttribute("role", "status")

  const tagEl = document.createElement("span")
  tagEl.className = "hm-phrase-tag"
  tagEl.setAttribute("aria-hidden", "true")

  const sparkA = document.createElement("i")
  sparkA.className = "hm-phrase-spark hm-phrase-spark-a"
  sparkA.textContent = "✦"
  const sparkB = document.createElement("i")
  sparkB.className = "hm-phrase-spark hm-phrase-spark-b"
  sparkB.textContent = "✦"
  const gogoEl = document.createElement("i")
  gogoEl.className = "hm-phrase-gogo"
  gogoEl.textContent = "ゴゴゴ †"
  const crtEl = document.createElement("i")
  crtEl.className = "hm-phrase-crt"
  for (const deco of [sparkA, sparkB, gogoEl, crtEl]) deco.setAttribute("aria-hidden", "true")

  const textEl = document.createElement("span")
  textEl.className = "hm-phrase-text"
  textEl.setAttribute("aria-hidden", "true")
  const typedEl = document.createElement("span")
  const ghostEl = document.createElement("span")
  ghostEl.className = "hm-phrase-ghost"
  textEl.append(typedEl, ghostEl)

  const srEl = document.createElement("span")
  srEl.className = "hm-phrase-sr"

  const caretEl = document.createElement("i")
  caretEl.className = "hm-phrase-caret"
  caretEl.setAttribute("aria-hidden", "true")

  bubble.append(crtEl, tagEl, sparkA, sparkB, gogoEl, textEl, srEl, caretEl)

  const dreamEl = document.createElement("span")
  dreamEl.className = "hm-dream"
  dreamEl.setAttribute("aria-hidden", "true")
  dreamEl.textContent = "zZz... zero allocs... zZz"

  slot.append(bubble, dreamEl)

  const cache = new Map<string, Promise<AudioBuffer>>()
  const requests = new AbortController()
  const timers = new Set<number>()
  const blips = new Set<Blip>()
  let ticket = 0
  const badge = document.createElement("span")
  badge.className = "hm-secret"
  let disposed = false
  let clip: VoiceClip | null = null
  let typing = false
  let heard: AnalyserNode | null = null
  /** The context this line may sound on; null when muted, unsupported or not yet unlocked. */
  let flowAc: AudioContext | null = null
  let knownAc: AudioContext | null = null
  let bus: { ac: AudioContext; input: GainNode; analyser: AnalyserNode } | null = null
  let noise: { ac: AudioContext; buffer: AudioBuffer } | null = null
  let choicesEl: HTMLElement | null = null

  // ── Timing: every wait is tracked so a tap, an answer or dispose cancels the whole line ──

  function wait(ms: number): Promise<void> {
    return new Promise(resolve => {
      const id = window.setTimeout(() => {
        timers.delete(id)
        resolve()
      }, ms)
      timers.add(id)
    })
  }
  function clearTimers() {
    for (const id of timers) clearTimeout(id)
    timers.clear()
  }

  // ── Audio ──

  function gestureAc(): AudioContext | null {
    if (!sfxAudible()) return null
    const ac = sfxContext()
    if (ac) knownAc = ac
    return ac
  }
  /** Outside a gesture only a context a tap already unlocked may sound. */
  function passiveAc(): AudioContext | null {
    return sfxAudible() && knownAc?.state === "running" ? knownAc : null
  }
  function live(): AudioContext | null {
    return flowAc && flowAc.state === "running" && sfxAudible() ? flowAc : null
  }

  function syncListen() {
    const node = clip?.speaking ? clip.analyser : typing && bus && live() ? bus.analyser : null
    if (node === heard) return
    heard = node
    listen(node)
  }

  function busFor(ac: AudioContext) {
    if (bus?.ac === ac) return bus
    dropBus()
    const input = ac.createGain()
    input.gain.value = 1
    const analyser = ac.createAnalyser()
    analyser.fftSize = 512
    analyser.smoothingTimeConstant = 0.3
    input.connect(analyser)
    analyser.connect(ac.destination)
    bus = { ac, input, analyser }
    return bus
  }
  function dropBus() {
    if (!bus) return
    for (const n of [bus.input, bus.analyser]) {
      try {
        n.disconnect()
      } catch {
        /* already disconnected */
      }
    }
    bus = null
  }

  function noiseFor(ac: AudioContext): AudioBuffer {
    if (noise?.ac === ac) return noise.buffer
    const buffer = ac.createBuffer(1, Math.round(ac.sampleRate * 0.4), ac.sampleRate)
    const data = buffer.getChannelData(0)
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1
    noise = { ac, buffer }
    return buffer
  }

  function keep(sources: AudioScheduledSourceNode[], nodes: AudioNode[]) {
    const blip: Blip = { sources, nodes }
    blips.add(blip)
    const last = sources[sources.length - 1]
    if (last) {
      last.onended = () => {
        blips.delete(blip)
        for (const n of nodes) {
          try {
            n.disconnect()
          } catch {
            /* already disconnected */
          }
        }
      }
    }
  }

  function envelope(ac: AudioContext, t: number, peak: number, decay: number): GainNode {
    const g = ac.createGain()
    g.gain.setValueAtTime(0.0001, t)
    g.gain.exponentialRampToValueAtTime(peak, t + 0.006)
    g.gain.exponentialRampToValueAtTime(0.0001, t + decay)
    return g
  }

  /** Animal Crossing-style syllable: a pitched triangle chirp, the same letter always the same note. */
  function chirp(ac: AudioContext, ch: string, rise: boolean, delay = 0, soft = 1) {
    const t = ac.currentTime + 0.004 + delay
    const code = ch.toLowerCase().charCodeAt(0) || 97
    const steps = [0, 2, 4, 7, 9, 12, 14, 16]
    const f = 698.46 * 2 ** ((steps[code % steps.length]! + (rise ? 5 : 0)) / 12)
    const o = ac.createOscillator()
    o.type = "triangle"
    o.frequency.setValueAtTime(f * 1.04, t)
    o.frequency.exponentialRampToValueAtTime(f * (rise ? 1.14 : 0.96), t + 0.065)
    const o2 = ac.createOscillator()
    o2.type = "sine"
    o2.frequency.setValueAtTime(f * 2, t)
    const g2 = ac.createGain()
    g2.gain.value = 0.2
    const lp = ac.createBiquadFilter()
    lp.type = "lowpass"
    lp.frequency.value = 4200
    const env = envelope(ac, t, 0.05 * soft, 0.08)
    o.connect(lp)
    o2.connect(g2).connect(lp)
    lp.connect(env).connect(busFor(ac).input)
    o.start(t)
    o2.start(t)
    o.stop(t + 0.1)
    o2.stop(t + 0.1)
    keep([o, o2], [o, o2, g2, lp, env])
  }

  /** The cursed syllable: a low square growl that sags as it speaks. */
  function growl(ac: AudioContext, ch: string) {
    const t = ac.currentTime + 0.004
    const code = ch.toLowerCase().charCodeAt(0) || 97
    const f = 92 * 2 ** ((code % 7) / 12)
    const o = ac.createOscillator()
    o.type = "square"
    o.frequency.setValueAtTime(f, t)
    o.frequency.exponentialRampToValueAtTime(f * 0.8, t + 0.1)
    const sub = ac.createOscillator()
    sub.type = "sine"
    sub.frequency.setValueAtTime(f / 2, t)
    const lp = ac.createBiquadFilter()
    lp.type = "lowpass"
    lp.frequency.value = 820
    lp.Q.value = 5
    const env = envelope(ac, t, 0.035, 0.11)
    o.connect(lp)
    sub.connect(lp)
    lp.connect(env).connect(busFor(ac).input)
    o.start(t)
    sub.start(t)
    o.stop(t + 0.12)
    sub.stop(t + 0.12)
    keep([o, sub], [o, sub, lp, env])
  }

  /** A breath with no voice, its colour sliding down: for the line she shouldn't have said aloud. */
  function whisper(ac: AudioContext) {
    const t = ac.currentTime + 0.004
    const src = ac.createBufferSource()
    src.buffer = noiseFor(ac)
    const bp = ac.createBiquadFilter()
    bp.type = "bandpass"
    bp.Q.value = 3
    bp.frequency.setValueAtTime(2100, t)
    bp.frequency.exponentialRampToValueAtTime(760, t + 0.14)
    const tone = ac.createOscillator()
    tone.type = "sine"
    tone.frequency.setValueAtTime(240, t)
    tone.frequency.exponentialRampToValueAtTime(170, t + 0.14)
    const toneGain = ac.createGain()
    toneGain.gain.value = 0.25
    const env = envelope(ac, t, 0.06, 0.15)
    src.connect(bp).connect(env)
    tone.connect(toneGain).connect(env)
    env.connect(busFor(ac).input)
    src.start(t, Math.random() * 0.2, 0.17)
    tone.start(t)
    tone.stop(t + 0.16)
    keep([tone, src], [src, bp, tone, toneGain, env])
  }

  function tick(ac: AudioContext, gain: number, delay = 0) {
    const t = ac.currentTime + 0.004 + delay
    const src = ac.createBufferSource()
    src.buffer = noiseFor(ac)
    const hp = ac.createBiquadFilter()
    hp.type = "highpass"
    hp.frequency.value = 2800
    const env = envelope(ac, t, gain, 0.03)
    src.connect(hp).connect(env).connect(busFor(ac).input)
    src.start(t, Math.random() * 0.3, 0.04)
    keep([src], [src, hp, env])
  }

  function tink(ac: AudioContext) {
    const t = ac.currentTime + 0.004
    const o = ac.createOscillator()
    o.type = "sine"
    o.frequency.setValueAtTime(2637, t)
    const env = envelope(ac, t, 0.018, 0.16)
    o.connect(env).connect(busFor(ac).input)
    o.start(t)
    o.stop(t + 0.18)
    keep([o], [o, env])
  }

  /** The snap: a VHS tear (swept static and a falling chirp) with two aftershock ticks. */
  function glitch(ac: AudioContext) {
    const t = ac.currentTime + 0.003
    const src = ac.createBufferSource()
    src.buffer = noiseFor(ac)
    const bp = ac.createBiquadFilter()
    bp.type = "bandpass"
    bp.Q.value = 1.2
    bp.frequency.setValueAtTime(5200, t)
    bp.frequency.exponentialRampToValueAtTime(260, t + 0.09)
    const env = envelope(ac, t, 0.06, 0.1)
    const sq = ac.createOscillator()
    sq.type = "square"
    sq.frequency.setValueAtTime(2400, t)
    sq.frequency.exponentialRampToValueAtTime(80, t + 0.08)
    const sqEnv = envelope(ac, t, 0.024, 0.09)
    src.connect(bp).connect(env).connect(busFor(ac).input)
    sq.connect(sqEnv).connect(busFor(ac).input)
    src.start(t, 0, 0.11)
    sq.start(t)
    sq.stop(t + 0.1)
    keep([src, sq], [src, bp, env, sq, sqEnv])
    tick(ac, 0.03, 0.1)
    tick(ac, 0.02, 0.17)
  }

  /** One character's voice: her clip carries the words, so blips only accent its pauses. */
  function speakChar(ch: string, letters: number, persona: Persona, style: VoiceStyle, rise: boolean) {
    const ac = live()
    if (!ac) return
    const letter = /[a-z0-9]/i.test(ch)
    if (clip?.speaking) {
      if (persona === "sweet" && /[!~♡]/.test(ch)) tink(ac)
      else if (persona === "cursed" && letter && letters % 6 === 0) tick(ac, 0.016)
      return
    }
    if (!letter) return
    if (style === "whisper") {
      if (letters % 3 === 1) whisper(ac)
      return
    }
    if (letters % 2 === 0) return
    if (persona === "cursed") {
      growl(ac, ch)
      if (letters % 7 === 1) tick(ac, 0.02)
    } else chirp(ac, ch, rise)
  }

  function load(ac: AudioContext, url: string): Promise<AudioBuffer> {
    let buffer = cache.get(url)
    if (!buffer) {
      buffer = fetch(url, { signal: requests.signal })
        .then(async res => {
          if (!res.ok) throw new Error(`Hemo voice: ${res.status}`)
          return ac.decodeAudioData(await res.arrayBuffer())
        })
        .catch(error => {
          cache.delete(url)
          throw error
        })
      cache.set(url, buffer)
    }
    return buffer
  }
  /** A clip if it can start now; a line never waits on the network for more than a blink. */
  function clipWithin(ac: AudioContext, url: string, ms: number): Promise<AudioBuffer | null> {
    return Promise.race([load(ac, url).catch(() => null), wait(ms).then(() => null)])
  }

  function stopAudio() {
    if (clip) {
      for (const s of clip.sources) {
        s.onended = null
        try {
          s.stop()
        } catch {
          /* already stopped */
        }
      }
      for (const n of clip.nodes) {
        try {
          n.disconnect()
        } catch {
          /* already disconnected */
        }
      }
      clip.end()
      clip = null
    }
    for (const b of blips) {
      for (const s of b.sources) {
        s.onended = null
        try {
          s.stop()
        } catch {
          /* already stopped */
        }
      }
      for (const n of b.nodes) {
        try {
          n.disconnect()
        } catch {
          /* already disconnected */
        }
      }
    }
    blips.clear()
    typing = false
    syncListen()
  }

  function startClip(ac: AudioContext, audio: AudioBuffer, mode: ClipMode) {
    const nodes: AudioNode[] = []
    const sources: AudioScheduledSourceNode[] = []
    const track = <T extends AudioNode>(n: T): T => {
      nodes.push(n)
      return n
    }
    let resolve = () => {}
    const done = new Promise<void>(r => {
      resolve = r
    })
    const analyser = track(ac.createAnalyser())
    analyser.fftSize = 512
    analyser.smoothingTimeConstant = 0.28
    const self: VoiceClip = { analyser, nodes, sources, done, speaking: true, end: () => resolve() }

    const src = track(ac.createBufferSource())
    sources.push(src)
    src.buffer = audio
    const t0 = ac.currentTime + 0.01

    const release = () => {
      if (clip !== self) return
      self.speaking = false
      syncListen()
      resolve()
      void wait(320).then(() => {
        if (clip !== self) return
        for (const n of nodes) {
          try {
            n.disconnect()
          } catch {
            /* already disconnected */
          }
        }
        clip = null
      })
    }

    if (mode.kind === "sweet") {
      // Sweet innocent mascot voice: bright airy presence + twinkling cloud shimmer.
      src.playbackRate.setValueAtTime(1.03 + mode.flavor * 0.012, t0)
      const hp = track(ac.createBiquadFilter())
      hp.type = "highpass"
      hp.frequency.value = 125
      hp.Q.value = 0.7
      const air = track(ac.createBiquadFilter())
      air.type = "highshelf"
      air.frequency.value = 6600
      air.gain.value = 3.5
      const dry = track(ac.createGain())
      dry.gain.value = 0.96
      const shimD = track(ac.createDelay(0.05))
      shimD.delayTime.value = 0.018
      const shimLP = track(ac.createBiquadFilter())
      shimLP.type = "lowpass"
      shimLP.frequency.value = 5600
      const shimG = track(ac.createGain())
      shimG.gain.value = 0.15

      src.connect(hp)
      hp.connect(air)
      air.connect(analyser)
      analyser.connect(dry).connect(ac.destination)
      analyser.connect(shimD).connect(shimLP).connect(shimG).connect(ac.destination)
      src.onended = release
      src.start(t0)
    } else {
      // The mask slips mid-sentence: the tape stops dead for the freeze, then the voice comes back
      // bending DOWN (1.03 -> 0.70) over a detuned lower-octave shadow (0.62x, bandpass +
      // ring-shimmer + haunted stereo delay), all keyed to the slip, not to the clip's length.
      const dur = Math.max(0.6, audio.duration)
      const tFreeze = t0 + mode.at
      const duck = mode.freeze > 0 ? 0.025 : 0
      const tWarp = tFreeze + mode.freeze
      const bufAtWarp = Math.min(dur - 0.05, (mode.at + duck) * 1.03)
      const tBendEnd = tWarp + Math.max(0.35, (dur - bufAtWarp) * 0.45)

      src.playbackRate.setValueAtTime(1.03, t0)
      src.playbackRate.setValueAtTime(1.03, tFreeze)
      if (mode.freeze > 0) src.playbackRate.setValueAtTime(0.0001, tFreeze + duck)
      src.playbackRate.setValueAtTime(1.03, tWarp)
      src.playbackRate.exponentialRampToValueAtTime(0.7, tBendEnd)

      const hp = track(ac.createBiquadFilter())
      hp.type = "highpass"
      hp.frequency.value = 105
      hp.Q.value = 0.7

      const throat = track(ac.createBiquadFilter())
      throat.type = "peaking"
      throat.frequency.value = 740
      throat.Q.value = 1.35
      throat.gain.setValueAtTime(0, t0)
      throat.gain.setValueAtTime(0, tWarp)
      throat.gain.linearRampToValueAtTime(4.5, tBendEnd)

      const air = track(ac.createBiquadFilter())
      air.type = "highshelf"
      air.frequency.value = 6500
      air.gain.setValueAtTime(3.2, t0)
      air.gain.setValueAtTime(3.2, tWarp)
      air.gain.linearRampToValueAtTime(-4.8, tBendEnd)

      const mainGain = track(ac.createGain())
      mainGain.gain.setValueAtTime(0.94, t0)
      if (mode.freeze > 0) {
        mainGain.gain.setValueAtTime(0.94, tFreeze)
        mainGain.gain.linearRampToValueAtTime(0.0001, tFreeze + duck)
        mainGain.gain.setValueAtTime(0.0001, tWarp)
        mainGain.gain.linearRampToValueAtTime(0.94, tWarp + 0.02)
      }

      // Cute initial cloud shimmer that yields to the haunted stereo delay at the slip
      const shimD = track(ac.createDelay(0.05))
      shimD.delayTime.value = 0.018
      const shimLP = track(ac.createBiquadFilter())
      shimLP.type = "lowpass"
      shimLP.frequency.value = 5400
      const shimG = track(ac.createGain())
      shimG.gain.setValueAtTime(0.14, t0)
      shimG.gain.setValueAtTime(0.14, tWarp)
      shimG.gain.linearRampToValueAtTime(0.02, tBendEnd)

      // Lower-octave ghostly shadow voice, syllable-locked to where the tape resumes
      const shadowSrc = track(ac.createBufferSource())
      sources.push(shadowSrc)
      shadowSrc.buffer = audio
      shadowSrc.playbackRate.setValueAtTime(0.62, tWarp)
      shadowSrc.detune.setValueAtTime(-18, tWarp)

      const shadowBP = track(ac.createBiquadFilter())
      shadowBP.type = "bandpass"
      shadowBP.frequency.value = 880
      shadowBP.Q.value = 0.9

      const shadowGain = track(ac.createGain())
      shadowGain.gain.setValueAtTime(0.0001, t0)
      shadowGain.gain.setValueAtTime(0.0001, tWarp)
      shadowGain.gain.linearRampToValueAtTime(0.48, tWarp + 0.22)

      // Bipolar 33 Hz ring-shimmer on the dark whisper
      const ringOsc = track(ac.createOscillator())
      sources.push(ringOsc)
      ringOsc.type = "sine"
      ringOsc.frequency.setValueAtTime(33, tWarp)
      const ringDepth = track(ac.createGain())
      ringDepth.gain.value = 0.18
      const ringCarrier = track(ac.createGain())
      ringCarrier.gain.value = 0

      // Haunted stereo ping-pong / Haas delay
      const eerieBus = track(ac.createGain())
      eerieBus.gain.value = 1
      const postWarpSend = track(ac.createGain())
      postWarpSend.gain.setValueAtTime(0, t0)
      postWarpSend.gain.setValueAtTime(0, tWarp)
      postWarpSend.gain.linearRampToValueAtTime(0.32, tWarp + 0.24)

      const delayLP = track(ac.createBiquadFilter())
      delayLP.type = "lowpass"
      delayLP.frequency.value = 2350
      const delayL = track(ac.createDelay(0.2))
      delayL.delayTime.value = 0.037
      const delayR = track(ac.createDelay(0.2))
      delayR.delayTime.value = 0.063
      const fbGain = track(ac.createGain())
      fbGain.gain.value = 0.28
      const panL = track(ac.createStereoPanner())
      panL.pan.value = -0.74
      const panR = track(ac.createStereoPanner())
      panR.pan.value = 0.74
      const wetGain = track(ac.createGain())
      wetGain.gain.setValueAtTime(0.0001, t0)
      wetGain.gain.setValueAtTime(0.0001, tWarp)
      wetGain.gain.linearRampToValueAtTime(0.36, tWarp + 0.24)

      const dry = track(ac.createGain())
      dry.gain.value = 0.94

      src.connect(hp)
      hp.connect(throat)
      throat.connect(air)
      air.connect(mainGain)
      mainGain.connect(analyser)
      mainGain.connect(postWarpSend).connect(eerieBus)

      shadowSrc.connect(shadowBP)
      shadowBP.connect(shadowGain)
      shadowGain.connect(analyser)
      shadowGain.connect(eerieBus)

      ringOsc.connect(ringDepth).connect(ringCarrier.gain)
      shadowBP.connect(ringCarrier)
      ringCarrier.connect(eerieBus)

      eerieBus.connect(delayLP)
      delayLP.connect(delayL).connect(panL).connect(wetGain)
      delayLP.connect(delayR).connect(panR).connect(wetGain)
      delayR.connect(fbGain).connect(delayLP)
      wetGain.connect(ac.destination)

      analyser.connect(dry).connect(ac.destination)
      analyser.connect(shimD).connect(shimLP).connect(shimG).connect(ac.destination)

      src.onended = () => {
        if (clip !== self) return
        const endNow = ac.currentTime
        shadowGain.gain.cancelScheduledValues(endNow)
        shadowGain.gain.setValueAtTime(Math.max(0.0001, shadowGain.gain.value), endNow)
        shadowGain.gain.exponentialRampToValueAtTime(0.0001, endNow + 0.26)
        wetGain.gain.cancelScheduledValues(endNow)
        wetGain.gain.setValueAtTime(Math.max(0.0001, wetGain.gain.value), endNow)
        wetGain.gain.exponentialRampToValueAtTime(0.0001, endNow + 0.28)
        void wait(290).then(() => {
          for (const s of sources) {
            s.onended = null
            try {
              s.stop()
            } catch {
              /* already stopped */
            }
          }
          release()
        })
      }

      src.start(t0)
      shadowSrc.start(tWarp, bufAtWarp)
      ringOsc.start(tWarp)
    }

    clip = self
    syncListen()
  }

  // ── The card ──

  function place() {
    if (!bubble.hasAttribute("data-show")) return
    const s = slot.getBoundingClientRect()
    const vw = document.documentElement.clientWidth
    const margin = 10, gap = 12, overhang = 13
    const baseLeft = s.left - 8
    const left = Math.max(margin, baseLeft)
    const setRoom = (room: number) => bubble.style.setProperty("--hm-room", `${Math.max(180, Math.floor(room))}px`)
    setRoom(Math.min(320, vw - 48, vw - margin - left))
    let w = bubble.offsetWidth, h = bubble.offsetHeight
    // Never slide under the corner controls (tools / sound) sharing the card's band.
    const corner = document.querySelector(".bs-corner")?.getBoundingClientRect()
    if (corner && corner.width > 0) {
      const top = s.top - gap - h - overhang
      if (corner.bottom > top && corner.top < s.top - gap && corner.left < left + w + 8 && corner.right > left) {
        setRoom(corner.left - 10 - left)
        w = bubble.offsetWidth
        h = bubble.offsetHeight
      }
    }
    let dx = left - baseLeft
    if (baseLeft + dx + w > vw - margin) dx -= baseLeft + dx + w - (vw - margin)
    const top = s.top - gap - h - overhang
    const dy = Math.min(28, Math.max(0, 6 - top))
    bubble.style.setProperty("--hm-dx", `${Math.round(dx)}px`)
    bubble.style.setProperty("--hm-dy", `${Math.round(dy)}px`)
  }
  const sizes = new ResizeObserver(() => place())
  sizes.observe(bubble)

  function look(persona: Persona, tag: string, mood?: Mood) {
    if (persona === "cursed") bubble.setAttribute("data-creepy", "1")
    else bubble.removeAttribute("data-creepy")
    if (mood) bubble.setAttribute("data-mood", mood)
    else bubble.removeAttribute("data-mood")
    tagEl.textContent = tag
    caretEl.textContent = persona === "cursed" ? "▼" : "▾"
  }

  function page(text: string) {
    typedEl.textContent = ""
    ghostEl.textContent = text
    srEl.textContent = text
    bubble.removeAttribute("data-done")
    place()
  }

  function open() {
    dream(false)
    const was = bubble.hasAttribute("data-show")
    bubble.setAttribute("data-show", "")
    place()
    if (!was && !reduced()) {
      bubble.animate(
        [
          { scale: "0.84", opacity: 0 },
          { scale: "1.04", opacity: 1, offset: 0.6 },
          { scale: "1", opacity: 1 },
        ],
        { duration: 260, easing: "cubic-bezier(0.22, 1.4, 0.36, 1)" },
      )
    }
  }

  function dropChoices() {
    choicesEl?.remove()
    choicesEl = null
  }

  function close() {
    bubble.removeAttribute("data-show")
    bubble.removeAttribute("data-done")
    bubble.removeAttribute("data-freeze")
    dropChoices()
  }

  /** A fresh line: cancels whatever she was saying and claims the card. */
  function begin(ac: AudioContext | null): number {
    const t = ++ticket
    clearTimers()
    stopAudio()
    dropChoices()
    badge.remove()
    bubble.removeAttribute("data-freeze")
    bubble.removeAttribute("data-pause")
    bubble.removeAttribute("data-crowned")
    flowAc = ac
    return t
  }

  async function typeOut(t: number, text: string, persona: Persona, delays: readonly number[], style: VoiceStyle = "chirp") {
    const chars = [...text]
    const question = text.trimEnd().endsWith("?")
    typing = true
    syncListen()
    // An absolute timeline, not a sleep per letter: a janky frame types the letters it owes at once,
    // so the words stay locked to the clip (and to its scheduled freeze).
    const start = performance.now()
    let shown = 0, due = 0, letters = 0
    while (shown < chars.length) {
      if (t !== ticket) return false
      const elapsed = performance.now() - start
      let voiced = -1
      while (shown < chars.length && due <= elapsed) {
        if (/[a-z0-9]/i.test(chars[shown]!)) letters++
        voiced = shown
        due += delays[shown] ?? 40
        shown++
      }
      if (voiced >= 0) {
        typedEl.textContent = chars.slice(0, shown).join("")
        ghostEl.textContent = chars.slice(shown).join("")
        speakChar(chars[voiced]!, letters, persona, style, question && voiced >= chars.length - 4)
      }
      await wait(Math.max(0, due - (performance.now() - start)))
    }
    if (t !== ticket) return false
    typing = false
    syncListen()
    return true
  }

  /** The 220ms mask-slip: the words stop dead, rot, and the card snaps into its other self. */
  async function slip(t: number, tag: string, mood?: Mood) {
    bubble.removeAttribute("data-done")
    bubble.setAttribute("data-freeze", "")
    await wait(FREEZE_MS - 80)
    if (t !== ticket) return false
    const frozen = typedEl.textContent ?? ""
    const tagWas = tagEl.textContent ?? ""
    for (const amount of [0.22, 0.5]) {
      typedEl.textContent = corrupt(frozen, amount)
      tagEl.textContent = corrupt(tagWas, amount + 0.15)
      await wait(40)
      if (t !== ticket) return false
    }
    const ac = live()
    if (ac) glitch(ac)
    bubble.removeAttribute("data-freeze")
    look("cursed", tag, mood)
    if (!reduced()) {
      bubble.animate(
        [
          { transform: "translateX(-3px) skewX(-7deg)", filter: "contrast(1.7) hue-rotate(-14deg)" },
          { transform: "translateX(2px) skewX(3deg)", filter: "contrast(1.3)", offset: 0.45 },
          { transform: "none", filter: "none" },
        ],
        { duration: 210, easing: "steps(4, end)" },
      )
    }
    return true
  }

  /** ...and back to cream for the punchline. */
  function unslip(tag = SWEET_TAG, mood?: Mood) {
    const ac = live()
    if (ac) tick(ac, 0.022)
    look("sweet", tag, mood)
    if (!reduced()) {
      bubble.animate([{ scale: "0.94" }, { scale: "1.03", offset: 0.55 }, { scale: "1" }], {
        duration: 240,
        easing: "cubic-bezier(0.22, 1.4, 0.36, 1)",
      })
    }
  }

  function unlock(secret: Secret) {
    if (progress.found.has(secret)) return
    progress.found.add(secret)
    badge.textContent = `✦ secret ${progress.found.size}/5 unlocked!`
    bubble.append(badge)
  }

  async function settle(t: number, hold: number) {
    bubble.setAttribute("data-done", "")
    if (clip) await clip.done
    if (t !== ticket) return
    const finale = progress.found.size === 5 && !progress.crowned
    await wait(finale ? 1450 : hold)
    if (t !== ticket) return
    if (!finale) return close()
    progress.crowned = true
    const next = begin(passiveAc())
    bubble.setAttribute("data-crowned", "")
    hearts(true)
    hooks.hop()
    await runBeat(next, { tag: GOLD_TAG, mood: "golden", say: "100% COMPILER GREMLIN · ZERO UNSAFE" })
  }

  const holdFor = (text: string) => 1500 + 26 * text.length

  async function runBeat(t: number, beat: Beat, flavor = 0) {
    const persona = beat.cursed ? "cursed" : "sweet"
    const style = beat.mood === "whisper" ? "whisper" : "chirp"
    look(persona, beat.tag ?? SWEET_TAG, beat.mood)
    page(beat.say)
    open()
    let delays = cadence(beat.say, persona)
    const ac = flowAc
    const audio = ac && beat.clip ? await clipWithin(ac, beat.clip, 650) : null
    if (t !== ticket) return
    if (ac && audio) {
      const spoken = audio.duration / 1.03
      if (beat.cursed) {
        startClip(ac, audio, { kind: "slip", at: 0.05, freeze: 0 })
      } else if (beat.slip) {
        // The freeze must land while the clip still has breath left to bend.
        delays = fitDelays(delays, Math.min(total(delays), Math.max(0.5, spoken - 0.9) * 1000), 0.4, 1)
        startClip(ac, audio, { kind: "slip", at: total(delays) / 1000, freeze: FREEZE_MS / 1000 })
      } else {
        delays = fitDelays(delays, spoken * 820)
        startClip(ac, audio, { kind: "sweet", flavor })
      }
    }
    prefetch()
    if (!(await typeOut(t, beat.say, persona, delays, style))) return
    let last = beat.say
    if (beat.slip) {
      if (!(await slip(t, beat.slip.tag, beat.slip.mood))) return
      page(beat.slip.text)
      const voice = beat.slip.mood === "whisper" ? "whisper" : "chirp"
      if (!(await typeOut(t, beat.slip.text, "cursed", cadence(beat.slip.text, "cursed"), voice))) return
      last = beat.slip.text
      bubble.setAttribute("data-done", "")
      if (beat.slip.punch) {
        await wait(1100)
        if (t !== ticket) return
        unslip(LOVE_TAG)
        page(beat.slip.punch)
        if (!(await typeOut(t, beat.slip.punch, "sweet", cadence(beat.slip.punch, "sweet")))) return
        last = beat.slip.punch
      }
    }
    if (beat.choice) {
      openChoice(t, beat.choice)
      return
    }
    await settle(t, beat.mood === "golden" ? 3600 : holdFor(last))
  }

  function prefetch() {
    const ac = flowAc
    if (!ac) return
    const next = beatAt(progress.taps)
    if (next.clip) void load(ac, next.clip).catch(() => {})
  }

  // ── Rigged visual-novel choices ──

  function openChoice(t: number, choice: Choice) {
    const [positive, negative] = ANSWERS[choice]
    const dodges = choice === "promise" || choice === "path"
    const row = document.createElement("span")
    row.className = "hm-phrase-choices"
    row.title = ""
    const yes = document.createElement("button")
    yes.type = "button"
    yes.className = "hm-choice hm-choice-yes"
    yes.textContent = `[ ${positive} ]`
    yes.setAttribute("aria-label", dodges ? "yes" : positive)
    const no = document.createElement("button")
    no.type = "button"
    no.className = "hm-choice hm-choice-no"
    no.textContent = `[ ${negative} ]`
    no.setAttribute("aria-label", negative)
    row.append(yes, no)
    textEl.after(row)
    choicesEl = row
    bubble.setAttribute("data-done", "")
    place()

    let dodged = false
    let mutated = false
    let mutatedAt = 0
    let patience = 0
    const arm = () => {
      if (t !== ticket) return
      clearTimeout(patience)
      timers.delete(patience)
      patience = window.setTimeout(() => {
        timers.delete(patience)
        if (t === ticket) void ignored()
      }, 9000)
      timers.add(patience)
    }
    const guard = (e: Event) => {
      e.preventDefault()
      e.stopPropagation()
    }
    const attempt = () => {
      if (t !== ticket || mutated) return
      arm()
      if (dodges && !dodged && !reduced()) {
        dodged = true
        dodge(yes, no, row)
      } else {
        mutated = true
        mutatedAt = performance.now()
        void mutate(t, no, choice).then(arm)
      }
    }
    yes.addEventListener("click", e => {
      guard(e)
      if (t === ticket && !bubble.hasAttribute("data-pause")) void answered(choice, mutated)
    })
    no.addEventListener("click", e => {
      guard(e)
      // The click that rides in on the hover which cracked it doesn't count: let it say "wrong answer~".
      if (mutated) {
        if (t === ticket && choice !== "gc" && performance.now() - mutatedAt > 700) void answered(choice, true)
      } else attempt()
    })
    no.addEventListener("pointerenter", e => {
      if (e.pointerType === "mouse" && (dodges || choice === "race" || choice === "stars")) attempt()
    })
    row.addEventListener("keydown", e => e.stopPropagation())
    arm()
  }

  /** First try at [ no ]: it hops over [ yes ♡ ] and they trade places. */
  function dodge(yes: HTMLElement, no: HTMLElement, row: HTMLElement) {
    const hop = yes.offsetWidth + 8
    const back = no.offsetWidth + 8
    const leap = no.animate(
      [
        { transform: "translate(0, 0) rotate(0deg)" },
        { transform: `translate(${-hop / 2}px, -14px) rotate(-14deg)`, offset: 0.45 },
        { transform: `translate(${-hop}px, 0) rotate(0deg)` },
      ],
      { duration: 320, easing: "cubic-bezier(0.3, 1.4, 0.5, 1)", fill: "forwards" },
    )
    const shuffle = yes.animate([{ transform: "translateX(0)" }, { transform: `translateX(${back}px)` }], {
      duration: 320,
      easing: "cubic-bezier(0.3, 1.3, 0.5, 1)",
      fill: "forwards",
    })
    // Land for real: swap them in the row so layout (not stale offsets) owns their places when
    // [ no ] later grows into [ YES † ].
    leap.onfinish = () => {
      leap.cancel()
      shuffle.cancel()
      if (no.parentElement === row) row.insertBefore(no, yes)
    }
    const note = document.createElement("span")
    note.className = "hm-nicetry"
    note.textContent = "nice try~"
    row.appendChild(note)
    note.animate(
      [
        { opacity: 0, transform: "translateY(4px) scale(0.7)" },
        { opacity: 1, transform: "translateY(-2px) scale(1.08)", offset: 0.25 },
        { opacity: 1, transform: "translateY(-3px) scale(1)", offset: 0.8 },
        { opacity: 0, transform: "translateY(-8px) scale(0.96)" },
      ],
      { duration: 1300, easing: "ease-out", fill: "forwards" },
    ).onfinish = () => note.remove()
    const ac = live() ?? passiveAc()
    if (ac) for (let i = 0; i < 3; i++) chirp(ac, "aei"[i]!, i === 2, i * 0.075, 0.9)
  }

  /** The GC joke freezes just this frame of dialogue; the page stays responsive. */
  async function pause(t: number, label: string, ms: number) {
    bubble.setAttribute("data-freeze", "")
    bubble.dataset.pause = label
    await wait(ms)
    if (t !== ticket) return false
    bubble.removeAttribute("data-freeze")
    bubble.removeAttribute("data-pause")
    return true
  }

  async function mutate(t: number, no: HTMLElement, choice: Choice) {
    const ac = flowAc ?? passiveAc()
    flowAc = ac
    if (choice === "gc") {
      if (!(await pause(t, "[ GC PAUSE: 412ms... ]", 600))) return
      const next = begin(ac)
      unlock("choice")
      hooks.hop()
      await runBeat(next, { say: "see how gross that felt?!", tag: LOVE_TAG, mood: "love" })
      return
    }

    let line = "wrong answer~ 'static only."
    let label = "YES †"
    let tag = "BORROW_CHECKER"
    if (choice === "race") {
      label = "unsafe {}"
      line = "nice try~ 0 unsafe in this house!"
    } else if (choice === "root") {
      label = "uid=0 ♡"
      tag = "HEMO.ERR [EACCES]"
      line = "permission denied? cute. retrying as uid 0..."
    } else if (choice === "stars") {
      label = "★★★★★"
    } else {
      for (const frame of ["[ n̷o ]", "[ ▓▒ ]", "[ Y̷E̷S ]"]) {
        no.textContent = frame
        await wait(reduced() ? 1 : 55)
        if (t !== ticket) return
      }
    }
    no.textContent = `[ ${label} ]`
    no.setAttribute("data-mutated", "")
    no.setAttribute("aria-label", label)
    if (choice === "stars") {
      if (ac) tink(ac)
      hearts()
      return
    }
    if (!(await slip(t, tag))) return
    page(line)
    if (choice === "promise" || choice === "path") {
      const audio = ac ? await clipWithin(ac, WRONG_ANSWER_CLIP, 400) : null
      if (t !== ticket) return
      if (ac && audio && !clip) startClip(ac, audio, { kind: "slip", at: 0.05, freeze: 0 })
    }
    if (!(await typeOut(t, line, "cursed", cadence(line, "cursed")))) return
    bubble.setAttribute("data-done", "")
  }

  function hearts(shower = false) {
    if (reduced()) return
    const glyphs = ["♥", "♡", "✦", "♥", "★", "♡", "✦", "♥"]
    const colors = ["#ff4f86", "#ff8fb1", "#ffc94d", "#ff6f98", "#ffe6a3", "#ff4f86", "#cdb8ff", "#ff8fb1"]
    if (shower) glyphs.push(...glyphs)
    glyphs.forEach((g, i) => {
      const el = document.createElement("i")
      el.className = "hm-phrase-heart"
      el.setAttribute("aria-hidden", "true")
      el.textContent = g
      el.style.color = colors[i % colors.length]!
      const host = shower ? slot : bubble
      host.appendChild(el)
      const angle = -Math.PI / 2 + ((i + 0.5) / glyphs.length - 0.5) * Math.PI * 1.5
      const r = (shower ? 68 : 46) + Math.random() * 30
      el.animate(
        [
          { transform: "translate(-50%, -50%) scale(0.3)", opacity: 0 },
          { transform: `translate(calc(-50% + ${Math.cos(angle) * r * 0.6}px), calc(-50% + ${Math.sin(angle) * r * 0.6}px)) scale(1.25)`, opacity: 1, offset: 0.3 },
          { transform: `translate(calc(-50% + ${Math.cos(angle) * r}px), calc(-50% + ${Math.sin(angle) * r + 10}px)) scale(0.8) rotate(${(i % 2 ? 1 : -1) * 30}deg)`, opacity: 0 },
        ],
        { duration: 900 + i * 30, delay: shower ? i * 55 : 0, easing: "cubic-bezier(0.2, 0.8, 0.3, 1)", fill: "both" },
      ).onfinish = () => el.remove()
    })
  }

  async function answered(choice: Choice, cursedYes: boolean) {
    const t = begin(gestureAc() ?? passiveAc())
    unlock("choice")
    const line = cursedYes && choice === "promise" ? "yay!! our lifetimes are bound now~ ♡" : ANSWERS[choice][2]
    unslip("HEMO-CHAN ♥", "love")
    page(line)
    open()
    hooks.hop()
    playSfx("copy")
    hearts()
    if (!(await typeOut(t, line, "sweet", cadence(line, "sweet")))) return
    if (choice === "path") {
      if (!(await slip(t, "BORROW_CHECKER"))) return
      const warning = "warning: soul moved into closure"
      page(warning)
      if (!(await typeOut(t, warning, "cursed", cadence(warning, "cursed")))) return
    }
    await settle(t, 2200)
  }

  async function ignored() {
    const t = begin(flowAc && flowAc.state === "running" ? flowAc : passiveAc())
    const line = "...I'll take that as a yes~ ♡"
    unslip("HEMO-CHAN ♥", "love")
    page(line)
    if (!(await typeOut(t, line, "sweet", cadence(line, "sweet")))) return
    await settle(t, 1700)
  }

  // ── Taps ──

  async function tap() {
    if (disposed || hooks.music() || bubble.hasAttribute("data-pause")) return
    const index = progress.taps++
    const beat = beatAt(index)
    let ac = gestureAc()
    const t = begin(ac)
    if (index === ARC.length) {
      unlock("god")
      if (ac) glitch(ac)
    }
    if (ac && ac.state !== "running") {
      await Promise.race([ac.resume().catch(() => {}), wait(250)])
      if (t !== ticket) return
      if ((ac.state as AudioContextState) !== "running") ac = null
      flowAc = ac
    }
    await runBeat(t, beat, (index % 3) - 1)
  }

  // ── Fourth wall: she notices the page (throttled, quiet during music, gone on dispose) ──

  const bornAt = performance.now()
  let lastCopy = -1e9
  let lastEdge = -1e9
  let lastY = -1
  const ready = () => !disposed && document.visibilityState === "visible" && hooks.visible() && !hooks.music()
  const canReact = () => ready() && !bubble.hasAttribute("data-show")
  let keys = ""

  function reaction(beat: Beat, secret?: Secret) {
    if (!ready()) return
    const t = begin(gestureAc())
    if (secret) unlock(secret)
    if (beat.mood === "golden") {
      hooks.hop()
      hearts(true)
      playSfx("copy")
    }
    void runBeat(t, beat)
  }

  function moon() {
    reaction({
      say: "WAIT— DON'T LOOK AT THE MOON'S BACK SIDE!!",
      slip: { tag: "...", mood: "whisper", text: "it saw you." },
    }, "moon")
  }

  function jackpot() {
    reaction({ say: "YOU SPELLED MY TRUE NAME!! ♡", tag: GOLD_TAG, mood: "golden" }, "name")
  }

  let scolds = 0
  /** A captive sticker was caught whispering: sweet first, then her other self, then sweet again. */
  function captiveCaught(event: Event) {
    const detail = (event as CustomEvent<{ nick?: string; heard?: boolean } | null>).detail
    if (!ready()) return
    if (detail) detail.heard = true
    const nick = detail?.nick ?? "sweetie"
    reaction({
      say: `${nick}~ ♡ what are we whispering about?`,
      slip: {
        tag: "BLOOD_GOD †",
        mood: "awakened",
        text: CAPTIVE_SCOLDS[scolds++ % CAPTIVE_SCOLDS.length]!,
        punch: `${nick}~ back to smiling on the border, please? ♡`,
      },
    })
  }

  async function stopWorld() {
    const t = begin(gestureAc())
    unlock("word")
    look("cursed", "COMP_WARN", "glitch-amber")
    page("STOP-THE-WORLD")
    open()
    if (await pause(t, "STOP-THE-WORLD", 280)) {
      await runBeat(t, { say: "ew!! don't say the G-word here!!" })
    }
  }

  function onKey(e: KeyboardEvent) {
    if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey || e.repeat || e.defaultPrevented ||
        (e.target instanceof Element && e.target.closest("input,textarea,select,[contenteditable],[role=textbox]")) ||
        !ready()) {
      keys = ""
      return
    }
    if (!/^[a-z]$/i.test(e.key)) {
      if (e.key !== "Shift") keys = ""
      return
    }
    keys = (keys + e.key.toLowerCase()).slice(-10)
    if (keys.endsWith("unsafe")) {
      reaction({ tag: "BORROW_CHECKER", say: "ILLEGAL KEYWORD `unsafe` DETECTED. PURGING KEYBOARD.", cursed: true }, "word")
      if (flowAc) glitch(flowAc)
      if (!reduced()) bubble.animate([{ filter: "brightness(2.5)", boxShadow: "0 0 60px 18px #ff1749" }, {}], { duration: 330 })
    } else if (keys.endsWith("hemo")) {
      reaction({ tag: GOLD_TAG, mood: "golden", say: "you called?! hi hi hi!! ♡" }, "word")
    } else if (keys.endsWith("gc")) void stopWorld()
  }

  // A run can start in the middle of a slip, a GC pause, or a question.
  function hushForMusic() {
    if (!hooks.music()) return
    keys = ""
    begin(null)
    close()
    dream(false)
  }
  const stage = new MutationObserver(hushForMusic)
  stage.observe(document.documentElement, { attributes: true, attributeFilter: ["data-rqfx"] })

  async function copied(ac: AudioContext | null) {
    const t = begin(ac)
    const first = "yay!! put me in your PATH!!"
    look("sweet", SWEET_TAG)
    page(first)
    open()
    hooks.hop()
    if (!(await typeOut(t, first, "sweet", cadence(first, "sweet")))) return
    await wait(420)
    if (t !== ticket) return
    if (!(await slip(t, "HEMO.ERR [E0666]"))) return
    const second = "$ chmod +x /dev/soul"
    page(second)
    if (!(await typeOut(t, second, "cursed", cadence(second, "cursed")))) return
    await settle(t, 1300)
  }
  function noticeCopy(gesture: boolean) {
    const now = performance.now()
    if (now - lastCopy < 20000 || !canReact()) return
    lastCopy = now
    void copied(gesture ? gestureAc() : passiveAc())
  }
  function onCopyClick(e: MouseEvent) {
    const target = e.target
    if (!(target instanceof Element)) return
    if (target.closest(".bs-copy, [data-copy]")) noticeCopy(true)
  }
  function onCopy() {
    noticeCopy(false)
  }

  async function peek() {
    const t = begin(passiveAc())
    const line = "wait... where are you going?"
    look("sweet", "HEMO-CHAN …", "hush")
    page(line)
    open()
    if (!(await typeOut(t, line, "sweet", fitDelays(cadence(line, "sweet"), total(cadence(line, "sweet")) * 1.35, 1, 1.5), "whisper"))) return
    await settle(t, 1900)
  }
  function onEdge(e: MouseEvent) {
    const y = e.clientY
    const rising = lastY >= 0 && y < lastY
    lastY = y
    if (!rising || y > 6) return
    const now = performance.now()
    if (now - bornAt < 12000 || now - lastEdge < 45000 || !canReact()) return
    lastEdge = now
    void peek()
  }

  /** The sleepy puddle's dream: shown by the nap clock, never over a line she is saying. */
  function dream(on: boolean) {
    if (on && !canReact()) return
    if (on) dreamEl.setAttribute("data-show", "")
    else dreamEl.removeAttribute("data-show")
  }

  let muted = isSfxMuted()
  const unsubscribe = subscribeSfx(() => {
    const wasMuted = muted
    muted = isSfxMuted()
    if (wasMuted && !muted) reaction({ say: "hey!! you put me in a jar!!" })
    if (!sfxAudible()) {
      stopAudio()
      flowAc = null
    }
  })

  const { signal } = requests
  window.addEventListener("hemo:moon-peek", moon, { signal })
  window.addEventListener("hemo:true-name", jackpot, { signal })
  window.addEventListener("hemo:captive-caught", captiveCaught, { signal })
  document.addEventListener("keydown", onKey, { signal })
  document.addEventListener("click", onCopyClick, true)
  document.addEventListener("copy", onCopy)
  document.addEventListener("mousemove", onEdge, { passive: true })
  window.addEventListener("resize", place)

  function dispose() {
    if (disposed) return
    disposed = true
    ticket++
    clearTimers()
    requests.abort()
    unsubscribe()
    stopAudio()
    dropBus()
    noise = null
    document.removeEventListener("click", onCopyClick, true)
    document.removeEventListener("copy", onCopy)
    document.removeEventListener("mousemove", onEdge)
    window.removeEventListener("resize", place)
    stage.disconnect()
    sizes.disconnect()
    for (const animation of slot.getAnimations({ subtree: true })) animation.cancel()
    slot.querySelectorAll(".hm-phrase-heart").forEach(el => el.remove())
    bubble.remove()
    dreamEl.remove()
    releasePhraseStyles()
  }

  return { tap, dream, hushForMusic, dispose }
}
function speechMeter(slot: HTMLElement, progress: HemoProgress, hooks: HemoHooks) {
  let analyser: AnalyserNode | null = null
  let samples: Uint8Array<ArrayBuffer> = new Uint8Array(0)
  let bins: Uint8Array<ArrayBuffer> = new Uint8Array(0)
  let peak = 0.1
  let finale: AnalyserNode | null = null
  let tapped: AnalyserNode | null = null

  const voice = tapVoice(slot, progress, node => {
    tapped = node
    listen(tapped ?? finale)
  }, hooks)
  function onSpeech(event: Event) {
    const { speaking, analyser: node } = (event as CustomEvent<{ speaking: boolean; analyser: AnalyserNode | null }>).detail
    finale = speaking ? node : null
    if (!tapped) listen(finale)
  }
  function listen(node: AnalyserNode | null) {
    analyser = node
    if (!node) return
    if (samples.length !== node.fftSize) {
      samples = new Uint8Array(node.fftSize)
      bins = new Uint8Array(node.frequencyBinCount)
    }
    peak = 0.1
    node.maxDecibels = -10
  }
  function sample(dt: number): { active: number; amp: number; bright: number } {
    if (!analyser) return { active: 0, amp: 0, bright: -1 }
    analyser.getByteTimeDomainData(samples)
    let sum = 0
    for (let i = 0; i < samples.length; i++) sum += ((samples[i] - 128) / 128) ** 2
    const rms = Math.sqrt(sum / samples.length)
    peak = Math.max(0.045, peak * Math.exp(-dt * 1.5), rms)
    const amp = clamp01((rms - 0.008) / peak) ** 0.64

    analyser.getByteFrequencyData(bins)
    const hz = analyser.context.sampleRate / analyser.fftSize
    let energy = 0, moment = 0
    for (let i = 1; i < bins.length && i * hz < 6000; i++) {
      const weight = (bins[i] / 255) ** 6
      energy += weight
      moment += weight * i * hz
    }
    const bright = energy > 0 ? clamp01((moment / energy - 385) / 1060) : -1
    return { active: 1, amp, bright }
  }
  function dispose() {
    window.removeEventListener("hemo:speak", onSpeech)
    voice.dispose()
    analyser = tapped = finale = null
  }
  window.addEventListener("hemo:speak", onSpeech)
  return { tap: voice.tap, dream: voice.dream, hushForMusic: voice.hushForMusic, sample, dispose }
}

/**
 * Thin Canvas2D command-stream executor: replays the zero-copy `Float32Array` draw buffer emitted
 * by `blood_hemo_rig.wasm` (`site/wasm/hemo_rig.blood`). The rig owns all geometry and poses.
 */
export function replayHemoCommands(c: CanvasRenderingContext2D, cmds: Float32Array, len: number, awakened = false): void {
  let i = 0, previous = -1, eyeDepth = 0
  let iris: CanvasGradient | null = null
  while (i < len) {
    const op = cmds[i++] | 0
    switch (op) {
      case HEMO_CMD_SAVE:
        if (eyeDepth) eyeDepth++
        c.save()
        break
      case HEMO_CMD_RESTORE:
        if (eyeDepth && --eyeDepth === 0) iris = null
        c.restore()
        break
      case HEMO_CMD_TRANSLATE:
        c.translate(cmds[i++], cmds[i++])
        // emit_eye is the only face wrap with a horizontal gaze translation after its scale.
        // Tint that saved path (including the nested combo star) all the way to its restore.
        if (awakened && previous === HEMO_CMD_SCALE && cmds[i - 1] === 0) {
          eyeDepth = 1
          iris = c.createRadialGradient(0, 0, 0, 0, 0, 3.8)
          iris.addColorStop(0, "#fffad2")
          iris.addColorStop(0.43, "#ffbe28")
          iris.addColorStop(0.7, "#e50035")
          iris.addColorStop(1, "#69051b")
          c.shadowColor = "#ff123e"
          c.shadowBlur = 4
        }
        break
      case HEMO_CMD_ROTATE:
        c.rotate(cmds[i++])
        break
      case HEMO_CMD_SCALE:
        c.scale(cmds[i++], cmds[i++])
        break
      case HEMO_CMD_TRANSFORM:
        c.transform(cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        break
      case HEMO_CMD_ALPHA:
        c.globalAlpha = cmds[i++]
        break
      case HEMO_CMD_BEGIN:
        c.beginPath()
        break
      case HEMO_CMD_MOVE:
        c.moveTo(cmds[i++], cmds[i++])
        break
      case HEMO_CMD_LINE:
        c.lineTo(cmds[i++], cmds[i++])
        break
      case HEMO_CMD_QUAD:
        c.quadraticCurveTo(cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        break
      case HEMO_CMD_BEZIER:
        c.bezierCurveTo(cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        break
      case HEMO_CMD_ELLIPSE:
        c.ellipse(cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++], 0, TAU)
        break
      case HEMO_CMD_ARC:
        c.arc(cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        break
      case HEMO_CMD_CLOSE:
        c.closePath()
        break
      case HEMO_CMD_CLIP:
        c.clip()
        break
      case HEMO_CMD_FILL_RGBA:
        c.fillStyle = iris ?? rgbaCss(cmds[i], cmds[i + 1], cmds[i + 2], cmds[i + 3])
        i += 4
        c.fill()
        break
      case HEMO_CMD_FILL_RADIAL_GRAD: {
        const g = c.createRadialGradient(cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        const stops = cmds[i++] | 0
        for (let s = 0; s < stops; s++) {
          g.addColorStop(cmds[i++], rgbaCss(cmds[i++], cmds[i++], cmds[i++], cmds[i++]))
        }
        c.fillStyle = g
        c.fill()
        break
      }
      case HEMO_CMD_FILL_LINEAR_GRAD: {
        const g = c.createLinearGradient(cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        const stops = cmds[i++] | 0
        for (let s = 0; s < stops; s++) {
          g.addColorStop(cmds[i++], rgbaCss(cmds[i++], cmds[i++], cmds[i++], cmds[i++]))
        }
        c.fillStyle = g
        c.fill()
        break
      }
      case HEMO_CMD_FILL_RECT_LINEAR_GRAD: {
        const rx = cmds[i++], ry = cmds[i++], rw = cmds[i++], rh = cmds[i++]
        const g = c.createLinearGradient(cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        const stops = cmds[i++] | 0
        for (let s = 0; s < stops; s++) {
          g.addColorStop(cmds[i++], rgbaCss(cmds[i++], cmds[i++], cmds[i++], cmds[i++]))
        }
        c.fillStyle = g
        c.fillRect(rx, ry, rw, rh)
        break
      }
      case HEMO_CMD_SET_STROKE_RGBA:
        c.strokeStyle = iris ?? rgbaCss(cmds[i], cmds[i + 1], cmds[i + 2], cmds[i + 3])
        i += 4
        c.lineWidth = cmds[i++]
        break
      case HEMO_CMD_STROKE:
        c.stroke()
        break
      case HEMO_CMD_STROKE_RGBA:
        c.strokeStyle = rgbaCss(cmds[i++], cmds[i++], cmds[i++], cmds[i++])
        c.lineWidth = cmds[i++]
        c.stroke()
        break
      default:
        return
    }
    previous = op
  }
}

export function mountHemoCharacter(slot: HTMLElement, progress: HemoProgress) {
  const canvas = document.createElement("canvas")
  canvas.setAttribute("aria-hidden", "true")
  slot.appendChild(canvas)
  const c = canvas.getContext("2d")!
  const reduced = matchMedia("(prefers-reduced-motion: reduce)")
  const voice = speechMeter(slot, progress, {
    hop() {
      if (disposed || reduced.matches) return
      const nowSec = performance.now() * 0.001
      if (rig) rig.tap(nowSec)
      else pendingTaps.push(nowSec)
    },
    visible: () => visible,
    music: () => idolActive > 0 || document.documentElement.hasAttribute("data-rqfx"),
  })

  let size = canvas.clientWidth, visible = true
  const ro = new ResizeObserver(([entry]) => { size = entry.contentRect.width })
  const io = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting })
  ro.observe(canvas)
  io.observe(slot)

  const seed = ((Math.random() * 0xffff_fffe) >>> 0) + 1
  let rig: HemoRigWasm | null = peekHemoRigWasm(seed)
  const pendingTaps: number[] = []
  let idolActive = 0, idolBeatPhase = 0, idolEnergy = 0
  let dirty = true
  let disposed = false

  function onIdol(event: Event) {
    const d = (
      event as CustomEvent<{
        active?: boolean | number
        beatPhase?: number
        beat_phase?: number
        energy?: number
      } | null>
    ).detail
    if (!d) {
      idolActive = 0
      idolBeatPhase = 0
      idolEnergy = 0
    } else {
      const wasActive = idolActive
      idolActive = d.active ? 1 : 0
      if (!wasActive && idolActive) voice.hushForMusic()
      idolBeatPhase =
        typeof d.beatPhase === "number"
          ? d.beatPhase
          : typeof d.beat_phase === "number"
            ? d.beat_phase
            : idolBeatPhase
      idolEnergy = typeof d.energy === "number" ? d.energy : idolActive ? 0.85 : 0
    }
    if (rig) rig.setIdol(idolActive, idolBeatPhase, idolEnergy)
    dirty = true
  }

  if (!rig) {
    void loadHemoRigWasm(seed).then(loaded => {
      if (disposed) return
      rig = loaded
      if (idolActive) rig.setIdol(idolActive, idolBeatPhase, idolEnergy)
      for (const t of pendingTaps) rig.tap(t)
      pendingTaps.length = 0
      dirty = true
    }).catch(() => { /* offline fallback leaves caption active */ })
  }

  let ptrDx = 0, ptrDy = 0, ptrNear = 0, ptrHover = false
  function look(e: PointerEvent) {
    if (!visible || reduced.matches || e.pointerType === "touch") return
    const r = slot.getBoundingClientRect()
    if (r.width <= 0) return
    ptrDx = e.clientX - r.left - r.width / 2
    ptrDy = e.clientY - r.top - r.height * 0.57
    const distance = Math.hypot(ptrDx, ptrDy) / r.width
    ptrNear = ease01((1.85 - distance) / 1.14)
    ptrHover = true
  }
  function relax() {
    ptrDx = ptrDy = ptrNear = 0
    ptrHover = false
  }

  function delight(e: MouseEvent) {
    e.preventDefault()
    e.stopPropagation()
    lastTapAt = performance.now()
    void voice.tap()
    dirty = true
    if (reduced.matches) return
    const nowSec = performance.now() * 0.001
    if (rig) rig.tap(nowSec)
    else pendingTaps.push(nowSec)
  }

  // The rig naps after ~12.6-15.4s of untouched quiet and sleeps 5.8s; this mirrors its quiet clock
  // (same dt, same "engaged" test) so the dream bubble floats up only while she is a puddle.
  let quiet = 0, dreamt = false, dreaming = false, lastTapAt = -1e9, lastDreamAt = -1e9
  function napClock(dt: number, speaking: number) {
    const now = performance.now()
    const engaged = (ptrHover && ptrNear >= 0.06) || speaking > 0 || idolActive > 0 || now - lastTapAt < 1200
    if (engaged) {
      quiet = 0
      dreamt = false
      if (dreaming) { dreaming = false; voice.dream(false) }
      return
    }
    quiet += dt
    if (!dreamt && quiet >= 16) {
      dreamt = true
      if (now - lastDreamAt > 30000) { lastDreamAt = now; dreaming = true; voice.dream(true) }
    } else if (dreaming && quiet >= 18.2) {
      dreaming = false
      voice.dream(false)
    }
  }

  function paint(dt: number) {
    if (!rig) return
    const still = reduced.matches
    const pixels = Math.max(1, Math.round(size * window.devicePixelRatio))
    if (canvas.width !== pixels || canvas.height !== pixels) canvas.width = canvas.height = pixels
    const scale = pixels / 160
    c.setTransform(scale, 0, 0, scale, 30 * scale, 40 * scale)
    c.clearRect(-30, -40, 160, 160)
    c.lineCap = c.lineJoin = "round"

    const spec = still ? { active: 0, amp: 0, bright: -1 } : voice.sample(dt)
    rig.speak(spec.amp, spec.bright, spec.active)
    if (!still) napClock(dt, spec.active)
    const cmdLen = rig.step(dt, ptrDx, ptrDy, ptrHover ? 1 : 0, ptrNear, still ? 1 : 0)
    replayHemoCommands(c, rig.cmdsF32, cmdLen, progress.taps > ARC.length && !idolActive)
  }

  let raf = 0, last = performance.now()
  function frame(now: number) {
    if (!slot.isConnected) { dispose(); return }
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000))
    last = now
    if (rig && visible && !document.hidden && size > 0) {
      if (!reduced.matches) {
        paint(dt)
      } else if (dirty || canvas.width !== Math.round(size * window.devicePixelRatio)) {
        paint(0)
        dirty = false
      }
    }
    raf = requestAnimationFrame(frame)
  }

  function motionChange() {
    if (!reduced.matches) return
    relax()
    dirty = true
  }

  function dispose() {
    if (disposed) return
    disposed = true
    cancelAnimationFrame(raf)
    io.disconnect()
    ro.disconnect()
    reduced.removeEventListener("change", motionChange)
    window.removeEventListener("hemo:idol", onIdol)
    window.removeEventListener("pointermove", look)
    window.removeEventListener("blur", relax)
    document.documentElement.removeEventListener("pointerleave", relax)
    slot.removeEventListener("click", delight)
    voice.dispose()
    canvas.remove()
  }

  reduced.addEventListener("change", motionChange)
  window.addEventListener("hemo:idol", onIdol)
  window.addEventListener("pointermove", look, { passive: true })
  window.addEventListener("blur", relax)
  document.documentElement.addEventListener("pointerleave", relax)
  slot.addEventListener("click", delight)
  frame(last)
  return { dispose }
}