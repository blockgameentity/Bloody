// Run against the built switches example: bun tools/ui-preview/replay.js target/ui-preview
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { EV, A11Y_ACT, ROLE, A11Y_FLAG, STRIDE } from '../../pkg/ui/web/js/abi.js'
import { assertAbiSync } from '../../pkg/ui/web/js/abi_check.js'
import { openWindow, ABI_VERSION } from '../../pkg/ui/web/js/window.js'
import { decodeTrap, formatTrap } from '../../pkg/ui/web/js/trap.js'

await assertAbiSync()
await import('../../pkg/ui/web/js/window_render_test.js')

const bytes = await readFile(`${process.argv[2] ?? 'target/ui-preview'}/surface.wasm`)
const previewModule = new WebAssembly.Module(bytes)
assert.deepEqual(WebAssembly.Module.imports(previewModule), [])
assert.ok(!WebAssembly.Module.exports(previewModule).some(e => e.name === "blood_ui_live_relayout_cb"))

// Verify trap-record decoding on a synthetic wasm32 memory layout.
{
  const memory = new WebAssembly.Memory({ initial: 1 })
  const view = new DataView(memory.buffer)
  const name = new TextEncoder().encode('ui_web.step')
  new Uint8Array(memory.buffer, 256, name.length).set(name)
  view.setUint32(64, 7, true)
  view.setUint32(68, 42, true)
  view.setUint32(72, 256, true)
  view.setUint32(76, name.length, true)
  const fake = { memory, __blood_last_trap_ptr: () => 64 }
  assert.deepEqual(decodeTrap(fake), { kind: 7, exprId: 42, fnWord: 256, fnLen: name.length, fn: 'ui_web.step' })
  assert.equal(formatTrap(fake, Error('unreachable')).message, 'Blood Wasm trap kind=7 expr=42 in ui_web.step')
}

for (const reduced of [false, true]) {
  const ui = await openWindow(bytes, 416, 134, reduced)
  let time = 0
  const step = (...args) => ui.step(time += 1000/120, ...args)
  const first = step()
  assert.equal(first.abi, ABI_VERSION)
  const [a,b,c] = first.controls
  assert.equal(a.role, ROLE.switch)
  assert.equal(a.flags & A11Y_FLAG.checked, A11Y_FLAG.checked)
  assert.equal(b.flags & A11Y_FLAG.checked, 0)
  const find = frame => frame.controls.find(ctrl => ctrl.id === a.id)
  const action = id => step(EV.a11yAction, A11Y_ACT.press, Number(id & 0xffffffffn), Number(id >> 32n))
  const quadBoxes = f => Array.from({length: f.count}, (_, i) =>
    [...new Float32Array(f.quads.buffer, f.quads.byteOffset + STRIDE.quad * i, 4)])
  const reorderThumbX = f => {
    const [, cy, , ch] = c.rect
    const q = quadBoxes(f).find(([, y, w, h]) => w === 26 && h === 16 && y === cy + (ch - 16) / 2)
    assert.ok(q, 'missing reorder switch thumb quad')
    return q[0]
  }
  // Press, reorder through an application binding, cancel, then release.
  // Inspect the painted contours too: a full-row focus or fill must not
  // return, and the ring must stay centered on the track after a swap.
  const verify = f => {
    const boxes = quadBoxes(f)
    assert.ok(boxes.every(([, , w]) => w <= 51))
    for (let i = 0; i < f.controls.length; i++) {
      const {rect: [x,y,w,h], name, id} = f.controls[i]
      if (i) assert.ok(f.controls[i-1].rect[1] + f.controls[i-1].rect[3] <= y)
      assert.ok(f.runs.some(r => r.text === name && Math.abs(r.y - 12 - y) < .001))
      if (f.ring && f.focus === id) {
        assert.deepEqual(boxes.find(b => b[2] === 51), [x+w-63.5, y+h/2-13.5, 51, 27])
      }
    }
  }
  verify(first)
  const [cx, , cw] = c.rect
  // REGULAR_SWITCH in pkg/ui/kit/switch.blood: w=44, h=20, thumb_w=26, right pad=16, inset=2.
  const thumbOffX = cx + cw - 16 - 44 + 2
  const thumbOnX = cx + cw - 16 - 2 - 26
  assert.equal(reorderThumbX(first), thumbOffX)
  const pressed = step(4, 0, 200*16, 21*16)
  assert.equal(pressed.focus, a.id)
  assert.equal(pressed.ring, false)
  let frame = step(7, 0, 114)
  assert.equal(frame.ring, true)
  verify(frame)
  assert.equal(frame.controls[0].id, b.id)
  // Pressing 'r' toggles `s.reversed`, flipping the 3rd switch (`reorder`) on.
  // Under Reduced motion, geometry snaps immediately while its accent opacity (`Alpha`) keeps cross-fading.
  assert.equal(frame.wakeup.kind, 'now')
  // Read quads before the next step() because frame.quads aliases Wasm linear memory.
  const pressThumbX = reorderThumbX(frame)
  const afterCancel = step(12)
  const nextThumbX = reorderThumbX(afterCancel)
  if (reduced) {
    assert.equal(pressThumbX, thumbOnX)
    assert.equal(nextThumbX, thumbOnX)
  } else {
    assert.equal(pressThumbX, thumbOffX)
    assert.ok(nextThumbX > thumbOffX && nextThumbX < thumbOnX, `expected reorder thumb in flight, got ${nextThumbX}`)
  }
  frame = step(5, 0, 200*16, 21*16)
  assert.equal(find(frame).flags & 1, 1)
  assert.equal(frame.focus, a.id)
  frame = step(7, 0, 32)
  assert.equal(find(frame).flags & 1, 0)
  assert.equal(frame.controls[0].flags & 1, 0)
  let ticks = 0
  while (frame.wakeup.kind === 'now' && ++ticks <= 180) {
    frame = step()
    verify(frame)
  }
  assert.deepEqual(frame.wakeup, { kind: 'idle' })
  assert.equal(find(frame).rect[1], b.rect[1])
  assert.equal(find(action(a.id & 0xffffffffn)).flags & 1, 0)
  assert.equal(find(action(a.id)).flags & 1, 1)
  // Reversal during motion, resizing, then dropping a click outside.
  action(a.id)
  frame = step(EV.resize, 0, 500*16, 134*16)
  for (let i = 0; i < 120 && frame.wakeup.kind === 'now'; i++) frame = step()
  assert.deepEqual([...find(frame).rect], [0,46,500,42])
  step(4, 0, 480*16, 60*16)
  assert.equal(find(step(5, 0, 510*16, 60*16)).flags & 1, 0)
  step(4, 0, 480*16, 60*16)
  assert.equal(find(step(5, 0, 480*16, 60*16)).flags & 1, 1)
  // Disabled controls remain visible to accessibility. Neither a captured
  // pointer nor a full-width assistive action can reach the disabled row.
  const alias = f => f.controls.find(c => c.id === b.id)
  const keyD = () => step(7, 0, 100)
  step(4, 0, 36*16, 22*16)
  const dimmed = alias(keyD())
  assert.equal(dimmed.flags & 8, 8)
  assert.deepEqual([...dimmed.rect], [0, 4, 500, 42])
  assert.equal(alias(step(5, 0, 36*16, 22*16)).flags & 1, 0)
  assert.equal(alias(action(b.id)).flags & 1, 0)
  assert.equal(alias(keyD()).flags & 8, 0)
  assert.equal(alias(action(b.id)).flags & 1, 1)
  const size = frame.memoryBytes
  for (let i = 0; i < 2000; i++) {
    frame = i % 30 === 0 ? action(a.id) : step()
  }
  assert.equal(frame.memoryBytes, size)
  ui.close()
  assert.equal(ui.dead, true)
  console.log({ reduced, ticks, memory: size, wasm: bytes.length })
}