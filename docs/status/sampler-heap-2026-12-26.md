# Sampler heap slot (`VICTORY_SAMPLER_HEAP`, 2026-12-26)

**On by default since 2026-12-26 (`=0` = old)**, keyed (needs a warm), coupled to the runtime: shader and host must run with
the same value. Loaded in w324 (`=1`): 10.9M slices with the heap, `no_device` 0, `slot_taken` 0, 82 samplers made, no collision;
ped caps, fence and wall textures and the lens glass that were wrong without it were right.

- **What was wrong.** A program that indexes samplers has a `SamplerHeap` root parameter, which its layout gives root
  slot 0, the slot of the title's first table. `8c964b1ce250023f` reads 52 S# at heap `+0x400..+0x430`; the translation
  reads `root_parameter_0 + 0x400..`, which in that table is the record of `t93`. These are not the baked samplers: its
  13 `ImmediateSampler` parameters are listed separately. `90a55780` declares the heap too, `b6e5a094` does not.
- **What `=1` does.** `SetDescriptorHeaps` keeps the shader-visible sampler heap's device address with the list; every
  slice of that list carries it in slot 55 (`victory_shader::emit::SAMPLER_HEAP_SLOT`); the emitter reads that slot.
  A heap of ours is a mirror, already in the pointer guard's table; one the title placed in its own memory is imported
  when it is set and its address looked up at each publish. Both hold raw S# words: nothing to stamp.
- **Needs the pointer guard.** With `VICTORY_PTR_CHECK=0` (or `VICTORY_PTR_FORM=stub`) the switch has no effect: a list
  without a sampler heap has 0 in slot 55, and an unguarded read through it faults the card. Samplers then come from table 0,
  as with the switch off.
- **No fallback address.** No heap set, or one that cannot be imported: slot 55 is 0 and the guard makes the S# zero.
  A program with a root argument of its own in slot 55 is refused.
- **Replay** writes slot 55 on its own (`framereplay/samplers.rs`): where the captured heap is now, `--no-relocate` or not;
  0 and a WARNING when the capture does not hold it.
- **Read** `sampler_heap.{published,none,no_device,slot_taken}`: the last two must be 0. `none` = slices of a list with no heap set
  (comparison samples through a zero S# answer 0 there). `sampler made` log lines give each slot's S# words once.
- **Old captures** hold no slot 55. A capture records the switch's effective value now; one that does not name it is replayed as off.
  `--retranslate` on such a capture needs `VICTORY_SAMPLER_HEAP=0`.

## Review fixes (2026-12-26, not compiled or run here)

- **A placed heap that moves is published again.** Slot 55 of a clean list kept 0 or an old address after the heap's import
  appeared, moved or was retired. Each bind point now keeps the address its slice holds (`ListMeta::sampler_dev`) and a flush
  compares it (`sampler_heap::Published::moved`). A heap of ours: two relaxed loads and one bit test. A refused import is only looked up.
- **No "last heap set on any list".** It was one global that raced across recording threads and outlived the heap. The
  submission's slice (`roots::publish`) is bound only by a list with no slice of its own, which has set no heap: slot 55 is 0 there.

## Which programs change with the switch on

**870 of the 3,092 modules in w324's cache read slot 55** (81 mesh, 700 with an implicit-LOD sample), +0.03 % SPIR-V at the median.
The eight below were the ones first read by hand. All eight declare the heap and sample through it; none through `image_sample_c*`, so **compare state cannot change**.
Off, they take the stand-in (linear, clamp, no anisotropy, no bias) unless the table bytes hash to a known sampler.

| programs | heap offsets (index) | sampled with | can change |
|---|---|---|---|
| `8c964b1c`, `90a55780`, `af41f5f8`, `15520833` (mesh) | `0x400 0x410 0x420 0x430` (64..67) | `image_sample_lz`, `_l` | wrap, filter, LOD bias/clamp; not anisotropy |
| `a08d5ded`, `4768db2b` (ped pixel) | `0x4b0 0x500 0x520` (75, 80, 82) | `image_sample` | wrap, filter, anisotropy, LOD bias/clamp |
| `91a94a82`, `6962456b` (foliage pixel) | `0x430 0x4b0 0x520` (67, 75, 82) | `image_sample` | wrap, filter, anisotropy, LOD bias/clamp |

Which of these *do* change is not known: no log or capture holds the S# words of indices 64-67, 75, 80 and 82.
