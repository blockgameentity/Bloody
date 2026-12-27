# audio.sfx

Deterministic procedural sound effects, calibrated foley, modal strikes, granular scanning, and
production cues in pure Blood (`caps: []`, zero FFI, zero filesystem access).

## Audio Stack Position

`pkg/audio/sfx` sits at **Layer 2 (Generation)** and depends downward **only** on `pkg/audio`:

| Layer | Role | Package |
|---|---|---|
| 1 | Signal processing, buffers, WAV codec, mastering, QA | `pkg/audio` |
| **2** | **Generation: procedural SFX, foley, instruments, effects** | **`pkg/audio/sfx`** |
| 3 | Plugin ABI | *(separate)* |
| 4 | Arrangement, mixer, timelines, songs | *(separate — e.g. `MixGraph`, `Ensemble`)* |
| 5 | Applications, sample kits, visualizers | *(separate)* |

`pkg/audio/sfx` owns no timelines, no `MixGraph`, no `std.sys.Fs` sample loaders, and no UI drawing.
Cues that accept external audio (`Track.mix_buffer`, `Track.grains`,
`Track.add_cinema_impact_with`) take pre-decoded `audio.Buffer` values or `[f32]` slices.

## Modules

- `track.blood` — `Track` interleaved stereo accumulator, zero-copy `to_buffer`,
  `master_clean` / `master_loop` (via `audio.master_buffer_lufs` / `audio.master_loop`),
  `mix_buffer` (via `audio.sinc8_stereo`), `white_noise`, and 64-bit arbitrary-rate `Biquad`.
- `synth.blood` — `tap`, `chime`, `sweep`, `brush`, `glide_tone`, `sub_lock`, tactile UI/document
  foley presets (`key_tick`, `mouse_click`, `stamp_thunk`, `wipe_zip`, `modal_pop`, `tab_switch`,
  `ticker_tick`, `cha_ching`, `page_flip`, `highlighter_swipe`), `add_room_tone` (Paul Kellet
  pink noise), and `add_early_reflections` (Schroeder comb/allpass).
- `modal.blood` — 8-mode parallel 2-pole `f64` modal resonator (`ModalMaterial`, `strike`,
  `clack`, `friction`) with arbitrary sample rates, explicit `dur_ms` T60, `Felt`, and `> 8 kHz`
  contact-air excitation (complementing `audio.ModalVoice`'s fixed-48 kHz 16-mode SIMD voice).
- `sampler.blood` — pure-buffer `Track.sample` and `Track.sample_hit` one-shot playback
  (via `audio.sinc_stereo_bandlimited` and `audio.Buffer.onset_ns`, zero `Fs`).
- `grains.blood` — `GrainScan` and `Track.grains` (4-overlap Hann granular scanner over
  `audio.sinc8_stereo`).
- `velvet.blood` — `VelvetCue`, `add_bronze_gong`, and `add_velvet_swell` (bowed bass drone,
  sub-drop, and detuned bronze tam-tam).
- `foley.blood` — `FoleyLevel` (`Hero`, `Accent`, `Tactile`, `Shimmer`, `Bed`) calibrated gain
  vocabulary and high-level cues (`lock_hit`, `cascade_tick`, `whoosh`, `proof_stamp`,
  `verify_chime`, `key_press`).
- `cinema_sfx.blood` — `add_studio_bed` (seamless periodic drone + warmed air),
  `add_anticipation_riser`, `add_cinema_impact` (pure synthesis), `add_cinema_impact_with`
  (optional gated transient slices), `add_harmonic_tick`, and `harmonic_tick_hz`.
- `sfx_tests.blood` — hermetic tests (`marks: [.Leaf]`, zero WAV files on disk).

## Quick Example

```blood
let tr = audio.sfx.Track.new(audio.ms_to_ns(2000.0), audio.SR)
tr.add_studio_bed(2.0, 55.0, -36.0)
tr.add_anticipation_riser(0.5, 0.25, -14.0)
tr.add_cinema_impact(0.5, 1.0, -6.0)
tr.add_harmonic_tick(0.75, audio.sfx.harmonic_tick_hz(3), 0.15, -14.0)
let mastered: audio.Buffer = tr.master_clean(-16.5, -1.6)
```
