# ffv1

Encode or decode one lossless video frame in memory. Add `Dep { name: "ffv1" }`
to a workspace package. The container supplies the frame size, configuration
record (Matroska `CodecPrivate`), and complete packets. It owns timestamps and
seeking.

```blood
fn read_frame(width: u64, height: u64, config: [u8], packet: [u8]) -> Vec<u8> fails { ffv1.Error } {
    let size = ffv1.Size { width, height }
    let decoder = ffv1.Decoder.new(size, config)?
    decoder.decode(packet)?
}
```

Keep the decoder for the whole stream. In `intra = 1` streams (including default
`gop = 1` encoder output), every packet is an independent keyframe; in `intra = 0` streams, keep
feeding packets in order—each non-keyframe reuses the preceding frame's per-slice
entropy-coder states—and start (or call `decoder.reset()` before seeking) on a
keyframe. Inspect `decoder.format()` and `decoder.frame_bytes()`
for the pixel layout and byte length declared by the configuration record. For
reuse, pass an exact-sized mutable slice to
`decoder.decode_into(packet, mut pixels)`. A packet error clears the
destination; an invalid buffer length fails before writing.

## Pixel layouts

All supported `PixelFormat` layouts are packed, row-major, with no row padding
(widths and heights in `16..=4,096`). Grayscale and YUV formats are planar, and RGB/RGBA formats are interleaved
(8-bit, plus 10-, 12-, and 16-bit little-endian `u16` in `0..(1 << bits)` with
upper unused bits zero):

- `Gray8`: `Y` (`w * h`).
- `Ya8p`: `Y`, then `A` (`2 * w * h`; planar, distinct from interleaved `ya8`).
- `Yuv420p` / `Yuva420p`: `Y`, `Cb`, `Cr` (and `A`); chroma planes are half as
  wide and half as high (even `width` and `height`).
- `Yuv422p` / `Yuva422p`: `Y`, `Cb`, `Cr` (and `A`); chroma planes are half as
  wide and full height (even `width`).
- `Yuv444p` / `Yuva444p`: `Y`, `Cb`, `Cr` (and `A`) at full resolution.
- High-bit-depth planar (`*10le`, `*12le`, `*16le`): `Gray{10,12,16}le`,
  `Ya{10,12,16}ple` (planar, distinct from FFmpeg's interleaved `ya16le`),
  `Yuv{420,422,444}p{10,12,16}le`, and `Yuva{420,422,444}p{10,12,16}le` (same
  alignment rules and plane order as the 8-bit layouts, 2 bytes per sample in
  little-endian `u16`). `Ya{10,12,16}ple` and `Yuva420p12le` follow the same
  RFC 9043 v3 rules and round-trip within this package, though FFmpeg's FFV1
  codec does not expose those four layouts.
- `Rgb8` / `Rgba8`: interleaved `R, G, B` (`3 * w * h`) or `R, G, B, A`
  (`4 * w * h`), coded with JPEG 2000 RCT (`colorspace_type = 1`, RFC 9043
  §3.7.2). FFmpeg exposes 8-bit FFV1 RGB as little-endian `bgr0` and `bgra`
  (`B, G, R, 0/A` in memory).
- `Rgb{10,12,16}le` / `Rgba{10,12,16}le`: interleaved `R, G, B` (`6 * w * h`)
  or `R, G, B, A` (`8 * w * h`), 2 bytes per channel in little-endian `u16`
  (`0..(1 << bits)`), coded with JPEG 2000 RCT. FFmpeg exposes 10-, 12-, and
  16-bit FFV1 RGB as planar `gbrp{10,12,16}le` and `gbrap{10,12,16}le` (and
  accepts packed `rgb48le` / `rgba64le` as 16-bit input).

`size.frame_bytes(format)` validates dimensions and returns the exact buffer
length (`size.byte_len()` is the `Yuv420p` shorthand).

## Encoding

For default 2 × 2 CRC-protected `Yuv420p` streams, write `ffv1.configuration()`
once as the track configuration and call `ffv1.encode(size, pixels)` per frame.
For other formats (including RGB/RGBA and high-bit-depth layouts), custom slice
grids, optional CRC, stateful multi-frame GOPs (`gop`), or buffer reuse across
frames, construct `ffv1.Encoder.new(size, options)` with `EncoderOptions`, write
`encoder.configuration()`, and call `encoder.encode(pixels)` or
`encoder.encode_into(pixels, mut packet)` (reusing quantization tables,
range-coder state buffers, RCT line buffers, the high-bit-depth line ring, and
`packet` capacity). Set `gop` to `1` (default) for intra-only (`intra = 1`)
streams, `0` for one initial keyframe followed by inter frames until
`encoder.reset()`, or `N >= 2` for a keyframe every `N` frames (`intra = 0`,
retaining per-slice range-coder states across non-keyframes; note that FFmpeg's
`-g 0` means intra-only rather than infinite GOP). Call
`encoder.next_is_keyframe()` before encoding to record container keyframe flags.
Use a finer grid (such as 4 × 4 or 8 × 2) for incompressible 4K RGB, alpha, or
high-bit-depth frames so each slice stays within the 24-bit `slice_size` limit
(16 MiB − 1). Encoding rejects 10- or 12-bit input samples with nonzero upper bits
(`>= 1 << bits`) as `Error.InvalidBuffer`. On `gop != 1` streams, a wrong input
length leaves GOP state unchanged, while a mid-frame error (an invalid 10/12-bit
sample or a slice exceeding 16 MiB − 1) clears `packet` and resets the encoder so
the next frame starts a fresh keyframe.
Packets mark the picture progressive with unspecified sample aspect ratio.

## Supported profile

The encoder writes [FFV1 version 3](https://www.rfc-editor.org/rfc/rfc9043.html),
micro-version 4, in either YCbCr (`colorspace_type = 0`) or JPEG 2000 RCT
(`colorspace_type = 1`), using the default range coder and initial states,
intra-only (`intra = 1`, `gop = 1`) or stateful multi-frame (`intra = 0`,
`gop != 1`) streams, three gradients, and one slice per grid cell (`1 <= cols * rows <= 256`,
at least 4 slices above 101,376 pixels per RFC 9043 §5).

The decoder accepts compatible later version 3 micro-versions using any of the
three RFC 9043 §4.2.3 entropy coders at 8 bits—Golomb-Rice (`coder_type = 0`,
including zero-context run mode), the default range coder (`coder_type = 1`),
and custom state-transition range coding (`coder_type = 2`, declared transitions
in `0..=255`); streams above 8 bits accept range coding (`coder_type = 1` or `2`)
only. It accepts both default and custom initial states (`states_coded = 0` or
`1`, RFC 9043 §§4.2.14–4.2.15, as written by two-pass encoders; for range coders,
all initial states and states reachable from them and `128` must remain in
`1..=255` with nonzero transitions—`8..=248` for `coder_type = 1`, returning
`Error.Malformed` if any initial state can reach `0`—while `coder_type = 0`
parses and ignores coded initial states), any slice raster up to 256 cells
(including multi-cell slices), both CRC-protected (`ec = 1`, 8-byte footer) and
unchecked (`ec = 0`, 3-byte footer) slice footers, and both intra-only
(`intra = 1`) and stateful multi-frame (`intra = 0`) streams. On `intra = 0`
streams, non-keyframe packets carry forward per-slice adaptive range-coder or
Golomb-Rice VLC states across frames (RFC 9043 §§4.5–4.8), with aggregate
retained state capped at 64 MiB (checked before allocation; larger streams
return `Error.Unsupported`, and keyframes release mismatched slot buffers before
allocating replacements so rotating large tables cannot exceed the cap).
Non-keyframes before the first keyframe, with a changed slice count, changed
slice geometry (RFC 9043 §5), or larger quantization table context count, or
after `reset()` return `Error.Malformed`.
`Error.InvalidBuffer` leaves `pixels` and retained state untouched; any other
packet error on an `intra = 0` stream clears `pixels` and invalidates retained
state until the next valid keyframe so dropping a damaged packet cannot decode
later non-keyframes against stale contexts. It reads the stream's quantization
tables, including the five-gradient model, and checks configuration parity,
slice lengths, error status and CRC-32 when enabled, exact grid coverage with no
overlap (including RFC 9043 §5's quarter-raster slice cap above 101,376 pixels),
and the end sentinel for range-coded slices (Golomb-Rice slices discard the
range-coded header sentinel bit per RFC 9043 §3.8.1.1.1, reject noncanonical
escapes per §3.8.2.1.2, and check zero-bit padding and exact slice length per
§4.5).

Chroma planes share probability states within each slice. Per RFC 9043 §§3.6 and
4.6.5, version 3 slice headers always carry `2 + extra_plane` quantization table
indices (even when `chroma_planes = 0`), and the extra/alpha plane (including
`Ya8p`) selects index 2 (FFmpeg's `ya8` decoder reads index 1 instead; FFmpeg's
encoder writes equal indices for all planes so its streams agree with both,
while a third-party `Ya8p` stream with `qti[1] != qti[2]` follows RFC 9043).
When `chroma_planes = 0`, declared subsampling shifts in `0..=4` are ignored;
shifts above `4`, unsupported chroma subsampling ratios (4:4:0, 4:1:1, 4:1:0),
and `colorspace_type = 1` with `chroma_planes != 1` or nonzero subsampling
return `Error.Unsupported`. Slice boundaries follow RFC 9043 §§4.7–4.8 (with
overlapping edge chroma samples on odd luma splits).

For 10-, 12-, and 16-bit streams (both planar and RGB/RGBA), only range coding
(`coder_type = 1` or `2`) is supported; Golomb-Rice (`coder_type = 0`) above
8 bits returns `Error.Unsupported` (RFC 9043 §4.2.3 marks it `SHOULD NOT`, and
FFmpeg forces range coding for version 3 streams above 8 bits). Planar
high-bit-depth residuals outside `[-2^(bits-1), 2^(bits-1) - 1]` are rejected as
`Error.Malformed`, and 16-bit planar YCbCr/grayscale streams (`colorspace_type
= 0`) apply the RFC 9043 §3.3.1 signed 16-bit median predictor exception. For
`Rgb*` and `Rgba*`, planes are line-interleaved and coded at `bits + 1` bits (9,
11, 13, or 17 bits, using the standard unsigned median predictor, with the
RFC 9043 §3.7.2.1 green/blue swap on opaque `Rgb10le` and `Rgb12le`); range-coded
residuals outside `[-2^bits, 2^bits - 1]` and reconstructed components outside
`0..(1 << bits)` are rejected as `Error.Malformed` (stricter than FFmpeg, which
masks out-of-range RCT outputs).

For a compatible reference stream, run FFmpeg with `-c:v ffv1 -level:v 3`,
`-pix_fmt` set to one of the 8-bit formats (`gray`, `ya8`, `yuv420p`, `yuv422p`,
`yuv444p`, `yuva420p`, `yuva422p`, `yuva444p`, `bgr0`, `bgra`) or high-bit-depth
formats (`gray{10,12,16}le`, `yuv{420,422,444}p{10,12,16}le`,
`yuva{420,422,444}p{10,16}le`, `yuva{422,444}p12le`, `gbrp{10,12,16}le`,
`gbrap{10,12,16}le`, `rgb48le`, `rgba64le`), `-coder` set to `range_def` or
`range_tab` (plus `rice` at 8 bits), any GOP size (`-g:v 1` for intra-only, or
default `-g:v 12` / omitted for multi-frame `intra = 0`), any supported
`-slices:v` count up to 256 (within the 64 MiB `intra = 0` cap for large
quantization tables), and `-slicecrc:v 0` or `1` (an empty configuration
record returns `Truncated`, and versions other than 3 return `Unsupported`).

Other profiles, including versions other than 3 and bit
depths outside `{8, 10, 12, 16}` (such as 9- or 14-bit), need a different
decoder. The package applies only the reversible RGB color transform for `Rgb*`
and `Rgba*`, leaving YCbCr matrix conversion and display metadata to the caller.
