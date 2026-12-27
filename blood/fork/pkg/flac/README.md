# flac

Read and write native [FLAC streams](https://www.rfc-editor.org/rfc/rfc9639.html) in memory.
Add `Dep { name: "flac" }` to a workspace package. The caller owns file I/O.

```blood
fn transcode(file: [u8], byte_limit: u64) -> Vec<u8> fails { flac.Error } {
    let audio = flac.decode(file, byte_limit)?
    flac.encode(audio.format, audio.pcm_le)?
}
```

`flac.probe(file)` reads the metadata and reports the format and sample count per
channel. A count of zero means unknown. The probe skips optional metadata in place;
it checks the block directory, padding, seek table length and comment lengths
without decoding tags or audio.

`flac.decode` returns signed, interleaved little-endian PCM. Each sample occupies
`ceil(bits_per_sample / 8)` bytes — one (`4–8` bits, signed `i8`), two (`9–16` bits,
`i16`), three (`17–24` bits, `i24`), or four (`25–32` bits, `i32`) — with
non-byte-multiple depths sign-extended to the next whole byte (matching the
RFC 9639 §8.2 MD5 input layout), in standard FLAC
encoded channel order (RFC 9639 §9.1.3; `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` in
Vorbis comments is not parsed, §8.6.2). `audio.format.frame_bytes()` gives this
stride. The byte limit applies
to decoded PCM, including streams with an unknown sample count. The decoder also
uses up to one block of scratch per channel. `flac.decode_into(file, byte_limit,
mut pcm)` reuses a `Vec<u8>` and returns the format. The vector is empty on error.

- **Input:** one `fLaC` stream, 4–32 bits per sample with one to eight channels and a constant format
  and a nonzero sample rate. Both fixed and variable block sizes work, including
  the earlier sample-number convention in RFC 9639 Appendix B.1. The decoder
  handles constant, verbatim, fixed and LPC subframes, partitioned Rice coding
  with both parameter widths, escape codes, wasted bits and stereo decorrelation
  (including 33-bit side subframes for 32-bit stereo).
  It checks frame numbering, block and frame sizes, header and frame CRCs, and
  the STREAMINFO sample count and MD5 when present.
- **Output:** supply one or more complete signed 4–32-bit PCM frames across one
  to eight channels (in standard FLAC channel order, sign-extended to
  `ceil(bits_per_sample / 8)` little-endian bytes inside
  `[-2^(bits-1), 2^(bits-1) - 1]`; out-of-range samples fail with
  `Error.InvalidInput` without modifying encoder state; 4–8-bit PCM is signed,
  not unsigned, and stereo uses decorrelation while 3–8 channels code
  independently). The encoder writes STREAMINFO
  with the sample count and MD5, then blocks of 4,096 samples per channel with
  a possibly shorter final block. It selects constant, verbatim, fixed (orders
  0–4) or linear (orders 8 and 12) subframes. Both linear fits share a
  floating-point autocorrelation pass. Blood computes the residuals with
  the integer coefficients it writes. It chooses order 12 only when the
  entire subframe takes fewer bits than the initial choice, including the
  warm-up samples and coefficients. Blood checks every prediction error
  for the twelve-tap filter. If any magnitude reaches 2^31, it keeps the
  initial choice (RFC 9639 §9.2.7).
  Blood estimates stereo layouts from first differences. On blocks of
  at least 128 samples per channel, it rechecks close calls that favor
  independent channels. It samples up to 128 positions. Second differences
  must reduce the estimated error by more than 20% in each channel. To
  switch to mid/side, fixed predictors of orders two and four must each
  estimate a drop of more than 20% in the product of the channel errors
  compared with independent coding. Blood encodes only the selected layout.
  For full blocks it selects up to 32 Rice partitions per predicted subframe.
  For a short final block the encoder searches power-of-two partition counts
  that divide the block and leave at least 16 samples per partition. It falls
  back to one partition when none qualifies and may choose a coarser partition
  from that search. The full 20-bit sample rate is available through
  STREAMINFO. Depths `{8, 12, 16, 20, 24, 32}` emit explicit RFC 9639 §9.1.4
  frame-header codes (`0b001`, `0b010`, `0b100`, `0b101`, `0b110`, `0b111`);
  other 4–31-bit depths emit `0b000` (inherit from STREAMINFO) and, like some
  sample rates, sit outside the FLAC streamable subset (RFC 9639 §7).
  Re-encoding any supported 4–32-bit stream (1–8 channels) preserves the
  samples; tags and artwork are omitted.

For standalone frames extracted from a container, construct a reusable `flac.Decoder`
with `Decoder.from_streaminfo` (raw 34-byte STREAMINFO body),
`Decoder.from_stream_header` (`fLaC` marker plus metadata blocks with no trailing
bytes, as in Matroska `A_FLAC` `CodecPrivate`), or `Decoder.from_dfla` (ISO BMFF
`dfLa` full-box payload: version `0`, zero flags, and metadata blocks with no
trailing bytes; RFC 9639 §10.3). Call `decode_frame` or `decode_frame_into` (which
reuses the destination buffer and internal scratch, returning `FrameInfo` with the
sample count and `FramePosition`). Packets may be decoded in any order after
seeking; when `STREAMINFO` declares a nonzero total sample count, single-frame
calls verify that the frame lies within `total` and that a block shorter than
`min_block` ends at `total` (when total is zero, any block shorter than
`min_block` is allowed). Single-frame calls reject trailing bytes and do not
verify the stream-wide MD5.

For streaming or container-framed encoding, construct a reusable `flac.Encoder`
with `Encoder.new(format)` and call `encode_frame` or `encode_frame_into` (which
reuses `packet` and performs no heap allocations once `packet` has capacity
`max_encoded_frame_bytes()`). Feed `block_size()` (4,096) samples per channel
for each full frame, ending with an optional shorter final frame (`1..4,096`
samples); passing another frame after a short frame returns `Error.InvalidInput`
without modifying encoder state. `streaminfo()` (34 bytes), `stream_header()`
(42 bytes, `fLaC` + `STREAMINFO`, for native headers or Matroska `A_FLAC`
`CodecPrivate`), and `dfla()` (42 bytes, ISO BMFF `dfLa` full-box payload, RFC
9639 §10.3) return the header reflecting all frames encoded so far (with
`min_frame`, `max_frame`, `total`, and the MD5 signature zero before the first
frame) without mutating the encoder. Prepending `stream_header()` (after encoding the final frame) to the
concatenated frames matches `flac.encode` byte-for-byte.

Container parsing, seeking, and sample-rate conversion are outside this API.
