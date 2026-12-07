//! Platform-level data formats, shared by every Xbox Series title.
//!
//! Each module is pure (bytes in, bytes out, no I/O): [`texture`] (the
//! GPU's tiled texture layouts and copies to and from linear rows). Planned:
//! BCPack textures, audio codecs (XMA2, Opus), and the zlib streams used by
//! hardware decompression; [`range_probe`] (what a NaN/Inf reduction can say
//! about a console pixel format, and the pass table it prints); [`pixel`] (the
//! packed 11/11/10 and 9/9/9/5 floats, and the sRGB view of a UNORM byte).

pub mod bcn;
pub mod bcpack;
pub mod block_view;
mod detile_parallel;
pub mod pixel;
pub mod range_probe;
pub mod texture;
pub mod xma;
