//! Platform-level data formats, shared by every Xbox Series title.
//!
//! Each module is pure (bytes in, bytes out, no I/O): [`texture`] (the
//! GPU's tiled texture layouts and copies to and from linear rows). Planned:
//! BCPack textures, audio codecs (XMA2, Opus), and the zlib streams used by
//! hardware decompression; [`range_probe`] (what a NaN/Inf reduction can say
//! about a console pixel format, and the pass table it prints).

pub mod bcn;
pub mod bcpack;
pub mod range_probe;
pub mod texture;
pub mod xma;
