//! Safe wrapper of `blood/kernels/bcpack.blood`: the rANS lanes of a BCPack stream, all stepped at once. The blocks
//! behind them are `victory_formats::bcpack`'s own.

use victory_formats::bcpack::{BUCKETS, Error, MODELS, Tables, decode_with};

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn victory_blood_bcpack_lanes(
        ent: *const u64,
        ent_len: usize,
        starts: *const i32,
        starts_len: usize,
        keep: *const u8,
        keep_len: usize,
        spread: *const u64,
        spread_len: usize,
        widths: *const u8,
        widths_len: usize,
        src: *const u8,
        src_len: usize,
        out: *mut u8,
        out_len: usize,
        lanes: u32,
        per: u32,
    ) -> u32;
}

/// Whether this processor has what the Blood library is built for here (x86-64-v3).
pub fn supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
}

/// The models as the lane decoder reads them (27 KiB).
pub struct LaneTables {
    /// 16 a model, one a bucket: first slot | frequency << 16 | reciprocal << 32. The reciprocal of bucket `b > 1` is
    /// `ceil(2^(33 - b) / frequency)`: the bucket has `2^(b - 1)` symbols, so an offset times it stays below 2^32 and
    /// its top `b - 1` bits are the quotient. 0 where the bucket holds one symbol.
    pub ent: [u64; 16 * MODELS],
    /// 8 a model: the first slots of buckets 1 to 8.
    pub starts: [i32; 8 * MODELS],
    /// `[k * 256 + m]`: the lowest `k` set bits of `m`, `k` up to 8.
    pub keep: [u8; 9 * 256],
    /// For each set of eight lanes, a byte a lane: how many lower lanes are in it, or 0x80 for a lane that is not.
    pub spread: [u64; 256],
}

impl LaneTables {
    pub fn new(tables: &Tables) -> Box<Self> {
        let mut t = Box::new(Self {
            ent: [0; 16 * MODELS],
            starts: [0; 8 * MODELS],
            keep: [0; 9 * 256],
            spread: [0; 256],
        });
        for m in 0..MODELS {
            let (freq, start) = tables.model(m);
            for b in 0..BUCKETS {
                if b > 0 {
                    t.starts[8 * m + b - 1] = start[b] as i32;
                }
                // Slot 0 is never used: symbol 0 owns slots 1 to f - 1.
                let (first, f, reciprocal) = match (b, freq[b]) {
                    (0, f) => (1, f.saturating_sub(1), 0),
                    (_, 0) => continue,
                    (1, f) => (start[1], f, 0),
                    (b, f) => (start[b], f, (1u64 << (33 - b)).div_ceil(u64::from(f))),
                };
                t.ent[16 * m + b] = u64::from(first | f << 16) | reciprocal << 32;
            }
        }
        for m in 0..256usize {
            let mut spread = [0x80u8; 8];
            for lane in (0..8).filter(|lane| m >> lane & 1 != 0) {
                let below = (m & ((1 << lane) - 1)).count_ones() as usize;
                spread[lane] = below as u8;
                for k in below + 1..9 {
                    t.keep[256 * k + m] |= 1 << lane;
                }
            }
            t.spread[m] = u64::from_le_bytes(spread);
        }
        t
    }

    /// Fills `out` with symbols, 16 bytes for each of the `per` (1 or 2) symbols a lane gives a block; a lane's two
    /// lie side by side. `false` = the stream ends early or is corrupt, or the arguments are bad.
    pub fn rows(&self, widths: &[u8], per: usize, src: &[u8], out: &mut [u8]) -> bool {
        let mut padded = [0u8; 16];
        let Some(head) = padded.get_mut(..widths.len()) else {
            return false;
        };
        head.copy_from_slice(widths);
        // SAFETY: live slices with their lengths; `out` is exclusive and apart from the inputs. The kernel checks every
        // length it relies on.
        let status = unsafe {
            victory_blood_bcpack_lanes(
                self.ent.as_ptr(),
                self.ent.len(),
                self.starts.as_ptr(),
                self.starts.len(),
                self.keep.as_ptr(),
                self.keep.len(),
                self.spread.as_ptr(),
                self.spread.len(),
                padded.as_ptr(),
                padded.len(),
                src.as_ptr(),
                src.len(),
                out.as_mut_ptr(),
                out.len(),
                widths.len() as u32,
                per as u32,
            )
        };
        status == 0
    }
}

/// `victory_formats::bcpack::decode` with the lanes in Blood: the same bytes, the same refusals. `lanes` must be made
/// from `tables`. Call only where [`supported`].
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables, lanes: &LaneTables) -> Result<(), Error> {
    decode_with(bc, src, dst, tables, |widths, per, src, out| lanes.rows(widths, per, src, out))
}
