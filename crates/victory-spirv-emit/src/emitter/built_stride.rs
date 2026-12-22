//! The stride of a `V#` the program builds around a root descriptor.
//!
//! A root SRV or UAV arrives as a bare address; the code makes the `V#` itself, OR-ing the
//! element stride into dword 1 (`s_or_b32 s13, s9, 0x00400000` is 64 bytes;
//! `resource::Source::Built::bits`), and an `idxen` access is at `index * stride`. The
//! translation used the access's own size (`dwords * 4`) instead: a `dwordx3` store into a
//! 64-byte element went to `index * 12`, and a `dwordx4` load of a 4-byte counter to
//! `index * 16`, past the buffer. `XboxBvhBuilder.dll`'s programs build every descriptor this
//! way.
//!
//! `VICTORY_BUILT_STRIDE=0` = the access's size.

use victory_shader::resource::{REGISTER, Source};

use super::Emitter;

pub(super) fn enabled() -> bool {
    std::env::var_os("VICTORY_BUILT_STRIDE").is_none_or(|v| v != "0")
}

/// The stride every source of a built descriptor agrees on; `None` for a descriptor that is
/// not built around a root parameter, or whose paths disagree.
fn stride_of(source: &Source) -> Option<u32> {
    let mut stride = None;
    for leaf in source.leaves() {
        let Source::Built { address, bits, .. } = leaf else { return None };
        if address.param == REGISTER {
            return None;
        }
        let this = bits >> 16 & 0x3fff;
        if stride.is_some_and(|s| s != this) {
            return None;
        }
        stride = Some(this);
    }
    stride
}

impl Emitter<'_> {
    /// The built stride of the access now being emitted.
    pub(super) fn built_stride(&self) -> Option<u32> {
        if !enabled() {
            return None;
        }
        let d = self.res.descriptors.iter().find(|d| d.site == self.site)?;
        stride_of(&d.source)
    }
}

#[cfg(test)]
mod tests {
    use victory_shader::resource::Address;

    use super::*;

    fn built(param: usize, stride: u32) -> Source {
        let address = Address { param, offset: 0, dynamic: None, register: None };
        Source::Built { address, bits: stride << 16, words: [u32::MAX, 0x1101_4fac] }
    }

    #[test]
    fn the_stride_is_the_one_in_dword_1_of_a_root_built_descriptor() {
        assert_eq!(stride_of(&built(2, 64)), Some(64));
        assert_eq!(stride_of(&Source::Phi { block: 1, args: vec![built(0, 8), built(1, 8)] }), Some(8));
        // Paths that disagree, a register address and a loaded descriptor are not ours to name.
        assert_eq!(stride_of(&Source::Phi { block: 1, args: vec![built(0, 8), built(1, 4)] }), None);
        assert_eq!(stride_of(&built(REGISTER, 64)), None);
        assert_eq!(stride_of(&Source::Constant(vec![0; 4])), None);
    }
}
