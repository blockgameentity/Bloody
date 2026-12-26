//! Which native programs leave memory as they found it: what a draw's shaders must do before it may be recorded again
//! (`victory_vulkan::repeat_probe::draws`).

use crate::gfx10::{Encoding, Instruction};

/// Whether `i` may write memory that outlives the draw: buffers, images, global memory or GDS. LDS and scratch are the
/// invocation's own. An opcode with no name in a memory encoding counts as a write.
fn writes(i: &Instruction) -> bool {
    match i.encoding {
        Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global | Encoding::Smem => {
            i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
        }
        // Bit 17 of the first word: GDS instead of LDS (ordered counts and `ds_gws_*` too).
        Encoding::Ds => i.words.first().is_none_or(|w| w >> 17 & 1 != 0),
        _ => false,
    }
}

/// Whether every native program of `container` is decoded whole and none writes memory. Anything unreadable: `false`.
pub fn keeps_memory(container: &[u8]) -> bool {
    let Ok(c) = crate::Container::parse(container) else { return false };
    let Some(part) = c.part(crate::FourCC::DXIL) else { return false };
    let Ok(programs) = crate::native::native_programs(part.data) else { return false };
    !programs.is_empty()
        && programs.iter().all(|p| crate::gfx10::decode(&p.code).is_ok_and(|insts| !insts.iter().any(writes)))
}

/// Threads of a workgroup of `container`'s mesh program, as the emitter declares them; `None` without one that can be read.
pub fn mesh_threads(container: &[u8]) -> Option<u32> {
    let c = crate::Container::parse(container).ok()?;
    let programs = crate::native::native_programs(c.part(crate::FourCC::DXIL)?.data).ok()?;
    programs.iter().find_map(|p| match &p.io {
        crate::native::StageIo::Ms(ms) => Some(ms.threads.clamp(1, 128)),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(encoding: Encoding, opcode: u16, word: u32) -> Instruction {
        Instruction { offset: 0, encoding, opcode, words: vec![word, 0] }
    }

    #[test]
    fn stores_atomics_gds_and_unknown_memory_opcodes_write() {
        for (encoding, opcode, name) in [
            (Encoding::Mubuf, 0x1c, "buffer_store_dword"),
            (Encoding::Mtbuf, 0x4, "tbuffer_store_format_x"),
            (Encoding::Global, 0x1c, "global_store_dword"),
            (Encoding::Smem, 0x10, "s_store_dword"),
        ] {
            let i = inst(encoding, opcode, 0);
            assert_eq!(i.name(), Some(name));
            assert!(writes(&i), "{name}");
        }
        let unknown = inst(Encoding::Mtbuf, 0xffff, 0);
        assert_eq!(unknown.name(), None);
        assert!(writes(&unknown));
        assert!(writes(&inst(Encoding::Ds, 0x3e, 1 << 17)), "ds_append gds");
    }

    #[test]
    fn loads_and_lds_do_not_write() {
        for (encoding, opcode, name) in [
            (Encoding::Mubuf, 0xc, "buffer_load_dword"),
            (Encoding::Smem, 0x8, "s_buffer_load_dword"),
            (Encoding::Ds, 0x3e, "ds_append"),
        ] {
            let i = inst(encoding, opcode, 0);
            assert_eq!(i.name(), Some(name));
            assert!(!writes(&i), "{name}");
        }
    }

    #[test]
    fn a_container_that_cannot_be_read_is_not_vouched_for() {
        assert!(!keeps_memory(&[]));
        assert_eq!(mesh_threads(&[]), None);
        assert!(!keeps_memory(b"DXBC but not really"));
    }
}
