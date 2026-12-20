//! Which compute programs add to memory with atomics (see [`super::accumulates`]).

use parking_lot::Mutex;

pub(crate) fn accumulates_of(hash: &str, container: &[u8]) -> bool {
    accumulates_cached(hash, container)
}

pub(super) fn accumulates_cached(hash: &str, container: &[u8]) -> bool {
    static SEEN: Mutex<Option<std::collections::HashMap<String, bool>>> = Mutex::new(None);
    if let Some(&known) = SEEN.lock().get_or_insert_with(Default::default).get(hash) {
        return known;
    }
    let found = accumulates(container);
    SEEN.lock().get_or_insert_with(Default::default).insert(hash.to_owned(), found);
    found
}

/// Whether a compute container's program updates buffer or image memory with atomics
/// (`buffer_atomic_*`, `image_atomic_*`, `global/flat_atomic_*`; LDS atomics are its own).
/// Such a write adds to what is there, so it does not make a tainted range whole again:
/// `DepthOfField:CS_TileClassificationNeighborhood3x3` adds its tile count to the heat-haze
/// dispatch record that `CS_ResetIndirectArgsBuffer` zeroes; with the reset dropped, the
/// record is last frame's count plus this frame's, and the ready adder used to clear the taint.
pub(crate) fn accumulates(container: &[u8]) -> bool {
    use victory_shader::gfx10::Encoding;
    let Ok(c) = victory_shader::Container::parse(container) else {
        return false;
    };
    let Some(part) = c.part(victory_shader::FourCC::DXIL) else {
        return false;
    };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else {
        return false;
    };
    programs.iter().filter(|p| p.stage == victory_shader::native::HwStage::Cs).any(|p| {
        victory_shader::gfx10::decode(&p.code).is_ok_and(|insts| {
            insts.iter().any(|i| {
                matches!(
                    i.encoding,
                    Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global
                ) && i.name().is_some_and(|n| n.contains("atomic"))
            })
        })
    })
}

