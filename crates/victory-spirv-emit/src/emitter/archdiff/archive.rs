//! The title's `shaders.rpf`: named containers and their native programs.

use std::path::Path;

use victory_game::sgd5;
use victory_shader::native::{HwStage, NativeProgram, native_programs};
use victory_shader::{Container, FourCC};

/// Where the archive lives on the development machine.
pub const ARCHIVE: &str = "/home/desu/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf";

/// One named container's native program of the wanted stage.
pub struct Entry {
    pub name: String,
    pub program: NativeProgram,
}

/// The archive's bytes, if it is there.
pub fn open() -> Option<Vec<u8>> {
    let path = std::env::var("ARCHDIFF_ARCHIVE").unwrap_or_else(|_| ARCHIVE.to_owned());
    std::fs::read(Path::new(&path)).ok()
}

/// Every compute program whose record name contains `filter`, unpacked, in
/// file order, at most `limit`.
pub fn compute(data: &[u8], filter: &str, limit: usize) -> Vec<Entry> {
    let mut out = Vec::new();
    for record in sgd5::records(data) {
        let Some(name) = record.name else { continue };
        if !name.contains(filter) {
            continue;
        }
        let Some(bytes) = record.unpack() else { continue };
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        if let Some(program) = programs.into_iter().find(|p| p.stage == HwStage::Cs) {
            out.push(Entry { name: name.to_owned(), program });
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}
