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
    /// The container's 16-hex-digit content hash (`shader-names`).
    pub hash: String,
    pub program: NativeProgram,
}

/// The archive's bytes, if it is there.
pub fn open() -> Option<Vec<u8>> {
    let path = std::env::var("ARCHDIFF_ARCHIVE").unwrap_or_else(|_| ARCHIVE.to_owned());
    std::fs::read(Path::new(&path)).ok()
}

/// The stage `ARCHDIFF_STAGE` asks for (`cs` default, `ms`, `ps`).
pub fn wanted_stage() -> HwStage {
    match std::env::var("ARCHDIFF_STAGE").as_deref() {
        Ok("ms") => HwStage::Ms,
        Ok("ps") => HwStage::Ps,
        _ => HwStage::Cs,
    }
}

/// Every program of the wanted stage (`ARCHDIFF_STAGE`) whose record name
/// contains `filter`, unpacked, in file order, at most `limit`.
pub fn compute(data: &[u8], filter: &str, limit: usize) -> Vec<Entry> {
    let stage = wanted_stage();
    // `ARCHDIFF_SKIP=n`: leave out the first n matches (programs of one name differ by variant).
    let mut skip: usize = std::env::var("ARCHDIFF_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // `ARCHDIFF_HASH=<hex>[,<hex>...]`: only containers whose content hash starts so.
    let hashes: Option<Vec<String>> =
        std::env::var("ARCHDIFF_HASH").ok().map(|v| v.split(',').map(str::to_owned).collect());
    let mut out = Vec::new();
    for record in sgd5::records(data) {
        let Some(name) = record.name else { continue };
        if !name.contains(filter) {
            continue;
        }
        let Some(bytes) = record.unpack() else { continue };
        let hash = hash16(&bytes);
        if hashes.as_ref().is_some_and(|h| !h.iter().any(|x| hash.starts_with(x.as_str()))) {
            continue;
        }
        let Ok(container) = Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        if let Some(program) = programs.into_iter().find(|p| p.stage == stage) {
            if skip > 0 {
                skip -= 1;
                continue;
            }
            out.push(Entry { name: name.to_owned(), hash, program });
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

/// Registers some instruction at or after `offset` (file order, so a superset
/// of what is live there) reads.
pub fn read_after(program: &NativeProgram, offset: usize) -> std::collections::BTreeSet<victory_shader::ir::Reg> {
    let mut live = std::collections::BTreeSet::new();
    if let Ok(p) = victory_shader::ir::build(&program.patched_code(), program.wave64, program.vgprs) {
        for inst in p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.machine.offset > offset) {
            live.extend(inst.reads.iter().map(|r| r.0));
        }
    }
    live
}

/// The program with every instruction after number `k` of `list` replaced by
/// `s_endpgm` (a literal's extra words become `s_nop`): branches keep their
/// targets, and a path that leaves the first `k + 1` instructions ends there.
/// The prefix cut that works across branches.
pub fn end_after(program: &NativeProgram, list: &[victory_shader::gfx10::Instruction], k: usize) -> NativeProgram {
    let mut cut = program.clone();
    for inst in &list[k + 1..] {
        for w in 0..inst.words.len() {
            let at = inst.offset + 4 * w;
            let word: u32 = if w == 0 { 0xBF81_0000 } else { 0xBF80_0000 };
            cut.code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    cut
}

/// The 16 hex digits the shader-name table and the logs name a container by.
pub fn hash16(container: &[u8]) -> String {
    victory_core::hash::hash(container).to_hex()[..16].to_owned()
}
