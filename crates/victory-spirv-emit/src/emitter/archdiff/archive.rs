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
    // `ARCHDIFF_SHARD=i/n`: every n-th record, from the i-th.
    let (first, step) = std::env::var("ARCHDIFF_SHARD")
        .ok()
        .and_then(|v| v.split_once('/').and_then(|(i, n)| Some((i.parse().ok()?, n.parse().ok()?))))
        .unwrap_or((0usize, 1usize));
    let entry = |record: sgd5::Record<'_>| {
        let name = record.name.filter(|n| n.contains(filter))?;
        let bytes = record.unpack()?;
        let hash = hash16(&bytes);
        if hashes.as_ref().is_some_and(|h| !h.iter().any(|x| hash.starts_with(x.as_str()))) {
            return None;
        }
        let container = Container::parse(&bytes).ok()?;
        let programs = native_programs(container.part(FourCC::DXIL)?.data).ok()?;
        let program = programs.into_iter().find(|p| p.stage == stage)?;
        let program = if std::env::var_os("ARCHDIFF_PS_AS_CS").is_some() { ps_as_cs(program) } else { program };
        Some(Entry { name: name.to_owned(), hash, program })
    };
    let records = sgd5::records(data).skip(first).step_by(step.max(1));
    if limit == usize::MAX {
        use rayon::prelude::*;
        let records: Vec<_> = records.collect();
        let mut out: Vec<Entry> = records.into_par_iter().filter_map(entry).collect();
        out.drain(..skip.min(out.len()));
        return out;
    }
    let mut out = Vec::new();
    for e in records.filter_map(entry) {
        if skip > 0 {
            skip -= 1;
            continue;
        }
        out.push(e);
        if out.len() >= limit {
            break;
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

/// `ARCHDIFF_PS_OPEN=1` (with `ARCHDIFF_PS_AS_CS`): no branch is taken and no lane leaves EXEC, so every instruction runs
/// once, in code order, in every lane, on both sides. For what lies behind tests of depth and coverage, which no seed
/// passes while the position reads zero. The control flow itself is not compared then.
///
/// `s_ff1` of a lane mask for a `v_readlane` finds the first live lane of EXEC, not of the mask: behind an open guard the
/// mask can be empty, and lane -1 is lane 63 on the console and 31 in a half (nothing reads it with the guard in place).
fn open_guards(code: &mut [u8], list: &[victory_shader::gfx10::Instruction]) {
    const NOP: u32 = 0xBF80_0000;
    for (k, inst) in list.iter().enumerate() {
        if matches!(inst.name(), Some("s_ff1_i32_b64" | "s_ff1_i32_b32")) {
            let picks = u32::from_le_bytes(code[inst.offset..][..4].try_into().unwrap()) >> 16 & 0x7f;
            // VOP3 `v_readlane_b32`: the lane select is source 1.
            let reads = |i: &victory_shader::gfx10::Instruction| i.name() == Some("v_readlane_b32") && i.words[1] >> 9 & 0x1ff == picks;
            if list[k + 1..].iter().take(200).any(reads) {
                code[inst.offset] = 126;
                continue;
            }
        }
        let name = inst.name().unwrap_or("");
        let w = inst.words[0];
        let dst = w >> 16 & 0x7f;
        let first = if name.contains("saveexec") {
            // `s_mov_b64 dst, exec` / `s_mov_b32 dst, exec_lo`
            (if name.ends_with("b64") { 0xBE80_047E } else { 0xBE80_037E }) | dst << 16
        } else if name.starts_with("s_cbranch_") || name.starts_with("v_cmpx_") || (w >> 30 == 2 && w >> 23 & 0x7f < 0x60 && dst == 126) {
            NOP
        } else {
            continue;
        };
        for k in 0..inst.words.len() {
            let word = if k == 0 { first } else { NOP };
            code[inst.offset + 4 * k..][..4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// `ARCHDIFF_PS_AS_CS=1`: a pixel program run as a compute program, its export patches applied
/// and its exports turned into `s_nop`, so the reference and the translation can be compared
/// register by register (`explain_first` cuts). The pixel system values (barycentrics, position)
/// read as zero on both sides; textures read zero on both sides as always.
pub fn ps_as_cs(program: NativeProgram) -> NativeProgram {
    use victory_shader::native::{ComputeIo, StageIo};
    if program.stage != HwStage::Ps {
        return program;
    }
    let mut code = program.patched_code();
    if let Ok(list) = victory_shader::gfx10::decode(&code) {
        for inst in list.iter().filter(|i| i.name() == Some("exp")) {
            for w in 0..inst.words.len() {
                code[inst.offset + 4 * w..][..4].copy_from_slice(&0xBF80_0000u32.to_le_bytes());
            }
        }
        if std::env::var_os("ARCHDIFF_PS_OPEN").is_some() {
            open_guards(&mut code, &list);
        }
        // Interpolants (a compute stage has none): `v_interp_p1_f32` / `v_interp_mov_f32` become
        // `v_cvt_f32_u32 vdst, v0` (the lane's index as a float) and `v_interp_p2_f32` scales it
        // by an inline constant chosen by attribute and channel, so every lane sees its own
        // value and a branch on an interpolant diverges across the wave.
        for inst in list.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("v_interp_"))) {
            let w = u32::from_le_bytes(code[inst.offset..][..4].try_into().unwrap());
            if w >> 26 == 0x35 && inst.words.len() == 2 {
                // A VOP3 interpolation (`v_interp_p2_f16`, `_p1ll_f16`, ...): `v_cvt_f32_u32` as VOP3.
                let dst = w & 0xff;
                // `v_interp_p2_f16` writes a half (op_sel[3] picks it; omod/clamp apply): its stand-in
                // is `v_cvt_f16_f32` of the attribute's inline constant (as the f32 forms) as VOP3 with the same op_sel/clamp/omod, so the consumers read
                // halves on both sides (`VICTORY_INTERP_F16`).
                if (w >> 16) & 0x3ff == 0x35a {
                    let w1 = u32::from_le_bytes(code[inst.offset + 4..][..4].try_into().unwrap());
                    let new0 = (w & 0xF800) | (0x35 << 26) | (0x18a << 16) | dst;
                    code[inst.offset..][..4].copy_from_slice(&new0.to_le_bytes());
                    code[inst.offset + 4..][..4].copy_from_slice(&((240 + ((w1 & 0x3f) * 4 + (w1 >> 6 & 3)) % 8) | (w1 & (3 << 27))).to_le_bytes());
                    continue;
                }
                code[inst.offset..][..4].copy_from_slice(&((0x35 << 26) | (0x186 << 16) | dst).to_le_bytes());
                code[inst.offset + 4..][..4].copy_from_slice(&256u32.to_le_bytes());
                continue;
            }
            if w >> 26 != 0x32 {
                continue;
            }
            let (dst, op, attr, chan) = ((w >> 18) & 0xff, (w >> 16) & 3, (w >> 10) & 0x3f, (w >> 8) & 3);
            let new = if op == 1 {
                // v_mul_f32 vdst, <0.5 | -0.5 | 1.0 | ... | -4.0>, vdst
                (0x08 << 25) | dst << 17 | dst << 9 | (240 + (attr * 4 + chan) % 8)
            } else {
                // v_cvt_f32_u32 vdst, v0
                0x7E00_0000 | dst << 17 | 0x06 << 9 | 256
            };
            code[inst.offset..][..4].copy_from_slice(&new.to_le_bytes());
        }
    }
    let users = program.layout.iter().map(|p| u32::from(p.user_data) + u32::from(p.sgprs)).max().unwrap_or(0).min(31);
    // `ARCHDIFF_PS_THREADS` (default 32): 64 runs a wave64 pixel program as a whole wave, both
    // host halves at host wave 32.
    let threads = std::env::var("ARCHDIFF_PS_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    NativeProgram { stage: HwStage::Cs, io: StageIo::Cs(ComputeIo { rsrc2: users << 1, threads: [threads, 1, 1] }), code, ..program }
}

/// The first live lane for a `v_readlane` is taken from EXEC (`2c44e4b2`'s idiom); a bit search for anything else stays.
#[test]
fn open_guards_never_reads_lane_minus_one() {
    let words = [
        0x8780_7E4Cu32, // s_and_b64 s[0:1], s[76:77], exec
        0xBE80_1400,    // s_ff1_i32_b64 s0, s[0:1]
        0xD760_0016,    // v_readlane_b32 s22, v50, s0
        0x0000_0132,
        0xBE84_1404, // s_ff1_i32_b64 s4, s[4:5], read by no v_readlane
        0xBF81_0000,
    ];
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let list = victory_shader::gfx10::decode(&code).unwrap();
    open_guards(&mut code, &list);
    let after: Vec<u32> = code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    assert_eq!(after, [words[0], 0xBE80_147E, words[2], words[3], words[4], words[5]]);
}
