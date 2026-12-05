//! `VICTORY_FIND_CODE`: which shader container holds a piece of bare GFX10
//! code. A console pipeline description (device methods 0x1c8 and 0x218)
//! hands over code with no container; every native program starts with a
//! 24-byte header that carries its hash (two `v_nop`s with literals), and the
//! containers in `shaders.rpf` carry the same header, so the header finds the
//! container and with it the root layout and stage data the code needs.

use std::path::PathBuf;

use victory_shader::native::NativeProgram;

/// The header bytes that identify a program.
pub const HEADER: usize = 24;

/// One block to find: where it came from and its bytes.
pub struct Needle {
    path: PathBuf,
    code: Vec<u8>,
}

/// The blocks `VICTORY_FIND_CODE` names: one file, or every file in a folder
/// that is long enough to be code (a description's hash records are 20 B).
pub fn needles() -> Vec<Needle> {
    let Some(at) = std::env::var_os("VICTORY_FIND_CODE").map(PathBuf::from) else {
        return Vec::new();
    };
    let paths: Vec<PathBuf> = if at.is_dir() {
        let mut all: Vec<PathBuf> = std::fs::read_dir(&at)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().contains("Gfx10"))
            .collect();
        all.sort();
        all
    } else {
        vec![at]
    };
    paths
        .into_iter()
        .filter_map(|path| {
            let code = std::fs::read(&path).ok()?;
            (code.len() >= 64).then_some(Needle { path, code })
        })
        .collect()
}

/// Prints each needle `program` matches; `found` marks them.
pub fn check(
    needles: &[Needle],
    found: &mut [bool],
    program: &NativeProgram,
    label: impl Fn() -> String,
) {
    if program.code.len() < HEADER {
        return;
    }
    for (needle, seen) in needles.iter().zip(found.iter_mut()) {
        if needle.code[..HEADER] != program.code[..HEADER] {
            continue;
        }
        *seen = true;
        let n = program.code.len().min(needle.code.len());
        println!(
            "code match: {} -> {:?} {} B (block {} B, body equal over {} B: {}) {}",
            needle.path.display(),
            program.stage,
            program.code.len(),
            needle.code.len(),
            n,
            program.code[..n] == needle.code[..n],
            label()
        );
    }
}

/// The needles nothing matched.
pub fn report(needles: &[Needle], found: &[bool]) {
    if needles.is_empty() {
        return;
    }
    let missing: Vec<_> = needles
        .iter()
        .zip(found)
        .filter(|(_, f)| !**f)
        .map(|(n, _)| n.path.display().to_string())
        .collect();
    println!(
        "code blocks: {} matched, {} not",
        needles.len() - missing.len(),
        missing.len()
    );
    for path in missing {
        println!("  no container: {path}");
    }
}
