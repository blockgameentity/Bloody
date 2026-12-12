//! The SPIR-V of a list of programs, as this process's environment translates them, for a
//! byte-for-byte A/B of translator switches (one process per side: switches are read once).
//!
//! `ARCHDIFF_TABLE=<file>` (every 16-digit hex word is one of our hashes) `ARCHDIFF_DUMP=<dir>`
//! `[ARCHDIFF_HOST=32]`: `cargo nextest run -p victory-spirv-emit dump_table --run-ignored all
//! --no-capture` writes `<dir>/<hash>.spv` (or `<hash>.refused`) and prints one line per program
//! with its name, stage, SPIR-V size and the validator's verdict.

use std::collections::HashSet;

use victory_game::sgd5;

use super::archive;

#[test]
#[ignore = "needs the archive, ARCHDIFF_TABLE and ARCHDIFF_DUMP"]
fn dump_table() {
    let (Some(data), Ok(file), Ok(dir)) =
        (archive::open(), std::env::var("ARCHDIFF_TABLE"), std::env::var("ARCHDIFF_DUMP"))
    else {
        return;
    };
    let host: u32 = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    victory_shader::emit::set_host_max_wave(host);
    std::fs::create_dir_all(&dir).expect("ARCHDIFF_DUMP is a directory");
    let text = std::fs::read_to_string(&file).expect("ARCHDIFF_TABLE reads");
    let wanted: HashSet<&str> =
        text.split(|c: char| !c.is_ascii_hexdigit()).filter(|w| w.len() == 16).collect();
    let mut jobs = Vec::new();
    let mut seen = HashSet::new();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        if wanted.contains(hash.as_str()) && seen.insert(hash.clone()) {
            jobs.push((hash, record.name.unwrap_or("").to_owned(), bytes));
        }
    }
    let threads: usize = std::env::var("ARCHDIFF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some((hash, name, bytes)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    match crate::driver::translate(bytes) {
                        Ok(t) => {
                            let why = crate::validate::validate(&t.spirv).reason().map(|r| r.to_string());
                            std::fs::write(format!("{dir}/{hash}.spv"), &t.spirv).expect("write");
                            println!("{hash}\t{name}\t{}\tvalid={}", t.spirv.len(), why.unwrap_or_else(|| "yes".into()));
                        }
                        Err(e) => {
                            std::fs::write(format!("{dir}/{hash}.refused"), e.to_string()).expect("write");
                            println!("{hash}\t{name}\trefused {e}");
                        }
                    }
                }
            });
        }
    });
    println!("programs found: {} of {}", seen.len(), wanted.len());
}
