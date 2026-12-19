//! `ARCHDIFF_ROTATE_CENSUS=1`: every compute program whose IR changes under
//! `VICTORY_ROTATED_LOOPS` on (default) vs `=0` (rotated loops entered twice fused into one header
//! instead of node splitting), with its block count and whether the module
//! leaves the state machine, then the totals. `ARCHDIFF_HOST` is the host wave.

use super::archive;

fn translate(e: &archive::Entry, host: u32) -> String {
    let t = victory_shader::emit::with_host_max_wave(host, || {
        victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(&e.program))
    });
    match t {
        Ok(t) => format!("{} words machine={}", t.spirv.len() / 4, t.machine),
        Err(err) => format!("refused: {err}"),
    }
}

#[test]
fn rotate_census() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_ROTATE_CENSUS")) else { return };
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let set = |on: &str| {
        // SAFETY: nextest runs each test in its own process; no other thread reads it.
        unsafe { std::env::set_var("VICTORY_ROTATED_LOOPS", on) };
    };
    let (mut seen, mut moved) = (0usize, 0usize);
    for e in archive::compute(&data, "", usize::MAX) {
        set("0");
        let Ok(before) = victory_shader::spill::build(&e.program) else { continue };
        set("1");
        let after = victory_shader::spill::build(&e.program);
        seen += 1;
        let after_blocks = after.as_ref().map_or(0, |p| p.blocks.len());
        if after_blocks == before.blocks.len() {
            continue;
        }
        moved += 1;
        let on = translate(&e, host);
        set("0");
        let off = translate(&e, host);
        println!("{} {} blocks {} -> {after_blocks}: off {off} | on {on}", e.hash, e.name, before.blocks.len());
    }
    println!("rotate census: {seen} programs, {moved} change");
}
