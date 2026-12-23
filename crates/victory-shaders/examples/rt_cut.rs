//! Checks the walk site tables against the title's programs: each program's
//! code key, and which sites the ray-query cut wires or refuses.
//!
//! `cargo run -p victory-shaders --example rt_cut -- <shaders.rpf>`
use victory_shader::rt_sites::{self, cut};
use victory_shader::{Container, FourCC, native_programs, rt_tables};
use victory_shaders::sources::sources;

fn main() {
    let path = std::env::args().nth(1).expect("shaders.rpf");
    let data = std::fs::read(path).expect("archive");
    listed(&data);
    let mut found = vec![None; rt_sites::SHADOW32.len()];
    for src in sources(&data) {
        let Some(bytes) = src.bytes() else { continue };
        let ours = u64::from_str_radix(&victory_shaders::names::hash16(&bytes), 16).expect("hex");
        let Some(n) = rt_sites::SHADOW32.iter().position(|t| t.ours == ours) else { continue };
        let dxil = Container::parse(&bytes).expect("container").part(FourCC::DXIL).expect("DXIL").data.to_vec();
        let p = native_programs(&dxil).expect("native").remove(0);
        if n == 1 {
            println!("layout {:?}", p.layout);
        }
        found[n] = Some(p);
    }
    let (mut wired, mut sites) = (0, 0);
    for (n, program) in found.iter().enumerate() {
        let table = &rt_sites::SHADOW32[n];
        sites += table.sites.len();
        let Some(program) = program else {
            println!("{:016x} {}: not in the archive", table.ours, table.name);
            continue;
        };
        let (len, fnv) = cut::key(&program.code);
        println!("key {n} ({len}, {fnv:#018x}),");
        match cut::of_table(program, n) {
            Ok(c) => {
                wired += c.wired.len();
                println!("{:016x} {}: {}/{} wired, {} ops", table.ours, table.name, c.wired.len(), table.sites.len(), c.ops.len());
                for (k, why) in &c.refused {
                    println!("    site {k}: {why}");
                }
            }
            Err(why) => println!("{:016x} {}: refused: {why}", table.ours, table.name),
        }
    }
    println!("wired {wired}/{sites}");
}

/// Each program of `rt_tables`: its code key, and what the cut wires of it.
fn listed(data: &[u8]) {
    for src in sources(data) {
        let Some(bytes) = src.bytes() else { continue };
        let ours = u64::from_str_radix(&victory_shaders::names::hash16(&bytes), 16).expect("hex");
        let Some(entry) = rt_tables::table().iter().find(|e| e.ours == ours) else { continue };
        let dxil = Container::parse(&bytes).expect("container").part(FourCC::DXIL).expect("DXIL").data.to_vec();
        let p = native_programs(&dxil).expect("native").remove(0);
        let (len, fnv) = cut::key(&p.code);
        println!("listed ({len}, {fnv:#018x}, {ours:#018x}),");
        match cut::listed::of_listed(&p, ours) {
            Ok(c) => {
                println!("{ours:016x} {}: {}/{} wired", entry.name, c.wired.len(), entry.sites.len());
                for (k, why) in &c.refused {
                    println!("    site {k}: {why}");
                }
            }
            Err(why) => println!("{ours:016x} {}: refused: {why}", entry.name),
        }
    }
}
