//! Translates walker programs (every one with a BVH node test) and, with
//! `--sample N`, every Nth other program, offline: one line per program with
//! a hash of its SPIR-V and the validator's verdict, so two builds or two
//! switch settings can be compared with `diff`.
//!
//! `cargo run -p victory-shaders --example rt_emit -- <shaders.rpf> [--sample N] [--out DIR] [--tabled]`
//!
//! For the ray-query cut: `VICTORY_BVH_RAY_QUERY=1 VICTORY_SPV_FEATURES=8000007f`.
use std::sync::Arc;

use rayon::prelude::*;
use victory_shader::psv::Psv;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::validate::{Validity, validate};

fn walks(code: &[u8]) -> bool {
    victory_shader::gfx10::decode(code).is_ok_and(|l| {
        l.iter().any(|i| matches!(i.name(), Some("image_bvh_intersect_ray" | "image_bvh64_intersect_ray")))
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("shaders.rpf");
    let (mut sample, mut out, mut tabled) = (0usize, None, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--sample" => sample = args.next().and_then(|v| v.parse().ok()).expect("--sample N"),
            "--out" => out = Some(std::path::PathBuf::from(args.next().expect("--out DIR"))),
            "--tabled" => tabled = true,
            other => panic!("unknown argument {other}"),
        }
    }
    if let Some(dir) = &out {
        std::fs::create_dir_all(dir).expect("out dir");
    }
    let data = std::fs::read(path).expect("archive");
    let mut lines: Vec<String> = sources(&data)
        .par_iter()
        .enumerate()
        .flat_map_iter(|(n, s)| {
            let none = Vec::new;
            let Some(bytes) = s.bytes() else { return none() };
            let hash = victory_shaders::names::hash16(&bytes);
            let is_tabled = u64::from_str_radix(&hash, 16).is_ok_and(|h| victory_shader::rt_sites::of(h).is_some());
            if tabled && !is_tabled {
                return none();
            }
            let Ok(c) = Container::parse(&bytes) else { return none() };
            let Some(Ok(programs)) = c.part(FourCC::DXIL).map(|d| native_programs(d.data)) else { return none() };
            let walker = programs.iter().any(|p| walks(&p.code));
            if !walker && !(sample > 0 && n % sample == 0) {
                return none();
            }
            let psv = c.part(FourCC::PSV0).and_then(|x| Psv::parse(x.data).ok());
            programs
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let psv = psv.clone().filter(|x| x.is_stage(p.stage)).map(Arc::new);
                    let kind = if walker { "walker" } else { "other" };
                    let made = victory_shader::emit::with_program(&hash, || {
                        victory_spirv_emit::driver::translate_full(p, false, psv)
                    });
                    match made {
                        Ok(t) => {
                            if let Some(dir) = &out {
                                std::fs::write(dir.join(format!("{hash}-{k}.spv")), &t.spirv).expect("write");
                            }
                            let verdict = match validate(&t.spirv) {
                                Validity::Valid => "valid".to_owned(),
                                Validity::Invalid(why) => format!("INVALID {}", why.lines().next().unwrap_or("")),
                                Validity::Unavailable => "unchecked".to_owned(),
                            };
                            let sum = victory_shaders::names::hash16(&t.spirv);
                            format!("{hash}-{k} {kind} {sum} {} {verdict}", t.spirv.len())
                        }
                        Err(e) => format!("{hash}-{k} {kind} error {e}"),
                    }
                })
                .collect()
        })
        .collect();
    lines.sort();
    for line in &lines {
        println!("{line}");
    }
    println!(
        "programs {}, cut walks {}, left {}",
        lines.len(),
        victory_shader::rt_sites::cut::WIRED.load(std::sync::atomic::Ordering::Relaxed),
        victory_shader::rt_sites::cut::REFUSED.load(std::sync::atomic::Ordering::Relaxed)
    );
}
