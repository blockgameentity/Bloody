//! `descheap_module_check <shaders.rpf> <hash-prefix>...`
//!
//! CPU check of the heap form of real modules: translates each program with
//! `VICTORY_DESC_HEAP=1`, reports whether it uses the heap, whether the heap
//! mapping covers every binding it declares (`needs_legacy`), its
//! `DescriptorSet`/`Binding` decorations, and what `spirv-val` says
//! (vulkan1.4, when on `PATH`).
use std::collections::BTreeSet;
use std::io::Write;
use std::process::{Command, Stdio};

use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::sources::sources;
use victory_spirv_emit::driver::translate_program;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // SAFETY: single-threaded at this point.
    unsafe { std::env::set_var("VICTORY_DESC_HEAP", "1") };
    unsafe { std::env::set_var("VICTORY_HOST_MAX_WAVE", "32") };
    let data = std::fs::read(&args[0]).expect("read");
    for s in sources(&data) {
        let Some(bytes) = s.bytes() else { continue };
        let hash = victory_core::hash::hash(&bytes).to_hex()[..16].to_owned();
        if !args[1..].iter().any(|p| hash.starts_with(p.as_str())) {
            continue;
        }
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(progs) = native_programs(dxil.data) else { continue };
        for p in progs {
            let Ok(t) = victory_shader::emit::with_program(&hash, || translate_program(&p)) else {
                println!("{hash} {:?}: translation refused", p.stage);
                continue;
            };
            let words: Vec<u32> =
                t.spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let uses = victory_spirv_emit::emitter::heap_image::module_uses_descriptor_heap(&t.spirv);
            let legacy = victory_vulkan::desc_heap::pipeline::needs_legacy(&words);
            let mut decos = BTreeSet::new();
            let mut i = 5;
            while i < words.len() {
                let (op, n) = (words[i] & 0xffff, (words[i] >> 16) as usize);
                if n == 0 {
                    break;
                }
                if op == 71 && n >= 4 && (words[i + 2] == 33 || words[i + 2] == 34) {
                    decos.insert(format!("{}={}", if words[i + 2] == 34 { "set" } else { "binding" }, words[i + 3]));
                }
                i += n;
            }
            let val = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.4", "-"])
                .stdin(Stdio::piped())
                .stderr(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .ok()
                .and_then(|mut ch| {
                    ch.stdin.take()?.write_all(&t.spirv).ok()?;
                    ch.wait_with_output().ok()
                })
                .map_or("no spirv-val".to_owned(), |o| {
                    if o.status.success() { "valid".to_owned() } else { String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("").to_owned() }
                });
            println!("{hash} {:?}: {} words, heap={uses}, needs_legacy={legacy}, decorations {decos:?}, spirv-val: {val}", p.stage, words.len());
        }
    }
}
