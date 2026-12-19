//! G20: what the driver keeps in *host* memory per pipeline, and what destroying one gives back.
//!
//! A plain game load holds 5.2-5.4 GiB of glibc-mapped chunks at 60 s (`smaps.t<N>.malloc.hblkhd`, the
//! `other.anon` of the footprint) that only the NVIDIA driver can have made, growing with the pipelines
//! made (~1.5 MB per library part, ~1.2 MB per link, ~2.7 MB per compute, a least-squares fit over 67 runs:
//! `docs/status/driver-host-mem-2026-12-19.md`). The fit says nothing about whether *destroying* a pipeline
//! returns that memory (a link shares its parts' data?), nor whether destroying a part under a live link is
//! safe: `VICTORY_GPL_PART_KEEP=400` died with a SIGSEGV in `libnvidia-glcore` 31 s into w122 side 4. This
//! gate measures both with real translated modules and no title.
//!
//! Phases, each printing glibc bytes in use (`uordblks + hblkhd`) and `RssAnon` before and after:
//! 1. N unique computes created, then destroyed;
//! 2. N pre-raster + N fragment parts (+ the two interface parts), then N links, then the links destroyed,
//!    then the parts;
//! 3. only with `VICTORY_G20_DESTROY_PARTS=1` (the crash class): N links kept, their parts destroyed, M more
//!    parts and links made. Do not run it first on a desktop GPU: read the verdict of 1-2 before.
//!
//! Each module is made unique by an `OpModuleProcessed "g20-<n>"` (the driver compiles every one afresh;
//! `__GL_SHADER_DISK_CACHE=0` keeps its disk cache from answering). Modules come from the SPIR-V cache like
//! G14 (`VICTORY_G14_SPV_CACHE`); `VICTORY_G20_VS`/`_PS`/`_CS` name the hashes, `VICTORY_G20_N` the count (64).
//!
//! Run: `scripts/gpu env VICTORY_GATES=G20 __GL_SHADER_DISK_CACHE=0 cargo nextest run -p victory-vulkan
//! g20_driver_host_mem --no-capture` and read the `GATE G20` lines. CPU part: `cargo nextest run -p victory-vulkan g20_cpu`.

use ash::vk;

use super::g14_spv::{check_module, load_real};
use super::{opted_in, say};
use crate::pipeline::{Layout, Pipeline, Stage};
use crate::pipeline_library as lib;

const DEFAULT_VS: &str = "5fdfc8d9993a7b3b";
const DEFAULT_PS: &str = "a65d3d1c7388e353";
const DEFAULT_CS: &str = "02e29c340c3814a6";

/// The words of a module as an iterator-friendly vector.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Opcodes that come before `OpModuleProcessed` in a module's layout (capabilities up to debug names).
fn is_preamble(op: u32) -> bool {
    // Source continued, source, source extension, name, member name, string, capability, extension,
    // ext-inst import, memory model, entry point, execution mode, execution mode id, module processed, no line.
    matches!(op, 2..=7 | 10 | 11 | 14..=17 | 317 | 330 | 331)
}

/// `module` with an `OpModuleProcessed "g20-<n>"` just after its debug section: a different module to the
/// driver, the same program. Pure; checked with [`check_module`].
pub(super) fn unique(module: &[u8], n: u32) -> Vec<u8> {
    let w = words(module);
    let mut at = 5;
    while at < w.len() {
        let (op, count) = (w[at] & 0xffff, (w[at] >> 16) as usize);
        if !is_preamble(op) || count == 0 {
            break;
        }
        at += count;
    }
    let mut text = format!("g20-{n}").into_bytes();
    text.push(0);
    while text.len() % 4 != 0 {
        text.push(0);
    }
    let mut ins = vec![(((text.len() / 4 + 1) as u32) << 16) | 330];
    ins.extend(text.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
    let mut out = w[..at].to_vec();
    out.extend(ins);
    out.extend_from_slice(&w[at..]);
    out.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// glibc bytes in use (arena chunks + mapped chunks) and this process's anonymous resident bytes.
fn reading() -> (u64, u64) {
    // SAFETY: plain query of the process's malloc state.
    let m = unsafe { libc::mallinfo2() };
    let anon = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("RssAnon:").map(str::to_owned)))
        .and_then(|l| l.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()))
        .unwrap_or(0);
    ((m.uordblks as u64) + (m.hblkhd as u64), anon << 10)
}

fn mib(x: i128) -> String {
    format!("{:+.1} MiB", x as f64 / 1048576.0)
}

/// Prints one phase: the change of glibc bytes and RssAnon since `from`, per object, and returns the new reading.
fn phase(what: &str, from: (u64, u64), n: usize) -> (u64, u64) {
    let now = reading();
    let (dm, da) = (i128::from(now.0) - i128::from(from.0), i128::from(now.1) - i128::from(from.1));
    let per = |d: i128| if n == 0 { 0 } else { d / n as i128 / 1024 };
    say("G20", "INFO", &format!("{what}: malloc {} ({} KiB each), RssAnon {} ({} KiB each), n={n}", mib(dm), per(dm), mib(da), per(da)));
    now
}

fn n_of(var: &str, default: usize) -> usize {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(default)
}

fn compute_phase(dev: &crate::device::Device, layout: &Layout, cs: &[u8], n: usize) -> Result<(), String> {
    let base = reading();
    let mut pipes = Vec::new();
    for i in 0..n {
        let module = dev.shader_module(&unique(cs, i as u32))?;
        pipes.push(Pipeline::compute(dev, layout, &module, vk::PipelineCache::null())?);
    }
    let made = phase("compute: made", base, n);
    drop(pipes);
    phase("compute: destroyed", made, n);
    Ok(())
}

fn graphics_phase(dev: &crate::device::Device, layout: &Layout, vs: &[u8], ps: &[u8], n: usize, destroy_parts: bool) -> Result<(), String> {
    let base = reading();
    let none = vk::PipelineCache::null();
    let input = lib::vertex_input(dev, None, none)?;
    let output = lib::fragment_output(dev, &[vk::Format::R16G16B16A16_SFLOAT], None, none)?;
    let (mut pre, mut frag) = (Vec::new(), Vec::new());
    for i in 0..n {
        let vm = dev.shader_module(&unique(vs, i as u32))?;
        let pm = dev.shader_module(&unique(ps, i as u32))?;
        pre.push(lib::pre_raster(dev, layout, &[Stage { stage: vk::ShaderStageFlags::VERTEX, module: &vm }], none)?);
        frag.push(lib::fragment_shader(dev, layout, &Stage { stage: vk::ShaderStageFlags::FRAGMENT, module: &pm }, none)?);
    }
    let parts = phase("graphics: parts made (pre_raster + fragment)", base, 2 * n);
    let mut links = (0..n).map(|i| lib::link(dev, layout, &[&input, &pre[i], &frag[i], &output], false, none)).collect::<Result<Vec<_>, _>>()?;
    let linked = phase("graphics: links made (fast link)", parts, n);
    if destroy_parts {
        // The crash class: parts gone under live links, then more made.
        let before = reading();
        pre.truncate(0);
        frag.truncate(0);
        let gone = phase("graphics: parts destroyed under live links", before, 2 * n);
        let vm = dev.shader_module(&unique(vs, 10_000))?;
        let pm = dev.shader_module(&unique(ps, 10_000))?;
        let p = lib::pre_raster(dev, layout, &[Stage { stage: vk::ShaderStageFlags::VERTEX, module: &vm }], none)?;
        let f = lib::fragment_shader(dev, layout, &Stage { stage: vk::ShaderStageFlags::FRAGMENT, module: &pm }, none)?;
        links.push(lib::link(dev, layout, &[&input, &p, &f, &output], false, none)?);
        phase("graphics: one more link after the destroy", gone, 1);
        drop(links);
        return Ok(());
    }
    drop(links);
    let unlinked = phase("graphics: links destroyed (parts alive)", linked, n);
    drop((pre, frag));
    phase("graphics: parts destroyed", unlinked, 2 * n);
    Ok(())
}

#[test]
fn g20_driver_host_mem() {
    if !opted_in("G20") {
        return say("G20", "SKIP", "opt-in: VICTORY_GATES=G20 (set __GL_SHADER_DISK_CACHE=0)");
    }
    if std::env::var("__GL_SHADER_DISK_CACHE").as_deref() != Ok("0") {
        return say("G20", "SKIP", "set __GL_SHADER_DISK_CACHE=0: the driver's disk cache would answer every create");
    }
    let dev = match crate::device::create(c"g20_driver_host_mem", &[]) {
        Ok(Some(d)) => d,
        Ok(None) => return say("G20", "SKIP", "no Vulkan device"),
        Err(e) => panic!("device: {e}"),
    };
    let pick = |var: &str, default: &str| std::env::var(var).unwrap_or_else(|_| default.to_owned());
    let n = n_of("VICTORY_G20_N", 64);
    let layout = Layout::new(&dev).expect("layout");
    let mut failed = false;
    match load_real(&pick("VICTORY_G20_CS", DEFAULT_CS)) {
        Ok((cs, from)) => {
            say("G20", "INFO", &format!("compute module {from}"));
            if let Err(e) = compute_phase(&dev, &layout, &cs, n) {
                failed = true;
                say("G20", "FAIL", &format!("compute: {e}"));
            }
        }
        Err(e) => say("G20", "SKIP", &format!("no translated compute: {e}")),
    }
    let (vs, ps) = (load_real(&pick("VICTORY_G20_VS", DEFAULT_VS)), load_real(&pick("VICTORY_G20_PS", DEFAULT_PS)));
    match (vs, ps) {
        (Ok((vs, _)), Ok((ps, _))) => {
            let destroy = std::env::var("VICTORY_G20_DESTROY_PARTS").as_deref() == Ok("1");
            if let Err(e) = graphics_phase(&dev, &layout, &vs, &ps, n, destroy) {
                failed = true;
                say("G20", "FAIL", &format!("graphics: {e}"));
            }
        }
        (a, b) => say("G20", "SKIP", &format!("no translated vertex/pixel pair: {:?} / {:?}", a.err(), b.err())),
    }
    say("G20", if failed { "FAIL" } else { "PASS" }, "see the INFO lines: KiB of driver host memory per object, and what each destroy gave back");
}

#[cfg(test)]
mod g20_cpu {
    use super::*;

    /// A minimal valid module: header, `OpCapability Shader`, `OpMemoryModel`, `OpName %1 "x"`, `OpTypeVoid %1`.
    fn tiny() -> Vec<u8> {
        let w: [u32; 12] = [0x0723_0203, 0x0001_0500, 0, 3, 0, 0x0002_0011, 1, 0x0003_000e, 0, 1, 0x0002_0013, 1];
        let mut v: Vec<u32> = w.to_vec();
        // Insert an OpName after the memory model: `OpName %1 "x"` = 3 words.
        let name = [0x0003_0005u32, 1, 0x78];
        v.splice(10..10, name.iter().copied());
        v[3] = 3;
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn a_made_unique_module_is_valid_differs_and_keeps_the_program() {
        let base = tiny();
        check_module(&base).expect("the fixture is a module");
        let a = unique(&base, 1);
        let b = unique(&base, 2);
        check_module(&a).expect("unique module walks");
        assert_ne!(a, b);
        assert_ne!(a, base);
        // The program's own instructions follow the inserted one unchanged.
        let tail = &base[base.len() - 8..];
        assert!(a.ends_with(tail));
        // OpModuleProcessed (330) sits after the OpName (5) and before the type (19).
        let w = words(&a);
        let ops: Vec<u32> = {
            let (mut at, mut v) = (5, vec![]);
            while at < w.len() {
                v.push(w[at] & 0xffff);
                at += (w[at] >> 16) as usize;
            }
            v
        };
        assert_eq!(ops, vec![17, 14, 5, 330, 19]);
    }

    #[test]
    fn the_text_is_padded_to_whole_words_with_its_nul() {
        for n in [0, 9, 10, 99999] {
            let m = unique(&tiny(), n);
            check_module(&m).unwrap();
        }
    }

    #[test]
    fn the_delta_text_has_a_sign_and_a_unit() {
        assert_eq!(mib(1048576), "+1.0 MiB");
        assert_eq!(mib(-2097152), "-2.0 MiB");
    }
}
