//! `ARCHDIFF_TL=<dump dir>`: the tiled-lighting pixel program (`TL_PS_PBR_MATERIAL_STANDARD`
//! 70b2acaf and siblings) run on the console reference (`victory-isa-ref`) as one whole pixel wave,
//! on the inputs of a live load, to separate "our translation computes the wrong value from correct
//! inputs" (A) from "an input is wrong" (B).
//!
//! The program is a pure function of its pixel position and its two root tables: it has no
//! interpolants (`input_addr` 770 = position x/y + the unused centre barycentrics), reads the
//! G-buffer by `image_load` at the pixel, and sums lights it finds in the light buffers by wave-wide
//! loops (`dpp8` min/max reductions, `s_ff1` over masks), so it runs as a whole wave, 32 lanes laid
//! out as 4 x 2 quads = an 8 x 4 pixel block at `ARCHDIFF_TL_PIXEL=x,y` (default 1280,720).
//!
//! Inputs (see `tl_dump.rs`): `ARCHDIFF_TL` = a dump directory with `images/index.txt` (or
//! `at-*/images/`), optionally `ARCHDIFF_TL_VIEWS=<dir>` (default `<dir>/views`) from
//! `VICTORY_DUMP_VIEW_BIN`. A slot with no dump keeps the seeded fake descriptor, so a dump that
//! misses something runs anyway and says what it lacked (the dry run); its loops then follow noise
//! and stop at `ARCHDIFF_STEPS` (default here 3,000,000 per wave).
//!
//! Also: `ARCHDIFF_TL_HASH` (default 70b2acaf), `ARCHDIFF_TL_TABLES` (SGPRs holding table 0 / 1,
//! default `8,9`), `ARCHDIFF_SGPR=10:0,11:52921536` (the draw's root constants: `rc4=Constants([..])`
//! of `frame-dump.txt`), `ARCHDIFF_TL_LIT=<raw>:<W>x<H>` (an RGBA16F dump of the lit target,
//! e.g. a `CS_GenerateMaterialMasks` `+0xe0` or a post-TL image) to print beside the native output.
//! `cargo nextest run -p victory-spirv-emit tl_oracle --run-ignored all --no-capture`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

use victory_isa_ref::WAVE_LANES;
use victory_shader::gfx10::{Fields, Instruction, Operand};
use victory_shader::io::{self, Input};
use victory_shader::ir::{self, Reg};

use super::archive;
use super::fake::{self, Mem, Side};
use super::native;
use super::run::{setup, silence_panics};
use super::tl_dump::{self, TlBacking};
use super::tl_image::{Img, MODEL, TL_STATS};
use super::wg::native_group;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// How a program uses one table slot, from the instructions that reach its descriptor.
#[derive(Default, Debug)]
pub(super) struct Use {
    pub kinds: BTreeSet<String>,
    pub raw_cb: bool,
}

/// `(root table, byte offset)` of every descriptor the program loads (`s_load_dwordx4/x8` from a
/// table pointer SGPR pair) with the ops that then use it as a resource.
pub(super) fn census(list: &[Instruction], wave64: bool, tables: [u8; 2], alias: &[u8]) -> BTreeMap<(u32, u32), Use> {
    let mut at: HashMap<u8, (u32, u32)> = HashMap::new();
    let mut out: BTreeMap<(u32, u32), Use> = BTreeMap::new();
    for i in list {
        let Some(name) = i.name() else { continue };
        let f = i.fields(wave64);
        match &f {
            Fields::Smem { data: Some(Operand::Scalar { code: d, .. }), base: Operand::Scalar { code: b, .. }, offset, .. }
                if matches!(name, "s_load_dwordx4" | "s_load_dwordx8") =>
            {
                // The program copies table 1's pointer to s10 (`s_mov s10, s9; s_mov s9, 0`).
                let root = if *b == tables[0] { 0 } else if alias.contains(b) || *b == tables[1] { 1 } else { continue };
                at.insert(*d, (root, *offset as u32));
            }
            Fields::Smem { base: Operand::Scalar { code: b, .. }, .. } if name.starts_with("s_buffer_load") => {
                if let Some(k) = at.get(b) {
                    let u = out.entry(*k).or_default();
                    u.kinds.insert(name.to_owned());
                    u.raw_cb = true;
                }
            }
            Fields::Buffer { rsrc: Operand::Scalar { code, .. }, idxen, offen, .. } => {
                if let Some(k) = at.get(code) {
                    out.entry(*k).or_default().kinds.insert(format!("{name}{}{}", if *idxen { " idxen" } else { "" }, if *offen { " offen" } else { "" }));
                }
            }
            Fields::Image { rsrc: Operand::Scalar { code, .. }, .. } => {
                if let Some(k) = at.get(code) {
                    out.entry(*k).or_default().kinds.insert(name.split('_').take(2).collect::<Vec<_>>().join("_"));
                }
            }
            _ => {}
        }
    }
    out
}

/// The pixel of lane `l` of the wave: 4 x 2 quads of 2 x 2 pixels from `(x0, y0)`.
pub(super) fn lane_pixel(x0: u32, y0: u32, l: usize) -> (u32, u32) {
    let (q, p) = (l / 4, l % 4);
    (x0 + (q as u32 % 4) * 2 + (p as u32 & 1), y0 + (q as u32 / 4) * 2 + (p as u32 >> 1))
}

/// An RGBA16F raw dump's texel as floats.
fn lit_at(raw: &[u8], w: u32, x: u32, y: u32) -> Option<[f32; 4]> {
    let at = (y as usize * w as usize + x as usize) * 8;
    let b = raw.get(at..at + 8)?;
    let h = |k: usize| super::native_typed::half_to_f32(u16::from_le_bytes([b[2 * k], b[2 * k + 1]]));
    Some([h(0), h(1), h(2), h(3)])
}

#[test]
#[ignore = "needs ARCHDIFF_TL=<dump dir> and the archive"]
fn tl_oracle() {
    let (Some(data), Ok(dir)) = (archive::open(), std::env::var("ARCHDIFF_TL")) else { return };
    silence_panics();
    let hash: String = env("ARCHDIFF_TL_HASH", "70b2acaf".to_owned());
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_STAGE", "ps");
        std::env::set_var("ARCHDIFF_HASH", &hash);
        if std::env::var_os("ARCHDIFF_STEPS").is_none() {
            std::env::set_var("ARCHDIFF_STEPS", "3000000");
        }
    }
    let e = archive::compute(&data, "", 1).into_iter().next().expect("the program is in the archive");
    println!("== {} {} ({} B, wave64 {})", e.hash, e.name, e.program.code.len(), e.program.wave64);
    let code = e.program.patched_code();
    let list = victory_shader::gfx10::decode(&code).expect("decode");
    let tables: [u8; 2] = {
        let t: Vec<u8> = env("ARCHDIFF_TL_TABLES", "8,9".to_owned()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
        [t.first().copied().unwrap_or(8), t.get(1).copied().unwrap_or(9)]
    };
    let uses = census(&list, e.program.wave64, tables, &[10]);

    // What the dump holds.
    let root = PathBuf::from(&dir);
    let images_at = tl_dump::images_dir(&root);
    let mut images = images_at.as_deref().map(tl_dump::parse_images).unwrap_or_default();
    // `ARCHDIFF_TL_AFTER=<producer hash>`: where a snapshot taken right after that producer (`VICTORY_DUMP_AFTER`) holds
    // the same image (same `key=`) as one the consumer reads, the snapshot stands in for it: the A/B of "what the
    // producer wrote" against "what the consumer saw".
    if let (Ok(after), Some(dir)) = (std::env::var("ARCHDIFF_TL_AFTER"), images_at.as_deref()) {
        let snaps = tl_dump::parse_after_images(dir, after.trim());
        let mut swapped = 0;
        for i in images.iter_mut().filter(|i| i.key != 0) {
            // The last run of the producer (the highest `-after-<hash>-<n>`) is the one nearest the consumer.
            if let Some(s) = snaps.iter().rev().find(|s| s.key == i.key && s.raw.exists()) {
                i.raw = s.raw.clone();
                i.depth = s.depth;
                swapped += 1;
            }
        }
        println!("ARCHDIFF_TL_AFTER={after}: {swapped} image(s) taken from producer snapshots ({} snapshots in the dump)", snaps.len());
    }
    let views = std::env::var("ARCHDIFF_TL_VIEWS").map(PathBuf::from).unwrap_or_else(|_| tl_dump::views_dir_near(&root, tl_dump::images_frame(&images)));
    if let (Some(img), Some(v)) = (tl_dump::images_frame(&images), views.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix('f')).and_then(|n| n.parse::<u64>().ok())) {
        println!("frames: images {img}, views f{v}{}", if img != v { "  (MISMATCH: images and buffers are of different frames)" } else { "" });
    }
    let mut buffers = tl_dump::parse_buffers(&views);
    // A slot of this program whose buffer another program's block wrote first has no index line of its own.
    let own_block = tl_dump::parse_block_buffers(&views, &hash[..hash.len().min(8)]);
    println!("views: {} index lines, {} buffers named by this program's own [VIEWS] block", buffers.len(), own_block.len());
    buffers.extend(own_block);
    println!("dump: {} images, {} buffer views ({})", images.len(), buffers.len(), views.display());

    let p = ir::build(&code, e.program.wave64, e.program.vgprs).expect("ir");
    let io = io::raise(&p, &e.program).expect("io");
    let s = setup(&e.program, &p, &io, env("ARCHDIFF_SEED", 7u64), 0).expect("setup");
    let table_base = |root: u32| u64::from(s.wave.sgpr[tables[root as usize] as usize]);

    let any_label = env("ARCHDIFF_TL_ANY_LABEL", 0u8) != 0;
    let mut backing = TlBacking::default();
    let mut model: HashMap<u32, Img> = HashMap::new();
    let mut next_region = 0x20_0000_0000u64;
    let (mut have, mut missing) = (0, Vec::new());
    for ((rt, off), u) in &uses {
        let slot = off / 32;
        let kinds = u.kinds.iter().cloned().collect::<Vec<_>>().join(", ");
        let desc_at = table_base(*rt) + u64::from(*off);
        // A slot read by a buffer op too is a buffer (the census attributes a neighbouring sampler load to it).
        let is_image = u.kinds.iter().any(|k| k.starts_with("image")) && !u.kinds.iter().any(|k| k.contains("buffer_load"));
        if is_image {
            // Only this program's own dump: a slot number alone also names another shader's image (the h2-hair
            // run reused `CS_ResolveToGBufferTiled_0` images for TL slots). `ARCHDIFF_TL_ANY_LABEL=1` = any label.
            let own = |i: &tl_dump::ImageEntry| any_label || i.label.contains(&hash[..hash.len().min(8)]);
            let found = images.iter().rev().find(|i| i.root == *rt && i.slot == slot && i.raw.exists() && own(i));
            match found {
                Some(i) => {
                    let id = 0x1000 + model.len() as u32;
                    model.insert(id, Img::from_entry(i));
                    for k in 0..8u64 {
                        backing.desc.insert(desc_at + 4 * k, if k == 0 { id } else { 0 });
                    }
                    have += 1;
                    println!("  image  t{rt}+{off:#x} {kinds}: {}x{} vk{} dxgi{} from {} ({})", i.w, i.h, i.vkfmt, i.view_dxgi, i.raw.file_name().map_or_else(String::new, |n| n.to_string_lossy().into()), i.label);
                }
                None => {
                    backing.missing_slot(desc_at, *rt, *off, 8);
                    missing.push(format!("image t{rt}+{off:#x} ({kinds})"));
                    println!("  image  t{rt}+{off:#x} {kinds}: NOT DUMPED (seeded descriptor)");
                }
            }
        } else {
            match buffers.iter().rev().find(|b| b.root == *rt && b.slot == slot && b.file.exists()) {
                Some(b) => {
                    let bytes = std::fs::read(&b.file).unwrap_or_default();
                    let start = next_region;
                    next_region += (bytes.len() as u64 + 0xffff) & !0xffff;
                    next_region += 0x1_0000;
                    let structured = !u.raw_cb && b.stride >= 8 && b.full % u64::from(b.stride) == 0;
                    let (stride, records, oob) = if structured { (b.stride, (b.full / u64::from(b.stride)) as u32, 1) } else { (0, b.full.min(u64::from(u32::MAX)) as u32, 3) };
                    let w = [start as u32, (start >> 32) as u32 & 0xffff | stride << 16, records, victory_isa_ref::buffer::Vsharp::with_oob(0x0002_4fac, oob)];
                    for (k, x) in w.iter().enumerate() {
                        backing.desc.insert(desc_at + 4 * k as u64, *x);
                    }
                    println!("  buffer t{rt}+{off:#x} {kinds}: {} B of {} (stride {stride}, {})", bytes.len(), b.full, if structured { "structured" } else { "raw" });
                    backing.region(start, bytes);
                    have += 1;
                }
                None => {
                    backing.missing_slot(desc_at, *rt, *off, 4);
                    missing.push(format!("buffer t{rt}+{off:#x} ({kinds})"));
                    println!("  buffer t{rt}+{off:#x} {kinds}: NOT DUMPED (seeded descriptor)");
                }
            }
        }
    }
    println!("inputs: {} descriptors read, {have} dumped, {} missing", uses.len(), missing.len());
    if missing.iter().any(|m| m.starts_with("image")) {
        // What to ask the next load for: this program's own image slots (byte offsets, every table searched).
        let offs: BTreeSet<u32> = uses.iter().filter(|(_, u)| u.kinds.iter().any(|k| k.starts_with("image")) && !u.kinds.iter().any(|k| k.contains("buffer_load"))).map(|((_, o), _)| *o).collect();
        println!("NO VERDICT POSSIBLE: {} image slot(s) missing (a vacuous run if one is a G-buffer image; block-compressed textures [BC1/BC6H] and 1x1 stand-ins cannot be dumped and are seeded, that alone is not the cause). Ask the load for:", missing.iter().filter(|m| m.starts_with("image")).count());
        println!("  VICTORY_DUMP_IMAGES='{hash}:{}'", offs.iter().map(|o| format!("{o:#x}")).collect::<Vec<_>>().join("+"));
    }

    // The wave: 32 lanes of one pixel block.
    let (x0, y0): (u32, u32) = {
        let v: Vec<u32> = env("ARCHDIFF_TL_PIXEL", "1280,720".to_owned()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
        (v.first().copied().unwrap_or(1280), v.get(1).copied().unwrap_or(720))
    };
    let mut wave = s.wave.clone();
    let lanes = if e.program.wave64 { WAVE_LANES } else { 32 };
    wave.exec = if lanes >= 64 { u64::MAX } else { (1u64 << lanes) - 1 };
    for (reg, value) in &p.inputs {
        let Some((_, input)) = io.inputs.iter().find(|(v, _)| v == value) else { continue };
        for l in 0..lanes {
            let (px, py) = lane_pixel(x0, y0, l);
            let word = match input {
                Input::Position(0) => (px as f32 + 0.5).to_bits(),
                Input::Position(1) => (py as f32 + 0.5).to_bits(),
                Input::Position(2) => 0.5f32.to_bits(),
                Input::Position(_) => 1.0f32.to_bits(),
                Input::FrontFace => 1,
                _ => 0,
            };
            match reg {
                Reg::V(r) => wave.vgpr[*r as usize][l] = word,
                Reg::S(r) => wave.sgpr[*r as usize] = word,
                Reg::Scc => {}
            }
        }
    }

    let mut mem = Mem::new(env("ARCHDIFF_SEED", 7u64), Side::Native, s.windows.clone());
    for (k, &b) in code.iter().enumerate() {
        mem.poke(native::CODE_BASE + k as u64, 1, u64::from(b));
    }
    let missing_reads = backing.missing_reads.clone();
    fake::BACKING.with(|b| *b.borrow_mut() = Some(Box::new(backing)));
    MODEL.with(|m| *m.borrow_mut() = Some(model));
    let mut edges = BTreeMap::new();
    let clock = std::time::Instant::now();
    let run = native_group(&list, e.program.wave64, vec![wave], &mut mem, &s.pointers, &mut edges);
    // A descriptor load can be speculative. It does not by itself prove a texture sample.
    let reached: Vec<_> = missing_reads.borrow().iter().map(|(r, off)| format!("t{r}+{off:#x}")).collect();
    println!("missing descriptor slots read by wave: {reached:?}");
    println!("native wave: {:.1}s, {}", clock.elapsed().as_secs_f32(), run.as_ref().map(|_| "finished".to_owned()).unwrap_or_else(|e| format!("STOPPED: {e}")));
    TL_STATS.with(|t| println!("texel model: {:?}", t.borrow()));
    let mut hot: Vec<_> = edges.iter().collect();
    hot.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    println!("hottest back edges (loop head offset: trips): {:?}", hot.iter().take(8).map(|((_, at), n)| format!("{at:#x}:{n}")).collect::<Vec<_>>());
    if hot.is_empty() {
        println!("NO LIGHT LOOP RAN (0 back edges): the wave left at the class/G-buffer tests. Run `python3 -I scripts/hair_pixels.py {dir}` to see whether the dump holds any pixel of the program's material at all; a block of the wrong pixel (or an empty G-buffer, as in h5 at 45 s) reads like this.");
    }
    let Ok(runs) = run else { return };

    let lit: Option<(Vec<u8>, u32)> = std::env::var("ARCHDIFF_TL_LIT").ok().and_then(|v| {
        let (path, size) = v.rsplit_once(':')?;
        Some((std::fs::read(path).ok()?, size.split_once('x')?.0.parse().ok()?))
    });
    #[allow(clippy::type_complexity)] let mut by_lane: BTreeMap<usize, Vec<(u8, [Option<u32>; 4])>> = BTreeMap::new();
    for (lane, target, ch) in &runs[0].exports {
        by_lane.entry(*lane).or_default().push((*target, *ch));
    }
    println!("lane  pixel        mrt0 (native, f32)                         dumped lit (RGBA16F)");
    for l in 0..lanes {
        let (px, py) = lane_pixel(x0, y0, l);
        let f = |c: &Option<u32>| c.map_or(f32::NAN, f32::from_bits);
        let mrt0 = by_lane.get(&l).and_then(|v| v.iter().find(|(t, _)| *t == 0)).map(|(_, c)| c.iter().map(f).collect::<Vec<_>>());
        let dumped = lit.as_ref().and_then(|(raw, w)| lit_at(raw, *w, px, py));
        let sci = |v: &Option<Vec<f32>>| v.as_ref().map(|c| c.iter().map(|x| format!("{x:.3e}")).collect::<Vec<_>>().join(" "));
        println!("{l:4}  ({px:4},{py:4})  native {}  dumped {}", sci(&mrt0).unwrap_or_default(), sci(&dumped.map(|d| d.to_vec())).unwrap_or_default());
    }
}

#[test]
fn quads_tile_an_8x4_block() {
    let px: BTreeSet<(u32, u32)> = (0..32).map(|l| lane_pixel(100, 50, l)).collect();
    assert_eq!(px.len(), 32);
    assert!(px.iter().all(|&(x, y)| (100..108).contains(&x) && (50..54).contains(&y)));
    assert_eq!(lane_pixel(0, 0, 3), (1, 1));
    assert_eq!(lane_pixel(0, 0, 4), (2, 0));
}
