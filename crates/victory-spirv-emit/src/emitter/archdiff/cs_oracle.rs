//! `ARCHDIFF_CS_ORACLE=<dump dir>:<hash>`: any compute program run on the console reference
//! (`victory-isa-ref`), one workgroup at a time, on the inputs a live load dumped, and its stores
//! compared with the **post-dispatch** state the dump took of the same images / buffers.
//!
//! Generalises `tl_oracle.rs` (a pixel wave): the descriptors, the texel model and the buffer
//! backing are the same (`tl_dump`, `tl_image`); what is new is the compute inputs (group id, thread
//! ids), the recording of `image_store`s (`tl_image::STORES`) and of buffer stores (`Mem::log`),
//! and the comparison with the dumped output. An image the program writes is dumped right after its
//! dispatch (`img_dump`), so the dumped texel at a store's coordinate is the value the GPU wrote
//! (unless a later writer of the same frame overwrote it before the copy: none is queued between).
//!
//! * `ARCHDIFF_CS_ORACLE=<dir>:<hash>`: `<dir>` holds `images/index.txt` (or is it, or is a run dir
//!   with `at-*/images`); `<hash>` is the program's content hash prefix.
//! * `ARCHDIFF_CS_FRAME_DUMP=<frame-dump.txt>` (default `<dir>/../frame-dump.txt`, `<dir>/frame-dump.txt`):
//!   the `[VIEWS]` block of the program says which `.bin` is which slot (and image slots' keys).
//! * `ARCHDIFF_CS_BLOCK=6` selects the printed [VIEWS] block number (default first matching dispatch).
//! * `ARCHDIFF_CS_VIEWS=<bin dir>` (default `<dir>/../views`, `<dir>/views`).
//! * `ARCHDIFF_CS_GROUPS=1,2,3` or `scan:<n>:<max>` (n groups spread over `0..max`; default `scan:48:20000`).
//! * `ARCHDIFF_CS_TABLES=4,5` (the SGPRs of table 0 / 1; table 1 is also found through `s_mov sN, s5`).
//! * `ARCHDIFF_CS_CONSTANTS=0,0` supplies decimal root words in layout order when absent from the dump.
//! * `ARCHDIFF_CS_SHOW=<n>` mismatches printed per target (default 6).
//! * `ARCHDIFF_STEPS` bounds one wave (default 3,000,000).
//!
//! `cargo nextest run -p victory-spirv-emit cs_oracle --run-ignored all --no-capture`.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use victory_isa_ref::WAVE_LANES;
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::io::{self, Input};
use victory_shader::ir::{self, Reg};

use super::archive;
use super::cs_views::{parse_frame_image_keys, parse_frame_views};
use super::fake::{self, Mem, Side};
use super::native;
use super::run::{setup, silence_panics};
use super::tl_dump::{self, TlBacking};
use super::tl_image::{Img, MODEL, STORES, TL_STATS};
use super::tl_oracle::census;
use super::wg::native_group;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Groups to run: `a,b,c` or `scan:<n>:<max>`.
pub(super) fn groups(spec: &str) -> Vec<u32> {
    if let Some(r) = spec.strip_prefix("scan:") {
        let v: Vec<u32> = r.split(':').filter_map(|x| x.parse().ok()).collect();
        let (n, max) = (v.first().copied().unwrap_or(48).max(1), v.get(1).copied().unwrap_or(20000).max(1));
        return (0..n).map(|k| (u64::from(k) * u64::from(max) / u64::from(n)) as u32).collect();
    }
    spec.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

/// Whether two stored words are the same value: bit-equal, or (float formats) within f16 rounding.
pub(super) fn same_value(a: u32, b: u32, floats: bool) -> bool {
    if a == b {
        return true;
    }
    if !floats {
        return false;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    x.is_finite() && y.is_finite() && (x - y).abs() <= 2e-3 * x.abs().max(y.abs()) + 4e-3
}

/// Per-target tally of native stores against the dumped result.
#[derive(Default, Debug)]
struct Tally {
    stores: u64,
    native_nonzero: u64,
    dumped_nonzero: u64,
    equal: u64,
    native_nz_dumped_zero: u64,
    native_zero_dumped_nz: u64,
    differ_both_nz: u64,
    max_native: u32,
    examples: Vec<String>,
}

impl Tally {
    fn add(&mut self, at: String, native: &[u32], dumped: &[u32], floats: bool, show: usize) {
        self.stores += 1;
        let (nn, dn) = (native.iter().any(|w| *w != 0), dumped.iter().any(|w| *w != 0));
        self.native_nonzero += u64::from(nn);
        self.dumped_nonzero += u64::from(dn);
        self.max_native = self.max_native.max(native.first().copied().unwrap_or(0));
        let eq = native.iter().zip(dumped).all(|(a, b)| same_value(*a, *b, floats));
        let kind = if eq {
            self.equal += 1;
            return;
        } else if nn && !dn {
            self.native_nz_dumped_zero += 1;
            "native>0 dumped=0"
        } else if !nn && dn {
            self.native_zero_dumped_nz += 1;
            "native=0 dumped>0"
        } else {
            self.differ_both_nz += 1;
            "both nonzero, differ"
        };
        if self.examples.len() < show {
            self.examples.push(format!("{at} {kind}: native {native:x?} dumped {dumped:x?}"));
        }
    }
}

/// The SGPR a `s_mov_b32 sN, s<table 1>` copies table 1's pointer to (the programs keep table 0's
/// pair in `s[4:5]` and park table 1 elsewhere because they zero `s5`).
fn table1_aliases(list: &[victory_shader::gfx10::Instruction], wave64: bool, table1: u8) -> Vec<u8> {
    list.iter()
        .filter(|i| i.name() == Some("s_mov_b32"))
        .filter_map(|i| match i.fields(wave64) {
            Fields::Sop { dst: Some(Operand::Scalar { code: d, .. }), src, .. } if matches!(src.as_slice(), [Operand::Scalar { code: s, .. }] if *s == table1) => Some(d),
            _ => None,
        })
        .collect()
}

#[test]
#[ignore = "needs ARCHDIFF_CS_ORACLE=<dump dir>:<hash> and the archive"]
fn cs_oracle() {
    let (Some(data), Ok(spec)) = (archive::open(), std::env::var("ARCHDIFF_CS_ORACLE")) else { return };
    silence_panics();
    let (dir, hash) = spec.rsplit_once(':').map(|(d, h)| (d.to_owned(), h.to_owned())).unwrap_or((spec.clone(), String::new()));
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_STAGE", "cs");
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
        let t: Vec<u8> = env("ARCHDIFF_CS_TABLES", "4,5".to_owned()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
        [t.first().copied().unwrap_or(4), t.get(1).copied().unwrap_or(5)]
    };
    let alias = table1_aliases(&list, e.program.wave64, tables[1]);
    println!("tables s{} / s{} (table 1 also through {alias:?})", tables[0], tables[1]);
    let uses = census(&list, e.program.wave64, tables, &alias);

    let root = PathBuf::from(&dir);
    let parent = root.parent().map(PathBuf::from).unwrap_or_default();
    let pick = |env_key: &str, names: &[PathBuf]| std::env::var(env_key).map(PathBuf::from).ok().or_else(|| names.iter().find(|p| p.exists()).cloned());
    let frame_dump = pick("ARCHDIFF_CS_FRAME_DUMP", &[parent.join("frame-dump.txt"), root.join("frame-dump.txt")]).unwrap_or_default();
    let views = pick("ARCHDIFF_CS_VIEWS", &[parent.join("views"), root.join("views")]).unwrap_or_default();
    let label = &e.hash[..e.hash.len().min(16)];
    let images: Vec<_> = tl_dump::images_dir(&root).map(|d| tl_dump::parse_images(&d)).unwrap_or_default();
    let own: Vec<_> = images.iter().filter(|i| i.label.starts_with(label)).collect();
    let number = std::env::var("ARCHDIFF_CS_BLOCK").ok().map(|n| n.parse::<u32>().expect("block number"));
    let text = std::fs::read_to_string(&frame_dump).unwrap_or_default();
    let selected = super::cs_views::block(&text, label, number);
    assert!(number.is_none() || selected.is_some(), "no block {number:?} for {label} in {}", frame_dump.display());
    let keys = parse_frame_image_keys(selected.unwrap_or_default());
    let buffers = parse_frame_views(selected.unwrap_or_default(), &views);
    println!("dump: {} images ({} of this program), {} buffer views, {} image keys ({} / {})", images.len(), own.len(), buffers.len(), keys.len(), frame_dump.display(), views.display());

    let p = ir::build(&code, e.program.wave64, e.program.vgprs).expect("ir");
    let io = io::raise(&p, &e.program).expect("io");
    let mut s = setup(&e.program, &p, &io, env("ARCHDIFF_SEED", 7u64), 0).expect("setup");
    let mut regs = Vec::new();
    for param in &e.program.layout {
        if param.root == victory_shader::native::RootType::Constants {
            let first = usize::from(param.user_data);
            for r in first..first + param.sgprs.min(64) as usize {
                if !regs.contains(&r) {
                    regs.push(r);
                }
            }
        }
    }
    if let Ok(spec) = std::env::var("ARCHDIFF_CS_CONSTANTS") {
        let words: Vec<u32> = spec.split(',').map(|v| v.trim().parse().expect("decimal constant")).collect();
        assert_eq!(regs.len(), words.len(), "root constants for {regs:?}");
        for (&r, word) in regs.iter().zip(words) {
            s.wave.sgpr[r] = word;
        }
        println!("root constants s{regs:?} supplied: {spec}");
    } else if !regs.is_empty() {
        let captured = selected.and_then(super::cs_views::slot1);
        for param in &e.program.layout {
            if param.root != victory_shader::native::RootType::Constants {
                continue;
            }
            let first = usize::from(param.user_data);
            let count = param.sgprs.min(64) as usize;
            if param.slot == 1 && let Some(words) = captured.as_ref().and_then(|v| v.get(..count)) {
                s.wave.sgpr[first..first + count].copy_from_slice(words);
                println!("root constants slot1 captured: {words:?}");
            } else {
                println!("WARNING: root constants slot{} are seeded, not captured", param.slot);
            }
        }
    }
    let table_base = |r: u32| u64::from(s.wave.sgpr[tables[r as usize] as usize]);

    // `ARCHDIFF_CS_PATCH=t1+0xc0:0=32,t1+0x100:0=0`: dumped words to set (counters a dump caught after
    // the frame cleared them, `<table>+<offset>:<word index>=<value>`, decimal or 0x hex).
    let patches: Vec<(String, usize, u32)> = env("ARCHDIFF_CS_PATCH", String::new())
        .split(',')
        .filter_map(|p| {
            let (n, rest) = p.trim().split_once(':')?;
            let (w, v) = rest.split_once('=')?;
            let num = |s: &str| s.strip_prefix("0x").map_or_else(|| s.parse::<u64>().ok(), |h| u64::from_str_radix(h, 16).ok());
            Some((n.to_owned(), num(w)? as usize, num(v)? as u32))
        })
        .collect();
    let mut backing = TlBacking::default();
    let mut model: HashMap<u32, Img> = HashMap::new();
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut buf_names: Vec<(u64, Vec<u8>, String)> = Vec::new();
    let mut next_region = 0x20_0000_0000u64;
    let mut missing = Vec::new();
    let mut have = 0;
    for ((rt, off), u) in &uses {
        let slot = off / 32;
        let kinds = u.kinds.iter().cloned().collect::<Vec<_>>().join(", ");
        let desc_at = table_base(*rt) + u64::from(*off);
        let name = format!("t{rt}+{off:#x}");
        // Reused SGPRs can leave both image and buffer uses in the linear
        // census. The actual table identifies the hair colour LUT at +0x400.
        let is_image = keys.contains_key(&(*rt, *off))
            || (u.kinds.iter().any(|k| k.starts_with("image")) && !u.kinds.iter().any(|k| k.contains("buffer_")));
        if is_image {
            let by_slot = own.iter().rev().find(|i| i.root == *rt && i.slot == slot && i.raw.exists());
            let by_key = || keys.get(&(*rt, *off)).and_then(|k| own.iter().rev().chain(images.iter().rev().filter(|i| !i.label.starts_with(label)).collect::<Vec<_>>().iter()).find(|i| i.key == *k && i.raw.exists()).copied());
            let image = if number.is_some() { by_key() } else { by_slot.copied().or_else(by_key) };
            match image {
                Some(i) => {
                    let id = 0x1000 + model.len() as u32;
                    model.insert(id, Img { w: i.w, h: i.h, vkfmt: i.vkfmt, view_dxgi: i.view_dxgi, data: std::fs::read(&i.raw).unwrap_or_default() });
                    names.insert(id, name.clone());
                    for k in 0..8u64 {
                        backing.desc.insert(desc_at + 4 * k, if k == 0 { id } else { 0 });
                    }
                    have += 1;
                    println!("  image  {name} {kinds}: {}x{} vk{} dxgi{} key {:#x} from {} ({})", i.w, i.h, i.vkfmt, i.view_dxgi, i.key, i.raw.file_name().map_or_else(String::new, |n| n.to_string_lossy().into()), if i.label.starts_with(label) { "own dispatch" } else { "OTHER shader's dump" });
                }
                None => {
                    missing.push(format!("image {name} ({kinds})"));
                    println!("  image  {name} {kinds}: NOT DUMPED (seeded descriptor)");
                }
            }
        } else {
            match buffers.iter().rev().find(|b| b.root == *rt && b.slot == slot && b.file.exists()) {
                Some(b) => {
                    let mut bytes = std::fs::read(&b.file).unwrap_or_default();
                    for (n, w, v) in patches.iter().filter(|(n, ..)| *n == name) {
                        if let Some(dst) = bytes.get_mut(w * 4..w * 4 + 4) {
                            dst.copy_from_slice(&v.to_le_bytes());
                            println!("  patch  {n} word {w} = {v:#x}");
                        }
                    }
                    let start = next_region;
                    next_region += (bytes.len() as u64 + 0xffff) & !0xffff;
                    next_region += 0x1_0000;
                    let idx = u.kinds.iter().any(|k| k.contains("idxen"));
                    // A typed access (`buffer_load_format_x`: R32 = 4 bytes, `..xyzw` = 16) takes its element size
                    // from the V#; the dump's stride word is the host stamp's (junk for those views).
                    let typed = u.kinds.iter().filter_map(|k| k.split("_format_").nth(1).map(|c| 4 * c.split(' ').next().map_or(1, str::len) as u32)).max();
                    // The blendshape index SRV is R16_UINT (stamp code 52). Its
                    // single result occupies a VGPR but only two bytes in memory.
                    let r16 = typed.is_some() && b.stride == 0x4300_0002;
                    let stride_w = if r16 { 2 } else { typed.unwrap_or(b.stride) };
                    let structured = !u.raw_cb && (idx || b.stride >= 8) && (1..=0x3fff).contains(&stride_w) && (typed.is_some() || b.full % u64::from(stride_w) == 0);
                    let (stride, records, oob) = if structured { (stride_w, (b.full / u64::from(stride_w)) as u32, 1) } else { (0, b.full.min(u64::from(u32::MAX)) as u32, 3) };
                    let word3 = if r16 { (11 << 12) | 0xfac } else { 0x0002_4fac };
                    let w = [start as u32, (start >> 32) as u32 & 0xffff | stride << 16, records, victory_isa_ref::buffer::Vsharp::with_oob(word3, oob)];
                    for (k, x) in w.iter().enumerate() {
                        backing.desc.insert(desc_at + 4 * k as u64, *x);
                    }
                    println!("  buffer {name} {kinds}: {} B of {} (stride {stride}, {})", bytes.len(), b.full, if structured { "structured" } else { "raw" });
                    buf_names.push((start, bytes.clone(), name));
                    backing.region(start, bytes);
                    have += 1;
                }
                None => {
                    missing.push(format!("buffer {name} ({kinds})"));
                    println!("  buffer {name} {kinds}: NOT DUMPED (seeded descriptor)");
                }
            }
        }
    }
    println!("inputs: {} descriptors read, {have} dumped, {} missing", uses.len(), missing.len());

    let threads = match &e.program.io {
        victory_shader::native::StageIo::Cs(cs) => cs.threads.map(|t| t.max(1)),
        _ => [1, 1, 1],
    };
    let total = threads[0] * threads[1] * threads[2];
    let lanes = if e.program.wave64 { WAVE_LANES } else { 32 };
    let nwaves = (total as usize).div_ceil(lanes);
    let list_groups = groups(&env("ARCHDIFF_CS_GROUPS", "scan:48:20000".to_owned()));
    let show: usize = env("ARCHDIFF_CS_SHOW", 6);
    // `ARCHDIFF_CS_YZ=y,z`: the group id's other components (default 0,0).
    let yz: [u32; 2] = {
        let v: Vec<u32> = env("ARCHDIFF_CS_YZ", "0,0".to_owned()).split(',').filter_map(|x| x.trim().parse().ok()).collect();
        [v.first().copied().unwrap_or(0), v.get(1).copied().unwrap_or(0)]
    };
    println!("group inputs: {:?}; threads {threads:?}, {nwaves} wave(s)", p.inputs.iter().filter_map(|(r, v)| io.inputs.iter().find(|(x, _)| x == v).map(|(_, i)| format!("{r:?}={i:?}"))).collect::<Vec<_>>());
    fake::BACKING.with(|b| *b.borrow_mut() = Some(Box::new(backing)));
    MODEL.with(|m| *m.borrow_mut() = Some(model));

    let mut image_tally: BTreeMap<String, Tally> = BTreeMap::new();
    let mut buffer_tally: BTreeMap<String, Tally> = BTreeMap::new();
    let (mut finished, mut stopped) = (0, Vec::new());
    let clock = std::time::Instant::now();
    for &g in &list_groups {
        let mut waves = Vec::new();
        for w in 0..nwaves {
            let mut wave = s.wave.clone();
            let live = (total as usize - w * lanes).min(lanes);
            wave.exec = if live >= 64 { u64::MAX } else { (1u64 << live) - 1 };
            for (reg, value) in &p.inputs {
                let Some((_, input)) = io.inputs.iter().find(|(v, _)| v == value) else { continue };
                for l in 0..live {
                    let id = (w * lanes + l) as u32;
                    let local = [id % threads[0], id / threads[0] % threads[1], id / (threads[0] * threads[1])];
                    let word = match input {
                        Input::ThreadIdInGroup(c) => local[*c as usize % 3],
                        Input::GroupId(0) => g,
                        Input::GroupId(c) => yz[(*c as usize).clamp(1, 2) - 1],
                        _ => 0,
                    };
                    match reg {
                        Reg::V(r) => wave.vgpr[*r as usize][l] = word,
                        Reg::S(r) => wave.sgpr[*r as usize] = word,
                        Reg::Scc => {}
                    }
                }
            }
            waves.push(wave);
        }
        let mut mem = Mem::new(env("ARCHDIFF_SEED", 7u64), Side::Native, s.windows.clone());
        for (k, &b) in code.iter().enumerate() {
            mem.poke(native::CODE_BASE + k as u64, 1, u64::from(b));
        }
        STORES.with(|s| s.borrow_mut().clear());
        let mut edges = BTreeMap::new();
        match native_group(&list, e.program.wave64, waves, &mut mem, &s.pointers, &mut edges) {
            Ok(_) => finished += 1,
            Err(err) => {
                stopped.push(format!("group {g}: {err}"));
                continue;
            }
        }
        for (id, x, y, vals) in STORES.with(|s| s.borrow().clone()) {
            let n = names.get(&id).cloned().unwrap_or_else(|| format!("T# {id:#x} (not dumped)"));
            let dumped = MODEL.with(|m| m.borrow().as_ref().and_then(|m| m.get(&id)).and_then(|i| i.texel(x, y).map(|t| (t, i.channels(), i.vkfmt))));
            let Some((texel, ch, vk)) = dumped else {
                image_tally.entry(format!("{n} (no dumped image)")).or_default().stores += 1;
                continue;
            };
            let floats = matches!(vk, 9 | 16 | 70 | 76 | 83 | 97 | 37 | 43 | 44 | 50);
            let k = ch.min(vals.len()).max(1);
            // Float views give the texel as the f32 a load returns; compare as f32 bits of the stored word.
            image_tally.entry(n.clone()).or_default().add(format!("g{g} ({x},{y})"), &vals[..k], &texel[..k], floats, show);
        }
        for &(at, bytes, value, _) in &mem.log {
            let Some((start, data, n)) = buf_names.iter().find(|(s0, d, _)| at >= *s0 && at < s0 + d.len() as u64) else { continue };
            let o = (at - start) as usize;
            let Some(b) = data.get(o..o + bytes as usize) else { continue };
            let dumped = b.iter().enumerate().fold(0u64, |v, (k, x)| v | u64::from(*x) << (8 * k));
            buffer_tally.entry(n.clone()).or_default().add(format!("g{g} +{o:#x}"), &[value as u32], &[dumped as u32], false, show);
        }
    }
    println!("native: {finished} of {} groups finished in {:.1}s; {} stopped", list_groups.len(), clock.elapsed().as_secs_f32(), stopped.len());
    for s in stopped.iter().take(4) {
        println!("  stopped {s}");
    }
    TL_STATS.with(|t| println!("texel model: {:?}", t.borrow()));
    for (kind, tally) in [("image", &image_tally), ("buffer", &buffer_tally)] {
        for (n, t) in tally {
            println!("{kind} store {n}: {} stores, native nonzero {}, dumped nonzero {}, equal {}, native>0/dumped 0: {}, native 0/dumped>0: {}, both nonzero differ: {}, max native word {:#x}", t.stores, t.native_nonzero, t.dumped_nonzero, t.equal, t.native_nz_dumped_zero, t.native_zero_dumped_nz, t.differ_both_nz, t.max_native);
            for x in &t.examples {
                println!("    {x}");
            }
        }
    }
}

#[test]
fn group_specs_parse() {
    assert_eq!(groups("3,5, 9"), vec![3, 5, 9]);
    assert_eq!(groups("scan:4:100"), vec![0, 25, 50, 75]);
    assert!(same_value(0x3f800000, 0x3f800001, true));
    assert!(!same_value(0x3f800000, 0x3f800001, false));
    let mut t = Tally::default();
    t.add("a".into(), &[1], &[0], false, 2);
    t.add("b".into(), &[0], &[0], false, 2);
    assert_eq!((t.stores, t.native_nz_dumped_zero, t.equal), (2, 1, 1));
}
